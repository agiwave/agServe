// Per-layer embedding (PLE) module: per-stream RMSNorm, signed-sqrt gate,
// dilated depthwise conv with dil=3/K=4/H=9, residual add and history advance.
#include <ace.h>

#include "agserve/core/backend/ace_bridge.h"
#include "agserve/core/module.h"
#include "agserve/core/op.h"
#include "agserve/core/registry.h"

// IQ4_NL table gather + dequantize (kind 3). Used when the PLE embedding table
// is resident on the PLE device (GPU VRAM) instead of the host mmap.
ACE_KERNEL(ags_ple_embed_gather,
    float ags_ple_embed_iq4nl_value(int i) {
        if (i == 0) return -127.0f;
        if (i == 1) return -104.0f;
        if (i == 2) return -83.0f;
        if (i == 3) return -65.0f;
        if (i == 4) return -49.0f;
        if (i == 5) return -35.0f;
        if (i == 6) return -22.0f;
        if (i == 7) return -10.0f;
        if (i == 8) return 1.0f;
        if (i == 9) return 13.0f;
        if (i == 10) return 25.0f;
        if (i == 11) return 38.0f;
        if (i == 12) return 53.0f;
        if (i == 13) return 69.0f;
        if (i == 14) return 89.0f;
        return 113.0f;
    }
    void ags_ple_embed_gather(int M, int heads, int head_dim, unsigned char* table,
                              int* rows, ACE_T* out) {
        // One block per (token, head); each thread writes one output element
        // of the 128-element head row (4 blocks of 32, 18 bytes per block).
        int bid = GID / BSIZE;
        if (bid >= M * heads) return;
        int e = LID;
        if (e >= head_dim) return;
        int blocks = head_dim / 32;
        int row_bytes = blocks * 18;
        long long row = (long long)rows[bid];
        int b = e / 32;
        int j = e - b * 32;
        long long p = row * (long long)row_bytes + (long long)(b * 18);
        int hb = (int)table[p] | ((int)table[p + 1] << 8);
        float d = k_f16_to_f32((unsigned short)hb);
        int qs = (int)table[p + 2 + (j & 15)];
        int idx;
        if (j < 16) idx = qs & 15;
        else idx = qs >> 4;
        out[bid * head_dim + e] = k_from_float(d * ags_ple_embed_iq4nl_value(idx));
    }
)

ACE_KERNEL(ags_ple_norm,
    void ags_ple_norm(int M, int hc, int D, float eps, ACE_T* x, ACE_T* gamma, ACE_T* y) {
        // One block per (token, stream) row so decode (m=1) uses 256 threads
        // per row instead of a single serial lane over D elements.
        ACE_SHARED(float, work, 256);
        int bid = GID / BSIZE;
        if (bid >= M * hc) return;
        int c = bid % hc;
        int base = bid * D;
        int gbase = c * D;
        float ss = 0.0f;
        for (int d = LID; d < D; d += BSIZE) {
            float v = k_to_float(x[base + d]);
            ss += v * v;
        }
        k_reduce_sum(ss, work);
        float scale = krsqrt(work[0] / (float)D + eps);
        for (int d = LID; d < D; d += BSIZE) {
            y[base + d] = k_from_float(k_to_float(x[base + d]) * scale * k_to_float(gamma[gbase + d]));
        }
    }
)

ACE_KERNEL(ags_ple_gate,
    void ags_ple_gate(int M, int hc, int D, ACE_T* ple_kn, ACE_T* ple_qn,
                      ACE_T* ple_val, ACE_T* gv) {
        // One block per (token, stream) row: block reduction for the dot
        // product, then all lanes write the gated value vector.
        ACE_SHARED(float, work, 256);
        int bid = GID / BSIZE;
        if (bid >= M * hc) return;
        int m = bid / hc;
        int base = bid * D;
        float acc = 0.0f;
        for (int d = LID; d < D; d += BSIZE) {
            acc += k_to_float(ple_kn[base + d]) * k_to_float(ple_qn[base + d]);
        }
        k_reduce_sum(acc, work);
        float s = work[0] / ksqrt((float)D);
        float mag = ksqrt(kmax(kabs(s), 1.0e-6f));
        float sign;
        if (s > 0.0f) sign = 1.0f;
        else if (s < 0.0f) sign = -1.0f;
        else sign = 0.0f;
        float sg = 1.0f / (1.0f + kexp(-sign * mag));
        for (int d = LID; d < D; d += BSIZE) {
            gv[base + d] = k_from_float(sg * k_to_float(ple_val[m * D + d]));
        }
    }
)

ACE_KERNEL(ags_ple_conv_add,
    void ags_ple_conv_add(int M, int ch, int tap, int dil, int H,
                          unsigned short* conv_w, ACE_T* hist, ACE_T* gvn, ACE_T* gv,
                          int* token_state_slot, int* token_local, ACE_T* h) {
        int gid = GID;
        if (gid >= M * ch) return;
        int t = gid / ch;
        int c = gid - t * ch;
        int slot = (int)token_state_slot[t];
        int local = (int)token_local[t];
        int row_base = t - local;
        int hbase = slot * ch * H + c * H;
        float sum = 0.0f;
        for (int k = 0; k < tap; ++k) {
            int p = local - (tap - 1 - k) * dil;
            float x;
            if (p >= 0) {
                x = k_to_float(gvn[(row_base + p) * ch + c]);
            } else {
                x = k_to_float(hist[hbase + H + p]);
            }
            int wb = c * tap + k;
            sum += x * k_f16_to_f32(conv_w[wb]);
        }
        float act = sum / (1.0f + kexp(-sum));
        h[gid] = k_from_float(k_to_float(h[gid]) + k_to_float(gv[gid]) + act);
    }
)

ACE_KERNEL(ags_ple_hist_upd,
    void ags_ple_hist_upd(int ch, int H, int n_batch_seqs, ACE_T* gvn, ACE_T* hist,
                          int* seq_state_slot, int* seq_tok_start, int* seq_tok_count) {
        int gid = GID;
        if (gid >= n_batch_seqs * ch) return;
        int s = gid / ch;
        int c = gid - s * ch;
        int slot = (int)seq_state_slot[s];
        int start = (int)seq_tok_start[s];
        int count = (int)seq_tok_count[s];
        int hbase = slot * ch * H + c * H;
        float nh[9];
        for (int row = 0; row < H; ++row) {
            int i = count + row;
            if (i < H) {
                nh[row] = k_to_float(hist[hbase + i]);
            } else {
                nh[row] = k_to_float(gvn[(start + i - H) * ch + c]);
            }
        }
        for (int row = 0; row < H; ++row) {
            hist[hbase + row] = k_from_float(nh[row]);
        }
    }
)

namespace {

using agserve::core::ComputeModule;
using agserve::core::ModuleInfo;
using agserve::core::OpCall;
using agserve::core::OpCode;
using agserve::core::PerLayerEmbeddingArgs;
using agserve::core::Status;
using agserve::core::StatusCode;
using agserve::modules::AceBuffer;
using agserve::modules::AceDevice;
using agserve::modules::CheckAce;
using agserve::modules::LaunchKernelAsync;

class PerLayerEmbeddingModule final : public ComputeModule {
public:
    ModuleInfo info() const override {
        return ModuleInfo{"per_layer_embedding", "per_layer_embedding",
                          {OpCode::kPerLayerEmbedding}};
    }

    Status Execute(const OpCall& call) override {
        if (call.op != OpCode::kPerLayerEmbedding) {
            return Status::Error(StatusCode::kInvalidArgument, "per_layer_embedding: unexpected op");
        }
        const auto* a = static_cast<const PerLayerEmbeddingArgs*>(call.args);
        if (!a || a->m <= 0 || a->d <= 0) {
            return Status::Error(StatusCode::kInvalidArgument, "per_layer_embedding: invalid args");
        }
        int m = static_cast<int>(a->m);
        int d = static_cast<int>(a->d);
        int hc = static_cast<int>(a->hc);
        int ch = hc * d;
        float eps = a->eps;
        ace_device_t dev = AceDevice(call.device);
        void* stream = call.stream;
        ace_error_t err = ACE_ERROR;

        if (a->kind == 0) {  // gate_norm
            int total = m * hc;
            // ple_kn = RMSNorm_D(ple_key, norm_key)
            void* a1[] = {&m, &hc, &d, &eps, AceBuffer(a->ple_key),
                          AceBuffer(a->norm_key), AceBuffer(a->gv)};
            int s1[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(float), 0, 0, 0};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_ple_norm(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(total) * 256, 256, a1, s1, 7);
            if (err != ACE_OK) return CheckAce(err, "ple_norm_key");
            // ple_qn = RMSNorm_D(h, norm_query) -> reuse gvn as temp
            void* a2[] = {&m, &hc, &d, &eps, AceBuffer(a->h),
                          AceBuffer(a->norm_query), AceBuffer(a->gvn)};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_ple_norm(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(total) * 256, 256, a2, s1, 7);
            if (err != ACE_OK) return CheckAce(err, "ple_norm_query");
            // gv = gate * ple_val
            void* a3[] = {&m, &hc, &d, AceBuffer(a->gv), AceBuffer(a->gvn),
                          AceBuffer(a->ple_val), AceBuffer(a->gv)};
            int s3[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_ple_gate(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(total) * 256, 256, a3, s3, 7);
            if (err != ACE_OK) return CheckAce(err, "ple_gate");
            // gvn = RMSNorm_D(gv, norm_conv)
            void* a4[] = {&m, &hc, &d, &eps, AceBuffer(a->gv),
                          AceBuffer(a->norm_conv), AceBuffer(a->gvn)};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_ple_norm(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(total) * 256, 256, a4, s1, 7);
        } else if (a->kind == 1) {  // conv_add
            int tap = 4;
            int dil = 3;
            int hist_h = 9;
            void* args[] = {&m, &ch, &tap, &dil, &hist_h, AceBuffer(a->conv_w),
                            AceBuffer(a->hist), AceBuffer(a->gvn), AceBuffer(a->gv),
                            AceBuffer(a->token_state_slot), AceBuffer(a->token_local),
                            AceBuffer(a->h)};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                           0, 0, 0, 0, 0, 0, 0};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_ple_conv_add(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(m) * ch, 256, args, sizes, 12);
        } else if (a->kind == 2) {  // hist_upd
            int hist_h = 9;
            int nb = static_cast<int>(a->n_batch_seqs);
            void* args[] = {&ch, &hist_h, &nb, AceBuffer(a->gvn), AceBuffer(a->hist),
                            AceBuffer(a->seq_state_slot), AceBuffer(a->seq_tok_start),
                            AceBuffer(a->seq_tok_count)};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_ple_hist_upd(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(nb) * ch, 256, args, sizes, 8);
        } else if (a->kind == 3) {  // embed_gather (device-resident IQ4_NL table)
            int heads = static_cast<int>(a->d / 128);
            int head_dim = 128;
            void* args[] = {&m, &heads, &head_dim, AceBuffer(a->table),
                            AceBuffer(a->rows), AceBuffer(a->emb)};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_ple_embed_gather(),
                                    ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(m) * heads * head_dim, head_dim,
                                    args, sizes, 6);
        } else {
            return Status::Error(StatusCode::kInvalidArgument, "per_layer_embedding: unknown kind");
        }
        return CheckAce(err, "per_layer_embedding");
    }
};

}  // namespace

AGSERVE_REGISTER_MODULE(PerLayerEmbeddingModule)
