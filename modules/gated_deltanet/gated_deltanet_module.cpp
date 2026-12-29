// Gated DeltaNet mixer module (Qwen4 linear-attention layers).
// All compute runs through AgCompute kernels; state layouts are paged by
// sequence slot so one forward batch may mix prefill chunks and decode steps.
#include <ace.h>

#include "agserve/core/backend/ace_bridge.h"
#include "agserve/core/module.h"
#include "agserve/core/op.h"
#include "agserve/core/registry.h"

ACE_KERNEL(ags_gdn_prep_conv,
    void ags_gdn_prep_conv(int M, int C, int tap, ACE_T* qkv, ACE_T* conv_w, ACE_T* hist,
                           int* token_state_slot, int* token_local, ACE_T* h) {
        int gid = GID;
        if (gid >= M * C) return;
        int t = gid / C;
        int c = gid - t * C;
        int slot = (int)token_state_slot[t];
        int local = (int)token_local[t];
        int row_base = t - local;
        float sum = 0.0f;
        for (int k = 0; k < tap; ++k) {
            int j = local - tap + 1 + k;
            float x;
            if (j >= 0) {
                x = k_to_float(qkv[(row_base + j) * C + c]);
            } else {
                x = k_to_float(hist[slot * C * 3 + c * 3 + local + k]);
            }
            sum += x * k_to_float(conv_w[c * tap + k]);
        }
        h[gid] = k_from_float(sum / (1.0f + kexp(-sum)));
    }
)

ACE_KERNEL(ags_gdn_prep_l2,
    void ags_gdn_prep_l2(int M, int C, int qk_heads, int s_dim, float eps, ACE_T* h) {
        int gid = GID;
        if (gid >= M * qk_heads) return;
        int t = gid / qk_heads;
        int bh = gid - t * qk_heads;
        int base = t * C + bh * s_dim;
        float ss = 0.0f;
        for (int d = 0; d < s_dim; ++d) {
            float v = k_to_float(h[base + d]);
            ss += v * v;
        }
        float scale = krsqrt(ss + eps);
        for (int d = 0; d < s_dim; ++d) {
            h[base + d] = k_from_float(k_to_float(h[base + d]) * scale);
        }
    }
)

ACE_KERNEL(ags_gdn_hist_upd,
    void ags_gdn_hist_upd(int C, int n_batch_seqs, ACE_T* qkv, ACE_T* hist,
                          int* seq_state_slot, int* seq_tok_start, int* seq_tok_count) {
        int gid = GID;
        if (gid >= n_batch_seqs * C) return;
        int s = gid / C;
        int c = gid - s * C;
        int slot = (int)seq_state_slot[s];
        int start = (int)seq_tok_start[s];
        int count = (int)seq_tok_count[s];
        float nh[3];
        for (int j = 0; j < 3; ++j) {
            int i = count + j;
            if (i < 3) {
                nh[j] = k_to_float(hist[slot * C * 3 + c * 3 + i]);
            } else {
                nh[j] = k_to_float(qkv[(start + i - 3) * C + c]);
            }
        }
        for (int j = 0; j < 3; ++j) {
            hist[slot * C * 3 + c * 3 + j] = k_from_float(nh[j]);
        }
    }
)

ACE_KERNEL(ags_gdn_gates,
    void ags_gdn_gates(int M, int hv, ACE_T* ba, ACE_T* dt_bias, ACE_T* ssm_a,
                       ACE_T* gate, ACE_T* beta) {
        int gid = GID;
        if (gid >= M * hv) return;
        int h = gid % hv;
        int t = gid / hv;
        float b = k_to_float(ba[t * 2 * hv + h]);
        float a = k_to_float(ba[t * 2 * hv + hv + h]);
        float v = a + k_to_float(dt_bias[h]);
        float sp;
        if (v > 20.0f) {
            sp = v;
        } else {
            sp = klog(1.0f + kexp(v));
        }
        gate[gid] = k_from_float(sp * k_to_float(ssm_a[h]));
        beta[gid] = k_from_float(1.0f / (1.0f + kexp(-b)));
    }
)

ACE_KERNEL(ags_gdn_state_step,
    void ags_gdn_state_step(int M, int C, int hv, int hk, int S, int state_stride,
                            ACE_T* h, ACE_T* gate_e, ACE_T* beta_e, int* token_state_slot,
                            ACE_T* state, ACE_T* oc) {
        int gid = GID;
        int per_tok = hv * S;
        if (gid >= M * per_tok) return;
        int t = gid / per_tok;
        int rem = gid - t * per_tok;
        int head = rem / S;
        int col = rem - head * S;
        int slot = (int)token_state_slot[t];
        int qh = head % hk;
        int q_off = t * C + qh * S;
        int k_off = t * C + hk * S + qh * S;
        int v_off = t * C + 2 * hk * S + head * S;
        int st = slot * state_stride;
        float kv = 0.0f;
        for (int r = 0; r < S; ++r) {
            kv += k_to_float(state[st + (r * hv + head) * S + col]) *
                  k_to_float(h[k_off + r]);
        }
        float g = kexp(k_to_float(gate_e[t * hv + head]));
        float b = k_to_float(beta_e[t * hv + head]);
        float delta = (k_to_float(h[v_off + col]) - g * kv) * b;
        float acc = 0.0f;
        for (int r = 0; r < S; ++r) {
            int idx = st + (r * hv + head) * S + col;
            float s = k_to_float(state[idx]);
            float sk = k_to_float(h[k_off + r]);
            float sn = k_fma(g, s, sk * delta);
            state[idx] = k_from_float(sn);
            acc = k_fma(sn, k_to_float(h[q_off + r]), acc);
        }
        oc[gid] = k_from_float(acc * krsqrt((float)S));
    }
)

ACE_KERNEL(ags_gdn_out_norm,
    void ags_gdn_out_norm(int M, int hv, int S, float eps, ACE_T* oc, ACE_T* z,
                          ACE_T* norm, ACE_T* y) {
        int gid = GID;
        int per_tok = hv * S;
        if (gid >= M * hv) return;
        int t = gid / hv;
        int head = gid - t * hv;
        int base = t * per_tok + head * S;
        float ss = 0.0f;
        for (int d = 0; d < S; ++d) {
            float v = k_to_float(oc[base + d]);
            ss += v * v;
        }
        float scale = krsqrt(ss / (float)S + eps);
        for (int d = 0; d < S; ++d) {
            float zz = k_to_float(z[base + d]);
            y[base + d] = k_from_float(k_to_float(oc[base + d]) * scale *
                                       k_to_float(norm[d]) / (1.0f + kexp(-zz)));
        }
    }
)

namespace {

using agserve::core::ComputeModule;
using agserve::core::GatedDeltaNetArgs;
using agserve::core::ModuleInfo;
using agserve::core::OpCall;
using agserve::core::OpCode;
using agserve::core::Status;
using agserve::core::StatusCode;
using agserve::modules::AceBuffer;
using agserve::modules::AceDevice;
using agserve::modules::CheckAce;
using agserve::modules::LaunchKernelAsync;

class GatedDeltaNetModule final : public ComputeModule {
public:
    ModuleInfo info() const override {
        return ModuleInfo{"gated_deltanet", "gated_deltanet", {OpCode::kGatedDeltaNet}};
    }

    Status Execute(const OpCall& call) override {
        if (call.op != OpCode::kGatedDeltaNet) {
            return Status::Error(StatusCode::kInvalidArgument, "gated_deltanet: unexpected op");
        }
        const auto* a = static_cast<const GatedDeltaNetArgs*>(call.args);
        if (!a || a->m <= 0) {
            return Status::Error(StatusCode::kInvalidArgument, "gated_deltanet: invalid args");
        }
        int m = static_cast<int>(a->m);
        int c = static_cast<int>(a->conv_dim);
        int hv = static_cast<int>(a->hv);
        int hk = static_cast<int>(a->hk);
        int s = static_cast<int>(a->s_dim);
        int tap = static_cast<int>(a->tap);
        int hist_stride = static_cast<int>(a->hist_stride);
        int state_stride = static_cast<int>(a->state_stride);
        int n_batch_seqs = static_cast<int>(a->n_batch_seqs);
        float eps = a->eps;
        ace_device_t dev = AceDevice(call.device);
        void* stream = call.stream;
        ace_error_t err = ACE_ERROR;

        if (a->kind == 0) {  // conv + silu
            void* args[] = {&m, &c, &tap, AceBuffer(a->qkv), AceBuffer(a->conv_w),
                            AceBuffer(a->hist), AceBuffer(a->token_state_slot),
                            AceBuffer(a->token_local), AceBuffer(a->h)};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_gdn_prep_conv(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(m) * c, 256, args, sizes, 9);
        } else if (a->kind == 1) {  // l2 over q/k heads
            int qk_heads = 2 * hk;
            void* args[] = {&m, &c, &qk_heads, &s, &eps, AceBuffer(a->h)};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(float), 0};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_gdn_prep_l2(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(m) * qk_heads, 128, args, sizes, 6);
        } else if (a->kind == 2) {  // hist_upd
            (void)hist_stride;
            void* args[] = {&c, &n_batch_seqs, AceBuffer(a->qkv), AceBuffer(a->hist),
                            AceBuffer(a->seq_state_slot), AceBuffer(a->seq_tok_start),
                            AceBuffer(a->seq_tok_count)};
            int sizes[] = {sizeof(int), sizeof(int), 0, 0, 0, 0, 0};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_gdn_hist_upd(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(n_batch_seqs) * c, 256, args, sizes, 7);
        } else if (a->kind == 3) {  // gates
            void* args[] = {&m, &hv, AceBuffer(a->ba), AceBuffer(a->dt_bias),
                            AceBuffer(a->ssm_a), AceBuffer(a->gate), AceBuffer(a->beta)};
            int sizes[] = {sizeof(int), sizeof(int), 0, 0, 0, 0, 0};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_gdn_gates(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(m) * hv, 128, args, sizes, 7);
        } else if (a->kind == 4) {  // state_step
            void* args[] = {&m, &c, &hv, &hk, &s, &state_stride, AceBuffer(a->h),
                            AceBuffer(a->gate), AceBuffer(a->beta),
                            AceBuffer(a->token_state_slot), AceBuffer(a->state), AceBuffer(a->oc)};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                           sizeof(int), 0, 0, 0, 0, 0, 0};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_gdn_state_step(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(m) * hv * s, 256, args, sizes, 12);
        } else if (a->kind == 5) {  // out_norm
            void* args[] = {&m, &hv, &s, &eps, AceBuffer(a->oc), AceBuffer(a->z),
                            AceBuffer(a->norm), AceBuffer(a->y)};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(float), 0, 0, 0, 0};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_gdn_out_norm(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(m) * hv, 128, args, sizes, 8);
        } else {
            return Status::Error(StatusCode::kInvalidArgument, "gated_deltanet: unknown kind");
        }
        return CheckAce(err, "gated_deltanet");
    }
};

}  // namespace

AGSERVE_REGISTER_MODULE(GatedDeltaNetModule)
