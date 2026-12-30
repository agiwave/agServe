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
        ACE_SHARED(float, red, 128);
        int bid = GID / BSIZE;
        int lid = LID;
        if (bid >= M * qk_heads) return;
        int t = bid / qk_heads;
        int bh = bid - t * qk_heads;
        int base = t * C + bh * s_dim;
        float ss = 0.0f;
        for (int d = lid; d < s_dim; d += BSIZE) {
            float v = k_to_float(h[base + d]);
            ss += v * v;
        }
        red[lid] = ss;
        BARRIER();
        for (int st = 64; st > 0; st >>= 1) {
            if (lid < st) red[lid] += red[lid + st];
            BARRIER();
        }
        float scale = krsqrt(red[0] + eps);
        for (int d = lid; d < s_dim; d += BSIZE) {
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
    void ags_gdn_state_step(int nb, int C, int hv, int hk, int S, int state_stride,
                            ACE_T* h, ACE_T* gate_e, ACE_T* beta_e,
                            int* seq_state_slot, int* seq_tok_start, int* seq_tok_count,
                            ACE_T* state, ACE_T* oc) {
        // Block = (sequence, head, 16-column tile); 256 threads = 16 columns x
        // 16 row-lanes. The 16xS state tile stays in shared memory for all
        // tokens of the sequence (only one global load/store per call), and
        // the row sum is reduced across 16 lanes.
        ACE_SHARED(ACE_T, st_sh, 2048);
        ACE_SHARED(ACE_T, q_sh, 128);
        ACE_SHARED(ACE_T, k_sh, 128);
        ACE_SHARED(ACE_T, v_sh, 16);
        ACE_SHARED(float, part, 256);
        ACE_SHARED(float, part2, 256);
        ACE_SHARED(float, gb_sh, 2);
        int bid = GID / BSIZE;
        int lid = LID;
        int col_blocks = S / 16;
        int s = bid / (hv * col_blocks);
        int rem = bid - s * (hv * col_blocks);
        int head = rem / col_blocks;
        int cb = rem - head * col_blocks;
        if (s >= nb) return;
        int col_local = lid / 16;
        int rlane = lid - col_local * 16;
        int col = cb * 16 + col_local;
        int slot = (int)seq_state_slot[s];
        int start = (int)seq_tok_start[s];
        int count = (int)seq_tok_count[s];
        int qh = head % hk;
        int st = slot * state_stride;
        if (col < S) {
            for (int r = rlane; r < S; r += 16) {
                st_sh[col_local * S + r] = state[st + (r * hv + head) * S + col];
            }
        }
        BARRIER();
        float inv_sqrt = krsqrt((float)S);
        for (int i = 0; i < count; ++i) {
            int t = start + i;
            int q_off = t * C + qh * S;
            int k_off = t * C + hk * S + qh * S;
            int v_off = t * C + 2 * hk * S + head * S;
            if (lid == 0) {
                gb_sh[0] = kexp(k_to_float(gate_e[t * hv + head]));
                gb_sh[1] = k_to_float(beta_e[t * hv + head]);
            }
            if (lid < 16 && cb * 16 + lid < S) {
                v_sh[lid] = h[v_off + cb * 16 + lid];
            }
            if (lid < S) {
                q_sh[lid] = h[q_off + lid];
                k_sh[lid] = h[k_off + lid];
            }
            BARRIER();
            float kvp = 0.0f;
            if (col < S) {
                for (int r = rlane; r < S; r += 16) {
                    kvp += k_to_float(st_sh[col_local * S + r]) *
                           k_to_float(k_sh[r]);
                }
            }
            part[col_local * 16 + rlane] = kvp;
            BARRIER();
            float kv = 0.0f;
            for (int l = 0; l < 16; ++l) kv += part[col_local * 16 + l];
            float g = gb_sh[0];
            float b = gb_sh[1];
            float vv = k_to_float(v_sh[col_local]);
            float dlt = (vv - g * kv) * b;
            float accp = 0.0f;
            if (col < S) {
                for (int r = rlane; r < S; r += 16) {
                    int si = col_local * S + r;
                    float sv = k_to_float(st_sh[si]);
                    float sn = k_fma(g, sv, k_to_float(k_sh[r]) * dlt);
                    st_sh[si] = k_from_float(sn);
                    accp = k_fma(sn, k_to_float(q_sh[r]), accp);
                }
            }
            part2[col_local * 16 + rlane] = accp;
            BARRIER();
            float acc = 0.0f;
            for (int l = 0; l < 16; ++l) acc += part2[col_local * 16 + l];
            if (rlane == 0 && col < S) {
                oc[(t * hv + head) * S + col] = k_from_float(acc * inv_sqrt);
            }
            BARRIER();
        }
        if (col < S) {
            for (int r = rlane; r < S; r += 16) {
                state[st + (r * hv + head) * S + col] = st_sh[col_local * S + r];
            }
        }
    }
)


// Wave-adaptive GDN recurrent step for S == 128: each block of BSIZE=8*cpb threads
// owns cpb state columns (8 row-groups x 16 rows per thread in registers) and needs one barrier
// and an 8-partial reduction per token. LDS partials are double-buffered so
// multi-thread CPU execution is race-free with a single barrier per token.
ACE_KERNEL(ags_gdn_state_step_wv,
    void ags_gdn_state_step_wv(int nb, int C, int hv, int hk, int S, int state_stride,
                              ACE_T* h, ACE_T* gate_e, ACE_T* beta_e,
                              int* seq_state_slot, int* seq_tok_start, int* seq_tok_count,
                              ACE_T* state, ACE_T* oc) {
        ACE_SHARED(float, pkv, 128);
        ACE_SHARED(float, poq, 128);
        ACE_SHARED(float, pqk, 128);
        int bid = GID / BSIZE;
        int lid = LID;
        int cpb = BSIZE >> 3;
        int col_blocks = S / cpb;
        int s = bid / (hv * col_blocks);
        int rem = bid - s * (hv * col_blocks);
        int head = rem / col_blocks;
        int cb = rem - head * col_blocks;
        if (s >= nb) return;
        int col_sub = lid & (cpb - 1);
        int row_grp = lid / cpb;
        int col = cb * 8 + col_sub;
        int slot = (int)seq_state_slot[s];
        int start = (int)seq_tok_start[s];
        int count = (int)seq_tok_count[s];
        int qh = head % hk;
        int st = slot * state_stride;
        int rbase = row_grp * 16;
        float sreg[16];
        for (int j = 0; j < 16; ++j) {
            sreg[j] = k_to_float(state[st + ((rbase + j) * hv + head) * S + col]);
        }
        float inv_sqrt = krsqrt((float)S);
        for (int i = 0; i < count; ++i) {
            int t = start + i;
            int q_off = t * C + qh * S + rbase;
            int k_off = t * C + hk * S + qh * S + rbase;
            float kreg[16];
            float qreg[16];
            for (int v = 0; v < 4; ++v) {
                float k0; float k1; float k2; float k3; float q0; float q1; float q2; float q3;
                k_vload4f(h, (k_off >> 2) + v, k0, k1, k2, k3);
                k_vload4f(h, (q_off >> 2) + v, q0, q1, q2, q3);
                kreg[v * 4 + 0] = k_to_float(k0); kreg[v * 4 + 1] = k_to_float(k1);
                kreg[v * 4 + 2] = k_to_float(k2); kreg[v * 4 + 3] = k_to_float(k3);
                qreg[v * 4 + 0] = k_to_float(q0); qreg[v * 4 + 1] = k_to_float(q1);
                qreg[v * 4 + 2] = k_to_float(q2); qreg[v * 4 + 3] = k_to_float(q3);
            }
            float g = kexp(k_to_float(gate_e[t * hv + head]));
            float b = k_to_float(beta_e[t * hv + head]);
            float vv = k_to_float(h[t * C + 2 * hk * S + head * S + col]);
            float a_kv = 0.0f;
            float a_oq = 0.0f;
            float a_qk = 0.0f;
            for (int j = 0; j < 16; ++j) {
                a_kv = k_fma(sreg[j], kreg[j], a_kv);
                a_oq = k_fma(sreg[j], qreg[j], a_oq);
                a_qk = k_fma(qreg[j], kreg[j], a_qk);
            }
            int pbase = (i & 1) * 64;
            pkv[pbase + lid] = a_kv;
            poq[pbase + lid] = a_oq;
            pqk[pbase + lid] = a_qk;
            BARRIER();
            float kv = 0.0f;
            float oq = 0.0f;
            float qk = 0.0f;
            for (int g8 = 0; g8 < 8; ++g8) {
                int ix = pbase + col_sub + cpb * g8;
                kv += pkv[ix];
                oq += poq[ix];
                qk += pqk[ix];
            }
            float dlt = (vv - g * kv) * b;
            if (row_grp == 0) {
                oc[(t * hv + head) * S + col] = k_from_float((g * oq + qk * dlt) * inv_sqrt);
            }
            for (int j = 0; j < 16; ++j) {
                sreg[j] = k_fma(g, sreg[j], kreg[j] * dlt);
            }
        }
        for (int j = 0; j < 16; ++j) {
            state[st + ((rbase + j) * hv + head) * S + col] = k_from_float(sreg[j]);
        }
    }
)

ACE_KERNEL(ags_gdn_out_norm,
    void ags_gdn_out_norm(int M, int hv, int S, float eps, ACE_T* oc, ACE_T* z,
                          ACE_T* norm, ACE_T* y) {
        ACE_SHARED(float, red, 128);
        int bid = GID / BSIZE;
        int lid = LID;
        int per_tok = hv * S;
        if (bid >= M * hv) return;
        int t = bid / hv;
        int head = bid - t * hv;
        int base = t * per_tok + head * S;
        float ss = 0.0f;
        for (int d = lid; d < S; d += BSIZE) {
            float v = k_to_float(oc[base + d]);
            ss += v * v;
        }
        red[lid] = ss;
        BARRIER();
        for (int st = 64; st > 0; st >>= 1) {
            if (lid < st) red[lid] += red[lid + st];
            BARRIER();
        }
        float scale = krsqrt(red[0] / (float)S + eps);
        for (int d = lid; d < S; d += BSIZE) {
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
                                    static_cast<size_t>(m) * qk_heads * 128, 128, args, sizes, 6);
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
            void* args[] = {&n_batch_seqs, &c, &hv, &hk, &s, &state_stride, AceBuffer(a->h),
                            AceBuffer(a->gate), AceBuffer(a->beta),
                            AceBuffer(a->seq_state_slot), AceBuffer(a->seq_tok_start),
                            AceBuffer(a->seq_tok_count), AceBuffer(a->state), AceBuffer(a->oc)};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                           sizeof(int), 0, 0, 0, 0, 0, 0, 0, 0};
            if (s > 128 || (s % 16) != 0) {
                return Status::Error(StatusCode::kInvalidArgument,
                                     "gated_deltanet: state_step expects s <= 128 and s % 16 == 0");
            }
            int ws = (int)agserve::modules::DeviceProps(dev).warp_size;
            int blk = (ws == 32 || ws == 64) ? ws : 64;
            if (s == 128) {
                int cpb = blk / 8;
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_gdn_state_step_wv(), ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(n_batch_seqs) * hv * (s / cpb) * blk, blk,
                                        args, sizes, 14);
            } else {
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_gdn_state_step(), ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(n_batch_seqs) * hv * (s / 16) * 256, 256,
                                        args, sizes, 14);
            }
        } else if (a->kind == 5) {  // out_norm
            void* args[] = {&m, &hv, &s, &eps, AceBuffer(a->oc), AceBuffer(a->z),
                            AceBuffer(a->norm), AceBuffer(a->y)};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(float), 0, 0, 0, 0};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_gdn_out_norm(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(m) * hv * 128, 128, args, sizes, 8);
        } else {
            return Status::Error(StatusCode::kInvalidArgument, "gated_deltanet: unknown kind");
        }
        return CheckAce(err, "gated_deltanet");
    }
};

}  // namespace

AGSERVE_REGISTER_MODULE(GatedDeltaNetModule)
