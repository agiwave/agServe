// Mixture-of-Experts module: softmax top-k router with probability
// renormalization, quantized routed experts (gate/up/SwiGLU/down) and merge
// with the sigmoid-gated shared expert.
#include <ace.h>

#include <cstdio>
#include <cstdlib>

#include "agserve/core/backend/ace_bridge.h"
#include "agserve/core/module.h"
#include "agserve/core/op.h"
#include "agserve/core/registry.h"

ACE_KERNEL(ags_moe_router,
    void ags_moe_router(int M, int E, int top_k, ACE_T* logits, ACE_T* shared_logits,
                        int* idx, ACE_T* weights, ACE_T* sg, int* perm) {
        int t = GID;
        if (t >= M) return;
        float mx = k_to_float(logits[t * E]);
        for (int e = 1; e < E; ++e) {
            float v = k_to_float(logits[t * E + e]);
            if (v > mx) mx = v;
        }
        float sum = 0.0f;
        for (int e = 0; e < E; ++e) {
            float ex = kexp(k_to_float(logits[t * E + e]) - mx);
            logits[t * E + e] = k_from_float(ex);
            sum += ex;
        }
        float inv = 1.0f / sum;
        for (int e = 0; e < E; ++e) {
            logits[t * E + e] = k_from_float(k_to_float(logits[t * E + e]) * inv);
        }
        for (int k = 0; k < top_k; ++k) weights[t * top_k + k] = k_from_float(0.0f);
        for (int e = 0; e < E; ++e) {
            float pe = k_to_float(logits[t * E + e]);
            if (pe != pe) continue;
            int rank = 0;
            for (int f = 0; f < E; ++f) {
                float pf = k_to_float(logits[t * E + f]);
                if (f < e) {
                    if (pf >= pe) ++rank;
                } else if (f > e) {
                    if (pf > pe) ++rank;
                }
            }
            if (rank < top_k) {
                int slot = e;
                if (perm) slot = perm[e];
                idx[t * top_k + rank] = slot;
                weights[t * top_k + rank] = k_from_float(pe);
            }
        }
        float chosen_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            chosen_sum += k_to_float(weights[t * top_k + k]);
        }
        if (chosen_sum < 6.103515625e-5f) chosen_sum = 6.103515625e-5f;
        float inv_chosen = 1.0f / chosen_sum;
        for (int k = 0; k < top_k; ++k) {
            weights[t * top_k + k] = k_from_float(k_to_float(weights[t * top_k + k]) * inv_chosen);
        }
        float s = k_to_float(shared_logits[t]);
        sg[t] = k_from_float(1.0f / (1.0f + kexp(-s)));
    }
)

// Quantized dot products. Format ids match core::QuantFormat:
//   0 Q8_0, 2 Q4_K, 3 Q5_K, 4 Q6_K, 6 IQ4_XS, 8 BF16.
ACE_KERNEL(ags_moe_expert_gu,
    float ags_moe_iq4nl_value(int i) {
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
    float ags_moe_dot(unsigned char* Wq, int row, int nb, int K, int fmt, int k0,
                      float x0, float x1, float x2, float x3,
                      float x4, float x5, float x6, float x7) {
        if (fmt == 0) {
            int base = (row * nb + (k0 >> 5)) * 34;
            int hb = (int)Wq[base] | ((int)Wq[base + 1] << 8);
            float d = k_f16_to_f32((unsigned short)hb);
            int l0 = k0 & 31;
            int q0 = (((int)Wq[base + 2 + l0 + 0]) ^ 128) - 128;
            int q1 = (((int)Wq[base + 2 + l0 + 1]) ^ 128) - 128;
            int q2 = (((int)Wq[base + 2 + l0 + 2]) ^ 128) - 128;
            int q3 = (((int)Wq[base + 2 + l0 + 3]) ^ 128) - 128;
            int q4 = (((int)Wq[base + 2 + l0 + 4]) ^ 128) - 128;
            int q5 = (((int)Wq[base + 2 + l0 + 5]) ^ 128) - 128;
            int q6 = (((int)Wq[base + 2 + l0 + 6]) ^ 128) - 128;
            int q7 = (((int)Wq[base + 2 + l0 + 7]) ^ 128) - 128;
            return d * (x0 * q0 + x1 * q1 + x2 * q2 + x3 * q3 +
                        x4 * q4 + x5 * q5 + x6 * q6 + x7 * q7);
        }
        if (fmt == 2 || fmt == 3) {
            int kk = k0 & 255;
            int j = kk >> 5;
            int l0 = kk & 31;
            int g = j >> 1;
            int nib = j & 1;
            int bsize;
            int ql;
            if (fmt == 2) {
                bsize = 144;
                ql = 16 + 32 * g + l0;
            } else {
                bsize = 176;
                ql = 48 + 32 * g + l0;
            }
            int base = (row * nb + (k0 >> 8)) * bsize;
            int hb = (int)Wq[base] | ((int)Wq[base + 1] << 8);
            int mb = (int)Wq[base + 2] | ((int)Wq[base + 3] << 8);
            float d = k_f16_to_f32((unsigned short)hb);
            float dmin = k_f16_to_f32((unsigned short)mb);
            int sc;
            int mn;
            if (j < 4) {
                sc = ((int)Wq[base + 4 + j]) & 63;
                mn = ((int)Wq[base + 8 + j]) & 63;
            } else {
                sc = (((int)Wq[base + 8 + j]) & 15) | ((((int)Wq[base + j]) >> 6) << 4);
                mn = (((int)Wq[base + 8 + j]) >> 4) | ((((int)Wq[base + 4 + j]) >> 6) << 4);
            }
            int qbase = base + ql;
            int qhbase = base + 16 + l0;
            float sq = 0.0f;
            float sx = 0.0f;
            for (int u = 0; u < 8; ++u) {
                float xv;
                if (u == 0) xv = x0;
                else if (u == 1) xv = x1;
                else if (u == 2) xv = x2;
                else if (u == 3) xv = x3;
                else if (u == 4) xv = x4;
                else if (u == 5) xv = x5;
                else if (u == 6) xv = x6;
                else xv = x7;
                int q = (((int)Wq[qbase + u]) >> (nib * 4)) & 15;
                if (fmt == 3) q += ((((int)Wq[qhbase + u] >> j) & 1) * 16);
                sq += xv * (float)q;
                sx += xv;
            }
            return d * (float)sc * sq - dmin * (float)mn * sx;
        }
        if (fmt == 4) {
            int kk = k0 & 255;
            int j = kk >> 5;
            int l0 = kk & 31;
            int nseg = j >> 2;
            int seg = j & 3;
            int si = nseg * 8 + seg * 2 + ((l0 >> 4) & 1);
            int base = (row * nb + (k0 >> 8)) * 210;
            int hb = (int)Wq[base + 208] | ((int)Wq[base + 209] << 8);
            float d = k_f16_to_f32((unsigned short)hb);
            int sc = (((int)Wq[base + 192 + si]) ^ 128) - 128;
            int qlbase = base + nseg * 64 + (seg & 1) * 32 + l0;
            int qhbase = base + 128 + nseg * 32 + l0;
            int shift = seg * 2;
            int hi_nib = seg >> 1;
            float sq = 0.0f;
            float sx = 0.0f;
            for (int u = 0; u < 8; ++u) {
                float xv;
                if (u == 0) xv = x0;
                else if (u == 1) xv = x1;
                else if (u == 2) xv = x2;
                else if (u == 3) xv = x3;
                else if (u == 4) xv = x4;
                else if (u == 5) xv = x5;
                else if (u == 6) xv = x6;
                else xv = x7;
                int q = ((((int)Wq[qlbase + u]) >> (hi_nib * 4)) & 15) |
                        ((((int)Wq[qhbase + u] >> shift) & 3) << 4);
                sq += xv * (float)q;
                sx += xv;
            }
            return d * (float)sc * (sq - 32.0f * sx);
        }
        if (fmt == 6) {
            int base = (row * nb + (k0 >> 8)) * 136;
            int sub = (k0 & 255) >> 5;
            int hb = (int)Wq[base] | ((int)Wq[base + 1] << 8);
            float d = k_f16_to_f32((unsigned short)hb);
            int sh = (int)Wq[base + 2] | ((int)Wq[base + 3] << 8);
            int sbyte = (int)Wq[base + 4 + (sub >> 1)];
            int sl = (sbyte >> ((sub & 1) * 4)) & 15;
            int ls = sl | (((sh >> (2 * sub)) & 3) << 4);
            float dl = d * (float)(ls - 32);
            int qs = base + 8 + sub * 16;
            int i0 = (k0 & 31) & 15;
            int hi = (k0 & 31) >> 4;
            float sq = 0.0f;
            for (int u = 0; u < 8; ++u) {
                float xv;
                if (u == 0) xv = x0;
                else if (u == 1) xv = x1;
                else if (u == 2) xv = x2;
                else if (u == 3) xv = x3;
                else if (u == 4) xv = x4;
                else if (u == 5) xv = x5;
                else if (u == 6) xv = x6;
                else xv = x7;
                int idx;
                if (hi) idx = ((int)Wq[qs + i0 + u]) >> 4;
                else idx = ((int)Wq[qs + i0 + u]) & 15;
                sq += xv * ags_moe_iq4nl_value(idx);
            }
            return dl * sq;
        }
        int b0 = (int)Wq[(row * K + k0 + 0) * 2] | ((int)Wq[(row * K + k0 + 0) * 2 + 1] << 8);
        int b1 = (int)Wq[(row * K + k0 + 1) * 2] | ((int)Wq[(row * K + k0 + 1) * 2 + 1] << 8);
        int b2 = (int)Wq[(row * K + k0 + 2) * 2] | ((int)Wq[(row * K + k0 + 2) * 2 + 1] << 8);
        int b3 = (int)Wq[(row * K + k0 + 3) * 2] | ((int)Wq[(row * K + k0 + 3) * 2 + 1] << 8);
        int b4 = (int)Wq[(row * K + k0 + 4) * 2] | ((int)Wq[(row * K + k0 + 4) * 2 + 1] << 8);
        int b5 = (int)Wq[(row * K + k0 + 5) * 2] | ((int)Wq[(row * K + k0 + 5) * 2 + 1] << 8);
        int b6 = (int)Wq[(row * K + k0 + 6) * 2] | ((int)Wq[(row * K + k0 + 6) * 2 + 1] << 8);
        int b7 = (int)Wq[(row * K + k0 + 7) * 2] | ((int)Wq[(row * K + k0 + 7) * 2 + 1] << 8);
        return x0 * k_bf16_to_f32((unsigned short)b0) + x1 * k_bf16_to_f32((unsigned short)b1) +
               x2 * k_bf16_to_f32((unsigned short)b2) + x3 * k_bf16_to_f32((unsigned short)b3) +
               x4 * k_bf16_to_f32((unsigned short)b4) + x5 * k_bf16_to_f32((unsigned short)b5) +
               x6 * k_bf16_to_f32((unsigned short)b6) + x7 * k_bf16_to_f32((unsigned short)b7);
    }
    void ags_moe_expert_gu(int M, int D, int inter, int top_k, int fmt,
                           ACE_T* x, int* idx, unsigned char* w_gate, unsigned char* w_up,
                           ACE_T* gu, int e_begin, int e_end, int e_shift,
                           int* slot_list, int slot_count) {
        int gid = GID;
        int pair_n = M * top_k * inter;
        if (gid >= pair_n) return;
        int n = gid % inter;
        int tk = gid / inter;
        int k = tk % top_k;
        int t = tk / top_k;
        int e = idx[t * top_k + k];
        if (slot_count > 0) {
            bool resident = false;
            for (int i = 0; i < slot_count; ++i) {
                if (slot_list[i] == e) { resident = true; break; }
            }
            if (!resident) {
                gu[tk * 2 * inter + n] = k_from_float(0.0f);
                gu[tk * 2 * inter + inter + n] = k_from_float(0.0f);
                return;
            }
        } else if (e < e_begin || e >= e_end) {
            gu[tk * 2 * inter + n] = k_from_float(0.0f);
            gu[tk * 2 * inter + inter + n] = k_from_float(0.0f);
            return;
        }
        int row = (e - e_shift) * inter + n;
        int nb = (fmt == 2 || fmt == 3 || fmt == 4 || fmt == 6) ? ((D + 255) >> 8) : ((D + 31) >> 5);
        int nchunks = (D + 7) >> 3;
        float ag = 0.0f;
        float au = 0.0f;
        for (int c = 0; c < nchunks; ++c) {
            int k0 = c << 3;
            float xv[8];
            for (int u = 0; u < 8; ++u) {
                if (k0 + u < D) xv[u] = k_to_float(x[t * D + k0 + u]);
                else xv[u] = 0.0f;
            }
            ag += ags_moe_dot(w_gate, row, nb, D, fmt, k0,
                              xv[0], xv[1], xv[2], xv[3], xv[4], xv[5], xv[6], xv[7]);
            au += ags_moe_dot(w_up, row, nb, D, fmt, k0,
                              xv[0], xv[1], xv[2], xv[3], xv[4], xv[5], xv[6], xv[7]);
        }
        gu[tk * 2 * inter + n] = k_from_float(ag);
        gu[tk * 2 * inter + inter + n] = k_from_float(au);
    }
)

ACE_KERNEL(ags_moe_expert_act,
    void ags_moe_expert_act(int total, int inter, ACE_T* gu, ACE_T* act) {
        int gid = GID;
        if (gid >= total) return;
        int tk = gid / inter;
        int n = gid - tk * inter;
        float g = k_to_float(gu[tk * 2 * inter + n]);
        float u = k_to_float(gu[tk * 2 * inter + inter + n]);
        act[gid] = k_from_float((g / (1.0f + kexp(-g))) * u);
    }
)

ACE_KERNEL(ags_moe_expert_down,
    float ags_moe_down_iq4nl_value(int i) {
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
    float ags_moe_down_dot(unsigned char* Wq, int row, int nb, int K, int fmt, int k0,
                           float x0, float x1, float x2, float x3,
                           float x4, float x5, float x6, float x7) {
        if (fmt == 3) {
            int kk = k0 & 255;
            int j = kk >> 5;
            int l0 = kk & 31;
            int g = j >> 1;
            int nib = j & 1;
            int base = (row * nb + (k0 >> 8)) * 176;
            int hb = (int)Wq[base] | ((int)Wq[base + 1] << 8);
            int mb = (int)Wq[base + 2] | ((int)Wq[base + 3] << 8);
            float d = k_f16_to_f32((unsigned short)hb);
            float dmin = k_f16_to_f32((unsigned short)mb);
            int sc;
            int mn;
            if (j < 4) {
                sc = ((int)Wq[base + 4 + j]) & 63;
                mn = ((int)Wq[base + 8 + j]) & 63;
            } else {
                sc = (((int)Wq[base + 8 + j]) & 15) | ((((int)Wq[base + j]) >> 6) << 4);
                mn = (((int)Wq[base + 8 + j]) >> 4) | ((((int)Wq[base + 4 + j]) >> 6) << 4);
            }
            int qlbase = base + 48 + 32 * g + l0;
            int qhbase = base + 16 + l0;
            float sq = 0.0f;
            float sx = 0.0f;
            for (int u = 0; u < 8; ++u) {
                float xv;
                if (u == 0) xv = x0;
                else if (u == 1) xv = x1;
                else if (u == 2) xv = x2;
                else if (u == 3) xv = x3;
                else if (u == 4) xv = x4;
                else if (u == 5) xv = x5;
                else if (u == 6) xv = x6;
                else xv = x7;
                int q = ((((int)Wq[qlbase + u]) >> (nib * 4)) & 15) +
                        ((((int)Wq[qhbase + u] >> j) & 1) * 16);
                sq += xv * (float)q;
                sx += xv;
            }
            return d * (float)sc * sq - dmin * (float)mn * sx;
        }
        int kk = k0 & 255;
        int j = kk >> 5;
        int l0 = kk & 31;
        int nseg = j >> 2;
        int seg = j & 3;
        int si = nseg * 8 + seg * 2 + ((l0 >> 4) & 1);
        int base = (row * nb + (k0 >> 8)) * 210;
        int hb = (int)Wq[base + 208] | ((int)Wq[base + 209] << 8);
        float d = k_f16_to_f32((unsigned short)hb);
        int sc = (((int)Wq[base + 192 + si]) ^ 128) - 128;
        int qlbase = base + nseg * 64 + (seg & 1) * 32 + l0;
        int qhbase = base + 128 + nseg * 32 + l0;
        int shift = seg * 2;
        int hi_nib = seg >> 1;
        float sq = 0.0f;
        float sx = 0.0f;
        for (int u = 0; u < 8; ++u) {
            float xv;
            if (u == 0) xv = x0;
            else if (u == 1) xv = x1;
            else if (u == 2) xv = x2;
            else if (u == 3) xv = x3;
            else if (u == 4) xv = x4;
            else if (u == 5) xv = x5;
            else if (u == 6) xv = x6;
            else xv = x7;
            int q = ((((int)Wq[qlbase + u]) >> (hi_nib * 4)) & 15) |
                    ((((int)Wq[qhbase + u] >> shift) & 3) << 4);
            sq += xv * (float)q;
            sx += xv;
        }
        return d * (float)sc * (sq - 32.0f * sx);
    }
    void ags_moe_expert_down(int M, int D, int inter, int top_k, int fmt,
                             ACE_T* act, int* idx, unsigned char* w_down, ACE_T* ye,
                             int e_begin, int e_end, int e_shift,
                             int* slot_list, int slot_count) {
        int gid = GID;
        int total = M * top_k * D;
        if (gid >= total) return;
        int d = gid % D;
        int tk = gid / D;
        int k = tk % top_k;
        int t = tk / top_k;
        int e = idx[t * top_k + k];
        if (slot_count > 0) {
            bool resident = false;
            for (int i = 0; i < slot_count; ++i) {
                if (slot_list[i] == e) { resident = true; break; }
            }
            if (!resident) {
                ye[gid] = k_from_float(0.0f);
                return;
            }
        } else if (e < e_begin || e >= e_end) {
            ye[gid] = k_from_float(0.0f);
            return;
        }
        int row = (e - e_shift) * D + d;
        int nb = (fmt == 3 || fmt == 4) ? ((inter + 255) >> 8) : ((inter + 31) >> 5);
        int nchunks = (inter + 7) >> 3;
        float acc = 0.0f;
        for (int c = 0; c < nchunks; ++c) {
            int k0 = c << 3;
            float xv[8];
            for (int u = 0; u < 8; ++u) {
                if (k0 + u < inter) xv[u] = k_to_float(act[tk * inter + k0 + u]);
                else xv[u] = 0.0f;
            }
            acc += ags_moe_down_dot(w_down, row, nb, inter, fmt, k0,
                                    xv[0], xv[1], xv[2], xv[3], xv[4], xv[5], xv[6], xv[7]);
        }
        ye[gid] = k_from_float(acc);
    }
)

ACE_KERNEL(ags_moe_merge,
    void ags_moe_merge(int M, int D, int top_k, ACE_T* ye, ACE_T* ye_other, ACE_T* w,
                       ACE_T* shared_y, ACE_T* sg, ACE_T* y) {
        int gid = GID;
        if (gid >= M * D) return;
        int t = gid / D;
        float s = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int off = (t * top_k + k) * D + (gid - t * D);
            float v = k_to_float(ye[off]);
            if (ye_other) v += k_to_float(ye_other[off]);
            s += k_to_float(w[t * top_k + k]) * v;
        }
        float sgv = k_to_float(sg[t]);
        y[gid] = k_from_float(s + sgv * k_to_float(shared_y[gid]));
    }
)

namespace {

using agserve::core::ComputeModule;
using agserve::core::MixtureOfExpertsArgs;
using agserve::core::ModuleInfo;
using agserve::core::OpCall;
using agserve::core::OpCode;
using agserve::core::Status;
using agserve::core::StatusCode;
using agserve::modules::AceBuffer;
using agserve::modules::AceDevice;
using agserve::modules::CheckAce;
using agserve::modules::LaunchKernelAsync;

class MixtureOfExpertsModule final : public ComputeModule {
public:
    ModuleInfo info() const override {
        return ModuleInfo{"mixture_of_experts", "mixture_of_experts", {OpCode::kMixtureOfExperts}};
    }

    Status Execute(const OpCall& call) override {
        if (call.op != OpCode::kMixtureOfExperts) {
            return Status::Error(StatusCode::kInvalidArgument, "mixture_of_experts: unexpected op");
        }
        const auto* a = static_cast<const MixtureOfExpertsArgs*>(call.args);
        if (!a || a->m <= 0) {
            return Status::Error(StatusCode::kInvalidArgument, "mixture_of_experts: invalid args");
        }
        int m = static_cast<int>(a->m);
        int d = static_cast<int>(a->d);
        int inter = static_cast<int>(a->inter);
        int e = static_cast<int>(a->n_experts);
        int topk = static_cast<int>(a->top_k);
        int fmt_gu = a->fmt_gu;
        int fmt_down = a->fmt_down;
        ace_device_t dev = AceDevice(call.device);
        void* stream = call.stream;
        ace_error_t err = ACE_ERROR;

        int e_begin = static_cast<int>(a->expert_begin);
        int e_end = static_cast<int>(a->expert_end);
        int e_shift = static_cast<int>(a->expert_shift);
        int slot_count = static_cast<int>(a->expert_count);
        if (a->kind == 0) {
            void* args[] = {&m, &e, &topk, AceBuffer(a->router_logits),
                            AceBuffer(a->shared_logits), AceBuffer(a->idx),
                            AceBuffer(a->weights), AceBuffer(a->sg),
                            AceBuffer(a->perm)};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_router(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(m), 64, args, sizes, 9);
        } else if (a->kind == 1) {
            void* args[] = {&m, &d, &inter, &topk, &fmt_gu, AceBuffer(a->x), AceBuffer(a->idx),
                            AceBuffer(a->w_gate_exps), AceBuffer(a->w_up_exps), AceBuffer(a->gu),
                            &e_begin, &e_end, &e_shift,
                            AceBuffer(a->expert_slots), &slot_count};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                           0, 0, 0, 0, 0, sizeof(int), sizeof(int), sizeof(int), 0, sizeof(int)};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_expert_gu(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(m) * topk * inter, 128, args, sizes, 15);
        } else if (a->kind == 2) {
            int total = m * topk * inter;
            void* args[] = {&total, &inter, AceBuffer(a->gu), AceBuffer(a->act)};
            int sizes[] = {sizeof(int), sizeof(int), 0, 0};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_expert_act(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(total), 256, args, sizes, 4);
        } else if (a->kind == 3) {
            // ags_moe_expert_down has 14 parameters: M, D, inter, top_k, fmt,
            // act, idx, w_down, ye, e_begin, e_end, e_shift, slot_list, slot_count.
            void* args[] = {&m, &d, &inter, &topk, &fmt_down, AceBuffer(a->act),
                            AceBuffer(a->idx), AceBuffer(a->w_down_exps), AceBuffer(a->ye),
                            &e_begin, &e_end, &e_shift,
                            AceBuffer(a->expert_slots), &slot_count};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                           0, 0, 0, 0, sizeof(int), sizeof(int), sizeof(int), 0, sizeof(int)};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_expert_down(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(m) * topk * d, 128, args, sizes, 14);
        } else if (a->kind == 4) {
            void* args[] = {&m, &d, &topk, AceBuffer(a->ye), AceBuffer(a->ye_other),
                            AceBuffer(a->weights), AceBuffer(a->shared_y),
                            AceBuffer(a->sg), AceBuffer(a->y)};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_merge(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(m) * d, 256, args, sizes, 9);
        } else {
            return Status::Error(StatusCode::kInvalidArgument, "mixture_of_experts: unknown kind");
        }
        return CheckAce(err, "mixture_of_experts");
    }
};

}  // namespace

AGSERVE_REGISTER_MODULE(MixtureOfExpertsModule)
