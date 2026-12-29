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
        // Softmax with max subtraction. Keep the un-normalized exp values in
        // logits[] for now; top-k selection is monotonic under the positive
        // scale, so ranking is identical whether or not we divide by `sum`.
        float sum = 0.0f;
        for (int e = 0; e < E; ++e) {
            float ex = kexp(k_to_float(logits[t * E + e]) - mx);
            logits[t * E + e] = k_from_float(ex);
            sum += ex;
        }
        float inv = 1.0f / sum;
        // Top-k via an insertion-maintained descending list of length top_k.
        // The old implementation compared every pair of experts (O(E^2),
        // 65536 iterations for E=256) inside a single work item — at decode
        // M=1 that is one GPU thread doing 65536 serial branches (~360ms).
        // Maintaining a bounded top-k list is O(E*top_k) (2048 iterations),
        // ~32x less work with identical tie semantics: an expert outranks an
        // already-selected one only when strictly greater (ties keep the
        // smaller expert index, matching the stable descending order).
        int k_idx[64];
        float k_val[64];
        int nk = 0;
        for (int e = 0; e < E; ++e) {
            float pe = k_to_float(logits[t * E + e]);
            if (pe != pe) continue;
            if (nk < top_k || pe > k_val[nk - 1]) {
                int pos = nk < top_k ? nk : top_k - 1;
                while (pos > 0 && k_val[pos - 1] < pe) {
                    k_val[pos] = k_val[pos - 1];
                    k_idx[pos] = k_idx[pos - 1];
                    --pos;
                }
                k_val[pos] = pe;
                k_idx[pos] = e;
                if (nk < top_k) ++nk;
            }
        }
        // Store normalized probabilities for the selected experts in rank
        // order (already descending); unselected entries become zero.
        for (int k = 0; k < top_k; ++k) {
            int e = k_idx[k];
            float pe = k < nk ? k_val[k] * inv : 0.0f;
            int slot = e;
            if (perm && k < nk) slot = perm[e];
            idx[t * top_k + k] = slot;
            weights[t * top_k + k] = k_from_float(pe);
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
        // Restore the full normalized distribution in logits[] so downstream
        // consumers (if any) still see softmax probabilities.
        for (int e = 0; e < E; ++e) {
            logits[t * E + e] = k_from_float(k_to_float(logits[t * E + e]) * inv);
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
    // Q4_K fast path: decode the block header (d/dmin fp16 and the 6-bit
    // scale/min) once for a 32-element sub-block instead of re-decoding it in
    // every 8-element dot. The 32 elements are still accumulated four chunks
    // at a time in the original order, so results are bit-identical to
    // ags_moe_dot(fmt=2). `k0` must be 32-aligned; `x` points at LDS xcache.
    float ags_moe_q4k_dot32(unsigned char* Wq, int row, int nb, int K, int k0, ACE_T* x) {
        int kk = k0 & 255;
        int j = kk >> 5;
        int g = j >> 1;
        int nib = j & 1;
        int base = (row * nb + (k0 >> 8)) * 144;
        int hb = (int)Wq[base] | ((int)Wq[base + 1] << 8);
        int mb = (int)Wq[base + 2] | ((int)Wq[base + 3] << 8);
        float d = k_f16_to_f32((unsigned short)hb);
        float dmin = k_f16_to_f32((unsigned short)mb);
        int sc = 0;
        int mn = 0;
        if (j < 4) {
            sc = ((int)Wq[base + 4 + j]) & 63;
            mn = ((int)Wq[base + 8 + j]) & 63;
        } else {
            sc = (((int)Wq[base + 8 + j]) & 15) | ((((int)Wq[base + j]) >> 6) << 4);
            mn = (((int)Wq[base + 8 + j]) >> 4) | ((((int)Wq[base + 4 + j]) >> 6) << 4);
        }
        int qbase = base + 16 + 32 * g;
        float total = 0.0f;
        for (int cc = 0; cc < 32; cc += 8) {
            float sq = 0.0f;
            float sx = 0.0f;
            for (int u = 0; u < 8; ++u) {
                if (k0 + cc + u < K) {
                    int q = (((int)Wq[qbase + cc + u]) >> (nib * 4)) & 15;
                    float xv = k_to_float(x[k0 + cc + u]);
                    sq += xv * (float)q;
                    sx += xv;
                }
            }
            total += d * (float)sc * sq - dmin * (float)mn * sx;
        }
        return total;
    }
    // Split-K variant of the gate/up expert GEMV. With split > 1 the K
    // reduction is cut into `split` contiguous chunk ranges; each work item
    // computes one (t, expert, n, split-slice) partial dot and stores it to
    // scratch[(tk*2*inter + o)*split + s]. A follow-up ags_moe_reduce kernel
    // folds the partials into gu. split == 1 keeps the original single-pass
    // behaviour (direct write to gu), so CPU and large-batch paths are
    // unchanged. The residency check is repeated per slice; non-resident
    // experts contribute zero partials so the reduce still yields zero.
    void ags_moe_expert_gu(int M, int D, int inter, int top_k, int fmt,
                           ACE_T* x, int* idx, unsigned char* w_gate, unsigned char* w_up,
                           ACE_T* gu, int e_begin, int e_end, int e_shift,
                           int* slot_list, int slot_count, int split, ACE_T* scratch) {
        int gid = GID;
        int pair_n = M * top_k * inter;
        int total = (split > 1) ? pair_n * split : pair_n;
        int s = 0;
        // NOTE: one declaration per line — a comma-separated declarator list
        // (e.g. `int n, tk;`) trips a GCC-15 preprocessor bug where the ACE_KERNEL
        // macro miscounts the code argument.
        int n = 0;
        int tk = 0;
        if (split > 1) {
            s = gid % split;
            int rest = gid / split;
            n = rest % inter;
            tk = rest / inter;
        } else {
            n = gid % inter;
            tk = gid / inter;
        }
        int k = tk % top_k;
        int t = tk / top_k;
        // LDS-resident activation. inter=512 is divisible by block=128 and the
        // split factor is a power of two, so all 128 work items in a block map
        // to the same (t,k) and read the same x[t]. Load it once cooperatively
        // instead of every item re-reading 2048 floats from global memory.
        // Every item (including out-of-range ones) must reach BARRIER, so the
        // range check is deferred until after the load.
        ACE_SHARED(ACE_T, xcache, 2048);
        int tsafe = (t < M) ? t : 0;
        for (int i = LID; i < D; i += BSIZE) {
            xcache[i] = x[tsafe * D + i];
        }
        BARRIER();
        if (gid >= total) return;
        int e = idx[t * top_k + k];
        bool resident = true;
        if (slot_count > 0) {
            resident = false;
            for (int i = 0; i < slot_count; ++i) {
                if (slot_list[i] == e) { resident = true; break; }
            }
        } else if (e < e_begin || e >= e_end) {
            resident = false;
        }
        int o_base = tk * 2 * inter;
        if (!resident) {
            if (split > 1) {
                scratch[(o_base + n) * split + s] = k_from_float(0.0f);
                scratch[(o_base + inter + n) * split + s] = k_from_float(0.0f);
            } else {
                gu[o_base + n] = k_from_float(0.0f);
                gu[o_base + inter + n] = k_from_float(0.0f);
            }
            return;
        }
        int row = (e - e_shift) * inter + n;
        int nb = (fmt == 2 || fmt == 3 || fmt == 4 || fmt == 6) ? ((D + 255) >> 8) : ((D + 31) >> 5);
        int nchunks = (D + 7) >> 3;
        int c0 = 0;
        int c1 = nchunks;
        if (split > 1) {
            c0 = (int)((long long)nchunks * s / split);
            c1 = (int)((long long)nchunks * (s + 1) / split);
        }
        float ag = 0.0f;
        float au = 0.0f;
        if (fmt == 2) {
            // Q4_K: iterate 32-element sub-blocks. c0/c1 are chunk (8-elem)
            // indices; round them out to sub-block boundaries so the block
            // header is decoded once per 32 elements. In split-K mode only
            // split at sub-block boundaries (nchunks is a multiple of 4 for
            // D=2048 and split a power of two <= 8), so no work is lost.
            int sub0 = c0 >> 2;
            int sub1 = (c1 + 3) >> 2;
            int subn = (D + 31) >> 5;
            for (int sb = sub0; sb < sub1 && sb < subn; ++sb) {
                int k0 = sb << 5;
                ag += ags_moe_q4k_dot32(w_gate, row, nb, D, k0, xcache);
                au += ags_moe_q4k_dot32(w_up, row, nb, D, k0, xcache);
            }
        } else {
            for (int c = c0; c < c1; ++c) {
                int k0 = c << 3;
                float xv[8];
                for (int u = 0; u < 8; ++u) {
                    if (k0 + u < D) xv[u] = k_to_float(xcache[k0 + u]);
                    else xv[u] = 0.0f;
                }
                ag += ags_moe_dot(w_gate, row, nb, D, fmt, k0,
                                  xv[0], xv[1], xv[2], xv[3], xv[4], xv[5], xv[6], xv[7]);
                au += ags_moe_dot(w_up, row, nb, D, fmt, k0,
                                  xv[0], xv[1], xv[2], xv[3], xv[4], xv[5], xv[6], xv[7]);
            }
        }
        if (split > 1) {
            scratch[(o_base + n) * split + s] = k_from_float(ag);
            scratch[(o_base + inter + n) * split + s] = k_from_float(au);
        } else {
            gu[o_base + n] = k_from_float(ag);
            gu[o_base + inter + n] = k_from_float(au);
        }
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
    // Split-K variant of the down-proj expert GEMV. Same scheme as the gu
    // kernel: split > 1 cuts the inter-dim reduction into contiguous chunk
    // ranges, each work item stores one partial to scratch[(tk*D + d)*split + s],
    // and ags_moe_reduce folds them into ye. split == 1 is the original path.
    void ags_moe_expert_down(int M, int D, int inter, int top_k, int fmt,
                             ACE_T* act, int* idx, unsigned char* w_down, ACE_T* ye,
                             int e_begin, int e_end, int e_shift,
                             int* slot_list, int slot_count, int split, ACE_T* scratch) {
        int gid = GID;
        int total_out = M * top_k * D;
        int total = (split > 1) ? total_out * split : total_out;
        int s = 0;
        // NOTE: one declaration per line — see the gu kernel note above.
        int d = 0;
        int tk = 0;
        if (split > 1) {
            s = gid % split;
            int rest = gid / split;
            d = rest % D;
            tk = rest / D;
        } else {
            d = gid % D;
            tk = gid / D;
        }
        int k = tk % top_k;
        int t = tk / top_k;
        // LDS-resident activation, same rationale as the gu kernel: D=2048 is
        // divisible by block=128 and split is a power of two, so all items in
        // a block share act[tk]. Load cooperatively before the range check so
        // every item reaches BARRIER.
        ACE_SHARED(ACE_T, acache, 512);
        int tsafe = (t < M) ? t : 0;
        int tksafe = tsafe * top_k + k;
        for (int i = LID; i < inter; i += BSIZE) {
            acache[i] = act[tksafe * inter + i];
        }
        BARRIER();
        if (gid >= total) return;
        int e = idx[t * top_k + k];
        bool resident = true;
        if (slot_count > 0) {
            resident = false;
            for (int i = 0; i < slot_count; ++i) {
                if (slot_list[i] == e) { resident = true; break; }
            }
        } else if (e < e_begin || e >= e_end) {
            resident = false;
        }
        int out_idx = tk * D + d;
        if (!resident) {
            if (split > 1) scratch[out_idx * split + s] = k_from_float(0.0f);
            else ye[out_idx] = k_from_float(0.0f);
            return;
        }
        int row = (e - e_shift) * D + d;
        int nb = (fmt == 3 || fmt == 4) ? ((inter + 255) >> 8) : ((inter + 31) >> 5);
        int nchunks = (inter + 7) >> 3;
        int c0 = 0;
        int c1 = nchunks;
        if (split > 1) {
            c0 = (int)((long long)nchunks * s / split);
            c1 = (int)((long long)nchunks * (s + 1) / split);
        }
        float acc = 0.0f;
        for (int c = c0; c < c1; ++c) {
            int k0 = c << 3;
            float xv[8];
            for (int u = 0; u < 8; ++u) {
                if (k0 + u < inter) xv[u] = k_to_float(acache[k0 + u]);
                else xv[u] = 0.0f;
            }
            acc += ags_moe_down_dot(w_down, row, nb, inter, fmt, k0,
                                    xv[0], xv[1], xv[2], xv[3], xv[4], xv[5], xv[6], xv[7]);
        }
        if (split > 1) scratch[out_idx * split + s] = k_from_float(acc);
        else ye[out_idx] = k_from_float(acc);
    }
)

// Folds split-K partial sums: out[gid] = sum_s scratch[gid*split + s]. Shared
// by the gu and down split paths (the output buffer is passed in).
ACE_KERNEL(ags_moe_reduce,
    void ags_moe_reduce(int total, int split, ACE_T* scratch, ACE_T* out) {
        int gid = GID;
        if (gid >= total) return;
        int base = gid * split;
        float acc = 0.0f;
        for (int s = 0; s < split; ++s) acc += k_to_float(scratch[base + s]);
        out[gid] = k_from_float(acc);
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
using agserve::modules::IsCpuDevice;
using agserve::modules::LaunchKernelAsync;
using agserve::core::kMoeSplitMaxDown;
using agserve::core::kMoeSplitMaxGu;

// Choose a split-K factor for `items` work items on large batches. Decode
// (small items, below `threshold`) is memory-bound and returns 1 (single
// pass — no block-header / activation re-reads). Long prefill (large items)
// is latency-bound: each work item still carries a long serial K-chain, so we
// split K into a fixed factor to shorten the chains and raise occupancy. The
// factor is capped at `max_split` and rounded down to a power of two (keeps
// the K chunks aligned to the quantization block boundaries).
int MoeSplitFor(int64_t items, int64_t threshold, int max_split) {
    if (items <= 0 || items < threshold) return 1;
    int s = max_split;
    int p = 1;
    while (p * 2 <= s) p *= 2;
    return p;
}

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
            // Split-K on GPU devices only for large batches (long prefill);
            // decode (small m) is memory-bound and stays single-pass.
            int split = 1;
            if (a->moe_scratch && a->moe_split_threshold > 0 && !IsCpuDevice(dev)) {
                split = MoeSplitFor(static_cast<int64_t>(m) * topk * inter,
                                    a->moe_split_threshold, kMoeSplitMaxGu);
            }
            void* args[] = {&m, &d, &inter, &topk, &fmt_gu, AceBuffer(a->x), AceBuffer(a->idx),
                            AceBuffer(a->w_gate_exps), AceBuffer(a->w_up_exps), AceBuffer(a->gu),
                            &e_begin, &e_end, &e_shift,
                            AceBuffer(a->expert_slots), &slot_count, &split,
                            AceBuffer(a->moe_scratch)};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                           0, 0, 0, 0, 0, sizeof(int), sizeof(int), sizeof(int), 0, sizeof(int),
                           sizeof(int), 0};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_expert_gu(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(m) * topk * inter * split, 128,
                                    args, sizes, 17);
            if (err == ACE_OK && split > 1) {
                int total_out = m * topk * 2 * inter;
                void* rargs[] = {&total_out, &split, AceBuffer(a->moe_scratch), AceBuffer(a->gu)};
                int rsizes[] = {sizeof(int), sizeof(int), 0, 0};
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_reduce(), ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(total_out), 256, rargs, rsizes, 4);
            }
        } else if (a->kind == 2) {
            int total = m * topk * inter;
            void* args[] = {&total, &inter, AceBuffer(a->gu), AceBuffer(a->act)};
            int sizes[] = {sizeof(int), sizeof(int), 0, 0};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_expert_act(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(total), 256, args, sizes, 4);
        } else if (a->kind == 3) {
            // ags_moe_expert_down has 16 parameters: M, D, inter, top_k, fmt,
            // act, idx, w_down, ye, e_begin, e_end, e_shift, slot_list,
            // slot_count, split, scratch. Split-K mirrors the gu path.
            // Split-K on GPU devices only for large batches (long prefill);
            // decode (small m) is memory-bound and stays single-pass.
            int split = 1;
            if (a->moe_scratch && a->moe_split_threshold > 0 && !IsCpuDevice(dev)) {
                split = MoeSplitFor(static_cast<int64_t>(m) * topk * d,
                                    a->moe_split_threshold, kMoeSplitMaxDown);
            }
            void* args[] = {&m, &d, &inter, &topk, &fmt_down, AceBuffer(a->act),
                            AceBuffer(a->idx), AceBuffer(a->w_down_exps), AceBuffer(a->ye),
                            &e_begin, &e_end, &e_shift,
                            AceBuffer(a->expert_slots), &slot_count, &split,
                            AceBuffer(a->moe_scratch)};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                           0, 0, 0, 0, sizeof(int), sizeof(int), sizeof(int), 0, sizeof(int),
                           sizeof(int), 0};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_expert_down(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(m) * topk * d * split, 128,
                                    args, sizes, 16);
            if (err == ACE_OK && split > 1) {
                int total_out = m * topk * d;
                void* rargs[] = {&total_out, &split, AceBuffer(a->moe_scratch), AceBuffer(a->ye)};
                int rsizes[] = {sizeof(int), sizeof(int), 0, 0};
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_reduce(), ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(total_out), 256, rargs, rsizes, 4);
            }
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
