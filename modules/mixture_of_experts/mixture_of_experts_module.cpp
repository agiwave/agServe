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

// AgCompute kernels live in moe_kernels.h (shared with tools/q4_modbench).
// AgCompute kernels are kept in this module source.
// `has_perm` flags the optional expert-id -> physical-slot remap `perm`
// (multi-GPU hot/cold sharding). Like ags_moe_merge's has_other, presence
// is an explicit int flag rather than a null test: the Vulkan backend
// declares buffer params as always-live SSBOs and rejects null handles.
// Callers without a remap pass has_perm = 0 and alias perm to another
// live int buffer; the kernel then never reads it.
ACE_KERNEL(ags_moe_router,
    void ags_moe_router(int M, int E, int top_k, ACE_T* logits, ACE_T* shared_logits,
                        int* idx, ACE_T* weights, ACE_T* sg, int* perm, int has_perm) {
        // One block per token, 256 lanes over the experts. The old version
        // ran the whole softmax and O(E*top_k) insertion list on a single
        // lane with dynamically indexed local arrays (spilled to local
        // memory): ~0.3 ms per layer at decode. Shared arrays + block
        // reduction cut that to a few microseconds; tie semantics are kept
        // bit-identical to the single-lane insertion list (strict > moves up).
        ACE_SHARED(float, probs, 512);
        ACE_SHARED(float, work, 256);
        ACE_SHARED(int, k_idx, 64);
        ACE_SHARED(float, k_val, 64);
        ACE_SHARED(int, s_pos, 512);
        ACE_SHARED(int, t_idx, 64);
        ACE_SHARED(float, t_val, 64);
        int t = GID / BSIZE;
        if (t >= M) return;
        float mx = k_to_float(logits[t * E]);
        for (int e = LID; e < E; e += BSIZE) {
            float v = k_to_float(logits[t * E + e]);
            if (v > mx) mx = v;
        }
        // Block max via k_reduce_max (same primitive as sum). The first
        // expert's value seeds every lane so NaN propagation matches the
        // scalar loop's initial value.
        k_reduce_max(mx, work);
        mx = work[0];
        BARRIER();
        float lsum = 0.0f;
        for (int e = LID; e < E; e += BSIZE) {
            float ex = kexp(k_to_float(logits[t * E + e]) - mx);
            probs[e] = ex;
            lsum += ex;
        }
        k_reduce_sum(lsum, work);
        float sum = work[0];
        float inv = 1.0f / sum;
        BARRIER();
        if (E <= 512 && top_k <= 64) {
            // Parallel rank: expert e's slot is the number of experts ahead in
            // (prob desc, expert index asc) order. NaN probs never satisfy > or
            // == and never enter the top-k, matching strict < insertion.
            for (int e = LID; e < E; e += BSIZE) {
                float pe = probs[e];
                int rk = E + 1;
                if (pe == pe) {
                    rk = 0;
                    for (int j = 0; j < E; ++j) {
                        float pj = probs[j];
                        if (pj > pe) rk += 1;
                        else if (pj == pe && j < e) rk += 1;
                    }
                }
                s_pos[e] = rk;
            }
            for (int k = LID; k < top_k; k += BSIZE) {
                t_idx[k] = 0;
                t_val[k] = 0.0f;
            }
            BARRIER();
            for (int e = LID; e < E; e += BSIZE) {
                int rk = s_pos[e];
                if (rk < top_k) {
                    t_idx[rk] = e;
                    t_val[rk] = probs[e] * inv;
                }
            }
            BARRIER();
            float cs = 0.0f;
            for (int k = LID; k < top_k; k += BSIZE) cs += t_val[k];
            k_reduce_sum(cs, work);
            BARRIER();
            float sum_c = work[0];
            if (sum_c < 6.103515625e-5f) sum_c = 6.103515625e-5f;
            float inv_chosen = 1.0f / sum_c;
            for (int k = LID; k < top_k; k += BSIZE) {
                int e = t_idx[k];
                float pe = t_val[k] * inv_chosen;
                int slot = e;
                if (has_perm != 0) slot = perm[e];
                idx[t * top_k + k] = slot;
                weights[t * top_k + k] = k_from_float(pe);
            }
        } else {
            if (LID == 0) {
                int nk = 0;
                for (int e = 0; e < E; ++e) {
                    float pe = probs[e];
                    if (pe != pe) continue;
                    if (nk < top_k || pe > k_val[nk - 1]) {
                        int pos = top_k - 1;
                        if (nk < top_k) pos = nk;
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
                float chosen_sum = 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    float pe = 0.0f;
                    if (k < nk) pe = k_val[k] * inv;
                    k_val[k] = pe;
                    chosen_sum += pe;
                }
                if (chosen_sum < 6.103515625e-5f) chosen_sum = 6.103515625e-5f;
                float inv_chosen = 1.0f / chosen_sum;
                for (int k = 0; k < top_k; ++k) {
                    int e = k_idx[k];
                    int slot = e;
                    if (has_perm != 0 && k < nk) slot = perm[e];
                    idx[t * top_k + k] = slot;
                    float pe = 0.0f;
                    if (k < nk) pe = k_val[k] * inv_chosen;
                    weights[t * top_k + k] = k_from_float(pe);
                }
                float s = k_to_float(shared_logits[t]);
                sg[t] = k_from_float(1.0f / (1.0f + kexp(-s)));
            }

        }
        if (LID == 0) {
            float ssg = k_to_float(shared_logits[t]);
            sg[t] = k_from_float(1.0f / (1.0f + kexp(-ssg)));
        }
        // Restore the full normalized distribution in logits[] so downstream
        // consumers (if any) still see softmax probabilities.
        for (int e = LID; e < E; e += BSIZE) {
            logits[t * E + e] = k_from_float(probs[e] * inv);
        }
    }
)

// Quantized dot products. Format ids match core::QuantFormat:
//   0 Q8_0, 2 Q4_K, 3 Q5_K, 4 Q6_K, 6 IQ4_XS, 8 BF16.
// Builds a compact per-expert token/expert-pair list in one block. The
// scratch buffer layout is: [0..256] expert offsets, [260..] pair indices
// (p = t*top_k + k). Grouping lets the expert GEMMs read each expert's
// weights once for all tokens routed to it instead of once per token.
ACE_KERNEL(ags_moe_group,
    void ags_moe_group(int M, int top_k, int e_begin, int e_end, int* idx,
                       int* group_buf) {
        ACE_SHARED(int, red, 256);
        int lid = LID;
        int bid = (GID - lid) / BSIZE;
        int ne = e_end - e_begin;
        int pairs = M * top_k;
        if (bid >= ne) return;
        int e = e_begin + bid;
        int c = 0;
        for (int p = lid; p < pairs; p += BSIZE) {
            if (idx[p] == e) c += 1;
        }
        k_reduce_sum(c, red);
        if (lid == 0) group_buf[131072 + bid] = red[0];
    }
)

// Second pass of expert grouping: converts raw per-expert counts (temporarily
// staged at group_buf[131072..131327], well past the 260+ pair list for chunk
// sizes with M*top_k < 130000) into exclusive offsets group_buf[0..ne] and
// scatters pair indices into group_buf[260 + pos]. Each block handles one
// expert with BSIZE (<= 256) threads. Pair indices are read coalesced
// (p = lid + k*BSIZE) instead of one contiguous per-lane segment, and both the
// expert-count scan and the scatter offsets use the framework block scan
// primitive (warp-shuffle fast path on hardware-wave devices, portable
// fallback elsewhere). The resulting pair order within an expert is a
// permutation of the previous ascending order; each pair writes its own
// output slot so numerical results are unchanged.
ACE_KERNEL(ags_moe_group_scat,
    void ags_moe_group_scat(int M, int top_k, int e_begin, int e_end, int* idx,
                            int* group_buf) {
        ACE_SHARED(int, soff, 256);
        ACE_SHARED(int, sc, 256);
        int lid = LID;
        int bid = (GID - lid) / BSIZE;
        int ne = e_end - e_begin;
        int pairs = M * top_k;
        if (bid >= ne) return;
        int e = e_begin + bid;
        int rawc = group_buf[131072 + bid];
        int cin = 0;
        if (lid < ne) cin = group_buf[131072 + lid];
        k_prefix_scan(cin, soff);
        int start_b = soff[bid] - rawc;
        if (lid == 0) {
            group_buf[bid] = start_b;
            if (bid == 0) group_buf[ne] = soff[BSIZE - 1];
        }
        int lc = 0;
        for (int p = lid; p < pairs; p += BSIZE) {
            if (idx[p] == e) lc += 1;
        }
        k_prefix_scan(lc, sc);
        int my_off = start_b + sc[lid] - lc;
        for (int p = lid; p < pairs; p += BSIZE) {
            if (idx[p] == e) {
                group_buf[260 + my_off] = p;
                my_off += 1;
            }
        }
        // Build compact 32-token tile list for 1-CTA-per-tile expert kernels.
        // Descriptors live at group_buf[131600 + tid] = (local_expert << 16) | lt,
        // count at group_buf[131584]; disjoint from offsets [0..256], pair list
        // [260..130259], and raw-count staging [131072..131327].
        BARRIER();
        int tin = 0;
        if (lid < ne) tin = (group_buf[131072 + lid] + 31) / 32;
        k_prefix_scan(tin, soff);
        int tc = (rawc + 31) / 32;
        int tbase = soff[bid] - tc;
        for (int lt = lid; lt < tc; lt += BSIZE) {
            group_buf[131600 + tbase + lt] = (bid << 16) | lt;
        }
        if (bid == 0 && lid == 0) group_buf[131584] = soff[BSIZE - 1];
    }
)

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
                // NOTE: `hi != 0`, not `hi` — the Vulkan helper-specialization
                // path does not run the bool-condition rewrite that the entry
                // path applies, and GLSL rejects a bare int as a condition.
                if (hi != 0) idx = ((int)Wq[qs + i0 + u]) >> 4;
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
            // Plain int32 math on purpose: nchunks*s <= D and c0*subn <=
            // D^2/256 are far below INT32_MAX for real shapes, and a
            // (long long) cast would nest inside the outer (int) cast,
            // which the single-pass Vulkan C->GLSL cast rewrite cannot
            // translate (the inner C-style cast survives and fails parsing).
            c0 = nchunks * s / split;
            c1 = nchunks * (s + 1) / split;
        }
        float ag = 0.0f;
        float au = 0.0f;
        if (fmt == 2) {
            // Q4_K: iterate 32-element sub-blocks. c0/c1 are chunk (8-elem)
            // indices; map them proportionally onto sub-block boundaries so
            // the block header is decoded once per 32 elements and the split
            // ranges tile [0, subn) exactly once for any split factor.
            int subn = (D + 31) >> 5;
            int sub0 = c0 * subn / nchunks;
            int sub1 = c1 * subn / nchunks;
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

// Coalesced, K-parallel decode (M=1) variant of ags_moe_expert_gu. The scalar
// kernel above assigns one thread to one (tk, n) output and serially reduces
// all D=2048 K elements while reading two rows (gate + up) strided by nb*bsize
// bytes -- warp loads are scattered and only one 128B line per 10-20 B is used.
// Here one 256-thread block cooperates on R rows of the SAME (t,k), sharing a
// single cooperative activation load, and `lanes = 256/R` lanes split K on
// 32-element quantization sub-block boundaries so each lane reads consecutive
// weight bytes from the same row. Partial gate/up sums are reduced via LDS.
// Geometry (R, lanes) is chosen purely by the host from the shape, never by
// device. Launch with block=256, grid=top_k*(inter/R)*256.
ACE_KERNEL(ags_moe_expert_gu_merged,
    float ags_moe_iq4nl_value(int i, float* tab) {
        return tab[i];
    }
    float ags_moe_q4k_dot32(unsigned char* Wq, int row, int nb, int K, int k0,
                            ACE_T* x, int xoff) {
        int kk = k0 & 255;
        int j = kk >> 5;
        int g = j >> 1;
        int nib = j & 1;
        int base = (row * nb + (k0 >> 8)) * 144;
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
        int qbase = base + 16 + 32 * g;
        const unsigned char* qp = Wq + qbase;
        int shift = nib * 4;
        float sq = 0.0f;
        float sx = 0.0f;
        /* Four offset bytes assemble into one 32-bit word (qbase and base are
         * 16-byte aligned), so the compiler emits one 32-bit load per 4 values
         * instead of 4 byte loads. K is a multiple of 256 on decode shapes. */
        for (int w = 0; w < 8; ++w) {
            int v = (int)qp[w * 4] | ((int)qp[w * 4 + 1] << 8) |
                    ((int)qp[w * 4 + 2] << 16) | ((int)qp[w * 4 + 3] << 24);
            int u = w * 4;
            float x0 = k_to_float(x[xoff + k0 + u + 0]);
            float x1 = k_to_float(x[xoff + k0 + u + 1]);
            float x2 = k_to_float(x[xoff + k0 + u + 2]);
            float x3 = k_to_float(x[xoff + k0 + u + 3]);
            sx += x0 + x1 + x2 + x3;
            sq += x0 * (float)(((v >> shift) & 15))
                + x1 * (float)(((v >> (8 + shift)) & 15))
                + x2 * (float)(((v >> (16 + shift)) & 15))
                + x3 * (float)(((v >> (24 + shift)) & 15));
        }
        return d * (float)sc * sq - dmin * (float)mn * sx;
    }
    float ags_moe_dot32(int fmt, unsigned char* Wq, int row, int nb, int K, int k0,
                        ACE_T* x, int xoff, float* tab) {
        if (fmt == 2) return ags_moe_q4k_dot32(Wq, row, nb, K, k0, x, xoff);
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
            const unsigned char* qs = Wq + base + 8 + sub * 16;
            float sq = 0.0f;
            /* 16 bytes = 4 words; each byte holds two 4-bit indices (low
             * nibble -> element j, high nibble -> element j+16). Assemble one
             * 32-bit load per 4 bytes and look up the 16-entry LDS table. */
            for (int w = 0; w < 4; ++w) {
                int v = (int)qs[w * 4] | ((int)qs[w * 4 + 1] << 8) |
                        ((int)qs[w * 4 + 2] << 16) | ((int)qs[w * 4 + 3] << 24);
                int u = w * 4;
                for (int j = 0; j < 4; ++j) {
                    int idx0 = (v >> (8 * j)) & 15;
                    int idx1 = (v >> (8 * j + 4)) & 15;
                    sq += k_to_float(x[xoff + k0 + u + j]) * ags_moe_iq4nl_value(idx0, tab)
                        + k_to_float(x[xoff + k0 + u + j + 16]) * ags_moe_iq4nl_value(idx1, tab);
                }
            }
            return dl * sq;
        }
        if (fmt == 3) {
            int j = (k0 & 255) >> 5;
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
            const unsigned char* ql = Wq + base + 48 + 32 * g;
            const unsigned char* qh = Wq + base + 16;
            int ls = nib * 4;
            float sq = 0.0f;
            float sx = 0.0f;
            for (int w = 0; w < 8; ++w) {
                int vl = (int)ql[w * 4] | ((int)ql[w * 4 + 1] << 8) |
                         ((int)ql[w * 4 + 2] << 16) | ((int)ql[w * 4 + 3] << 24);
                int vh = (int)qh[w * 4] | ((int)qh[w * 4 + 1] << 8) |
                         ((int)qh[w * 4 + 2] << 16) | ((int)qh[w * 4 + 3] << 24);
                int u = w * 4;
                float x0 = k_to_float(x[xoff + k0 + u + 0]);
                float x1 = k_to_float(x[xoff + k0 + u + 1]);
                float x2 = k_to_float(x[xoff + k0 + u + 2]);
                float x3 = k_to_float(x[xoff + k0 + u + 3]);
                sx += x0 + x1 + x2 + x3;
                sq += x0 * (float)(((vl >> ls) & 15) + (((vh >> j) & 1) * 16))
                    + x1 * (float)(((vl >> (8 + ls)) & 15) + (((vh >> (8 + j)) & 1) * 16))
                    + x2 * (float)(((vl >> (16 + ls)) & 15) + (((vh >> (16 + j)) & 1) * 16))
                    + x3 * (float)(((vl >> (24 + ls)) & 15) + (((vh >> (24 + j)) & 1) * 16));
            }
            return d * (float)sc * sq - dmin * (float)mn * sx;
        }
        /* fmt 4 (Q6_K): 32 elements split into two 16-element halves with
         * distinct per-16 scales; each half's 16 bytes assemble into 4 words. */
        int j = (k0 & 255) >> 5;
        int nseg = j >> 2;
        int seg = j & 3;
        int base = (row * nb + (k0 >> 8)) * 210;
        int hb = (int)Wq[base + 208] | ((int)Wq[base + 209] << 8);
        float d = k_f16_to_f32((unsigned short)hb);
        const unsigned char* ql = Wq + base + nseg * 64 + (seg & 1) * 32;
        const unsigned char* qh = Wq + base + 128 + nseg * 32;
        int shift = seg * 2;
        int hi_nib = (seg >> 1) * 4;
        float total = 0.0f;
        for (int half = 0; half < 2; ++half) {
            int si = nseg * 8 + seg * 2 + half;
            int sc = (((int)Wq[base + 192 + si]) ^ 128) - 128;
            const unsigned char* qlh = ql + half * 16;
            const unsigned char* qhh = qh + half * 16;
            float sq = 0.0f;
            float sx = 0.0f;
            for (int w = 0; w < 4; ++w) {
                int vl = (int)qlh[w * 4] | ((int)qlh[w * 4 + 1] << 8) |
                         ((int)qlh[w * 4 + 2] << 16) | ((int)qlh[w * 4 + 3] << 24);
                int vh = (int)qhh[w * 4] | ((int)qhh[w * 4 + 1] << 8) |
                         ((int)qhh[w * 4 + 2] << 16) | ((int)qhh[w * 4 + 3] << 24);
                int u = half * 16 + w * 4;
                float x0 = k_to_float(x[xoff + k0 + u + 0]);
                float x1 = k_to_float(x[xoff + k0 + u + 1]);
                float x2 = k_to_float(x[xoff + k0 + u + 2]);
                float x3 = k_to_float(x[xoff + k0 + u + 3]);
                sx += x0 + x1 + x2 + x3;
                sq += x0 * (float)(((vl >> hi_nib) & 15) | (((vh >> shift) & 3) << 4))
                    + x1 * (float)(((vl >> (8 + hi_nib)) & 15) | (((vh >> (8 + shift)) & 3) << 4))
                    + x2 * (float)(((vl >> (16 + hi_nib)) & 15) | (((vh >> (16 + shift)) & 3) << 4))
                    + x3 * (float)(((vl >> (24 + hi_nib)) & 15) | (((vh >> (24 + shift)) & 3) << 4));
            }
            total += d * (float)sc * (sq - 32.0f * sx);
        }
        return total;
    }
    void ags_moe_expert_gu_merged(int M, int D, int inter, int top_k, int fmt,
                                  ACE_T* x, int* idx, unsigned char* w_gate,
                                  unsigned char* w_up, ACE_T* gu,
                                  int e_begin, int e_end, int e_shift,
                                  int* slot_list, int slot_count,
                                  int R, int lanes, int grouped, int* group_buf) {
        ACE_SHARED(ACE_T, xcache, 2048);
        ACE_SHARED(float, part, 2048);
        ACE_SHARED(float, iq4tab, 16);
        int lid = LID;
        if (lid == 0) {
            iq4tab[0] = -127.0f; iq4tab[1] = -104.0f; iq4tab[2] = -83.0f; iq4tab[3] = -65.0f;
            iq4tab[4] = -49.0f;  iq4tab[5] = -35.0f;  iq4tab[6] = -22.0f; iq4tab[7] = -10.0f;
            iq4tab[8] = 1.0f;    iq4tab[9] = 13.0f;   iq4tab[10] = 25.0f; iq4tab[11] = 38.0f;
            iq4tab[12] = 53.0f;  iq4tab[13] = 69.0f;  iq4tab[14] = 89.0f; iq4tab[15] = 113.0f;
        }
        int bid = GID / BSIZE;
        if (grouped != 0) {
            // Prefill (M > 1) grouped path: block = expert * row-group; R=32
            // rows, lanes=8 split K. Lanes read consecutive weight blocks
            // (coalesced) and each expert's match list is processed in
            // tiles of 4 tokens with a shared lane reduction.
            BARRIER();
            int ne = e_end - e_begin;
            int ngrp2 = inter / R;
            int g = bid / ngrp2;
            int ng2 = bid - g * ngrp2;
            if (g >= ne || R != 32 || lanes != 8) return;
            int e = e_begin + g;
            int start = group_buf[g];
            int end = group_buf[g + 1];
            int rg = lid / lanes;
            int ln = lid - rg * lanes;
            int n2 = ng2 * R + rg;
            int row = (e - e_shift) * inter + n2;
            int nb2 = (fmt == 2 || fmt == 3 || fmt == 4 || fmt == 6)
                ? ((D + 255) >> 8) : ((D + 31) >> 5);
            int subn2 = (D + 31) >> 5;
            for (int base = start; base < end; base += 4) {
                int cnt = end - base;
                if (cnt > 4) cnt = 4;
                for (int t = 0; t < 4; ++t) {
                    if (t < cnt) {
                        int p = group_buf[260 + base + t];
                        int t2 = p / top_k;
                        int k2 = p - t2 * top_k;
                        int xoff = t2 * D;
                        float ag = 0.0f;
                        float au = 0.0f;
                        if (n2 < inter) {
                            for (int sb = ln; sb < subn2; sb += lanes) {
                                int k0 = sb << 5;
                                ag += ags_moe_dot32(fmt, w_gate, row, nb2, D, k0, x, xoff, iq4tab);
                                au += ags_moe_dot32(fmt, w_up, row, nb2, D, k0, x, xoff, iq4tab);
                            }
                        }
                        int pi = (rg * 4 + t) * 8 + ln;
                        part[pi] = ag;
                        part[1024 + pi] = au;
                    }
                }
                BARRIER();
                if (ln == 0 && n2 < inter) {
                    for (int t = 0; t < 4; ++t) {
                        if (t < cnt) {
                            int pi = (rg * 4 + t) * 8;
                            float sg = 0.0f;
                            float su = 0.0f;
                            for (int l = 0; l < 8; ++l) {
                                sg += part[pi + l];
                                su += part[1024 + pi + l];
                            }
                            int p = group_buf[260 + base + t];
                            int t2 = p / top_k;
                            int k2 = p - t2 * top_k;
                            int o_base = (t2 * top_k + k2) * 2 * inter;
                            gu[o_base + n2] = k_from_float(sg);
                            gu[o_base + inter + n2] = k_from_float(su);
                        }
                    }
                }
                BARRIER();
            }
            return;
        }
        int ngrp = inter / R;
        int tk = bid / ngrp;
        int ng = bid - tk * ngrp;
        int rg = lid / lanes;
        int ln = lid - rg * lanes;
        int t = tk / top_k;
        int tsafe = (t < M) ? t : 0;
        for (int i = lid; i < D; i += BSIZE) {
            xcache[i] = x[tsafe * D + i];
        }
        BARRIER();
        int k = tk - t * top_k;
        int n = ng * R + rg;
        int o_base = tk * 2 * inter;
        int row = 0;
        float ag = 0.0f;
        float au = 0.0f;
        if (t < M && n < inter) {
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
            if (resident) {
                row = (e - e_shift) * inter + n;
                int nb = (fmt == 2 || fmt == 3 || fmt == 4 || fmt == 6)
                    ? ((D + 255) >> 8) : ((D + 31) >> 5);
                int subn = (D + 31) >> 5;
                for (int sb = ln; sb < subn; sb += lanes) {
                    int k0 = sb << 5;
                    ag += ags_moe_dot32(fmt, w_gate, row, nb, D, k0, xcache, 0, iq4tab);
                    au += ags_moe_dot32(fmt, w_up, row, nb, D, k0, xcache, 0, iq4tab);
                }
            }
        }
        part[rg * lanes + ln] = ag;
        part[256 + rg * lanes + ln] = au;
        BARRIER();
        if (ln == 0 && t < M && n < inter) {
            float sg = 0.0f;
            float su = 0.0f;
            for (int i = 0; i < lanes; ++i) {
                sg += part[rg * lanes + i];
                su += part[256 + rg * lanes + i];
            }
            gu[o_base + n] = k_from_float(sg);
            gu[o_base + inter + n] = k_from_float(su);
        }
    }
)

ACE_KERNEL(ags_moe_gu_act_iq4s,
void ags_moe_gu_act_iq4s(int D, int inter, int top_k, ACE_T* x, int* idx, unsigned char* w_gate, unsigned char* w_up, ACE_T* act_out, int e_begin, int e_end, int e_shift, int* slot_list, int slot_count) {
    ACE_SHARED(float, Xsh, 2112);
    ACE_SHARED(float, part, 512);
    ACE_SHARED(unsigned int, lut32, 256);
    int lid = LID;
    int bid = GID / BSIZE;
    int nb32 = D >> 5;
    int nb256 = D >> 8;
    if (lid < 256) {
        unsigned int lo = (unsigned int)(lid & 15);
        unsigned int hi = (unsigned int)((lid >> 4) & 15);
        unsigned int rlo = 0x3c00u;
        unsigned int rhi = 0x3c00u;
        if (lo == 0u) rlo = 0xd7f0u;
        if (lo == 1u) rlo = 0xd680u;
        if (lo == 2u) rlo = 0xd530u;
        if (lo == 3u) rlo = 0xd410u;
        if (lo == 4u) rlo = 0xd220u;
        if (lo == 5u) rlo = 0xd060u;
        if (lo == 6u) rlo = 0xcd80u;
        if (lo == 7u) rlo = 0xc900u;
        if (lo == 8u) rlo = 0x3c00u;
        if (lo == 9u) rlo = 0x4a80u;
        if (lo == 10u) rlo = 0x4e40u;
        if (lo == 11u) rlo = 0x50c0u;
        if (lo == 12u) rlo = 0x52a0u;
        if (lo == 13u) rlo = 0x5450u;
        if (lo == 14u) rlo = 0x5590u;
        if (lo == 15u) rlo = 0x5710u;
        if (hi == 0u) rhi = 0xd7f0u;
        if (hi == 1u) rhi = 0xd680u;
        if (hi == 2u) rhi = 0xd530u;
        if (hi == 3u) rhi = 0xd410u;
        if (hi == 4u) rhi = 0xd220u;
        if (hi == 5u) rhi = 0xd060u;
        if (hi == 6u) rhi = 0xcd80u;
        if (hi == 7u) rhi = 0xc900u;
        if (hi == 8u) rhi = 0x3c00u;
        if (hi == 9u) rhi = 0x4a80u;
        if (hi == 10u) rhi = 0x4e40u;
        if (hi == 11u) rhi = 0x50c0u;
        if (hi == 12u) rhi = 0x52a0u;
        if (hi == 13u) rhi = 0x5450u;
        if (hi == 14u) rhi = 0x5590u;
        if (hi == 15u) rhi = 0x5710u;
        lut32[lid] = rlo | (rhi << 16);
    }
    int ngrp = inter / 16;
    int tk = bid / ngrp;
    int ng = bid - tk * ngrp;
    int rg = lid / 16;
    int ln = lid - rg * 16;
    int n = ng * 16 + rg;
    int e = idx[tk];
    bool resident = true;
    if (slot_count > 0) {
        resident = false;
        for (int i = 0; i < slot_count; ++i) {
            if (slot_list[i] == e) { resident = true; break; }
        }
    } else if (e < e_begin || e >= e_end) {
        resident = false;
    }
    int row = (e - e_shift) * inter + n;
    float ag = 0.0f;
    float au = 0.0f;
    for (int c0 = 0; c0 < nb32; c0 += 64) {
        int c1 = c0 + 64;
        if (c1 > nb32) c1 = nb32;
        for (int bb = lid; bb < c1 - c0; bb += 256) {
            int src = (c0 + bb) << 5;
            int dst = bb * 33;
            float f0;
            float f1;
            float f2;
            float f3;
            k_vload4f(x, src / 4 + 0, f0, f1, f2, f3);
            Xsh[dst + 0] = f0;
            Xsh[dst + 1] = f1;
            Xsh[dst + 2] = f2;
            Xsh[dst + 3] = f3;
            float f4;
            float f5;
            float f6;
            float f7;
            k_vload4f(x, src / 4 + 1, f4, f5, f6, f7);
            Xsh[dst + 4] = f4;
            Xsh[dst + 5] = f5;
            Xsh[dst + 6] = f6;
            Xsh[dst + 7] = f7;
            float f8;
            float f9;
            float f10;
            float f11;
            k_vload4f(x, src / 4 + 2, f8, f9, f10, f11);
            Xsh[dst + 8] = f8;
            Xsh[dst + 9] = f9;
            Xsh[dst + 10] = f10;
            Xsh[dst + 11] = f11;
            float f12;
            float f13;
            float f14;
            float f15;
            k_vload4f(x, src / 4 + 3, f12, f13, f14, f15);
            Xsh[dst + 12] = f12;
            Xsh[dst + 13] = f13;
            Xsh[dst + 14] = f14;
            Xsh[dst + 15] = f15;
            float f16;
            float f17;
            float f18;
            float f19;
            k_vload4f(x, src / 4 + 4, f16, f17, f18, f19);
            Xsh[dst + 16] = f16;
            Xsh[dst + 17] = f17;
            Xsh[dst + 18] = f18;
            Xsh[dst + 19] = f19;
            float f20;
            float f21;
            float f22;
            float f23;
            k_vload4f(x, src / 4 + 5, f20, f21, f22, f23);
            Xsh[dst + 20] = f20;
            Xsh[dst + 21] = f21;
            Xsh[dst + 22] = f22;
            Xsh[dst + 23] = f23;
            float f24;
            float f25;
            float f26;
            float f27;
            k_vload4f(x, src / 4 + 6, f24, f25, f26, f27);
            Xsh[dst + 24] = f24;
            Xsh[dst + 25] = f25;
            Xsh[dst + 26] = f26;
            Xsh[dst + 27] = f27;
            float f28;
            float f29;
            float f30;
            float f31;
            k_vload4f(x, src / 4 + 7, f28, f29, f30, f31);
            Xsh[dst + 28] = f28;
            Xsh[dst + 29] = f29;
            Xsh[dst + 30] = f30;
            Xsh[dst + 31] = f31;
        }
        BARRIER();
        if (resident) {
            for (int sb = c0 + ln; sb < c1; sb += 16) {
                int sup = sb >> 3;
                int sub = sb & 7;
                float dl_g = 0.0f;
                float dl_u = 0.0f;
                unsigned int q0_g = 0;
                unsigned int q1_g = 0;
                unsigned int q2_g = 0;
                unsigned int q3_g = 0;
                unsigned int q0_u = 0;
                unsigned int q1_u = 0;
                unsigned int q2_u = 0;
                unsigned int q3_u = 0;
                {
                int base = (row * nb256 + sup) * 136;
                int hb = (int)w_gate[base] | ((int)w_gate[base + 1] << 8);
                float d = k_f16_to_f32((unsigned short)hb);
                int sh16 = (int)w_gate[base + 2] | ((int)w_gate[base + 3] << 8);
                int sbyte = (int)w_gate[base + 4 + (sub >> 1)];
                int sl = (sbyte >> ((sub & 1) * 4)) & 15;
                int ls = sl | (((sh16 >> (2 * sub)) & 3) << 4);
                dl_g = d * (float)(ls - 32);
                int qs_off = base + 8 + sub * 16;
                int vidx = qs_off >> 4;
                unsigned int a0 = 0;
                unsigned int a1 = 0;
                unsigned int a2 = 0;
                unsigned int a3 = 0;
                unsigned int b0 = 0;
                unsigned int b1 = 0;
                unsigned int b2 = 0;
                unsigned int b3 = 0;
                k_vload4u_a(w_gate, vidx, a0, a1, a2, a3);
                k_vload4u_a(w_gate, vidx + 1, b0, b1, b2, b3);
                if ((qs_off & 15) == 0) {
                    q0_g = a0;
                    q1_g = a1;
                    q2_g = a2;
                    q3_g = a3;
                } else {
                    q0_g = a2;
                    q1_g = a3;
                    q2_g = b0;
                    q3_g = b1;
                }
                }
                {
                int base = (row * nb256 + sup) * 136;
                int hb = (int)w_up[base] | ((int)w_up[base + 1] << 8);
                float d = k_f16_to_f32((unsigned short)hb);
                int sh16 = (int)w_up[base + 2] | ((int)w_up[base + 3] << 8);
                int sbyte = (int)w_up[base + 4 + (sub >> 1)];
                int sl = (sbyte >> ((sub & 1) * 4)) & 15;
                int ls = sl | (((sh16 >> (2 * sub)) & 3) << 4);
                dl_u = d * (float)(ls - 32);
                int qs_off = base + 8 + sub * 16;
                int vidx = qs_off >> 4;
                unsigned int a0 = 0;
                unsigned int a1 = 0;
                unsigned int a2 = 0;
                unsigned int a3 = 0;
                unsigned int b0 = 0;
                unsigned int b1 = 0;
                unsigned int b2 = 0;
                unsigned int b3 = 0;
                k_vload4u_a(w_up, vidx, a0, a1, a2, a3);
                k_vload4u_a(w_up, vidx + 1, b0, b1, b2, b3);
                if ((qs_off & 15) == 0) {
                    q0_u = a0;
                    q1_u = a1;
                    q2_u = a2;
                    q3_u = a3;
                } else {
                    q0_u = a2;
                    q1_u = a3;
                    q2_u = b0;
                    q3_u = b1;
                }
                }
                float sqg = 0.0f;
                float squ = 0.0f;
                {
                unsigned int lg = lut32[(q0_g >> 0) & 255u];
                unsigned int lu = lut32[(q0_u >> 0) & 255u];
                float gl0; float gh0;
                float ul0; float uh0;
                k_f16x2_to_f32(lg, gl0, gh0);
                k_f16x2_to_f32(lu, ul0, uh0);
                float xlo = Xsh[(sb - c0) * 33 + 0];
                float xhi = Xsh[(sb - c0) * 33 + 16];
                sqg += xlo * gl0 + xhi * gh0;
                squ += xlo * ul0 + xhi * uh0;
                }
                {
                unsigned int lg = lut32[(q0_g >> 8) & 255u];
                unsigned int lu = lut32[(q0_u >> 8) & 255u];
                float gl0; float gh0;
                float ul0; float uh0;
                k_f16x2_to_f32(lg, gl0, gh0);
                k_f16x2_to_f32(lu, ul0, uh0);
                float xlo = Xsh[(sb - c0) * 33 + 1];
                float xhi = Xsh[(sb - c0) * 33 + 17];
                sqg += xlo * gl0 + xhi * gh0;
                squ += xlo * ul0 + xhi * uh0;
                }
                {
                unsigned int lg = lut32[(q0_g >> 16) & 255u];
                unsigned int lu = lut32[(q0_u >> 16) & 255u];
                float gl0; float gh0;
                float ul0; float uh0;
                k_f16x2_to_f32(lg, gl0, gh0);
                k_f16x2_to_f32(lu, ul0, uh0);
                float xlo = Xsh[(sb - c0) * 33 + 2];
                float xhi = Xsh[(sb - c0) * 33 + 18];
                sqg += xlo * gl0 + xhi * gh0;
                squ += xlo * ul0 + xhi * uh0;
                }
                {
                unsigned int lg = lut32[(q0_g >> 24) & 255u];
                unsigned int lu = lut32[(q0_u >> 24) & 255u];
                float gl0; float gh0;
                float ul0; float uh0;
                k_f16x2_to_f32(lg, gl0, gh0);
                k_f16x2_to_f32(lu, ul0, uh0);
                float xlo = Xsh[(sb - c0) * 33 + 3];
                float xhi = Xsh[(sb - c0) * 33 + 19];
                sqg += xlo * gl0 + xhi * gh0;
                squ += xlo * ul0 + xhi * uh0;
                }
                {
                unsigned int lg = lut32[(q1_g >> 0) & 255u];
                unsigned int lu = lut32[(q1_u >> 0) & 255u];
                float gl0; float gh0;
                float ul0; float uh0;
                k_f16x2_to_f32(lg, gl0, gh0);
                k_f16x2_to_f32(lu, ul0, uh0);
                float xlo = Xsh[(sb - c0) * 33 + 4];
                float xhi = Xsh[(sb - c0) * 33 + 20];
                sqg += xlo * gl0 + xhi * gh0;
                squ += xlo * ul0 + xhi * uh0;
                }
                {
                unsigned int lg = lut32[(q1_g >> 8) & 255u];
                unsigned int lu = lut32[(q1_u >> 8) & 255u];
                float gl0; float gh0;
                float ul0; float uh0;
                k_f16x2_to_f32(lg, gl0, gh0);
                k_f16x2_to_f32(lu, ul0, uh0);
                float xlo = Xsh[(sb - c0) * 33 + 5];
                float xhi = Xsh[(sb - c0) * 33 + 21];
                sqg += xlo * gl0 + xhi * gh0;
                squ += xlo * ul0 + xhi * uh0;
                }
                {
                unsigned int lg = lut32[(q1_g >> 16) & 255u];
                unsigned int lu = lut32[(q1_u >> 16) & 255u];
                float gl0; float gh0;
                float ul0; float uh0;
                k_f16x2_to_f32(lg, gl0, gh0);
                k_f16x2_to_f32(lu, ul0, uh0);
                float xlo = Xsh[(sb - c0) * 33 + 6];
                float xhi = Xsh[(sb - c0) * 33 + 22];
                sqg += xlo * gl0 + xhi * gh0;
                squ += xlo * ul0 + xhi * uh0;
                }
                {
                unsigned int lg = lut32[(q1_g >> 24) & 255u];
                unsigned int lu = lut32[(q1_u >> 24) & 255u];
                float gl0; float gh0;
                float ul0; float uh0;
                k_f16x2_to_f32(lg, gl0, gh0);
                k_f16x2_to_f32(lu, ul0, uh0);
                float xlo = Xsh[(sb - c0) * 33 + 7];
                float xhi = Xsh[(sb - c0) * 33 + 23];
                sqg += xlo * gl0 + xhi * gh0;
                squ += xlo * ul0 + xhi * uh0;
                }
                {
                unsigned int lg = lut32[(q2_g >> 0) & 255u];
                unsigned int lu = lut32[(q2_u >> 0) & 255u];
                float gl0; float gh0;
                float ul0; float uh0;
                k_f16x2_to_f32(lg, gl0, gh0);
                k_f16x2_to_f32(lu, ul0, uh0);
                float xlo = Xsh[(sb - c0) * 33 + 8];
                float xhi = Xsh[(sb - c0) * 33 + 24];
                sqg += xlo * gl0 + xhi * gh0;
                squ += xlo * ul0 + xhi * uh0;
                }
                {
                unsigned int lg = lut32[(q2_g >> 8) & 255u];
                unsigned int lu = lut32[(q2_u >> 8) & 255u];
                float gl0; float gh0;
                float ul0; float uh0;
                k_f16x2_to_f32(lg, gl0, gh0);
                k_f16x2_to_f32(lu, ul0, uh0);
                float xlo = Xsh[(sb - c0) * 33 + 9];
                float xhi = Xsh[(sb - c0) * 33 + 25];
                sqg += xlo * gl0 + xhi * gh0;
                squ += xlo * ul0 + xhi * uh0;
                }
                {
                unsigned int lg = lut32[(q2_g >> 16) & 255u];
                unsigned int lu = lut32[(q2_u >> 16) & 255u];
                float gl0; float gh0;
                float ul0; float uh0;
                k_f16x2_to_f32(lg, gl0, gh0);
                k_f16x2_to_f32(lu, ul0, uh0);
                float xlo = Xsh[(sb - c0) * 33 + 10];
                float xhi = Xsh[(sb - c0) * 33 + 26];
                sqg += xlo * gl0 + xhi * gh0;
                squ += xlo * ul0 + xhi * uh0;
                }
                {
                unsigned int lg = lut32[(q2_g >> 24) & 255u];
                unsigned int lu = lut32[(q2_u >> 24) & 255u];
                float gl0; float gh0;
                float ul0; float uh0;
                k_f16x2_to_f32(lg, gl0, gh0);
                k_f16x2_to_f32(lu, ul0, uh0);
                float xlo = Xsh[(sb - c0) * 33 + 11];
                float xhi = Xsh[(sb - c0) * 33 + 27];
                sqg += xlo * gl0 + xhi * gh0;
                squ += xlo * ul0 + xhi * uh0;
                }
                {
                unsigned int lg = lut32[(q3_g >> 0) & 255u];
                unsigned int lu = lut32[(q3_u >> 0) & 255u];
                float gl0; float gh0;
                float ul0; float uh0;
                k_f16x2_to_f32(lg, gl0, gh0);
                k_f16x2_to_f32(lu, ul0, uh0);
                float xlo = Xsh[(sb - c0) * 33 + 12];
                float xhi = Xsh[(sb - c0) * 33 + 28];
                sqg += xlo * gl0 + xhi * gh0;
                squ += xlo * ul0 + xhi * uh0;
                }
                {
                unsigned int lg = lut32[(q3_g >> 8) & 255u];
                unsigned int lu = lut32[(q3_u >> 8) & 255u];
                float gl0; float gh0;
                float ul0; float uh0;
                k_f16x2_to_f32(lg, gl0, gh0);
                k_f16x2_to_f32(lu, ul0, uh0);
                float xlo = Xsh[(sb - c0) * 33 + 13];
                float xhi = Xsh[(sb - c0) * 33 + 29];
                sqg += xlo * gl0 + xhi * gh0;
                squ += xlo * ul0 + xhi * uh0;
                }
                {
                unsigned int lg = lut32[(q3_g >> 16) & 255u];
                unsigned int lu = lut32[(q3_u >> 16) & 255u];
                float gl0; float gh0;
                float ul0; float uh0;
                k_f16x2_to_f32(lg, gl0, gh0);
                k_f16x2_to_f32(lu, ul0, uh0);
                float xlo = Xsh[(sb - c0) * 33 + 14];
                float xhi = Xsh[(sb - c0) * 33 + 30];
                sqg += xlo * gl0 + xhi * gh0;
                squ += xlo * ul0 + xhi * uh0;
                }
                {
                unsigned int lg = lut32[(q3_g >> 24) & 255u];
                unsigned int lu = lut32[(q3_u >> 24) & 255u];
                float gl0; float gh0;
                float ul0; float uh0;
                k_f16x2_to_f32(lg, gl0, gh0);
                k_f16x2_to_f32(lu, ul0, uh0);
                float xlo = Xsh[(sb - c0) * 33 + 15];
                float xhi = Xsh[(sb - c0) * 33 + 31];
                sqg += xlo * gl0 + xhi * gh0;
                squ += xlo * ul0 + xhi * uh0;
                }
                ag += dl_g * sqg;
                au += dl_u * squ;
            }
        }
        BARRIER();
    }
    part[lid] = ag;
    part[256 + lid] = au;
    BARRIER();
    if (ln == 0) {
        float sg = 0.0f;
        float su = 0.0f;
        for (int i = 0; i < 16; ++i) {
            sg += part[rg * 16 + i];
            su += part[256 + rg * 16 + i];
        }
        act_out[tk * inter + n] = k_from_float((sg / (1.0f + kexp(-sg))) * su);
    }
}
)


ACE_KERNEL(ags_moe_gu_act_q4k,
void ags_moe_gu_act_q4k(int D, int inter, int top_k, ACE_T* x, int* idx, unsigned char* w_gate, unsigned char* w_up, ACE_T* act_out, int e_begin, int e_end, int e_shift, int* slot_list, int slot_count) {
    ACE_SHARED(float, Xsh, 2112);
    ACE_SHARED(float, part, 512);
    int lid = LID;
    int bid = GID / BSIZE;
    int nb32 = D >> 5;
    int nb256 = D >> 8;
    int ngrp = inter / 32;
    int tk = bid / ngrp;
    int ng = bid - tk * ngrp;
    int rg = lid >> 3;
    int ln = lid & 7;
    int n = ng * 32 + rg;
    int e = idx[tk];
    int resident = 1;
    if (slot_count > 0) {
        resident = 0;
        for (int i = 0; i < slot_count; ++i) {
            if (slot_list[i] == e) { resident = 1; break; }
        }
    } else if (e < e_begin || e >= e_end) {
        resident = 0;
    }
    int row = (e - e_shift) * inter + n;
    for (int bb = lid; bb < nb32; bb += 256) {
        int src = bb << 5;
        for (int kk = 0; kk < 8; ++kk) {
            float a0;
            float a1;
            float a2;
            float a3;
            k_vload4f(x, (src >> 2) + kk, a0, a1, a2, a3);
            int dst = bb * 33 + kk * 4;
            Xsh[dst + 0] = a0;
            Xsh[dst + 1] = a1;
            Xsh[dst + 2] = a2;
            Xsh[dst + 3] = a3;
        }
    }
    BARRIER();
    float ag = 0.0f;
    float au = 0.0f;
    if (resident != 0 && ln < nb256) {
        int base = (row * nb256 + ln) * 144;
        int hbg = ((int)w_gate[base] | ((int)w_gate[base + 1] << 8));
        int mbg = ((int)w_gate[base + 2] | ((int)w_gate[base + 3] << 8));
        int hbu = ((int)w_up[base] | ((int)w_up[base + 1] << 8));
        int mbu = ((int)w_up[base + 2] | ((int)w_up[base + 3] << 8));
        float dg = k_f16_to_f32((unsigned short)hbg);
        float dmg = k_f16_to_f32((unsigned short)mbg);
        float du = k_f16_to_f32((unsigned short)hbu);
        float dmu = k_f16_to_f32((unsigned short)mbu);
        for (int g = 0; g < 4; ++g) {
            float sg0 = 0.0f;
            float sg1 = 0.0f;
            float su0 = 0.0f;
            float su1 = 0.0f;
            float sx0 = 0.0f;
            float sx1 = 0.0f;
            int j0 = g * 2;
            int j1 = g * 2 + 1;
            int scg0 = 0;
            int mng0 = 0;
            int scg1 = 0;
            int mng1 = 0;
            int scu0 = 0;
            int mnu0 = 0;
            int scu1 = 0;
            int mnu1 = 0;
            if (j0 < 4) {
                scg0 = ((int)w_gate[base + 4 + j0]) & 63;
                mng0 = ((int)w_gate[base + 8 + j0]) & 63;
                scu0 = ((int)w_up[base + 4 + j0]) & 63;
                mnu0 = ((int)w_up[base + 8 + j0]) & 63;
            } else {
                scg0 = (((int)w_gate[base + 8 + j0]) & 15) | ((((int)w_gate[base + j0]) >> 6) << 4);
                mng0 = (((int)w_gate[base + 8 + j0]) >> 4) | ((((int)w_gate[base + 4 + j0]) >> 6) << 4);
                scu0 = (((int)w_up[base + 8 + j0]) & 15) | ((((int)w_up[base + j0]) >> 6) << 4);
                mnu0 = (((int)w_up[base + 8 + j0]) >> 4) | ((((int)w_up[base + 4 + j0]) >> 6) << 4);
            }
            if (j1 < 4) {
                scg1 = ((int)w_gate[base + 4 + j1]) & 63;
                mng1 = ((int)w_gate[base + 8 + j1]) & 63;
                scu1 = ((int)w_up[base + 4 + j1]) & 63;
                mnu1 = ((int)w_up[base + 8 + j1]) & 63;
            } else {
                scg1 = (((int)w_gate[base + 8 + j1]) & 15) | ((((int)w_gate[base + j1]) >> 6) << 4);
                mng1 = (((int)w_gate[base + 8 + j1]) >> 4) | ((((int)w_gate[base + 4 + j1]) >> 6) << 4);
                scu1 = (((int)w_up[base + 8 + j1]) & 15) | ((((int)w_up[base + j1]) >> 6) << 4);
                mnu1 = (((int)w_up[base + 8 + j1]) >> 4) | ((((int)w_up[base + 4 + j1]) >> 6) << 4);
            }
            int qoff = base + 16 + 32 * g;
            int xb0 = (ln * 8 + j0) * 33;
            int xb1 = (ln * 8 + j1) * 33;
            for (int h = 0; h < 2; ++h) {
                unsigned int g0;
                unsigned int g1;
                unsigned int g2;
                unsigned int g3;
                unsigned int u0;
                unsigned int u1;
                unsigned int u2;
                unsigned int u3;
                int vi = (qoff >> 4) + h;
                k_vload4u_a(w_gate, vi, g0, g1, g2, g3);
                k_vload4u_a(w_up, vi, u0, u1, u2, u3);
                for (int wi = 0; wi < 4; ++wi) {
                    unsigned int wg = 0;
                    unsigned int wu = 0;
                    if (wi == 0) {
                        wg = g0;
                        wu = u0;
                    } else if (wi == 1) {
                        wg = g1;
                        wu = u1;
                    } else if (wi == 2) {
                        wg = g2;
                        wu = u2;
                    } else {
                        wg = g3;
                        wu = u3;
                    }
                    for (int u = 0; u < 4; ++u) {
                        int sh = u * 8;
                        int xoff = h * 16 + wi * 4 + u;
                        float x0 = Xsh[xb0 + xoff];
                        float x1 = Xsh[xb1 + xoff];
                        int qg0 = (int)((wg >> sh) & 15u);
                        int qu0 = (int)((wu >> sh) & 15u);
                        int qg1 = (int)((wg >> (sh + 4)) & 15u);
                        int qu1 = (int)((wu >> (sh + 4)) & 15u);
                        sg0 += x0 * (float)qg0;
                        su0 += x0 * (float)qu0;
                        sx0 += x0;
                        sg1 += x1 * (float)qg1;
                        su1 += x1 * (float)qu1;
                        sx1 += x1;
                    }
                }
            }
            ag += dg * (float)scg0 * sg0 - dmg * (float)mng0 * sx0;
            ag += dg * (float)scg1 * sg1 - dmg * (float)mng1 * sx1;
            au += du * (float)scu0 * su0 - dmu * (float)mnu0 * sx0;
            au += du * (float)scu1 * su1 - dmu * (float)mnu1 * sx1;
        }
    }
    part[lid] = ag;
    part[256 + lid] = au;
    BARRIER();
    if (ln == 0) {
        float tg = 0.0f;
        float tu = 0.0f;
        int pb = rg * 8;
        for (int i = 0; i < 8; ++i) {
            tg += part[pb + i];
            tu += part[256 + pb + i];
        }
        act_out[tk * inter + n] = k_from_float((tg / (1.0f + kexp(-tg))) * tu);
    }
}
)

ACE_KERNEL(ags_moe_gu_act_q4k_g64,
void ags_moe_gu_act_q4k_g64(int D, int inter, int top_k, ACE_T* x, int* idx, unsigned char* w_gate, unsigned char* w_up, ACE_T* act_out, int e_begin, int e_end, int e_shift, int* slot_list, int slot_count) {
    ACE_SHARED(float, Xsh, 2112);
    ACE_SHARED(float, part, 512);
    int lid = LID;
    int bid = GID / BSIZE;
    int nb32 = D >> 5;
    int nb256 = D >> 8;
    int ngrp = inter / 8;
    int tk = bid / ngrp;
    int ng = bid - tk * ngrp;
    int rg = lid >> 5;
    int ln = lid & 31;
    int n = ng * 8 + rg;
    int e = idx[tk];
    int resident = 1;
    if (slot_count > 0) {
        resident = 0;
        for (int i = 0; i < slot_count; ++i) {
            if (slot_list[i] == e) { resident = 1; break; }
        }
    } else if (e < e_begin || e >= e_end) {
        resident = 0;
    }
    int row = (e - e_shift) * inter + n;
    for (int bb = lid; bb < nb32; bb += 256) {
        int src = bb << 5;
        for (int kk = 0; kk < 8; ++kk) {
            float a0;
            float a1;
            float a2;
            float a3;
            k_vload4f(x, (src >> 2) + kk, a0, a1, a2, a3);
            int dst = bb * 33 + kk * 4;
            Xsh[dst + 0] = a0;
            Xsh[dst + 1] = a1;
            Xsh[dst + 2] = a2;
            Xsh[dst + 3] = a3;
        }
    }
    BARRIER();
    float ag = 0.0f;
    float au = 0.0f;
    if (resident != 0) {
        int blk256 = ln >> 2;
        int sub = ln & 3;
        int base = (row * nb256 + blk256) * 144;
        int hbg = ((int)w_gate[base] | ((int)w_gate[base + 1] << 8));
        int mbg = ((int)w_gate[base + 2] | ((int)w_gate[base + 3] << 8));
        int hbu = ((int)w_up[base] | ((int)w_up[base + 1] << 8));
        int mbu = ((int)w_up[base + 2] | ((int)w_up[base + 3] << 8));
        float dg = k_f16_to_f32((unsigned short)hbg);
        float dmg = k_f16_to_f32((unsigned short)mbg);
        float du = k_f16_to_f32((unsigned short)hbu);
        float dmu = k_f16_to_f32((unsigned short)mbu);
        float sg0 = 0.0f;
        float sg1 = 0.0f;
        float su0 = 0.0f;
        float su1 = 0.0f;
        float sx0 = 0.0f;
        float sx1 = 0.0f;
        int j0 = sub * 2;
        int j1 = j0 + 1;
        int scg0 = 0;
        int mng0 = 0;
        int scg1 = 0;
        int mng1 = 0;
        int scu0 = 0;
        int mnu0 = 0;
        int scu1 = 0;
        int mnu1 = 0;
        if (j0 < 4) {
            scg0 = ((int)w_gate[base + 4 + j0]) & 63;
            mng0 = ((int)w_gate[base + 8 + j0]) & 63;
            scu0 = ((int)w_up[base + 4 + j0]) & 63;
            mnu0 = ((int)w_up[base + 8 + j0]) & 63;
        } else {
            scg0 = (((int)w_gate[base + 8 + j0]) & 15) | ((((int)w_gate[base + j0]) >> 6) << 4);
            mng0 = (((int)w_gate[base + 8 + j0]) >> 4) | ((((int)w_gate[base + 4 + j0]) >> 6) << 4);
            scu0 = (((int)w_up[base + 8 + j0]) & 15) | ((((int)w_up[base + j0]) >> 6) << 4);
            mnu0 = (((int)w_up[base + 8 + j0]) >> 4) | ((((int)w_up[base + 4 + j0]) >> 6) << 4);
        }
        if (j1 < 4) {
            scg1 = ((int)w_gate[base + 4 + j1]) & 63;
            mng1 = ((int)w_gate[base + 8 + j1]) & 63;
            scu1 = ((int)w_up[base + 4 + j1]) & 63;
            mnu1 = ((int)w_up[base + 8 + j1]) & 63;
        } else {
            scg1 = (((int)w_gate[base + 8 + j1]) & 15) | ((((int)w_gate[base + j1]) >> 6) << 4);
            mng1 = (((int)w_gate[base + 8 + j1]) >> 4) | ((((int)w_gate[base + 4 + j1]) >> 6) << 4);
            scu1 = (((int)w_up[base + 8 + j1]) & 15) | ((((int)w_up[base + j1]) >> 6) << 4);
            mnu1 = (((int)w_up[base + 8 + j1]) >> 4) | ((((int)w_up[base + 4 + j1]) >> 6) << 4);
        }
        int qoff = base + 16 + 32 * sub;
        int xb0 = (blk256 * 8 + j0) * 33;
        int xb1 = (blk256 * 8 + j1) * 33;
        for (int h = 0; h < 2; ++h) {
            unsigned int g0;
            unsigned int g1;
            unsigned int g2;
            unsigned int g3;
            unsigned int u0;
            unsigned int u1;
            unsigned int u2;
            unsigned int u3;
            int vi = (qoff >> 4) + h;
            k_vload4u_a(w_gate, vi, g0, g1, g2, g3);
            k_vload4u_a(w_up, vi, u0, u1, u2, u3);
            for (int wi = 0; wi < 4; ++wi) {
                unsigned int wg = 0;
                unsigned int wu = 0;
                if (wi == 0) {
                    wg = g0;
                    wu = u0;
                } else if (wi == 1) {
                    wg = g1;
                    wu = u1;
                } else if (wi == 2) {
                    wg = g2;
                    wu = u2;
                } else {
                    wg = g3;
                    wu = u3;
                }
                for (int u = 0; u < 4; ++u) {
                    int sh = u * 8;
                    int xoff = h * 16 + wi * 4 + u;
                    float x0 = Xsh[xb0 + xoff];
                    float x1 = Xsh[xb1 + xoff];
                    int qg0 = (int)((wg >> sh) & 15u);
                    int qu0 = (int)((wu >> sh) & 15u);
                    int qg1 = (int)((wg >> (sh + 4)) & 15u);
                    int qu1 = (int)((wu >> (sh + 4)) & 15u);
                    sg0 += x0 * (float)qg0;
                    su0 += x0 * (float)qu0;
                    sx0 += x0;
                    sg1 += x1 * (float)qg1;
                    su1 += x1 * (float)qu1;
                    sx1 += x1;
                }
            }
        }
        ag += dg * (float)scg0 * sg0 - dmg * (float)mng0 * sx0;
        ag += dg * (float)scg1 * sg1 - dmg * (float)mng1 * sx1;
        au += du * (float)scu0 * su0 - dmu * (float)mnu0 * sx0;
        au += du * (float)scu1 * su1 - dmu * (float)mnu1 * sx1;
    }
    part[lid] = ag;
    part[256 + lid] = au;
    BARRIER();
    if (ln == 0) {
        float tg = 0.0f;
        float tu = 0.0f;
        int pb = rg * 32;
        for (int i = 0; i < 32; ++i) {
            tg += part[pb + i];
            tu += part[256 + pb + i];
        }
        act_out[tk * inter + n] = k_from_float((tg / (1.0f + kexp(-tg))) * tu);
    }
}
)

ACE_KERNEL(ags_moe_down_q5k_pair,
void ags_moe_down_q5k_pair(int D, int inter, int top_k, ACE_T* act, int* idx, unsigned char* w_down, ACE_T* ye, int e_begin, int e_end, int e_shift, int* slot_list, int slot_count) {
    ACE_SHARED(float, Xsh, 1056);
    ACE_SHARED(float, part, 512);
    int lid = LID;
    int bid = GID / BSIZE;
    int ngrp = D / 64;
    int tk = bid / ngrp;
    int dg = bid - tk * ngrp;
    int rg = lid / 4;
    int ln = lid - rg * 4;
    int nb = inter >> 8;
    for (int e = lid * 4; e < inter; e += 1024) {
        float a0; float a1; float a2; float a3;
        k_vload4f(act, (tk * inter + e) / 4, a0, a1, a2, a3);
        int b0 = e >> 5;
        int r0 = e & 31;
        Xsh[b0 * 33 + r0] = a0;
        Xsh[b0 * 33 + r0 + 1] = a1;
        Xsh[b0 * 33 + r0 + 2] = a2;
        Xsh[b0 * 33 + r0 + 3] = a3;
    }
    BARRIER();
    int dcol = dg * 64 + rg;
    int e = idx[tk];
    bool resident = true;
    if (slot_count > 0) {
        resident = false;
        for (int i = 0; i < slot_count; ++i) {
            if (slot_list[i] == e) { resident = true; break; }
        }
    } else if (e < e_begin || e >= e_end) {
        resident = false;
    }
    int row = (e - e_shift) * D + dcol;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    int npair = inter >> 6;
    if (resident) {
        for (int p = ln; p < npair; p += 4) {
            int gp = p & 3;
            int sup = p >> 2;
            int j = gp * 2;
            int sb0 = sup * 8 + j;
            int sb1 = sb0 + 1;
            int base = (row * nb + sup) * 176;
            int hb = (int)w_down[base] | ((int)w_down[base + 1] << 8);
            int mb = (int)w_down[base + 2] | ((int)w_down[base + 3] << 8);
            float d = k_f16_to_f32((unsigned short)hb);
            float dmin = k_f16_to_f32((unsigned short)mb);
            int sc0 = 0;
            int mn0 = 0;
            int sc1 = 0;
            int mn1 = 0;
            if (gp < 2) {
                sc0 = ((int)w_down[base + 4 + j]) & 63;
                mn0 = ((int)w_down[base + 8 + j]) & 63;
                sc1 = ((int)w_down[base + 5 + j]) & 63;
                mn1 = ((int)w_down[base + 9 + j]) & 63;
            } else {
                sc0 = (((int)w_down[base + 8 + j]) & 15) | ((((int)w_down[base + j]) >> 6) << 4);
                mn0 = (((int)w_down[base + 8 + j]) >> 4) | ((((int)w_down[base + 4 + j]) >> 6) << 4);
                sc1 = (((int)w_down[base + 9 + j]) & 15) | ((((int)w_down[base + j + 1]) >> 6) << 4);
                mn1 = (((int)w_down[base + 9 + j]) >> 4) | ((((int)w_down[base + 5 + j]) >> 6) << 4);
            }
            unsigned int l0 = 0;
            unsigned int l1 = 0;
            unsigned int l2 = 0;
            unsigned int l3 = 0;
            unsigned int l4 = 0;
            unsigned int l5 = 0;
            unsigned int l6 = 0;
            unsigned int l7 = 0;
            int qlv = (base + 48 + 32 * gp) >> 4;
            k_vload4u_a(w_down, qlv, l0, l1, l2, l3);
            k_vload4u_a(w_down, qlv + 1, l4, l5, l6, l7);
            unsigned int h0 = 0;
            unsigned int h1 = 0;
            unsigned int h2 = 0;
            unsigned int h3 = 0;
            unsigned int h4 = 0;
            unsigned int h5 = 0;
            unsigned int h6 = 0;
            unsigned int h7 = 0;
            int qhv = (base + 16) >> 4;
            k_vload4u_a(w_down, qhv, h0, h1, h2, h3);
            k_vload4u_a(w_down, qhv + 1, h4, h5, h6, h7);
            int ls = (j & 1) * 4;
            unsigned int lv0 = l0 >> ls;
            unsigned int lv1 = l1 >> ls;
            unsigned int lv2 = l2 >> ls;
            unsigned int lv3 = l3 >> ls;
            unsigned int lv4 = l4 >> ls;
            unsigned int lv5 = l5 >> ls;
            unsigned int lv6 = l6 >> ls;
            unsigned int lv7 = l7 >> ls;
            unsigned int hv0 = (h0 >> j) << 4;
            unsigned int hv1 = (h1 >> j) << 4;
            unsigned int hv2 = (h2 >> j) << 4;
            unsigned int hv3 = (h3 >> j) << 4;
            unsigned int hv4 = (h4 >> j) << 4;
            unsigned int hv5 = (h5 >> j) << 4;
            unsigned int hv6 = (h6 >> j) << 4;
            unsigned int hv7 = (h7 >> j) << 4;
            float sq0 = 0.0f;
            float sq1 = 0.0f;
            float sx0 = 0.0f;
            float sx1 = 0.0f;
            sq0 += Xsh[sb0 * 33 + 0] * (float)(((lv0 >> 0) & 15u) | ((hv0 >> 0) & 16u));
            sq1 += Xsh[sb1 * 33 + 0] * (float)(((lv0 >> 4) & 15u) | ((hv0 >> 1) & 16u));
            sx0 += Xsh[sb0 * 33 + 0];
            sx1 += Xsh[sb1 * 33 + 0];
            sq0 += Xsh[sb0 * 33 + 1] * (float)(((lv0 >> 8) & 15u) | ((hv0 >> 8) & 16u));
            sq1 += Xsh[sb1 * 33 + 1] * (float)(((lv0 >> 12) & 15u) | ((hv0 >> 9) & 16u));
            sx0 += Xsh[sb0 * 33 + 1];
            sx1 += Xsh[sb1 * 33 + 1];
            sq0 += Xsh[sb0 * 33 + 2] * (float)(((lv0 >> 16) & 15u) | ((hv0 >> 16) & 16u));
            sq1 += Xsh[sb1 * 33 + 2] * (float)(((lv0 >> 20) & 15u) | ((hv0 >> 17) & 16u));
            sx0 += Xsh[sb0 * 33 + 2];
            sx1 += Xsh[sb1 * 33 + 2];
            sq0 += Xsh[sb0 * 33 + 3] * (float)(((lv0 >> 24) & 15u) | ((hv0 >> 24) & 16u));
            sq1 += Xsh[sb1 * 33 + 3] * (float)(((lv0 >> 28) & 15u) | ((hv0 >> 25) & 16u));
            sx0 += Xsh[sb0 * 33 + 3];
            sx1 += Xsh[sb1 * 33 + 3];
            sq0 += Xsh[sb0 * 33 + 4] * (float)(((lv1 >> 0) & 15u) | ((hv1 >> 0) & 16u));
            sq1 += Xsh[sb1 * 33 + 4] * (float)(((lv1 >> 4) & 15u) | ((hv1 >> 1) & 16u));
            sx0 += Xsh[sb0 * 33 + 4];
            sx1 += Xsh[sb1 * 33 + 4];
            sq0 += Xsh[sb0 * 33 + 5] * (float)(((lv1 >> 8) & 15u) | ((hv1 >> 8) & 16u));
            sq1 += Xsh[sb1 * 33 + 5] * (float)(((lv1 >> 12) & 15u) | ((hv1 >> 9) & 16u));
            sx0 += Xsh[sb0 * 33 + 5];
            sx1 += Xsh[sb1 * 33 + 5];
            sq0 += Xsh[sb0 * 33 + 6] * (float)(((lv1 >> 16) & 15u) | ((hv1 >> 16) & 16u));
            sq1 += Xsh[sb1 * 33 + 6] * (float)(((lv1 >> 20) & 15u) | ((hv1 >> 17) & 16u));
            sx0 += Xsh[sb0 * 33 + 6];
            sx1 += Xsh[sb1 * 33 + 6];
            sq0 += Xsh[sb0 * 33 + 7] * (float)(((lv1 >> 24) & 15u) | ((hv1 >> 24) & 16u));
            sq1 += Xsh[sb1 * 33 + 7] * (float)(((lv1 >> 28) & 15u) | ((hv1 >> 25) & 16u));
            sx0 += Xsh[sb0 * 33 + 7];
            sx1 += Xsh[sb1 * 33 + 7];
            sq0 += Xsh[sb0 * 33 + 8] * (float)(((lv2 >> 0) & 15u) | ((hv2 >> 0) & 16u));
            sq1 += Xsh[sb1 * 33 + 8] * (float)(((lv2 >> 4) & 15u) | ((hv2 >> 1) & 16u));
            sx0 += Xsh[sb0 * 33 + 8];
            sx1 += Xsh[sb1 * 33 + 8];
            sq0 += Xsh[sb0 * 33 + 9] * (float)(((lv2 >> 8) & 15u) | ((hv2 >> 8) & 16u));
            sq1 += Xsh[sb1 * 33 + 9] * (float)(((lv2 >> 12) & 15u) | ((hv2 >> 9) & 16u));
            sx0 += Xsh[sb0 * 33 + 9];
            sx1 += Xsh[sb1 * 33 + 9];
            sq0 += Xsh[sb0 * 33 + 10] * (float)(((lv2 >> 16) & 15u) | ((hv2 >> 16) & 16u));
            sq1 += Xsh[sb1 * 33 + 10] * (float)(((lv2 >> 20) & 15u) | ((hv2 >> 17) & 16u));
            sx0 += Xsh[sb0 * 33 + 10];
            sx1 += Xsh[sb1 * 33 + 10];
            sq0 += Xsh[sb0 * 33 + 11] * (float)(((lv2 >> 24) & 15u) | ((hv2 >> 24) & 16u));
            sq1 += Xsh[sb1 * 33 + 11] * (float)(((lv2 >> 28) & 15u) | ((hv2 >> 25) & 16u));
            sx0 += Xsh[sb0 * 33 + 11];
            sx1 += Xsh[sb1 * 33 + 11];
            sq0 += Xsh[sb0 * 33 + 12] * (float)(((lv3 >> 0) & 15u) | ((hv3 >> 0) & 16u));
            sq1 += Xsh[sb1 * 33 + 12] * (float)(((lv3 >> 4) & 15u) | ((hv3 >> 1) & 16u));
            sx0 += Xsh[sb0 * 33 + 12];
            sx1 += Xsh[sb1 * 33 + 12];
            sq0 += Xsh[sb0 * 33 + 13] * (float)(((lv3 >> 8) & 15u) | ((hv3 >> 8) & 16u));
            sq1 += Xsh[sb1 * 33 + 13] * (float)(((lv3 >> 12) & 15u) | ((hv3 >> 9) & 16u));
            sx0 += Xsh[sb0 * 33 + 13];
            sx1 += Xsh[sb1 * 33 + 13];
            sq0 += Xsh[sb0 * 33 + 14] * (float)(((lv3 >> 16) & 15u) | ((hv3 >> 16) & 16u));
            sq1 += Xsh[sb1 * 33 + 14] * (float)(((lv3 >> 20) & 15u) | ((hv3 >> 17) & 16u));
            sx0 += Xsh[sb0 * 33 + 14];
            sx1 += Xsh[sb1 * 33 + 14];
            sq0 += Xsh[sb0 * 33 + 15] * (float)(((lv3 >> 24) & 15u) | ((hv3 >> 24) & 16u));
            sq1 += Xsh[sb1 * 33 + 15] * (float)(((lv3 >> 28) & 15u) | ((hv3 >> 25) & 16u));
            sx0 += Xsh[sb0 * 33 + 15];
            sx1 += Xsh[sb1 * 33 + 15];
            sq0 += Xsh[sb0 * 33 + 16] * (float)(((lv4 >> 0) & 15u) | ((hv4 >> 0) & 16u));
            sq1 += Xsh[sb1 * 33 + 16] * (float)(((lv4 >> 4) & 15u) | ((hv4 >> 1) & 16u));
            sx0 += Xsh[sb0 * 33 + 16];
            sx1 += Xsh[sb1 * 33 + 16];
            sq0 += Xsh[sb0 * 33 + 17] * (float)(((lv4 >> 8) & 15u) | ((hv4 >> 8) & 16u));
            sq1 += Xsh[sb1 * 33 + 17] * (float)(((lv4 >> 12) & 15u) | ((hv4 >> 9) & 16u));
            sx0 += Xsh[sb0 * 33 + 17];
            sx1 += Xsh[sb1 * 33 + 17];
            sq0 += Xsh[sb0 * 33 + 18] * (float)(((lv4 >> 16) & 15u) | ((hv4 >> 16) & 16u));
            sq1 += Xsh[sb1 * 33 + 18] * (float)(((lv4 >> 20) & 15u) | ((hv4 >> 17) & 16u));
            sx0 += Xsh[sb0 * 33 + 18];
            sx1 += Xsh[sb1 * 33 + 18];
            sq0 += Xsh[sb0 * 33 + 19] * (float)(((lv4 >> 24) & 15u) | ((hv4 >> 24) & 16u));
            sq1 += Xsh[sb1 * 33 + 19] * (float)(((lv4 >> 28) & 15u) | ((hv4 >> 25) & 16u));
            sx0 += Xsh[sb0 * 33 + 19];
            sx1 += Xsh[sb1 * 33 + 19];
            sq0 += Xsh[sb0 * 33 + 20] * (float)(((lv5 >> 0) & 15u) | ((hv5 >> 0) & 16u));
            sq1 += Xsh[sb1 * 33 + 20] * (float)(((lv5 >> 4) & 15u) | ((hv5 >> 1) & 16u));
            sx0 += Xsh[sb0 * 33 + 20];
            sx1 += Xsh[sb1 * 33 + 20];
            sq0 += Xsh[sb0 * 33 + 21] * (float)(((lv5 >> 8) & 15u) | ((hv5 >> 8) & 16u));
            sq1 += Xsh[sb1 * 33 + 21] * (float)(((lv5 >> 12) & 15u) | ((hv5 >> 9) & 16u));
            sx0 += Xsh[sb0 * 33 + 21];
            sx1 += Xsh[sb1 * 33 + 21];
            sq0 += Xsh[sb0 * 33 + 22] * (float)(((lv5 >> 16) & 15u) | ((hv5 >> 16) & 16u));
            sq1 += Xsh[sb1 * 33 + 22] * (float)(((lv5 >> 20) & 15u) | ((hv5 >> 17) & 16u));
            sx0 += Xsh[sb0 * 33 + 22];
            sx1 += Xsh[sb1 * 33 + 22];
            sq0 += Xsh[sb0 * 33 + 23] * (float)(((lv5 >> 24) & 15u) | ((hv5 >> 24) & 16u));
            sq1 += Xsh[sb1 * 33 + 23] * (float)(((lv5 >> 28) & 15u) | ((hv5 >> 25) & 16u));
            sx0 += Xsh[sb0 * 33 + 23];
            sx1 += Xsh[sb1 * 33 + 23];
            sq0 += Xsh[sb0 * 33 + 24] * (float)(((lv6 >> 0) & 15u) | ((hv6 >> 0) & 16u));
            sq1 += Xsh[sb1 * 33 + 24] * (float)(((lv6 >> 4) & 15u) | ((hv6 >> 1) & 16u));
            sx0 += Xsh[sb0 * 33 + 24];
            sx1 += Xsh[sb1 * 33 + 24];
            sq0 += Xsh[sb0 * 33 + 25] * (float)(((lv6 >> 8) & 15u) | ((hv6 >> 8) & 16u));
            sq1 += Xsh[sb1 * 33 + 25] * (float)(((lv6 >> 12) & 15u) | ((hv6 >> 9) & 16u));
            sx0 += Xsh[sb0 * 33 + 25];
            sx1 += Xsh[sb1 * 33 + 25];
            sq0 += Xsh[sb0 * 33 + 26] * (float)(((lv6 >> 16) & 15u) | ((hv6 >> 16) & 16u));
            sq1 += Xsh[sb1 * 33 + 26] * (float)(((lv6 >> 20) & 15u) | ((hv6 >> 17) & 16u));
            sx0 += Xsh[sb0 * 33 + 26];
            sx1 += Xsh[sb1 * 33 + 26];
            sq0 += Xsh[sb0 * 33 + 27] * (float)(((lv6 >> 24) & 15u) | ((hv6 >> 24) & 16u));
            sq1 += Xsh[sb1 * 33 + 27] * (float)(((lv6 >> 28) & 15u) | ((hv6 >> 25) & 16u));
            sx0 += Xsh[sb0 * 33 + 27];
            sx1 += Xsh[sb1 * 33 + 27];
            sq0 += Xsh[sb0 * 33 + 28] * (float)(((lv7 >> 0) & 15u) | ((hv7 >> 0) & 16u));
            sq1 += Xsh[sb1 * 33 + 28] * (float)(((lv7 >> 4) & 15u) | ((hv7 >> 1) & 16u));
            sx0 += Xsh[sb0 * 33 + 28];
            sx1 += Xsh[sb1 * 33 + 28];
            sq0 += Xsh[sb0 * 33 + 29] * (float)(((lv7 >> 8) & 15u) | ((hv7 >> 8) & 16u));
            sq1 += Xsh[sb1 * 33 + 29] * (float)(((lv7 >> 12) & 15u) | ((hv7 >> 9) & 16u));
            sx0 += Xsh[sb0 * 33 + 29];
            sx1 += Xsh[sb1 * 33 + 29];
            sq0 += Xsh[sb0 * 33 + 30] * (float)(((lv7 >> 16) & 15u) | ((hv7 >> 16) & 16u));
            sq1 += Xsh[sb1 * 33 + 30] * (float)(((lv7 >> 20) & 15u) | ((hv7 >> 17) & 16u));
            sx0 += Xsh[sb0 * 33 + 30];
            sx1 += Xsh[sb1 * 33 + 30];
            sq0 += Xsh[sb0 * 33 + 31] * (float)(((lv7 >> 24) & 15u) | ((hv7 >> 24) & 16u));
            sq1 += Xsh[sb1 * 33 + 31] * (float)(((lv7 >> 28) & 15u) | ((hv7 >> 25) & 16u));
            sx0 += Xsh[sb0 * 33 + 31];
            sx1 += Xsh[sb1 * 33 + 31];
            acc0 += (d * (float)sc0) * sq0 - (dmin * (float)mn0) * sx0;
            acc1 += (d * (float)sc1) * sq1 - (dmin * (float)mn1) * sx1;
        }
    }
    part[lid] = acc0;
    part[256 + lid] = acc1;
    BARRIER();
    if (ln == 0) {
        float s0 = 0.0f;
        float s1 = 0.0f;
        for (int i = 0; i < 4; ++i) {
            s0 += part[rg * 4 + i];
            s1 += part[256 + rg * 4 + i];
        }
        ye[tk * D + dcol] = k_from_float(s0 + s1);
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
            // Plain int32 math; see the note in ags_moe_expert_gu about
            // nested casts and the Vulkan GLSL cast rewrite.
            c0 = nchunks * s / split;
            c1 = nchunks * (s + 1) / split;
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

// Coalesced, K-parallel decode (M=1) variant of ags_moe_expert_down. Same
// structure as ags_moe_expert_gu_merged: one 256-thread block cooperates on R
// output rows of the same (t,k), shares one activation LDS load, and
// `lanes = 256/R` lanes split K=inter on 32-element quantization sub-blocks.
// Geometry (R, lanes) is chosen purely from the shape by the host.
ACE_KERNEL(ags_moe_expert_down_merged,
    float ags_moe_down_dot32(int fmt, unsigned char* Wq, int row, int nb, int K, int k0,
                             ACE_T* x, int xoff) {
        if (fmt == 3) {
            int j = (k0 & 255) >> 5;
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
            const unsigned char* ql = Wq + base + 48 + 32 * g;
            const unsigned char* qh = Wq + base + 16;
            int ls = nib * 4;
            float sq = 0.0f;
            float sx = 0.0f;
            for (int w = 0; w < 8; ++w) {
                int vl = (int)ql[w * 4] | ((int)ql[w * 4 + 1] << 8) |
                         ((int)ql[w * 4 + 2] << 16) | ((int)ql[w * 4 + 3] << 24);
                int vh = (int)qh[w * 4] | ((int)qh[w * 4 + 1] << 8) |
                         ((int)qh[w * 4 + 2] << 16) | ((int)qh[w * 4 + 3] << 24);
                int u = w * 4;
                float x0 = k_to_float(x[xoff + k0 + u + 0]);
                float x1 = k_to_float(x[xoff + k0 + u + 1]);
                float x2 = k_to_float(x[xoff + k0 + u + 2]);
                float x3 = k_to_float(x[xoff + k0 + u + 3]);
                sx += x0 + x1 + x2 + x3;
                sq += x0 * (float)(((vl >> ls) & 15) + (((vh >> j) & 1) * 16))
                    + x1 * (float)(((vl >> (8 + ls)) & 15) + (((vh >> (8 + j)) & 1) * 16))
                    + x2 * (float)(((vl >> (16 + ls)) & 15) + (((vh >> (16 + j)) & 1) * 16))
                    + x3 * (float)(((vl >> (24 + ls)) & 15) + (((vh >> (24 + j)) & 1) * 16));
            }
            return d * (float)sc * sq - dmin * (float)mn * sx;
        }
        int j = (k0 & 255) >> 5;
        int nseg = j >> 2;
        int seg = j & 3;
        int base = (row * nb + (k0 >> 8)) * 210;
        int hb = (int)Wq[base + 208] | ((int)Wq[base + 209] << 8);
        float d = k_f16_to_f32((unsigned short)hb);
        const unsigned char* ql = Wq + base + nseg * 64 + (seg & 1) * 32;
        const unsigned char* qh = Wq + base + 128 + nseg * 32;
        int shift = seg * 2;
        int hi_nib = (seg >> 1) * 4;
        float total = 0.0f;
        for (int half = 0; half < 2; ++half) {
            int si = nseg * 8 + seg * 2 + half;
            int sc = (((int)Wq[base + 192 + si]) ^ 128) - 128;
            const unsigned char* qlh = ql + half * 16;
            const unsigned char* qhh = qh + half * 16;
            float sq = 0.0f;
            float sx = 0.0f;
            for (int w = 0; w < 4; ++w) {
                int vl = (int)qlh[w * 4] | ((int)qlh[w * 4 + 1] << 8) |
                         ((int)qlh[w * 4 + 2] << 16) | ((int)qlh[w * 4 + 3] << 24);
                int vh = (int)qhh[w * 4] | ((int)qhh[w * 4 + 1] << 8) |
                         ((int)qhh[w * 4 + 2] << 16) | ((int)qhh[w * 4 + 3] << 24);
                int u = half * 16 + w * 4;
                float x0 = k_to_float(x[xoff + k0 + u + 0]);
                float x1 = k_to_float(x[xoff + k0 + u + 1]);
                float x2 = k_to_float(x[xoff + k0 + u + 2]);
                float x3 = k_to_float(x[xoff + k0 + u + 3]);
                sx += x0 + x1 + x2 + x3;
                sq += x0 * (float)(((vl >> hi_nib) & 15) | (((vh >> shift) & 3) << 4))
                    + x1 * (float)(((vl >> (8 + hi_nib)) & 15) | (((vh >> (8 + shift)) & 3) << 4))
                    + x2 * (float)(((vl >> (16 + hi_nib)) & 15) | (((vh >> (16 + shift)) & 3) << 4))
                    + x3 * (float)(((vl >> (24 + hi_nib)) & 15) | (((vh >> (24 + shift)) & 3) << 4));
            }
            total += d * (float)sc * (sq - 32.0f * sx);
        }
        return total;
    }
    void ags_moe_expert_down_merged(int M, int D, int inter, int top_k, int fmt,
                                    ACE_T* act, int* idx, unsigned char* w_down, ACE_T* ye,
                                    int e_begin, int e_end, int e_shift,
                                    int* slot_list, int slot_count,
                                    int R, int lanes, int grouped, int* group_buf) {
        ACE_SHARED(ACE_T, acache, 512);
        ACE_SHARED(float, part, 1024);
        int lid = LID;
        int bid = GID / BSIZE;
        if (grouped != 0) {
            int ne = e_end - e_begin;
            int dgrp2 = D / R;
            int g = bid / dgrp2;
            int dg2 = bid - g * dgrp2;
            if (g >= ne || R != 32 || lanes != 8) return;
            int e = e_begin + g;
            int start = group_buf[g];
            int end = group_buf[g + 1];
            int rg = lid / lanes;
            int ln = lid - rg * lanes;
            int d2 = dg2 * R + rg;
            int row = (e - e_shift) * D + d2;
            int nb2 = (fmt == 3 || fmt == 4) ? ((inter + 255) >> 8) : ((inter + 31) >> 5);
            int subn2 = (inter + 31) >> 5;
            for (int base = start; base < end; base += 4) {
                int cnt = end - base;
                if (cnt > 4) cnt = 4;
                for (int t = 0; t < 4; ++t) {
                    if (t < cnt) {
                        int p = group_buf[260 + base + t];
                        int t2 = p / top_k;
                        int k2 = p - t2 * top_k;
                        int xoff = (t2 * top_k + k2) * inter;
                        float acc2 = 0.0f;
                        if (d2 < D) {
                            for (int sb = ln; sb < subn2; sb += lanes) {
                                acc2 += ags_moe_down_dot32(fmt, w_down, row, nb2, inter,
                                                           sb << 5, act, xoff);
                            }
                        }
                        part[(rg * 4 + t) * 8 + ln] = acc2;
                    }
                }
                BARRIER();
                if (ln == 0 && d2 < D) {
                    for (int t = 0; t < 4; ++t) {
                        if (t < cnt) {
                            int pi = (rg * 4 + t) * 8;
                            float s = 0.0f;
                            for (int l = 0; l < 8; ++l) s += part[pi + l];
                            int p = group_buf[260 + base + t];
                            int t2 = p / top_k;
                            int k2 = p - t2 * top_k;
                            ye[(t2 * top_k + k2) * D + d2] = k_from_float(s);
                        }
                    }
                }
                BARRIER();
            }
            return;
        }
        int dgrp = D / R;
        int tk = bid / dgrp;
        int dg = bid - tk * dgrp;
        int rg = lid / lanes;
        int ln = lid - rg * lanes;
        int t = tk / top_k;
        int k = tk - t * top_k;
        int tsafe = (t < M) ? t : 0;
        int tksafe = tsafe * top_k + k;
        for (int i = lid; i < inter; i += BSIZE) {
            acache[i] = act[tksafe * inter + i];
        }
        BARRIER();
        int d = dg * R + rg;
        int out_idx = tk * D + d;
        float acc = 0.0f;
        if (t < M && d < D) {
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
            if (resident) {
                int row = (e - e_shift) * D + d;
                int nb = (fmt == 3 || fmt == 4) ? ((inter + 255) >> 8) : ((inter + 31) >> 5);
                int subn = (inter + 31) >> 5;
                for (int sb = ln; sb < subn; sb += lanes) {
                    acc += ags_moe_down_dot32(fmt, w_down, row, nb, inter, sb << 5, acache, 0);
                }
            }
        }
        part[rg * lanes + ln] = acc;
        BARRIER();
        if (ln == 0 && t < M && d < D) {
            float sum = 0.0f;
            for (int i = 0; i < lanes; ++i) sum += part[rg * lanes + i];
            ye[out_idx] = k_from_float(sum);
        }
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

// Merges the top-k expert outputs (weighted by w) plus the shared-expert
// residual. `has_other` adds the peer-device partial `ye_other` when set.
// NOTE: presence is an explicit int flag, never a null-pointer test on
// ye_other — the Vulkan backend turns buffer params into always-declared
// SSBOs (a bare `if (ye_other)` would not translate, and the Vulkan runtime
// rejects null buffer handles outright). Callers with no peer device pass
// has_other = 0 and alias ye_other to any live buffer of the same element
// type; the kernel then never touches it.
ACE_KERNEL(ags_moe_merge,
    void ags_moe_merge(int M, int D, int top_k, ACE_T* ye, ACE_T* ye_other, int has_other,
                       ACE_T* w, ACE_T* shared_y, ACE_T* sg, ACE_T* y) {
        int gid = GID;
        if (gid >= M * D) return;
        int t = gid / D;
        float s = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int off = (t * top_k + k) * D + (gid - t * D);
            float v = k_to_float(ye[off]);
            if (has_other != 0) v += k_to_float(ye_other[off]);
            s += k_to_float(w[t * top_k + k]) * v;
        }
        float sgv = k_to_float(sg[t]);
        y[gid] = k_from_float(s + sgv * k_to_float(shared_y[gid]));
    }
)

// Zeroes the output entries of expert pairs whose routed slot is not owned by
// this device slice. The grouped prefill kernels only launch blocks for the
// slice's own experts (group_buf holds just those pairs), so pairs belonging
// to a peer device would otherwise keep stale values; the hot/cold merge sums
// the two devices' partials directly and needs out-of-range entries to be 0.
// Single-device calls (full expert range, no slot list) skip this kernel.
ACE_KERNEL(ags_moe_slice_zero,
    void ags_moe_slice_zero(int total, int width, int e_begin, int e_end, int* idx,
                            int* slot_list, int slot_count, ACE_T* out) {
        int gid = GID;
        if (gid >= total) return;
        int p = gid / width;
        int e = idx[p];
        bool resident = true;
        if (slot_count > 0) {
            resident = false;
            for (int i = 0; i < slot_count; ++i) {
                if (slot_list[i] == e) { resident = true; break; }
            }
        } else if (e < e_begin || e >= e_end) {
            resident = false;
        }
        if (!resident) out[gid] = k_from_float(0.0f);
    }
)

// Host-side launch geometry for ags_moe_expert_gu_merged. A function of the
// quantization format and inter size only -- never of the device -- so all
// backends run identical code. R is rows per 256-thread block (must divide
// inter); lanes = 256/R split the K reduction on 32-element sub-blocks.
inline int ags_moe_gu_merged_r(int fmt, int inter) {
    int R = (fmt == 3) ? 32 : 64;
    while (R > 8 && (inter % R) != 0) R >>= 1;
    return R;
}

// Host-side launch geometry for ags_moe_expert_down_merged. Shape/format
// driven only (never device-specific). R is rows per 256-thread block and
// must divide D; lanes = 256/R split the K=inter reduction.
inline int ags_moe_down_merged_r(int fmt, int D) {
    (void)fmt;
    int R = 32;
    while (R > 8 && (D % R) != 0) R >>= 1;
    return R;
}


// Per-32-element symmetric activation quantization for the grouped MoE dp4a
// prefill path. One thread per (row, 32-value block): vectorized loads,
// register amax/quantize, no shared staging or barriers.
ACE_KERNEL(ags_moe_quant_i8,
void ags_moe_quant_i8(int M, int K, ACE_T* X, signed char* Xq, float* Xs,
                      float* Xsum) {
    int bid = GID;
    int total = M * (K >> 5);
    if (bid >= total) return;
    int base = bid * 8;
    float f0;
    float f1;
    float f2;
    float f3;
    k_vload4f(X, base + 0, f0, f1, f2, f3);
    float f4;
    float f5;
    float f6;
    float f7;
    k_vload4f(X, base + 1, f4, f5, f6, f7);
    float f8;
    float f9;
    float f10;
    float f11;
    k_vload4f(X, base + 2, f8, f9, f10, f11);
    float f12;
    float f13;
    float f14;
    float f15;
    k_vload4f(X, base + 3, f12, f13, f14, f15);
    float f16;
    float f17;
    float f18;
    float f19;
    k_vload4f(X, base + 4, f16, f17, f18, f19);
    float f20;
    float f21;
    float f22;
    float f23;
    k_vload4f(X, base + 5, f20, f21, f22, f23);
    float f24;
    float f25;
    float f26;
    float f27;
    k_vload4f(X, base + 6, f24, f25, f26, f27);
    float f28;
    float f29;
    float f30;
    float f31;
    k_vload4f(X, base + 7, f28, f29, f30, f31);
    float amax = 0.0f;
    { float av = f0; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f1; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f2; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f3; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f4; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f5; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f6; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f7; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f8; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f9; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f10; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f11; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f12; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f13; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f14; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f15; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f16; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f17; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f18; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f19; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f20; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f21; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f22; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f23; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f24; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f25; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f26; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f27; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f28; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f29; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f30; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f31; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    float scale = amax / 127.0f;
    float inv = 0.0f;
    if (amax > 0.0f) inv = 127.0f / amax;
    int sum = 0;
    float s0 = f0 * inv;
    int q0 = 0;
    if (s0 >= 0.0f) q0 = (int)(s0 + 0.5f); else q0 = (int)(s0 - 0.5f);
    if (q0 > 127) q0 = 127;
    if (q0 < -127) q0 = -127;
    sum += q0;
    float s1 = f1 * inv;
    int q1 = 0;
    if (s1 >= 0.0f) q1 = (int)(s1 + 0.5f); else q1 = (int)(s1 - 0.5f);
    if (q1 > 127) q1 = 127;
    if (q1 < -127) q1 = -127;
    sum += q1;
    float s2 = f2 * inv;
    int q2 = 0;
    if (s2 >= 0.0f) q2 = (int)(s2 + 0.5f); else q2 = (int)(s2 - 0.5f);
    if (q2 > 127) q2 = 127;
    if (q2 < -127) q2 = -127;
    sum += q2;
    float s3 = f3 * inv;
    int q3 = 0;
    if (s3 >= 0.0f) q3 = (int)(s3 + 0.5f); else q3 = (int)(s3 - 0.5f);
    if (q3 > 127) q3 = 127;
    if (q3 < -127) q3 = -127;
    sum += q3;
    float s4 = f4 * inv;
    int q4 = 0;
    if (s4 >= 0.0f) q4 = (int)(s4 + 0.5f); else q4 = (int)(s4 - 0.5f);
    if (q4 > 127) q4 = 127;
    if (q4 < -127) q4 = -127;
    sum += q4;
    float s5 = f5 * inv;
    int q5 = 0;
    if (s5 >= 0.0f) q5 = (int)(s5 + 0.5f); else q5 = (int)(s5 - 0.5f);
    if (q5 > 127) q5 = 127;
    if (q5 < -127) q5 = -127;
    sum += q5;
    float s6 = f6 * inv;
    int q6 = 0;
    if (s6 >= 0.0f) q6 = (int)(s6 + 0.5f); else q6 = (int)(s6 - 0.5f);
    if (q6 > 127) q6 = 127;
    if (q6 < -127) q6 = -127;
    sum += q6;
    float s7 = f7 * inv;
    int q7 = 0;
    if (s7 >= 0.0f) q7 = (int)(s7 + 0.5f); else q7 = (int)(s7 - 0.5f);
    if (q7 > 127) q7 = 127;
    if (q7 < -127) q7 = -127;
    sum += q7;
    float s8 = f8 * inv;
    int q8 = 0;
    if (s8 >= 0.0f) q8 = (int)(s8 + 0.5f); else q8 = (int)(s8 - 0.5f);
    if (q8 > 127) q8 = 127;
    if (q8 < -127) q8 = -127;
    sum += q8;
    float s9 = f9 * inv;
    int q9 = 0;
    if (s9 >= 0.0f) q9 = (int)(s9 + 0.5f); else q9 = (int)(s9 - 0.5f);
    if (q9 > 127) q9 = 127;
    if (q9 < -127) q9 = -127;
    sum += q9;
    float s10 = f10 * inv;
    int q10 = 0;
    if (s10 >= 0.0f) q10 = (int)(s10 + 0.5f); else q10 = (int)(s10 - 0.5f);
    if (q10 > 127) q10 = 127;
    if (q10 < -127) q10 = -127;
    sum += q10;
    float s11 = f11 * inv;
    int q11 = 0;
    if (s11 >= 0.0f) q11 = (int)(s11 + 0.5f); else q11 = (int)(s11 - 0.5f);
    if (q11 > 127) q11 = 127;
    if (q11 < -127) q11 = -127;
    sum += q11;
    float s12 = f12 * inv;
    int q12 = 0;
    if (s12 >= 0.0f) q12 = (int)(s12 + 0.5f); else q12 = (int)(s12 - 0.5f);
    if (q12 > 127) q12 = 127;
    if (q12 < -127) q12 = -127;
    sum += q12;
    float s13 = f13 * inv;
    int q13 = 0;
    if (s13 >= 0.0f) q13 = (int)(s13 + 0.5f); else q13 = (int)(s13 - 0.5f);
    if (q13 > 127) q13 = 127;
    if (q13 < -127) q13 = -127;
    sum += q13;
    float s14 = f14 * inv;
    int q14 = 0;
    if (s14 >= 0.0f) q14 = (int)(s14 + 0.5f); else q14 = (int)(s14 - 0.5f);
    if (q14 > 127) q14 = 127;
    if (q14 < -127) q14 = -127;
    sum += q14;
    float s15 = f15 * inv;
    int q15 = 0;
    if (s15 >= 0.0f) q15 = (int)(s15 + 0.5f); else q15 = (int)(s15 - 0.5f);
    if (q15 > 127) q15 = 127;
    if (q15 < -127) q15 = -127;
    sum += q15;
    float s16 = f16 * inv;
    int q16 = 0;
    if (s16 >= 0.0f) q16 = (int)(s16 + 0.5f); else q16 = (int)(s16 - 0.5f);
    if (q16 > 127) q16 = 127;
    if (q16 < -127) q16 = -127;
    sum += q16;
    float s17 = f17 * inv;
    int q17 = 0;
    if (s17 >= 0.0f) q17 = (int)(s17 + 0.5f); else q17 = (int)(s17 - 0.5f);
    if (q17 > 127) q17 = 127;
    if (q17 < -127) q17 = -127;
    sum += q17;
    float s18 = f18 * inv;
    int q18 = 0;
    if (s18 >= 0.0f) q18 = (int)(s18 + 0.5f); else q18 = (int)(s18 - 0.5f);
    if (q18 > 127) q18 = 127;
    if (q18 < -127) q18 = -127;
    sum += q18;
    float s19 = f19 * inv;
    int q19 = 0;
    if (s19 >= 0.0f) q19 = (int)(s19 + 0.5f); else q19 = (int)(s19 - 0.5f);
    if (q19 > 127) q19 = 127;
    if (q19 < -127) q19 = -127;
    sum += q19;
    float s20 = f20 * inv;
    int q20 = 0;
    if (s20 >= 0.0f) q20 = (int)(s20 + 0.5f); else q20 = (int)(s20 - 0.5f);
    if (q20 > 127) q20 = 127;
    if (q20 < -127) q20 = -127;
    sum += q20;
    float s21 = f21 * inv;
    int q21 = 0;
    if (s21 >= 0.0f) q21 = (int)(s21 + 0.5f); else q21 = (int)(s21 - 0.5f);
    if (q21 > 127) q21 = 127;
    if (q21 < -127) q21 = -127;
    sum += q21;
    float s22 = f22 * inv;
    int q22 = 0;
    if (s22 >= 0.0f) q22 = (int)(s22 + 0.5f); else q22 = (int)(s22 - 0.5f);
    if (q22 > 127) q22 = 127;
    if (q22 < -127) q22 = -127;
    sum += q22;
    float s23 = f23 * inv;
    int q23 = 0;
    if (s23 >= 0.0f) q23 = (int)(s23 + 0.5f); else q23 = (int)(s23 - 0.5f);
    if (q23 > 127) q23 = 127;
    if (q23 < -127) q23 = -127;
    sum += q23;
    float s24 = f24 * inv;
    int q24 = 0;
    if (s24 >= 0.0f) q24 = (int)(s24 + 0.5f); else q24 = (int)(s24 - 0.5f);
    if (q24 > 127) q24 = 127;
    if (q24 < -127) q24 = -127;
    sum += q24;
    float s25 = f25 * inv;
    int q25 = 0;
    if (s25 >= 0.0f) q25 = (int)(s25 + 0.5f); else q25 = (int)(s25 - 0.5f);
    if (q25 > 127) q25 = 127;
    if (q25 < -127) q25 = -127;
    sum += q25;
    float s26 = f26 * inv;
    int q26 = 0;
    if (s26 >= 0.0f) q26 = (int)(s26 + 0.5f); else q26 = (int)(s26 - 0.5f);
    if (q26 > 127) q26 = 127;
    if (q26 < -127) q26 = -127;
    sum += q26;
    float s27 = f27 * inv;
    int q27 = 0;
    if (s27 >= 0.0f) q27 = (int)(s27 + 0.5f); else q27 = (int)(s27 - 0.5f);
    if (q27 > 127) q27 = 127;
    if (q27 < -127) q27 = -127;
    sum += q27;
    float s28 = f28 * inv;
    int q28 = 0;
    if (s28 >= 0.0f) q28 = (int)(s28 + 0.5f); else q28 = (int)(s28 - 0.5f);
    if (q28 > 127) q28 = 127;
    if (q28 < -127) q28 = -127;
    sum += q28;
    float s29 = f29 * inv;
    int q29 = 0;
    if (s29 >= 0.0f) q29 = (int)(s29 + 0.5f); else q29 = (int)(s29 - 0.5f);
    if (q29 > 127) q29 = 127;
    if (q29 < -127) q29 = -127;
    sum += q29;
    float s30 = f30 * inv;
    int q30 = 0;
    if (s30 >= 0.0f) q30 = (int)(s30 + 0.5f); else q30 = (int)(s30 - 0.5f);
    if (q30 > 127) q30 = 127;
    if (q30 < -127) q30 = -127;
    sum += q30;
    float s31 = f31 * inv;
    int q31 = 0;
    if (s31 >= 0.0f) q31 = (int)(s31 + 0.5f); else q31 = (int)(s31 - 0.5f);
    if (q31 > 127) q31 = 127;
    if (q31 < -127) q31 = -127;
    sum += q31;
    unsigned int u0 = (unsigned int)(q0 & 255) | (unsigned int)(q1 & 255) << 8 | (unsigned int)(q2 & 255) << 16 | (unsigned int)(q3 & 255) << 24;
    unsigned int u1 = (unsigned int)(q4 & 255) | (unsigned int)(q5 & 255) << 8 | (unsigned int)(q6 & 255) << 16 | (unsigned int)(q7 & 255) << 24;
    unsigned int u2 = (unsigned int)(q8 & 255) | (unsigned int)(q9 & 255) << 8 | (unsigned int)(q10 & 255) << 16 | (unsigned int)(q11 & 255) << 24;
    unsigned int u3 = (unsigned int)(q12 & 255) | (unsigned int)(q13 & 255) << 8 | (unsigned int)(q14 & 255) << 16 | (unsigned int)(q15 & 255) << 24;
    unsigned int u4 = (unsigned int)(q16 & 255) | (unsigned int)(q17 & 255) << 8 | (unsigned int)(q18 & 255) << 16 | (unsigned int)(q19 & 255) << 24;
    unsigned int u5 = (unsigned int)(q20 & 255) | (unsigned int)(q21 & 255) << 8 | (unsigned int)(q22 & 255) << 16 | (unsigned int)(q23 & 255) << 24;
    unsigned int u6 = (unsigned int)(q24 & 255) | (unsigned int)(q25 & 255) << 8 | (unsigned int)(q26 & 255) << 16 | (unsigned int)(q27 & 255) << 24;
    unsigned int u7 = (unsigned int)(q28 & 255) | (unsigned int)(q29 & 255) << 8 | (unsigned int)(q30 & 255) << 16 | (unsigned int)(q31 & 255) << 24;
    k_vstore4u(Xq, bid * 2, u0, u1, u2, u3);
    k_vstore4u(Xq, bid * 2 + 1, u4, u5, u6, u7);
    Xs[bid] = scale;
    Xsum[bid] = (float)sum;
}
)

// Grouped MoE expert GEMV/GEMM via int8 dp4a. One 256-thread block handles one
// (expert, 32-row group): 32 row groups x 8 K-split lanes. Each thread decodes
// its weight row once per 32-element sub-block and reuses the decoded int8
// words across the 4 tokens of an expert's match tile; activations are
// pre-quantized by ags_moe_quant_i8. Raw GGUF Q4_K/Q5_K/Q6_K/IQ4_XS blocks are
// decoded straight into packed int8 words (no repack). When `has_pair != 0`
// (gate/up) the same activation load feeds both weight matrices.
ACE_KERNEL(ags_moe_expert_dp4a,
unsigned int ags_moe_ld4(unsigned char* W, int off) {
    return (unsigned int)((int)W[off] | ((int)W[off + 1] << 8) |
                          ((int)W[off + 2] << 16) | ((int)W[off + 3] << 24));
}
unsigned int ags_moe_ld4a(unsigned char* W, int off) {
    return ((const unsigned int*)W)[off >> 2];
}
unsigned int ags_moe_ld4u(unsigned char* W, int off) {
    int rem = off & 3;
    if (rem == 0) return ((const unsigned int*)W)[off >> 2];
    if (rem == 2) {
        int aoff = (off - 2) >> 2;
        unsigned int a = ((const unsigned int*)W)[aoff];
        unsigned int b = ((const unsigned int*)W)[aoff + 1];
        return (a >> 16) | (b << 16);
    }
    return ags_moe_ld4(W, off);
}
unsigned int ags_moe_q4k_word(unsigned char* W, int base, int j, int w) {
    unsigned int v = ags_moe_ld4a(W, base + 16 + 32 * (j >> 1) + w * 4);
    if ((j & 1) != 0) return (v >> 4) & 0x0f0f0f0fu;
    return v & 0x0f0f0f0fu;
}
unsigned int ags_moe_q5k_word(unsigned char* W, int base, int j, int w) {
    unsigned int vl = ags_moe_ld4a(W, base + 48 + 32 * (j >> 1) + w * 4);
    unsigned int vh = ags_moe_ld4a(W, base + 16 + w * 4);
    unsigned int low = vl & 0x0f0f0f0fu;
    if ((j & 1) != 0) low = (vl >> 4) & 0x0f0f0f0fu;
    unsigned int hi = ((vh >> j) & 0x01010101u) << 4;
    return low | hi;
}
unsigned int ags_moe_q6k_word(unsigned char* W, int base, int j, int h, int w) {
    int nseg = j >> 2;
    int seg = j & 3;
    unsigned int vl = ags_moe_ld4u(
        W, base + nseg * 64 + (seg & 1) * 32 + h * 16 + w * 4);
    unsigned int vh = ags_moe_ld4u(W, base + 128 + nseg * 32 + h * 16 + w * 4);
    unsigned int low = (vl >> ((seg >> 1) * 4)) & 0x0f0f0f0fu;
    unsigned int hi = ((vh >> (seg * 2)) & 0x03030303u) << 4;
    unsigned int q = low | hi;
    return (q + 0x60606060u) ^ 0x80808080u;
}
unsigned int ags_moe_iq_word(unsigned char* W, int base, int j, int w, int hi,
                             int* tab) {
    unsigned int v = ags_moe_ld4a(W, base + 8 + j * 16 + w * 4);
    if (hi != 0) v = (v >> 4) & 0x0f0f0f0fu;
    else v = v & 0x0f0f0f0fu;
    unsigned int b0 = v & 15u;
    unsigned int b1 = (v >> 8) & 15u;
    unsigned int b2 = (v >> 16) & 15u;
    unsigned int b3 = (v >> 24) & 15u;
    unsigned int r0 = ((unsigned int)tab[b0]) & 255u;
    unsigned int r1 = ((unsigned int)tab[b1]) & 255u;
    unsigned int r2 = ((unsigned int)tab[b2]) & 255u;
    unsigned int r3 = ((unsigned int)tab[b3]) & 255u;
    return r0 | (r1 << 8) | (r2 << 16) | (r3 << 24);
}
void ags_moe_expert_dp4a(int M, int K, int N, int top_k, int fmt, int has_pair,
                         unsigned char* Xq, float* Xs, float* Xsum,
                         unsigned char* W0, unsigned char* W1, ACE_T* Out,
                         int e_begin, int e_end, int e_shift, int* group_buf) {
    ACE_SHARED(float, part, 4096);
    ACE_SHARED(int, iqtab, 16);
    int lid = LID;
    if (lid == 0) {
        iqtab[0] = -127; iqtab[1] = -104; iqtab[2] = -83; iqtab[3] = -65;
        iqtab[4] = -49; iqtab[5] = -35; iqtab[6] = -22; iqtab[7] = -10;
        iqtab[8] = 1; iqtab[9] = 13; iqtab[10] = 25; iqtab[11] = 38;
        iqtab[12] = 53; iqtab[13] = 69; iqtab[14] = 89; iqtab[15] = 113;
    }
    BARRIER();
    int bid = GID / BSIZE;
    int ne = e_end - e_begin;
    int ngrp = (N + 31) >> 5;
    int g = bid / ngrp;
    int ng = bid - g * ngrp;
    if (g >= ne) return;
    int e = e_begin + g;
    int start = group_buf[g];
    int end = group_buf[g + 1];
    int rg = lid >> 3;
    int ln = lid & 7;
    int n = ng * 32 + rg;
    int row = (e - e_shift) * N + n;
    int nb = K >> 8;
    int subn = K >> 5;
    int kw4 = K >> 4;
    int bsize = 210;
    if (fmt == 2) bsize = 144;
    else if (fmt == 3) bsize = 176;
    else if (fmt == 6) bsize = 136;
    int stride = N;
    if (has_pair != 0) stride = 2 * N;
    (void)M;
    for (int base = start; base < end; base += 8) {
        int cnt = end - base;
        if (cnt > 8) cnt = 8;
        float ag[8];
        float au[8];
        ACE_LOOP_UNROLL
        for (int t = 0; t < 8; ++t) {
            ag[t] = 0.0f;
            au[t] = 0.0f;
        }
        if (n < N) {
            for (int sb = ln; sb < subn; sb += 8) {
                int blk = sb >> 3;
                int j = sb & 7;
                int wbase = (row * nb + blk) * bsize;
                unsigned int gw[8];
                unsigned int uw[8];
                float s0a = 0.0f;
                float s0b = 0.0f;
                float m0 = 0.0f;
                float s1a = 0.0f;
                float s1b = 0.0f;
                float m1 = 0.0f;
                if (fmt == 2 || fmt == 3) {
                    float d0 = k_f16_to_f32((unsigned short)((int)W0[wbase] |
                                            ((int)W0[wbase + 1] << 8)));
                    float dm0 = k_f16_to_f32((unsigned short)((int)W0[wbase + 2] |
                                             ((int)W0[wbase + 3] << 8)));
                    int sc0 = 0;
                    int mn0 = 0;
                    if (j < 4) {
                        sc0 = ((int)W0[wbase + 4 + j]) & 63;
                        mn0 = ((int)W0[wbase + 8 + j]) & 63;
                    } else {
                        sc0 = (((int)W0[wbase + 8 + j]) & 15) |
                              ((((int)W0[wbase + j]) >> 6) << 4);
                        mn0 = (((int)W0[wbase + 8 + j]) >> 4) |
                              ((((int)W0[wbase + 4 + j]) >> 6) << 4);
                    }
                    s0a = d0 * (float)sc0;
                    s0b = s0a;
                    m0 = dm0 * (float)mn0;
                    if (has_pair != 0) {
                        float d1 = k_f16_to_f32((unsigned short)((int)W1[wbase] |
                                                ((int)W1[wbase + 1] << 8)));
                        float dm1 = k_f16_to_f32((unsigned short)((int)W1[wbase + 2] |
                                                 ((int)W1[wbase + 3] << 8)));
                        int sc1 = 0;
                        int mn1 = 0;
                        if (j < 4) {
                            sc1 = ((int)W1[wbase + 4 + j]) & 63;
                            mn1 = ((int)W1[wbase + 8 + j]) & 63;
                        } else {
                            sc1 = (((int)W1[wbase + 8 + j]) & 15) |
                                  ((((int)W1[wbase + j]) >> 6) << 4);
                            mn1 = (((int)W1[wbase + 8 + j]) >> 4) |
                                  ((((int)W1[wbase + 4 + j]) >> 6) << 4);
                        }
                        s1a = d1 * (float)sc1;
                        s1b = s1a;
                        m1 = dm1 * (float)mn1;
                    }
                    if (fmt == 2) {
                        ACE_LOOP_UNROLL
                        for (int w = 0; w < 8; ++w) {
                            gw[w] = ags_moe_q4k_word(W0, wbase, j, w);
                            if (has_pair != 0) uw[w] = ags_moe_q4k_word(W1, wbase, j, w);
                        }
                    } else {
                        ACE_LOOP_UNROLL
                        for (int w = 0; w < 8; ++w) {
                            gw[w] = ags_moe_q5k_word(W0, wbase, j, w);
                            if (has_pair != 0) uw[w] = ags_moe_q5k_word(W1, wbase, j, w);
                        }
                    }
                } else if (fmt == 4) {
                    int nseg = j >> 2;
                    int seg = j & 3;
                    float d0 = k_f16_to_f32((unsigned short)((int)W0[wbase + 208] |
                                            ((int)W0[wbase + 209] << 8)));
                    int sc00 = (((int)W0[wbase + 192 + nseg * 8 + seg * 2]) ^ 128) - 128;
                    int sc01 = (((int)W0[wbase + 192 + nseg * 8 + seg * 2 + 1]) ^ 128) - 128;
                    s0a = d0 * (float)sc00;
                    s0b = d0 * (float)sc01;
                    if (has_pair != 0) {
                        float d1 = k_f16_to_f32((unsigned short)((int)W1[wbase + 208] |
                                                ((int)W1[wbase + 209] << 8)));
                        int sc10 = (((int)W1[wbase + 192 + nseg * 8 + seg * 2]) ^ 128) - 128;
                        int sc11 = (((int)W1[wbase + 192 + nseg * 8 + seg * 2 + 1]) ^ 128) - 128;
                        s1a = d1 * (float)sc10;
                        s1b = d1 * (float)sc11;
                    }
                    ACE_LOOP_UNROLL
                    for (int w = 0; w < 4; ++w) {
                        gw[w] = ags_moe_q6k_word(W0, wbase, j, 0, w);
                        gw[4 + w] = ags_moe_q6k_word(W0, wbase, j, 1, w);
                        if (has_pair != 0) {
                            uw[w] = ags_moe_q6k_word(W1, wbase, j, 0, w);
                            uw[4 + w] = ags_moe_q6k_word(W1, wbase, j, 1, w);
                        }
                    }
                } else {
                    float d0 = k_f16_to_f32((unsigned short)((int)W0[wbase] |
                                            ((int)W0[wbase + 1] << 8)));
                    int sh0 = (int)W0[wbase + 2] | ((int)W0[wbase + 3] << 8);
                    int sbyte0 = (int)W0[wbase + 4 + (j >> 1)];
                    int sl0 = (sbyte0 >> ((j & 1) * 4)) & 15;
                    int ls0 = sl0 | (((sh0 >> (2 * j)) & 3) << 4);
                    float dl0 = d0 * (float)(ls0 - 32);
                    s0a = dl0;
                    s0b = dl0;
                    if (has_pair != 0) {
                        float d1 = k_f16_to_f32((unsigned short)((int)W1[wbase] |
                                                ((int)W1[wbase + 1] << 8)));
                        int sh1 = (int)W1[wbase + 2] | ((int)W1[wbase + 3] << 8);
                        int sbyte1 = (int)W1[wbase + 4 + (j >> 1)];
                        int sl1 = (sbyte1 >> ((j & 1) * 4)) & 15;
                        int ls1 = sl1 | (((sh1 >> (2 * j)) & 3) << 4);
                        float dl1 = d1 * (float)(ls1 - 32);
                        s1a = dl1;
                        s1b = dl1;
                    }
                    ACE_LOOP_UNROLL
                    for (int w = 0; w < 4; ++w) {
                        gw[w] = ags_moe_iq_word(W0, wbase, j, w, 0, iqtab);
                        gw[4 + w] = ags_moe_iq_word(W0, wbase, j, w, 1, iqtab);
                        if (has_pair != 0) {
                            uw[w] = ags_moe_iq_word(W1, wbase, j, w, 0, iqtab);
                            uw[4 + w] = ags_moe_iq_word(W1, wbase, j, w, 1, iqtab);
                        }
                    }
                }
                ACE_LOOP_UNROLL
                for (int t = 0; t < 8; ++t) {
                    if (t < cnt) {
                        int p = group_buf[260 + base + t];
                        int xrow = p;
                        if (has_pair != 0) xrow = p / top_k;
                        int xb = xrow * subn + sb;
                        float sxv = Xs[xb];
                        float xsumv = Xsum[xb];
                        int vi = xrow * kw4 + sb * 2;
                        unsigned int a0;
                        unsigned int a1;
                        unsigned int a2;
                        unsigned int a3;
                        unsigned int b0;
                        unsigned int b1;
                        unsigned int b2;
                        unsigned int b3;
                        k_vload4u(Xq, vi, a0, a1, a2, a3);
                        k_vload4u(Xq, vi + 1, b0, b1, b2, b3);
                        int d0a = k_vdot4_i8(a0, a1, a2, a3, gw[0], gw[1], gw[2], gw[3]);
                        int d0b = k_vdot4_i8(b0, b1, b2, b3, gw[4], gw[5], gw[6], gw[7]);
                        ag[t] += sxv * (s0a * (float)d0a + s0b * (float)d0b - m0 * xsumv);
                        if (has_pair != 0) {
                            int d1a = k_vdot4_i8(a0, a1, a2, a3, uw[0], uw[1], uw[2], uw[3]);
                            int d1b = k_vdot4_i8(b0, b1, b2, b3, uw[4], uw[5], uw[6], uw[7]);
                            au[t] += sxv * (s1a * (float)d1a + s1b * (float)d1b - m1 * xsumv);
                        }
                    }
                }
            }
        }
        ACE_LOOP_UNROLL
        for (int t = 0; t < 8; ++t) {
            if (t < cnt) {
                int pi = (rg * 8 + t) * 2 * 8 + ln;
                part[pi] = ag[t];
                if (has_pair != 0) part[pi + 8] = au[t];
            }
        }
        BARRIER();
        if (ln == 0 && n < N) {
            ACE_LOOP_UNROLL
            for (int t = 0; t < 8; ++t) {
                if (t < cnt) {
                    int p = group_buf[260 + base + t];
                    int pi = (rg * 8 + t) * 2 * 8;
                    float sg = 0.0f;
                    float su = 0.0f;
                    ACE_LOOP_UNROLL
                    for (int l = 0; l < 8; ++l) {
                        sg += part[pi + l];
                        su += part[pi + 8 + l];
                    }
                    Out[p * stride + n] = k_from_float(sg);
                    if (has_pair != 0) Out[p * stride + N + n] = k_from_float(su);
                }
            }
        }
        BARRIER();
    }
}
)

// Shared-memory tiled grouped MoE expert GEMM for prefill. Each 256-thread
// block owns one (expert, output-row) tile and processes the expert's routed
// tokens in 32-token tiles. For each 128-value K chunk it decodes the
// quantized weight rows once into shared int8 words and stages the routed
// activation rows once into shared, then computes a 2-token register tile:
//   has_pair != 0 (gate+up): 32 output rows x 2 matrices, 2 rows x 2 tokens
//     per thread (8 outputs/thread);
//   has_pair == 0 (down): 64 output rows, 4 rows x 2 tokens per thread
//     (8 outputs/thread).
// The previous ags_moe_expert_dp4a decodes each weight row once per 8-token
// tile and re-reads activations per output row; this kernel amortizes both
// over 32 tokens and shares them across the row tile.
ACE_KERNEL(ags_moe_gu_q4k_pk,
unsigned int ags_moe_gu_q4k_sm(unsigned int h1, unsigned int h2, unsigned int h3, int j) {
    unsigned int sc = 0u;
    unsigned int mn = 0u;
    if (j < 4) {
        sc = (h1 >> (j * 8)) & 63u;
        mn = (h2 >> (j * 8)) & 63u;
    } else {
        int jj = j - 4;
        unsigned int a = (h3 >> (jj * 8)) & 255u;
        unsigned int b1 = (h1 >> (jj * 8)) & 255u;
        unsigned int b2 = (h2 >> (jj * 8)) & 255u;
        sc = (a & 15u) | ((b1 >> 6) << 4);
        mn = (a >> 4) | ((b2 >> 6) << 4);
    }
    return sc | (mn << 8);
}
void ags_moe_gu_q4k_pk(
    int M, int K, int N, int top_k, int fmt, int has_pair,
    unsigned int* Xq, float* Xs, float* Xsum,
    unsigned int* W0, unsigned int* W1, ACE_T* Out,
    int e_begin, int e_end, int e_shift, int* group_buf) {
    ACE_SHARED(unsigned int, Wsh, 4608);
    ACE_SHARED(unsigned int, Xsh, 1152);
    ACE_SHARED(float, Wsa, 512);
    ACE_SHARED(float, Wsm, 512);
    ACE_SHARED(float, Asc, 128);
    ACE_SHARED(float, Axs, 128);
    ACE_SHARED(int, s_pair, 32);
    ACE_SHARED(int, s_xrow, 32);

    int lid = LID;
    int bid = (GID / BSIZE);
    int ngrp = N >> 6;
    int g = bid / ngrp;
    int ng = bid - g * ngrp;
    int ne = e_end - e_begin;
    if (g >= ne) return;
    int e = e_begin + g;
    int start = group_buf[g];
    int end = group_buf[g + 1];
    if (start >= end) return;

    int n0 = ng * 64;
    int lane = lid & 31;
    int g8 = lid >> 5;
    int sr = lid >> 1;
    int sj = lid & 1;
    int subn = K >> 5;
    int nb = K >> 8;
    int nf = n0 + sr;
    int use_up = 0;
    if (sr >= 64) { nf = n0 + (sr - 64); use_up = 1; }
    int wrow_u4 = ((e - e_shift) * N + nf) * nb * 9;
    int nk2 = K >> 7;

    for (int base = start; base < end; base += 32) {
        if (lid < 32) {
            int pos = base + lid;
            int p = -1;
            int xr = 0;
            if (pos < end) { p = group_buf[260 + pos]; xr = p / top_k; }
            else { xr = group_buf[260 + start] / top_k; }
            s_pair[lid] = p; s_xrow[lid] = xr;
        }
        BARRIER();

        float a0[4];
        float a1[4];
        float a2[4];
        float a3[4];
        ACE_LOOP_UNROLL
        for (int q = 0; q < 4; ++q) { a0[q]=0.0f; a1[q]=0.0f; a2[q]=0.0f; a3[q]=0.0f; }

        ACE_LOOP_UNROLL_N(1)
        for (int ki2 = 0; ki2 < nk2; ++ki2) {

            int kc = ki2 * 128;
            int sb_u4 = wrow_u4 + (kc >> 8) * 9;
            unsigned int h0;
            unsigned int h1;
            unsigned int h2;
            unsigned int h3;
            if (use_up == 0) { k_vload4u_a(W0, sb_u4, h0, h1, h2, h3); }
            else { k_vload4u_a(W1, sb_u4, h0, h1, h2, h3); }
            int cu4 = sb_u4 + 1 + 4 * ((kc >> 7) & 1) + 2 * sj;
            unsigned int c0;
            unsigned int c1;
            unsigned int c2;
            unsigned int c3;
            unsigned int c4;
            unsigned int c5;
            unsigned int c6;
            unsigned int c7;
            if (use_up == 0) {
                k_vload4u_a(W0, cu4, c0, c1, c2, c3);
                k_vload4u_a(W0, cu4 + 1, c4, c5, c6, c7);
            } else {
                k_vload4u_a(W1, cu4, c0, c1, c2, c3);
                k_vload4u_a(W1, cu4 + 1, c4, c5, c6, c7);
            }
            k_vstore4u_a(Wsh, sr * 9 + (2*sj) * 2, c0 & 0x0f0f0f0fu, c1 & 0x0f0f0f0fu, c2 & 0x0f0f0f0fu, c3 & 0x0f0f0f0fu);
            k_vstore4u_a(Wsh, sr * 9 + (2*sj) * 2 + 1, c4 & 0x0f0f0f0fu, c5 & 0x0f0f0f0fu, c6 & 0x0f0f0f0fu, c7 & 0x0f0f0f0fu);
            k_vstore4u_a(Wsh, sr * 9 + (2*sj+1) * 2, (c0>>4) & 0x0f0f0f0fu, (c1>>4) & 0x0f0f0f0fu, (c2>>4) & 0x0f0f0f0fu, (c3>>4) & 0x0f0f0f0fu);
            k_vstore4u_a(Wsh, sr * 9 + (2*sj+1) * 2 + 1, (c4>>4) & 0x0f0f0f0fu, (c5>>4) & 0x0f0f0f0fu, (c6>>4) & 0x0f0f0f0fu, (c7>>4) & 0x0f0f0f0fu);
            float df;
            float dmf;
            k_f16x2_to_f32(h0, df, dmf);
            int jb = (kc >> 5) & 6; // 0 or 4
            {
                unsigned int j = (unsigned int)(jb + 2 * sj);
                
            unsigned int sc_;
            unsigned int mn_;
            if (j < 4u) { sc_ = (h1 >> (j * 8u)) & 63u; mn_ = (h2 >> (j * 8u)) & 63u; }
            else { unsigned int jj_ = j - 4u; unsigned int a_ = (h3 >> (jj_ * 8u)) & 255u;
            unsigned int b1_ = (h1 >> (jj_ * 8u)) & 255u;
            unsigned int b2_ = (h2 >> (jj_ * 8u)) & 255u; sc_ = (a_ & 15u) | ((b1_ >> 6) << 4); mn_ = (a_ >> 4) | ((b2_ >> 6) << 4); }

                Wsa[(2*sj) * 128 + sr] = df * (float)sc_;
                Wsm[(2*sj) * 128 + sr] = dmf * (float)mn_;
            }
            {
                unsigned int j = (unsigned int)(jb + 2 * sj + 1);
                
            unsigned int sc_;
            unsigned int mn_;
            if (j < 4u) { sc_ = (h1 >> (j * 8u)) & 63u; mn_ = (h2 >> (j * 8u)) & 63u; }
            else { unsigned int jj_ = j - 4u; unsigned int a_ = (h3 >> (jj_ * 8u)) & 255u;
            unsigned int b1_ = (h1 >> (jj_ * 8u)) & 255u;
            unsigned int b2_ = (h2 >> (jj_ * 8u)) & 255u; sc_ = (a_ & 15u) | ((b1_ >> 6) << 4); mn_ = (a_ >> 4) | ((b2_ >> 6) << 4); }

                Wsa[(2*sj+1) * 128 + sr] = df * (float)sc_;
                Wsm[(2*sj+1) * 128 + sr] = dmf * (float)mn_;
            }
            if (lid < 64) {
                int t = lid >> 1;
                int half = lid & 1;
                int xrow = s_xrow[t];
                int xb = xrow * subn + (kc >> 5) + 2 * half;
                int xu4 = ((xrow * K + kc) >> 4) + half * 4;
                unsigned int x0;
                unsigned int x1;
                unsigned int x2;
                unsigned int x3;
                unsigned int x4;
                unsigned int x5;
                unsigned int x6;
                unsigned int x7;
                unsigned int x8;
                unsigned int x9;
                unsigned int x10;
                unsigned int x11;
                unsigned int x12;
                unsigned int x13;
                unsigned int x14;
                unsigned int x15;
                k_vload4u_a(Xq, xu4, x0, x1, x2, x3);
                k_vload4u_a(Xq, xu4 + 1, x4, x5, x6, x7);
                k_vload4u_a(Xq, xu4 + 2, x8, x9, x10, x11);
                k_vload4u_a(Xq, xu4 + 3, x12, x13, x14, x15);
                k_vstore4u_a(Xsh, t * 9 + (2*half) * 2, x0, x1, x2, x3);
                k_vstore4u_a(Xsh, t * 9 + (2*half) * 2 + 1, x4, x5, x6, x7);
                k_vstore4u_a(Xsh, t * 9 + (2*half+1) * 2, x8, x9, x10, x11);
                k_vstore4u_a(Xsh, t * 9 + (2*half+1) * 2 + 1, x12, x13, x14, x15);
                Asc[(2*half) * 32 + t] = Xs[xb];
                Axs[(2*half) * 32 + t] = Xsum[xb];
                Asc[(2*half+1) * 32 + t] = Xs[xb + 1];
                Axs[(2*half+1) * 32 + t] = Xsum[xb + 1];
            }

            BARRIER();
            ACE_LOOP_UNROLL
            for (int s = 0; s < 4; ++s) {
            int t0 = g8 * 4;
            unsigned int x0[8];
            unsigned int x1[8];
            unsigned int x2[8];
            unsigned int x3[8];
            k_vload4u_a(Xsh, (t0 + 0) * 9 + s * 2, x0[0], x0[1], x0[2], x0[3]);
            k_vload4u_a(Xsh, (t0 + 0) * 9 + s * 2 + 1, x0[4], x0[5], x0[6], x0[7]);
            k_vload4u_a(Xsh, (t0 + 1) * 9 + s * 2, x1[0], x1[1], x1[2], x1[3]);
            k_vload4u_a(Xsh, (t0 + 1) * 9 + s * 2 + 1, x1[4], x1[5], x1[6], x1[7]);
            k_vload4u_a(Xsh, (t0 + 2) * 9 + s * 2, x2[0], x2[1], x2[2], x2[3]);
            k_vload4u_a(Xsh, (t0 + 2) * 9 + s * 2 + 1, x2[4], x2[5], x2[6], x2[7]);
            k_vload4u_a(Xsh, (t0 + 3) * 9 + s * 2, x3[0], x3[1], x3[2], x3[3]);
            k_vload4u_a(Xsh, (t0 + 3) * 9 + s * 2 + 1, x3[4], x3[5], x3[6], x3[7]);
            float sx0 = Asc[s * 32 + t0];
            float sx1 = Asc[s * 32 + t0 + 1];
            float sx2 = Asc[s * 32 + t0 + 2];
            float sx3 = Asc[s * 32 + t0 + 3];
            float xs0 = Axs[s * 32 + t0];
            float xs1 = Axs[s * 32 + t0 + 1];
            float xs2 = Axs[s * 32 + t0 + 2];
            float xs3 = Axs[s * 32 + t0 + 3];
            {
            int row = lane + 0;
            unsigned int w[8];
            k_vload4u_a(Wsh, row * 9 + s * 2, w[0], w[1], w[2], w[3]);
            k_vload4u_a(Wsh, row * 9 + s * 2 + 1, w[4], w[5], w[6], w[7]);
            float wa = Wsa[s * 128 + row];
            float wm = Wsm[s * 128 + row];
            a0[0] = k_fma(sx0, k_fma(wa, (float)(k_dot4_i8(x0[0], w[0], k_dot4_i8(x0[1], w[1], k_dot4_i8(x0[2], w[2], k_dot4_i8(x0[3], w[3], k_dot4_i8(x0[4], w[4], k_dot4_i8(x0[5], w[5], k_dot4_i8(x0[6], w[6], k_dot4_i8(x0[7], w[7], 0))))))))), -wm * xs0), a0[0]);
            a0[1] = k_fma(sx1, k_fma(wa, (float)(k_dot4_i8(x1[0], w[0], k_dot4_i8(x1[1], w[1], k_dot4_i8(x1[2], w[2], k_dot4_i8(x1[3], w[3], k_dot4_i8(x1[4], w[4], k_dot4_i8(x1[5], w[5], k_dot4_i8(x1[6], w[6], k_dot4_i8(x1[7], w[7], 0))))))))), -wm * xs1), a0[1]);
            a0[2] = k_fma(sx2, k_fma(wa, (float)(k_dot4_i8(x2[0], w[0], k_dot4_i8(x2[1], w[1], k_dot4_i8(x2[2], w[2], k_dot4_i8(x2[3], w[3], k_dot4_i8(x2[4], w[4], k_dot4_i8(x2[5], w[5], k_dot4_i8(x2[6], w[6], k_dot4_i8(x2[7], w[7], 0))))))))), -wm * xs2), a0[2]);
            a0[3] = k_fma(sx3, k_fma(wa, (float)(k_dot4_i8(x3[0], w[0], k_dot4_i8(x3[1], w[1], k_dot4_i8(x3[2], w[2], k_dot4_i8(x3[3], w[3], k_dot4_i8(x3[4], w[4], k_dot4_i8(x3[5], w[5], k_dot4_i8(x3[6], w[6], k_dot4_i8(x3[7], w[7], 0))))))))), -wm * xs3), a0[3]);
            }
            {
            int row = lane + 32;
            unsigned int w[8];
            k_vload4u_a(Wsh, row * 9 + s * 2, w[0], w[1], w[2], w[3]);
            k_vload4u_a(Wsh, row * 9 + s * 2 + 1, w[4], w[5], w[6], w[7]);
            float wa = Wsa[s * 128 + row];
            float wm = Wsm[s * 128 + row];
            a1[0] = k_fma(sx0, k_fma(wa, (float)(k_dot4_i8(x0[0], w[0], k_dot4_i8(x0[1], w[1], k_dot4_i8(x0[2], w[2], k_dot4_i8(x0[3], w[3], k_dot4_i8(x0[4], w[4], k_dot4_i8(x0[5], w[5], k_dot4_i8(x0[6], w[6], k_dot4_i8(x0[7], w[7], 0))))))))), -wm * xs0), a1[0]);
            a1[1] = k_fma(sx1, k_fma(wa, (float)(k_dot4_i8(x1[0], w[0], k_dot4_i8(x1[1], w[1], k_dot4_i8(x1[2], w[2], k_dot4_i8(x1[3], w[3], k_dot4_i8(x1[4], w[4], k_dot4_i8(x1[5], w[5], k_dot4_i8(x1[6], w[6], k_dot4_i8(x1[7], w[7], 0))))))))), -wm * xs1), a1[1]);
            a1[2] = k_fma(sx2, k_fma(wa, (float)(k_dot4_i8(x2[0], w[0], k_dot4_i8(x2[1], w[1], k_dot4_i8(x2[2], w[2], k_dot4_i8(x2[3], w[3], k_dot4_i8(x2[4], w[4], k_dot4_i8(x2[5], w[5], k_dot4_i8(x2[6], w[6], k_dot4_i8(x2[7], w[7], 0))))))))), -wm * xs2), a1[2]);
            a1[3] = k_fma(sx3, k_fma(wa, (float)(k_dot4_i8(x3[0], w[0], k_dot4_i8(x3[1], w[1], k_dot4_i8(x3[2], w[2], k_dot4_i8(x3[3], w[3], k_dot4_i8(x3[4], w[4], k_dot4_i8(x3[5], w[5], k_dot4_i8(x3[6], w[6], k_dot4_i8(x3[7], w[7], 0))))))))), -wm * xs3), a1[3]);
            }
            {
            int row = lane + 64;
            unsigned int w[8];
            k_vload4u_a(Wsh, row * 9 + s * 2, w[0], w[1], w[2], w[3]);
            k_vload4u_a(Wsh, row * 9 + s * 2 + 1, w[4], w[5], w[6], w[7]);
            float wa = Wsa[s * 128 + row];
            float wm = Wsm[s * 128 + row];
            a2[0] = k_fma(sx0, k_fma(wa, (float)(k_dot4_i8(x0[0], w[0], k_dot4_i8(x0[1], w[1], k_dot4_i8(x0[2], w[2], k_dot4_i8(x0[3], w[3], k_dot4_i8(x0[4], w[4], k_dot4_i8(x0[5], w[5], k_dot4_i8(x0[6], w[6], k_dot4_i8(x0[7], w[7], 0))))))))), -wm * xs0), a2[0]);
            a2[1] = k_fma(sx1, k_fma(wa, (float)(k_dot4_i8(x1[0], w[0], k_dot4_i8(x1[1], w[1], k_dot4_i8(x1[2], w[2], k_dot4_i8(x1[3], w[3], k_dot4_i8(x1[4], w[4], k_dot4_i8(x1[5], w[5], k_dot4_i8(x1[6], w[6], k_dot4_i8(x1[7], w[7], 0))))))))), -wm * xs1), a2[1]);
            a2[2] = k_fma(sx2, k_fma(wa, (float)(k_dot4_i8(x2[0], w[0], k_dot4_i8(x2[1], w[1], k_dot4_i8(x2[2], w[2], k_dot4_i8(x2[3], w[3], k_dot4_i8(x2[4], w[4], k_dot4_i8(x2[5], w[5], k_dot4_i8(x2[6], w[6], k_dot4_i8(x2[7], w[7], 0))))))))), -wm * xs2), a2[2]);
            a2[3] = k_fma(sx3, k_fma(wa, (float)(k_dot4_i8(x3[0], w[0], k_dot4_i8(x3[1], w[1], k_dot4_i8(x3[2], w[2], k_dot4_i8(x3[3], w[3], k_dot4_i8(x3[4], w[4], k_dot4_i8(x3[5], w[5], k_dot4_i8(x3[6], w[6], k_dot4_i8(x3[7], w[7], 0))))))))), -wm * xs3), a2[3]);
            }
            {
            int row = lane + 96;
            unsigned int w[8];
            k_vload4u_a(Wsh, row * 9 + s * 2, w[0], w[1], w[2], w[3]);
            k_vload4u_a(Wsh, row * 9 + s * 2 + 1, w[4], w[5], w[6], w[7]);
            float wa = Wsa[s * 128 + row];
            float wm = Wsm[s * 128 + row];
            a3[0] = k_fma(sx0, k_fma(wa, (float)(k_dot4_i8(x0[0], w[0], k_dot4_i8(x0[1], w[1], k_dot4_i8(x0[2], w[2], k_dot4_i8(x0[3], w[3], k_dot4_i8(x0[4], w[4], k_dot4_i8(x0[5], w[5], k_dot4_i8(x0[6], w[6], k_dot4_i8(x0[7], w[7], 0))))))))), -wm * xs0), a3[0]);
            a3[1] = k_fma(sx1, k_fma(wa, (float)(k_dot4_i8(x1[0], w[0], k_dot4_i8(x1[1], w[1], k_dot4_i8(x1[2], w[2], k_dot4_i8(x1[3], w[3], k_dot4_i8(x1[4], w[4], k_dot4_i8(x1[5], w[5], k_dot4_i8(x1[6], w[6], k_dot4_i8(x1[7], w[7], 0))))))))), -wm * xs1), a3[1]);
            a3[2] = k_fma(sx2, k_fma(wa, (float)(k_dot4_i8(x2[0], w[0], k_dot4_i8(x2[1], w[1], k_dot4_i8(x2[2], w[2], k_dot4_i8(x2[3], w[3], k_dot4_i8(x2[4], w[4], k_dot4_i8(x2[5], w[5], k_dot4_i8(x2[6], w[6], k_dot4_i8(x2[7], w[7], 0))))))))), -wm * xs2), a3[2]);
            a3[3] = k_fma(sx3, k_fma(wa, (float)(k_dot4_i8(x3[0], w[0], k_dot4_i8(x3[1], w[1], k_dot4_i8(x3[2], w[2], k_dot4_i8(x3[3], w[3], k_dot4_i8(x3[4], w[4], k_dot4_i8(x3[5], w[5], k_dot4_i8(x3[6], w[6], k_dot4_i8(x3[7], w[7], 0))))))))), -wm * xs3), a3[3]);
            }
            }
            BARRIER();
        }

        ACE_LOOP_UNROLL
        for (int q = 0; q < 4; ++q) {
            int t = g8 * 4 + q;
            int p = s_pair[t];
            if (p >= 0) {
                int fa = n0 + lane;
                int fb = fa + 32;
                int o = p * 2 * N;
                Out[o + fa] = k_from_float(a0[q]);
                Out[o + N + fa] = k_from_float(a2[q]);
                Out[o + fb] = k_from_float(a1[q]);
                Out[o + N + fb] = k_from_float(a3[q]);
            }
        }
        BARRIER();
    }
}
)


ACE_KERNEL(ags_moe_gu_q4k_tl,
void ags_moe_gu_q4k_tl(
    int M, int K, int N, int top_k, int fmt, int has_pair,
    unsigned int* Xq, float* Xs, float* Xsum,
    unsigned int* W0, unsigned int* W1, ACE_T* Out,
    int e_begin, int e_end, int e_shift, int* group_buf) {
    ACE_SHARED(unsigned int, Wsh, 4608);
    ACE_SHARED(unsigned int, Xsh, 1152);
    ACE_SHARED(float, Wsa, 512);
    ACE_SHARED(float, Wsm, 512);
    ACE_SHARED(float, Asc, 128);
    ACE_SHARED(float, Axs, 128);
    ACE_SHARED(int, s_pair, 32);
    ACE_SHARED(int, s_xrow, 32);
    int lid = LID;
    int bid = GID / BSIZE;
    int ngrp = N >> 6;
    int max_tiles = group_buf[131584];
    int tile_id = bid / ngrp;
    int ng = bid - tile_id * ngrp;
    if (tile_id >= max_tiles) return;
    int desc = group_buf[131600 + tile_id];
    int g = desc >> 16;
    int lt = desc & 65535;
    int ne = e_end - e_begin;
    if (g >= ne) return;
    int e = e_begin + g;
    int start = group_buf[g];
    int end = group_buf[g + 1];
    int base = start + lt * 32;
    int tend = base + 32;
    if (tend > end) tend = end;
    int n0 = ng * 64;
    int lane = lid & 31;
    int g8 = lid >> 5;
    int sr = lid >> 1;
    int sj = lid & 1;
    int subn = K >> 5;
    int nb = K >> 8;
    int nf = n0 + sr;
    int use_up = 0;
    if (sr >= 64) { nf = n0 + (sr - 64); use_up = 1; }
    int wrow_u4 = ((e - e_shift) * N + nf) * nb * 9;
    int nk2 = K >> 7;
    int t0 = g8 * 4 + 0; int t1 = g8 * 4 + 1; int t2 = g8 * 4 + 2; int t3 = g8 * 4 + 3;
    if (lid < 32) {
        int pos = base + lid;
        int p = -1;
        int xr = group_buf[260 + start] / top_k;
        if (pos < tend) { p = group_buf[260 + pos]; xr = p / top_k; }
        s_pair[lid] = p;
        s_xrow[lid] = xr;
    }
    BARRIER();
    float a0_0 = 0.0f;
    float a0_1 = 0.0f;
    float a0_2 = 0.0f;
    float a0_3 = 0.0f;
    float a1_0 = 0.0f;
    float a1_1 = 0.0f;
    float a1_2 = 0.0f;
    float a1_3 = 0.0f;
    float a2_0 = 0.0f;
    float a2_1 = 0.0f;
    float a2_2 = 0.0f;
    float a2_3 = 0.0f;
    float a3_0 = 0.0f;
    float a3_1 = 0.0f;
    float a3_2 = 0.0f;
    float a3_3 = 0.0f;
    ACE_LOOP_UNROLL_N(1)
    for (int ki2 = 0; ki2 < nk2; ++ki2) {
        int kc = ki2 * 128;
        int sb_u4 = wrow_u4 + (kc >> 8) * 9;
        unsigned int h0;
        unsigned int h1;
        unsigned int h2;
        unsigned int h3;
        if (use_up == 0) { k_vload4u_a(W0, sb_u4, h0, h1, h2, h3); }
        else { k_vload4u_a(W1, sb_u4, h0, h1, h2, h3); }
        int cu4 = sb_u4 + 1 + 4 * ((kc >> 7) & 1) + 2 * sj;
        unsigned int c0;
        unsigned int c1;
        unsigned int c2;
        unsigned int c3;
        unsigned int c4;
        unsigned int c5;
        unsigned int c6;
        unsigned int c7;
        if (use_up == 0) {
            k_vload4u_a(W0, cu4, c0, c1, c2, c3);
            k_vload4u_a(W0, cu4 + 1, c4, c5, c6, c7);
        } else {
            k_vload4u_a(W1, cu4, c0, c1, c2, c3);
            k_vload4u_a(W1, cu4 + 1, c4, c5, c6, c7);
        }
        k_vstore4u_a(Wsh, sr * 9 + (2*sj) * 2, c0 & 0x0f0f0f0fu, c1 & 0x0f0f0f0fu, c2 & 0x0f0f0f0fu, c3 & 0x0f0f0f0fu);
        k_vstore4u_a(Wsh, sr * 9 + (2*sj) * 2 + 1, c4 & 0x0f0f0f0fu, c5 & 0x0f0f0f0fu, c6 & 0x0f0f0f0fu, c7 & 0x0f0f0f0fu);
        k_vstore4u_a(Wsh, sr * 9 + (2*sj+1) * 2, (c0>>4) & 0x0f0f0f0fu, (c1>>4) & 0x0f0f0f0fu, (c2>>4) & 0x0f0f0f0fu, (c3>>4) & 0x0f0f0f0fu);
        k_vstore4u_a(Wsh, sr * 9 + (2*sj+1) * 2 + 1, (c4>>4) & 0x0f0f0f0fu, (c5>>4) & 0x0f0f0f0fu, (c6>>4) & 0x0f0f0f0fu, (c7>>4) & 0x0f0f0f0fu);
        float df;
        float dmf;
        k_f16x2_to_f32(h0, df, dmf);
        int jb = (kc >> 5) & 6;
        {
            unsigned int j = (unsigned int)(jb + 2 * sj);
            unsigned int sc_;
            unsigned int mn_;
            if (j < 4u) { sc_ = (h1 >> (j * 8u)) & 63u; mn_ = (h2 >> (j * 8u)) & 63u; }
            else {
                unsigned int jj_ = j - 4u;
                unsigned int a_ = (h3 >> (jj_ * 8u)) & 255u;
                unsigned int b1_ = (h1 >> (jj_ * 8u)) & 255u;
                unsigned int b2_ = (h2 >> (jj_ * 8u)) & 255u;
                sc_ = (a_ & 15u) | ((b1_ >> 6) << 4);
                mn_ = (a_ >> 4) | ((b2_ >> 6) << 4);
            }
            Wsa[(2*sj) * 128 + sr] = df * (float)sc_;
            Wsm[(2*sj) * 128 + sr] = dmf * (float)mn_;
        }
        {
            unsigned int j = (unsigned int)(jb + 2 * sj + 1);
            unsigned int sc_;
            unsigned int mn_;
            if (j < 4u) { sc_ = (h1 >> (j * 8u)) & 63u; mn_ = (h2 >> (j * 8u)) & 63u; }
            else {
                unsigned int jj_ = j - 4u;
                unsigned int a_ = (h3 >> (jj_ * 8u)) & 255u;
                unsigned int b1_ = (h1 >> (jj_ * 8u)) & 255u;
                unsigned int b2_ = (h2 >> (jj_ * 8u)) & 255u;
                sc_ = (a_ & 15u) | ((b1_ >> 6) << 4);
                mn_ = (a_ >> 4) | ((b2_ >> 6) << 4);
            }
            Wsa[(2*sj+1) * 128 + sr] = df * (float)sc_;
            Wsm[(2*sj+1) * 128 + sr] = dmf * (float)mn_;
        }
        if (lid < 256) {
            int t = lid >> 3;
            int part = lid & 7;
            int xrow = s_xrow[t];
            int xb = xrow * subn + (kc >> 5) + part;
            int xu4 = ((xrow * K + kc) >> 4) + part;
            unsigned int x0;
            unsigned int x1;
            unsigned int x2;
            unsigned int x3;
            k_vload4u_a(Xq, xu4, x0, x1, x2, x3);
            k_vstore4u_a(Xsh, t * 9 + part, x0, x1, x2, x3);
            if (part < 4) {
                Asc[part * 32 + t] = Xs[xb];
                Axs[part * 32 + t] = Xsum[xb];
            }
        }
        BARRIER();
        ACE_LOOP_UNROLL
        for (int s = 0; s < 4; ++s) {
                unsigned int x00;
                unsigned int x01;
                unsigned int x02;
                unsigned int x03;
                unsigned int x04;
                unsigned int x05;
                unsigned int x06;
                unsigned int x07;
                k_vload4u_a(Xsh, t0 * 9 + s * 2, x00, x01, x02, x03);
                k_vload4u_a(Xsh, t0 * 9 + s * 2 + 1, x04, x05, x06, x07);
                unsigned int x10;
                unsigned int x11;
                unsigned int x12;
                unsigned int x13;
                unsigned int x14;
                unsigned int x15;
                unsigned int x16;
                unsigned int x17;
                k_vload4u_a(Xsh, t1 * 9 + s * 2, x10, x11, x12, x13);
                k_vload4u_a(Xsh, t1 * 9 + s * 2 + 1, x14, x15, x16, x17);
                unsigned int x20;
                unsigned int x21;
                unsigned int x22;
                unsigned int x23;
                unsigned int x24;
                unsigned int x25;
                unsigned int x26;
                unsigned int x27;
                k_vload4u_a(Xsh, t2 * 9 + s * 2, x20, x21, x22, x23);
                k_vload4u_a(Xsh, t2 * 9 + s * 2 + 1, x24, x25, x26, x27);
                unsigned int x30;
                unsigned int x31;
                unsigned int x32;
                unsigned int x33;
                unsigned int x34;
                unsigned int x35;
                unsigned int x36;
                unsigned int x37;
                k_vload4u_a(Xsh, t3 * 9 + s * 2, x30, x31, x32, x33);
                k_vload4u_a(Xsh, t3 * 9 + s * 2 + 1, x34, x35, x36, x37);
                float sx0 = Asc[s * 32 + t0];
                float xs0 = Axs[s * 32 + t0];
                float sx1 = Asc[s * 32 + t1];
                float xs1 = Axs[s * 32 + t1];
                float sx2 = Asc[s * 32 + t2];
                float xs2 = Axs[s * 32 + t2];
                float sx3 = Asc[s * 32 + t3];
                float xs3 = Axs[s * 32 + t3];
                {
                    int r0 = lane + 0;
                    unsigned int w0_0;
                    unsigned int w0_1;
                    unsigned int w0_2;
                    unsigned int w0_3;
                    unsigned int w0_4;
                    unsigned int w0_5;
                    unsigned int w0_6;
                    unsigned int w0_7;
                    k_vload4u_a(Wsh, r0 * 9 + s * 2, w0_0, w0_1, w0_2, w0_3);
                    k_vload4u_a(Wsh, r0 * 9 + s * 2 + 1, w0_4, w0_5, w0_6, w0_7);
                    float wa0 = Wsa[s * 128 + r0];
                    float wm0 = Wsm[s * 128 + r0];
                    a0_0 = k_fma(sx0, k_fma(wa0, (float)k_dot4_i8(x00, w0_0, k_dot4_i8(x01, w0_1, k_dot4_i8(x02, w0_2, k_dot4_i8(x03, w0_3, k_dot4_i8(x04, w0_4, k_dot4_i8(x05, w0_5, k_dot4_i8(x06, w0_6, k_dot4_i8(x07, w0_7, 0)))))))), -wm0 * xs0), a0_0);
                    a0_1 = k_fma(sx1, k_fma(wa0, (float)k_dot4_i8(x10, w0_0, k_dot4_i8(x11, w0_1, k_dot4_i8(x12, w0_2, k_dot4_i8(x13, w0_3, k_dot4_i8(x14, w0_4, k_dot4_i8(x15, w0_5, k_dot4_i8(x16, w0_6, k_dot4_i8(x17, w0_7, 0)))))))), -wm0 * xs1), a0_1);
                    a0_2 = k_fma(sx2, k_fma(wa0, (float)k_dot4_i8(x20, w0_0, k_dot4_i8(x21, w0_1, k_dot4_i8(x22, w0_2, k_dot4_i8(x23, w0_3, k_dot4_i8(x24, w0_4, k_dot4_i8(x25, w0_5, k_dot4_i8(x26, w0_6, k_dot4_i8(x27, w0_7, 0)))))))), -wm0 * xs2), a0_2);
                    a0_3 = k_fma(sx3, k_fma(wa0, (float)k_dot4_i8(x30, w0_0, k_dot4_i8(x31, w0_1, k_dot4_i8(x32, w0_2, k_dot4_i8(x33, w0_3, k_dot4_i8(x34, w0_4, k_dot4_i8(x35, w0_5, k_dot4_i8(x36, w0_6, k_dot4_i8(x37, w0_7, 0)))))))), -wm0 * xs3), a0_3);
                }
                {
                    int r1 = lane + 32;
                    unsigned int w1_0;
                    unsigned int w1_1;
                    unsigned int w1_2;
                    unsigned int w1_3;
                    unsigned int w1_4;
                    unsigned int w1_5;
                    unsigned int w1_6;
                    unsigned int w1_7;
                    k_vload4u_a(Wsh, r1 * 9 + s * 2, w1_0, w1_1, w1_2, w1_3);
                    k_vload4u_a(Wsh, r1 * 9 + s * 2 + 1, w1_4, w1_5, w1_6, w1_7);
                    float wa1 = Wsa[s * 128 + r1];
                    float wm1 = Wsm[s * 128 + r1];
                    a1_0 = k_fma(sx0, k_fma(wa1, (float)k_dot4_i8(x00, w1_0, k_dot4_i8(x01, w1_1, k_dot4_i8(x02, w1_2, k_dot4_i8(x03, w1_3, k_dot4_i8(x04, w1_4, k_dot4_i8(x05, w1_5, k_dot4_i8(x06, w1_6, k_dot4_i8(x07, w1_7, 0)))))))), -wm1 * xs0), a1_0);
                    a1_1 = k_fma(sx1, k_fma(wa1, (float)k_dot4_i8(x10, w1_0, k_dot4_i8(x11, w1_1, k_dot4_i8(x12, w1_2, k_dot4_i8(x13, w1_3, k_dot4_i8(x14, w1_4, k_dot4_i8(x15, w1_5, k_dot4_i8(x16, w1_6, k_dot4_i8(x17, w1_7, 0)))))))), -wm1 * xs1), a1_1);
                    a1_2 = k_fma(sx2, k_fma(wa1, (float)k_dot4_i8(x20, w1_0, k_dot4_i8(x21, w1_1, k_dot4_i8(x22, w1_2, k_dot4_i8(x23, w1_3, k_dot4_i8(x24, w1_4, k_dot4_i8(x25, w1_5, k_dot4_i8(x26, w1_6, k_dot4_i8(x27, w1_7, 0)))))))), -wm1 * xs2), a1_2);
                    a1_3 = k_fma(sx3, k_fma(wa1, (float)k_dot4_i8(x30, w1_0, k_dot4_i8(x31, w1_1, k_dot4_i8(x32, w1_2, k_dot4_i8(x33, w1_3, k_dot4_i8(x34, w1_4, k_dot4_i8(x35, w1_5, k_dot4_i8(x36, w1_6, k_dot4_i8(x37, w1_7, 0)))))))), -wm1 * xs3), a1_3);
                }
                {
                    int r2 = lane + 64;
                    unsigned int w2_0;
                    unsigned int w2_1;
                    unsigned int w2_2;
                    unsigned int w2_3;
                    unsigned int w2_4;
                    unsigned int w2_5;
                    unsigned int w2_6;
                    unsigned int w2_7;
                    k_vload4u_a(Wsh, r2 * 9 + s * 2, w2_0, w2_1, w2_2, w2_3);
                    k_vload4u_a(Wsh, r2 * 9 + s * 2 + 1, w2_4, w2_5, w2_6, w2_7);
                    float wa2 = Wsa[s * 128 + r2];
                    float wm2 = Wsm[s * 128 + r2];
                    a2_0 = k_fma(sx0, k_fma(wa2, (float)k_dot4_i8(x00, w2_0, k_dot4_i8(x01, w2_1, k_dot4_i8(x02, w2_2, k_dot4_i8(x03, w2_3, k_dot4_i8(x04, w2_4, k_dot4_i8(x05, w2_5, k_dot4_i8(x06, w2_6, k_dot4_i8(x07, w2_7, 0)))))))), -wm2 * xs0), a2_0);
                    a2_1 = k_fma(sx1, k_fma(wa2, (float)k_dot4_i8(x10, w2_0, k_dot4_i8(x11, w2_1, k_dot4_i8(x12, w2_2, k_dot4_i8(x13, w2_3, k_dot4_i8(x14, w2_4, k_dot4_i8(x15, w2_5, k_dot4_i8(x16, w2_6, k_dot4_i8(x17, w2_7, 0)))))))), -wm2 * xs1), a2_1);
                    a2_2 = k_fma(sx2, k_fma(wa2, (float)k_dot4_i8(x20, w2_0, k_dot4_i8(x21, w2_1, k_dot4_i8(x22, w2_2, k_dot4_i8(x23, w2_3, k_dot4_i8(x24, w2_4, k_dot4_i8(x25, w2_5, k_dot4_i8(x26, w2_6, k_dot4_i8(x27, w2_7, 0)))))))), -wm2 * xs2), a2_2);
                    a2_3 = k_fma(sx3, k_fma(wa2, (float)k_dot4_i8(x30, w2_0, k_dot4_i8(x31, w2_1, k_dot4_i8(x32, w2_2, k_dot4_i8(x33, w2_3, k_dot4_i8(x34, w2_4, k_dot4_i8(x35, w2_5, k_dot4_i8(x36, w2_6, k_dot4_i8(x37, w2_7, 0)))))))), -wm2 * xs3), a2_3);
                }
                {
                    int r3 = lane + 96;
                    unsigned int w3_0;
                    unsigned int w3_1;
                    unsigned int w3_2;
                    unsigned int w3_3;
                    unsigned int w3_4;
                    unsigned int w3_5;
                    unsigned int w3_6;
                    unsigned int w3_7;
                    k_vload4u_a(Wsh, r3 * 9 + s * 2, w3_0, w3_1, w3_2, w3_3);
                    k_vload4u_a(Wsh, r3 * 9 + s * 2 + 1, w3_4, w3_5, w3_6, w3_7);
                    float wa3 = Wsa[s * 128 + r3];
                    float wm3 = Wsm[s * 128 + r3];
                    a3_0 = k_fma(sx0, k_fma(wa3, (float)k_dot4_i8(x00, w3_0, k_dot4_i8(x01, w3_1, k_dot4_i8(x02, w3_2, k_dot4_i8(x03, w3_3, k_dot4_i8(x04, w3_4, k_dot4_i8(x05, w3_5, k_dot4_i8(x06, w3_6, k_dot4_i8(x07, w3_7, 0)))))))), -wm3 * xs0), a3_0);
                    a3_1 = k_fma(sx1, k_fma(wa3, (float)k_dot4_i8(x10, w3_0, k_dot4_i8(x11, w3_1, k_dot4_i8(x12, w3_2, k_dot4_i8(x13, w3_3, k_dot4_i8(x14, w3_4, k_dot4_i8(x15, w3_5, k_dot4_i8(x16, w3_6, k_dot4_i8(x17, w3_7, 0)))))))), -wm3 * xs1), a3_1);
                    a3_2 = k_fma(sx2, k_fma(wa3, (float)k_dot4_i8(x20, w3_0, k_dot4_i8(x21, w3_1, k_dot4_i8(x22, w3_2, k_dot4_i8(x23, w3_3, k_dot4_i8(x24, w3_4, k_dot4_i8(x25, w3_5, k_dot4_i8(x26, w3_6, k_dot4_i8(x27, w3_7, 0)))))))), -wm3 * xs2), a3_2);
                    a3_3 = k_fma(sx3, k_fma(wa3, (float)k_dot4_i8(x30, w3_0, k_dot4_i8(x31, w3_1, k_dot4_i8(x32, w3_2, k_dot4_i8(x33, w3_3, k_dot4_i8(x34, w3_4, k_dot4_i8(x35, w3_5, k_dot4_i8(x36, w3_6, k_dot4_i8(x37, w3_7, 0)))))))), -wm3 * xs3), a3_3);
                }

        }
        BARRIER();
    }
    {
        int p = s_pair[t0];
        if (p >= 0) {
            int o = p * 2 * N;
            Out[o + n0 + lane] = k_from_float(a0_0);
            Out[o + N + n0 + lane] = k_from_float(a2_0);
            Out[o + n0 + lane + 32] = k_from_float(a1_0);
            Out[o + N + n0 + lane + 32] = k_from_float(a3_0);
        }
    }
    {
        int p = s_pair[t1];
        if (p >= 0) {
            int o = p * 2 * N;
            Out[o + n0 + lane] = k_from_float(a0_1);
            Out[o + N + n0 + lane] = k_from_float(a2_1);
            Out[o + n0 + lane + 32] = k_from_float(a1_1);
            Out[o + N + n0 + lane + 32] = k_from_float(a3_1);
        }
    }
    {
        int p = s_pair[t2];
        if (p >= 0) {
            int o = p * 2 * N;
            Out[o + n0 + lane] = k_from_float(a0_2);
            Out[o + N + n0 + lane] = k_from_float(a2_2);
            Out[o + n0 + lane + 32] = k_from_float(a1_2);
            Out[o + N + n0 + lane + 32] = k_from_float(a3_2);
        }
    }
    {
        int p = s_pair[t3];
        if (p >= 0) {
            int o = p * 2 * N;
            Out[o + n0 + lane] = k_from_float(a0_3);
            Out[o + N + n0 + lane] = k_from_float(a2_3);
            Out[o + n0 + lane + 32] = k_from_float(a1_3);
            Out[o + N + n0 + lane + 32] = k_from_float(a3_3);
        }
    }

}
)

ACE_KERNEL(ags_moe_gu_q5k_tl,
unsigned int ags_moe_q5kpk_sm_tl(unsigned int h1, unsigned int h2, unsigned int h3, int j) {
    unsigned int sc = 0u;
    unsigned int mn = 0u;
    if (j < 4) {
        sc = (h1 >> (j * 8)) & 63u;
        mn = (h2 >> (j * 8)) & 63u;
    } else {
        int jj = j - 4;
        unsigned int a = (h3 >> (jj * 8)) & 255u;
        unsigned int b1 = (h1 >> (jj * 8)) & 255u;
        unsigned int b2 = (h2 >> (jj * 8)) & 255u;
        sc = (a & 15u) | ((b1 >> 6) << 4);
        mn = (a >> 4) | ((b2 >> 6) << 4);
    }
    return sc | (mn << 8);
}
void ags_moe_gu_q5k_tl(
    int M, int K, int N, int top_k, int fmt, int has_pair,
    unsigned int* Xq, float* Xs, float* Xsum,
    unsigned char* W0, unsigned char* W1, ACE_T* Out,
    int e_begin, int e_end, int e_shift, int* group_buf) {
    ACE_SHARED(unsigned int, Wsh, 4608);
    ACE_SHARED(unsigned int, Xsh, 1152);
    ACE_SHARED(float, Wsa, 512);
    ACE_SHARED(float, Wsm, 512);
    ACE_SHARED(float, Asc, 128);
    ACE_SHARED(float, Axs, 128);
    ACE_SHARED(int, s_pair, 32);
    ACE_SHARED(int, s_xrow, 32);
    int lid = LID;
    int bid = GID / BSIZE;
    int ngrp = N >> 6;
    int max_tiles = group_buf[131584];
    int tile_id = bid / ngrp;
    int ng = bid - tile_id * ngrp;
    if (tile_id >= max_tiles) return;
    int desc = group_buf[131600 + tile_id];
    int g = desc >> 16;
    int lt = desc & 65535;
    int ne = e_end - e_begin;
    if (g >= ne) return;
    int e = e_begin + g;
    int start = group_buf[g];
    int end_g = group_buf[g + 1];
    int base0 = start + lt * 32;
    int end = base0 + 32;
    if (end > end_g) end = end_g;
    if (base0 >= end) return;
    int n0 = ng * 64;
    int lane = lid & 31;
    int g8 = lid >> 5;
    int sr = lid >> 1;
    int sj = lid & 1;
    int subn = K >> 5;
    int nb = K >> 8;
    int nf = n0 + sr;
    int use_up = 0;
    if (sr >= 64) {
        nf = n0 + (sr - 64);
        use_up = 1;
    }

    int wrow_u4 = ((e - e_shift) * N + nf) * nb * 11;
    int nk2 = K >> 7;
    for (int base = base0; base < end; base += 32) {
        if (lid < 32) {
            int pos = base + lid;
            int p = -1;
            int xr = 0;
            if (pos < end) {
                p = group_buf[260 + pos];
                xr = p / top_k;
            } else {
                xr = group_buf[260 + start] / top_k;
            }
            s_pair[lid] = p;
            s_xrow[lid] = xr;
        }
        BARRIER();
        float a0[4];
        float a1[4];
        float a2[4];
        float a3[4];
        ACE_LOOP_UNROLL
        for (int q = 0; q < 4; ++q) {
            a0[q] = 0.0f;
            a1[q] = 0.0f;
            a2[q] = 0.0f;
            a3[q] = 0.0f;
        }
        ACE_LOOP_UNROLL_N(1)
        for (int ki2 = 0; ki2 < nk2; ++ki2) {
            int kc = ki2 * 128;
            int sb_u4 = wrow_u4 + (kc >> 8) * 11;
            unsigned int h0;
            unsigned int h1;
            unsigned int h2;
            unsigned int h3;
            if (use_up == 0) {
                k_vload4u_a(W0, sb_u4, h0, h1, h2, h3);
            } else {
                k_vload4u_a(W1, sb_u4, h0, h1, h2, h3);
            }
            float df;
            float dmf;
            k_f16x2_to_f32(h0, df, dmf);
            int jb = (kc >> 5) & 6;
            int j0 = jb + 2 * sj;
            int j1 = j0 + 1;
            int s0 = 2 * sj;
            int s1 = s0 + 1;
            unsigned int q0;
            unsigned int q1;
            unsigned int q2;
            unsigned int q3;
            unsigned int q4;
            unsigned int q5;
            unsigned int q6;
            unsigned int q7;
            int cu4 = sb_u4 + 3 + 2 * (j0 >> 1);
            if (use_up == 0) {
                k_vload4u_a(W0, sb_u4 + 1, q0, q1, q2, q3);
                k_vload4u_a(W0, sb_u4 + 2, q4, q5, q6, q7);
            } else {
                k_vload4u_a(W1, sb_u4 + 1, q0, q1, q2, q3);
                k_vload4u_a(W1, sb_u4 + 2, q4, q5, q6, q7);
            }
            unsigned int c0;
            unsigned int c1;
            unsigned int c2;
            unsigned int c3;
            unsigned int c4;
            unsigned int c5;
            unsigned int c6;
            unsigned int c7;
            if (use_up == 0) {
                k_vload4u_a(W0, cu4, c0, c1, c2, c3);
                k_vload4u_a(W0, cu4 + 1, c4, c5, c6, c7);
            } else {
                k_vload4u_a(W1, cu4, c0, c1, c2, c3);
                k_vload4u_a(W1, cu4 + 1, c4, c5, c6, c7);
            }
            k_vstore4u_a(Wsh, sr * 9 + s0 * 2,
                         (c0 & 0x0f0f0f0fu) | (((q0 >> j0) & 0x01010101u) << 4),
                         (c1 & 0x0f0f0f0fu) | (((q1 >> j0) & 0x01010101u) << 4),
                         (c2 & 0x0f0f0f0fu) | (((q2 >> j0) & 0x01010101u) << 4),
                         (c3 & 0x0f0f0f0fu) | (((q3 >> j0) & 0x01010101u) << 4));
            k_vstore4u_a(Wsh, sr * 9 + s0 * 2 + 1,
                         (c4 & 0x0f0f0f0fu) | (((q4 >> j0) & 0x01010101u) << 4),
                         (c5 & 0x0f0f0f0fu) | (((q5 >> j0) & 0x01010101u) << 4),
                         (c6 & 0x0f0f0f0fu) | (((q6 >> j0) & 0x01010101u) << 4),
                         (c7 & 0x0f0f0f0fu) | (((q7 >> j0) & 0x01010101u) << 4));
            k_vstore4u_a(Wsh, sr * 9 + s1 * 2,
                         ((c0 >> 4) & 0x0f0f0f0fu) | (((q0 >> j1) & 0x01010101u) << 4),
                         ((c1 >> 4) & 0x0f0f0f0fu) | (((q1 >> j1) & 0x01010101u) << 4),
                         ((c2 >> 4) & 0x0f0f0f0fu) | (((q2 >> j1) & 0x01010101u) << 4),
                         ((c3 >> 4) & 0x0f0f0f0fu) | (((q3 >> j1) & 0x01010101u) << 4));
            k_vstore4u_a(Wsh, sr * 9 + s1 * 2 + 1,
                         ((c4 >> 4) & 0x0f0f0f0fu) | (((q4 >> j1) & 0x01010101u) << 4),
                         ((c5 >> 4) & 0x0f0f0f0fu) | (((q5 >> j1) & 0x01010101u) << 4),
                         ((c6 >> 4) & 0x0f0f0f0fu) | (((q6 >> j1) & 0x01010101u) << 4),
                         ((c7 >> 4) & 0x0f0f0f0fu) | (((q7 >> j1) & 0x01010101u) << 4));
            {
                unsigned int sm0 = ags_moe_q5kpk_sm_tl(h1, h2, h3, j0);
                unsigned int sm1 = ags_moe_q5kpk_sm_tl(h1, h2, h3, j1);
                Wsa[s0 * 128 + sr] = df * (float)(sm0 & 255u);
                Wsm[s0 * 128 + sr] = dmf * (float)(sm0 >> 8);
                Wsa[s1 * 128 + sr] = df * (float)(sm1 & 255u);
                Wsm[s1 * 128 + sr] = dmf * (float)(sm1 >> 8);
            }
            if (lid < 64) {
                int t = lid >> 1;
                int half = lid & 1;
                int xrow = s_xrow[t];
                int xb = xrow * subn + (kc >> 5) + 2 * half;
                unsigned int x0;
                unsigned int x1;
                unsigned int x2;
                unsigned int x3;
                unsigned int x4;
                unsigned int x5;
                unsigned int x6;
                unsigned int x7;
                unsigned int x8;
                unsigned int x9;
                unsigned int x10;
                unsigned int x11;
                unsigned int x12;
                unsigned int x13;
                unsigned int x14;
                unsigned int x15;
                int xu4 = ((xrow * K + kc) >> 4) + half * 4;
                k_vload4u_a(Xq, xu4, x0, x1, x2, x3);
                k_vload4u_a(Xq, xu4 + 1, x4, x5, x6, x7);
                k_vload4u_a(Xq, xu4 + 2, x8, x9, x10, x11);
                k_vload4u_a(Xq, xu4 + 3, x12, x13, x14, x15);
                k_vstore4u_a(Xsh, t * 9 + (2 * half) * 2, x0, x1, x2, x3);
                k_vstore4u_a(Xsh, t * 9 + (2 * half) * 2 + 1, x4, x5, x6, x7);
                k_vstore4u_a(Xsh, t * 9 + (2 * half + 1) * 2, x8, x9, x10, x11);
                k_vstore4u_a(Xsh, t * 9 + (2 * half + 1) * 2 + 1, x12, x13, x14, x15);
                Asc[(2 * half) * 32 + t] = Xs[xb];
                Axs[(2 * half) * 32 + t] = Xsum[xb];
                Asc[(2 * half + 1) * 32 + t] = Xs[xb + 1];
                Axs[(2 * half + 1) * 32 + t] = Xsum[xb + 1];
            }
            BARRIER();
            ACE_LOOP_UNROLL_N(1)
            for (int s = 0; s < 4; ++s) {
                int t0 = g8 * 4;
                unsigned int x00;
                unsigned int x01;
                unsigned int x02;
                unsigned int x03;
                unsigned int x04;
                unsigned int x05;
                unsigned int x06;
                unsigned int x07;
                unsigned int x10;
                unsigned int x11;
                unsigned int x12;
                unsigned int x13;
                unsigned int x14;
                unsigned int x15;
                unsigned int x16;
                unsigned int x17;
                unsigned int x20;
                unsigned int x21;
                unsigned int x22;
                unsigned int x23;
                unsigned int x24;
                unsigned int x25;
                unsigned int x26;
                unsigned int x27;
                unsigned int x30;
                unsigned int x31;
                unsigned int x32;
                unsigned int x33;
                unsigned int x34;
                unsigned int x35;
                unsigned int x36;
                unsigned int x37;
                k_vload4u_a(Xsh, (t0 + 0) * 9 + s * 2, x00, x01, x02, x03);
                k_vload4u_a(Xsh, (t0 + 0) * 9 + s * 2 + 1, x04, x05, x06, x07);
                k_vload4u_a(Xsh, (t0 + 1) * 9 + s * 2, x10, x11, x12, x13);
                k_vload4u_a(Xsh, (t0 + 1) * 9 + s * 2 + 1, x14, x15, x16, x17);
                k_vload4u_a(Xsh, (t0 + 2) * 9 + s * 2, x20, x21, x22, x23);
                k_vload4u_a(Xsh, (t0 + 2) * 9 + s * 2 + 1, x24, x25, x26, x27);
                k_vload4u_a(Xsh, (t0 + 3) * 9 + s * 2, x30, x31, x32, x33);
                k_vload4u_a(Xsh, (t0 + 3) * 9 + s * 2 + 1, x34, x35, x36, x37);
                float sx0 = Asc[s * 32 + t0 + 0];
                float xs0 = Axs[s * 32 + t0 + 0];
                float sx1 = Asc[s * 32 + t0 + 1];
                float xs1 = Axs[s * 32 + t0 + 1];
                float sx2 = Asc[s * 32 + t0 + 2];
                float xs2 = Axs[s * 32 + t0 + 2];
                float sx3 = Asc[s * 32 + t0 + 3];
                float xs3 = Axs[s * 32 + t0 + 3];
                {
                    int row = lane + 0;
                    unsigned int w0;
                    unsigned int w1;
                    unsigned int w2;
                    unsigned int w3;
                    unsigned int w4;
                    unsigned int w5;
                    unsigned int w6;
                    unsigned int w7;
                    k_vload4u_a(Wsh, row * 9 + s * 2, w0, w1, w2, w3);
                    k_vload4u_a(Wsh, row * 9 + s * 2 + 1, w4, w5, w6, w7);
                    float wa = Wsa[s * 128 + row];
                    float wm = Wsm[s * 128 + row];
                    a0[0] = k_fma(sx0, k_fma(wa, (float)(k_dot4_i8(x00, w0, k_dot4_i8(x01, w1, k_dot4_i8(x02, w2, k_dot4_i8(x03, w3, k_dot4_i8(x04, w4, k_dot4_i8(x05, w5, k_dot4_i8(x06, w6, k_dot4_i8(x07, w7, 0))))))))), -wm * xs0), a0[0]);
                    a0[1] = k_fma(sx1, k_fma(wa, (float)(k_dot4_i8(x10, w0, k_dot4_i8(x11, w1, k_dot4_i8(x12, w2, k_dot4_i8(x13, w3, k_dot4_i8(x14, w4, k_dot4_i8(x15, w5, k_dot4_i8(x16, w6, k_dot4_i8(x17, w7, 0))))))))), -wm * xs1), a0[1]);
                    a0[2] = k_fma(sx2, k_fma(wa, (float)(k_dot4_i8(x20, w0, k_dot4_i8(x21, w1, k_dot4_i8(x22, w2, k_dot4_i8(x23, w3, k_dot4_i8(x24, w4, k_dot4_i8(x25, w5, k_dot4_i8(x26, w6, k_dot4_i8(x27, w7, 0))))))))), -wm * xs2), a0[2]);
                    a0[3] = k_fma(sx3, k_fma(wa, (float)(k_dot4_i8(x30, w0, k_dot4_i8(x31, w1, k_dot4_i8(x32, w2, k_dot4_i8(x33, w3, k_dot4_i8(x34, w4, k_dot4_i8(x35, w5, k_dot4_i8(x36, w6, k_dot4_i8(x37, w7, 0))))))))), -wm * xs3), a0[3]);
                }
                {
                    int row = lane + 32;
                    unsigned int w0;
                    unsigned int w1;
                    unsigned int w2;
                    unsigned int w3;
                    unsigned int w4;
                    unsigned int w5;
                    unsigned int w6;
                    unsigned int w7;
                    k_vload4u_a(Wsh, row * 9 + s * 2, w0, w1, w2, w3);
                    k_vload4u_a(Wsh, row * 9 + s * 2 + 1, w4, w5, w6, w7);
                    float wa = Wsa[s * 128 + row];
                    float wm = Wsm[s * 128 + row];
                    a1[0] = k_fma(sx0, k_fma(wa, (float)(k_dot4_i8(x00, w0, k_dot4_i8(x01, w1, k_dot4_i8(x02, w2, k_dot4_i8(x03, w3, k_dot4_i8(x04, w4, k_dot4_i8(x05, w5, k_dot4_i8(x06, w6, k_dot4_i8(x07, w7, 0))))))))), -wm * xs0), a1[0]);
                    a1[1] = k_fma(sx1, k_fma(wa, (float)(k_dot4_i8(x10, w0, k_dot4_i8(x11, w1, k_dot4_i8(x12, w2, k_dot4_i8(x13, w3, k_dot4_i8(x14, w4, k_dot4_i8(x15, w5, k_dot4_i8(x16, w6, k_dot4_i8(x17, w7, 0))))))))), -wm * xs1), a1[1]);
                    a1[2] = k_fma(sx2, k_fma(wa, (float)(k_dot4_i8(x20, w0, k_dot4_i8(x21, w1, k_dot4_i8(x22, w2, k_dot4_i8(x23, w3, k_dot4_i8(x24, w4, k_dot4_i8(x25, w5, k_dot4_i8(x26, w6, k_dot4_i8(x27, w7, 0))))))))), -wm * xs2), a1[2]);
                    a1[3] = k_fma(sx3, k_fma(wa, (float)(k_dot4_i8(x30, w0, k_dot4_i8(x31, w1, k_dot4_i8(x32, w2, k_dot4_i8(x33, w3, k_dot4_i8(x34, w4, k_dot4_i8(x35, w5, k_dot4_i8(x36, w6, k_dot4_i8(x37, w7, 0))))))))), -wm * xs3), a1[3]);
                }
                {
                    int row = lane + 64;
                    unsigned int w0;
                    unsigned int w1;
                    unsigned int w2;
                    unsigned int w3;
                    unsigned int w4;
                    unsigned int w5;
                    unsigned int w6;
                    unsigned int w7;
                    k_vload4u_a(Wsh, row * 9 + s * 2, w0, w1, w2, w3);
                    k_vload4u_a(Wsh, row * 9 + s * 2 + 1, w4, w5, w6, w7);
                    float wa = Wsa[s * 128 + row];
                    float wm = Wsm[s * 128 + row];
                    a2[0] = k_fma(sx0, k_fma(wa, (float)(k_dot4_i8(x00, w0, k_dot4_i8(x01, w1, k_dot4_i8(x02, w2, k_dot4_i8(x03, w3, k_dot4_i8(x04, w4, k_dot4_i8(x05, w5, k_dot4_i8(x06, w6, k_dot4_i8(x07, w7, 0))))))))), -wm * xs0), a2[0]);
                    a2[1] = k_fma(sx1, k_fma(wa, (float)(k_dot4_i8(x10, w0, k_dot4_i8(x11, w1, k_dot4_i8(x12, w2, k_dot4_i8(x13, w3, k_dot4_i8(x14, w4, k_dot4_i8(x15, w5, k_dot4_i8(x16, w6, k_dot4_i8(x17, w7, 0))))))))), -wm * xs1), a2[1]);
                    a2[2] = k_fma(sx2, k_fma(wa, (float)(k_dot4_i8(x20, w0, k_dot4_i8(x21, w1, k_dot4_i8(x22, w2, k_dot4_i8(x23, w3, k_dot4_i8(x24, w4, k_dot4_i8(x25, w5, k_dot4_i8(x26, w6, k_dot4_i8(x27, w7, 0))))))))), -wm * xs2), a2[2]);
                    a2[3] = k_fma(sx3, k_fma(wa, (float)(k_dot4_i8(x30, w0, k_dot4_i8(x31, w1, k_dot4_i8(x32, w2, k_dot4_i8(x33, w3, k_dot4_i8(x34, w4, k_dot4_i8(x35, w5, k_dot4_i8(x36, w6, k_dot4_i8(x37, w7, 0))))))))), -wm * xs3), a2[3]);
                }
                {
                    int row = lane + 96;
                    unsigned int w0;
                    unsigned int w1;
                    unsigned int w2;
                    unsigned int w3;
                    unsigned int w4;
                    unsigned int w5;
                    unsigned int w6;
                    unsigned int w7;
                    k_vload4u_a(Wsh, row * 9 + s * 2, w0, w1, w2, w3);
                    k_vload4u_a(Wsh, row * 9 + s * 2 + 1, w4, w5, w6, w7);
                    float wa = Wsa[s * 128 + row];
                    float wm = Wsm[s * 128 + row];
                    a3[0] = k_fma(sx0, k_fma(wa, (float)(k_dot4_i8(x00, w0, k_dot4_i8(x01, w1, k_dot4_i8(x02, w2, k_dot4_i8(x03, w3, k_dot4_i8(x04, w4, k_dot4_i8(x05, w5, k_dot4_i8(x06, w6, k_dot4_i8(x07, w7, 0))))))))), -wm * xs0), a3[0]);
                    a3[1] = k_fma(sx1, k_fma(wa, (float)(k_dot4_i8(x10, w0, k_dot4_i8(x11, w1, k_dot4_i8(x12, w2, k_dot4_i8(x13, w3, k_dot4_i8(x14, w4, k_dot4_i8(x15, w5, k_dot4_i8(x16, w6, k_dot4_i8(x17, w7, 0))))))))), -wm * xs1), a3[1]);
                    a3[2] = k_fma(sx2, k_fma(wa, (float)(k_dot4_i8(x20, w0, k_dot4_i8(x21, w1, k_dot4_i8(x22, w2, k_dot4_i8(x23, w3, k_dot4_i8(x24, w4, k_dot4_i8(x25, w5, k_dot4_i8(x26, w6, k_dot4_i8(x27, w7, 0))))))))), -wm * xs2), a3[2]);
                    a3[3] = k_fma(sx3, k_fma(wa, (float)(k_dot4_i8(x30, w0, k_dot4_i8(x31, w1, k_dot4_i8(x32, w2, k_dot4_i8(x33, w3, k_dot4_i8(x34, w4, k_dot4_i8(x35, w5, k_dot4_i8(x36, w6, k_dot4_i8(x37, w7, 0))))))))), -wm * xs3), a3[3]);
                }
            }            BARRIER();
        }

        ACE_LOOP_UNROLL
        for (int q = 0; q < 4; ++q) {
            int t = g8 * 4 + q;
            int p = s_pair[t];
            if (p >= 0) {
                int fa = n0 + lane;
                int fb = fa + 32;
                int o = p * 2 * N;
                Out[o + fa] = k_from_float(a0[q]);
                Out[o + N + fa] = k_from_float(a2[q]);
                Out[o + fb] = k_from_float(a1[q]);
                Out[o + N + fb] = k_from_float(a3[q]);
            }
        }
        BARRIER();
    }
}

)

ACE_KERNEL(ags_moe_gu_iq4xs_tl,
unsigned int ags_moe_iqpk_ld4_tl(unsigned char* W, int off) {
    return ((const unsigned int*)W)[off >> 2];
}
void ags_moe_gu_iq4xs_tl(
    int M, int K, int N, int top_k, int fmt, int has_pair,
    unsigned int* Xq, float* Xs, float* Xsum,
    unsigned char* W0, unsigned char* W1, ACE_T* Out,
    int e_begin, int e_end, int e_shift, int* group_buf) {
    ACE_SHARED(unsigned int, Wsh, 4608);
    ACE_SHARED(unsigned int, Xsh, 1152);
    ACE_SHARED(float, Wsa, 512);
    ACE_SHARED(float, Wsm, 512);
    ACE_SHARED(float, Asc, 128);
    ACE_SHARED(float, Axs, 128);
    ACE_SHARED(int, s_pair, 32);
    ACE_SHARED(int, s_xrow, 32);
    int lid = LID;
    int bid = GID / BSIZE;
    int ngrp = N >> 6;
    int max_tiles = group_buf[131584];
    int tile_id = bid / ngrp;
    int ng = bid - tile_id * ngrp;
    if (tile_id >= max_tiles) return;
    int desc = group_buf[131600 + tile_id];
    int g = desc >> 16;
    int lt = desc & 65535;
    int ne = e_end - e_begin;
    if (g >= ne) return;
    int e = e_begin + g;
    int start = group_buf[g];
    int end_g = group_buf[g + 1];
    int base0 = start + lt * 32;
    int end = base0 + 32;
    if (end > end_g) end = end_g;
    if (base0 >= end) return;
    int n0 = ng * 64;
    int lane = lid & 31;
    int g8 = lid >> 5;
    int sr = lid >> 1;
    int sj = lid & 1;
    int subn = K >> 5;
    int nb = K >> 8;
    int nf = n0 + sr;
    int use_up = 0;
    if (sr >= 64) {
        nf = n0 + (sr - 64);
        use_up = 1;
    }
    ACE_SHARED(int, iqtab, 16);
    if (lid == 0) {
        iqtab[0] = -127; iqtab[1] = -104; iqtab[2] = -83; iqtab[3] = -65;
        iqtab[4] = -49; iqtab[5] = -35; iqtab[6] = -22; iqtab[7] = -10;
        iqtab[8] = 1; iqtab[9] = 13; iqtab[10] = 25; iqtab[11] = 38;
        iqtab[12] = 53; iqtab[13] = 69; iqtab[14] = 89; iqtab[15] = 113;
    }
    int row_b0 = ((e - e_shift) * N + nf) * nb * 136 + 0;
    int nk2 = K >> 7;
    for (int base = base0; base < end; base += 32) {
        if (lid < 32) {
            int pos = base + lid;
            int p = -1;
            int xr = 0;
            if (pos < end) {
                p = group_buf[260 + pos];
                xr = p / top_k;
            } else {
                xr = group_buf[260 + start] / top_k;
            }
            s_pair[lid] = p;
            s_xrow[lid] = xr;
        }
        BARRIER();
        float a0[4];
        float a1[4];
        float a2[4];
        float a3[4];
        ACE_LOOP_UNROLL
        for (int q = 0; q < 4; ++q) {
            a0[q] = 0.0f;
            a1[q] = 0.0f;
            a2[q] = 0.0f;
            a3[q] = 0.0f;
        }
        ACE_LOOP_UNROLL_N(1)
        for (int ki2 = 0; ki2 < nk2; ++ki2) {
            int kc = ki2 * 128;
            int jb = (kc >> 5) & 6;
            int j0 = jb + 2 * sj;
            int j1 = j0 + 1;
            int s0 = 2 * sj;
            int s1 = s0 + 1;
            int bo = row_b0 + (kc >> 8) * 136;
            unsigned int hd;
            unsigned int scb;
            unsigned int v0;
            unsigned int v1;
            unsigned int v2;
            unsigned int v3;
            unsigned int u0;
            unsigned int u1;
            unsigned int u2;
            unsigned int u3;
            if (use_up == 0) {
                hd = ags_moe_iqpk_ld4_tl(W0, bo);
                scb = ags_moe_iqpk_ld4_tl(W0, bo + 4);
                v0 = ags_moe_iqpk_ld4_tl(W0, bo + 8 + j0 * 16);
                v1 = ags_moe_iqpk_ld4_tl(W0, bo + 12 + j0 * 16);
                v2 = ags_moe_iqpk_ld4_tl(W0, bo + 16 + j0 * 16);
                v3 = ags_moe_iqpk_ld4_tl(W0, bo + 20 + j0 * 16);
                u0 = ags_moe_iqpk_ld4_tl(W0, bo + 8 + j1 * 16);
                u1 = ags_moe_iqpk_ld4_tl(W0, bo + 12 + j1 * 16);
                u2 = ags_moe_iqpk_ld4_tl(W0, bo + 16 + j1 * 16);
                u3 = ags_moe_iqpk_ld4_tl(W0, bo + 20 + j1 * 16);
            } else {
                hd = ags_moe_iqpk_ld4_tl(W1, bo);
                scb = ags_moe_iqpk_ld4_tl(W1, bo + 4);
                v0 = ags_moe_iqpk_ld4_tl(W1, bo + 8 + j0 * 16);
                v1 = ags_moe_iqpk_ld4_tl(W1, bo + 12 + j0 * 16);
                v2 = ags_moe_iqpk_ld4_tl(W1, bo + 16 + j0 * 16);
                v3 = ags_moe_iqpk_ld4_tl(W1, bo + 20 + j0 * 16);
                u0 = ags_moe_iqpk_ld4_tl(W1, bo + 8 + j1 * 16);
                u1 = ags_moe_iqpk_ld4_tl(W1, bo + 12 + j1 * 16);
                u2 = ags_moe_iqpk_ld4_tl(W1, bo + 16 + j1 * 16);
                u3 = ags_moe_iqpk_ld4_tl(W1, bo + 20 + j1 * 16);
            }
            float df = k_f16_to_f32((unsigned short)(hd & 0xFFFFu));
            int sh0 = (int)(hd >> 16);
            int sb0 = (int)((scb >> ((j0 & 1) * 4 + (j0 >> 1) * 8)) & 15u) | (((sh0 >> (2 * j0)) & 3) << 4);
            int sb1 = (int)((scb >> ((j1 & 1) * 4 + (j1 >> 1) * 8)) & 15u) | (((sh0 >> (2 * j1)) & 3) << 4);
            k_vstore4u_a(Wsh, sr * 9 + s0 * 2,
                         (((((unsigned int)iqtab[(v0 >> 0) & 15u]) & 255u) << 0) | ((((unsigned int)iqtab[(v0 >> 8) & 15u]) & 255u) << 8) | ((((unsigned int)iqtab[(v0 >> 16) & 15u]) & 255u) << 16) | ((((unsigned int)iqtab[(v0 >> 24) & 15u]) & 255u) << 24)),
                         (((((unsigned int)iqtab[(v1 >> 0) & 15u]) & 255u) << 0) | ((((unsigned int)iqtab[(v1 >> 8) & 15u]) & 255u) << 8) | ((((unsigned int)iqtab[(v1 >> 16) & 15u]) & 255u) << 16) | ((((unsigned int)iqtab[(v1 >> 24) & 15u]) & 255u) << 24)),
                         (((((unsigned int)iqtab[(v2 >> 0) & 15u]) & 255u) << 0) | ((((unsigned int)iqtab[(v2 >> 8) & 15u]) & 255u) << 8) | ((((unsigned int)iqtab[(v2 >> 16) & 15u]) & 255u) << 16) | ((((unsigned int)iqtab[(v2 >> 24) & 15u]) & 255u) << 24)),
                         (((((unsigned int)iqtab[(v3 >> 0) & 15u]) & 255u) << 0) | ((((unsigned int)iqtab[(v3 >> 8) & 15u]) & 255u) << 8) | ((((unsigned int)iqtab[(v3 >> 16) & 15u]) & 255u) << 16) | ((((unsigned int)iqtab[(v3 >> 24) & 15u]) & 255u) << 24)));
            k_vstore4u_a(Wsh, sr * 9 + s0 * 2 + 1,
                         (((((unsigned int)iqtab[(v0 >> 4) & 15u]) & 255u) << 0) | ((((unsigned int)iqtab[(v0 >> 12) & 15u]) & 255u) << 8) | ((((unsigned int)iqtab[(v0 >> 20) & 15u]) & 255u) << 16) | ((((unsigned int)iqtab[(v0 >> 28) & 15u]) & 255u) << 24)),
                         (((((unsigned int)iqtab[(v1 >> 4) & 15u]) & 255u) << 0) | ((((unsigned int)iqtab[(v1 >> 12) & 15u]) & 255u) << 8) | ((((unsigned int)iqtab[(v1 >> 20) & 15u]) & 255u) << 16) | ((((unsigned int)iqtab[(v1 >> 28) & 15u]) & 255u) << 24)),
                         (((((unsigned int)iqtab[(v2 >> 4) & 15u]) & 255u) << 0) | ((((unsigned int)iqtab[(v2 >> 12) & 15u]) & 255u) << 8) | ((((unsigned int)iqtab[(v2 >> 20) & 15u]) & 255u) << 16) | ((((unsigned int)iqtab[(v2 >> 28) & 15u]) & 255u) << 24)),
                         (((((unsigned int)iqtab[(v3 >> 4) & 15u]) & 255u) << 0) | ((((unsigned int)iqtab[(v3 >> 12) & 15u]) & 255u) << 8) | ((((unsigned int)iqtab[(v3 >> 20) & 15u]) & 255u) << 16) | ((((unsigned int)iqtab[(v3 >> 28) & 15u]) & 255u) << 24)));
            k_vstore4u_a(Wsh, sr * 9 + s1 * 2,
                         (((((unsigned int)iqtab[(u0 >> 0) & 15u]) & 255u) << 0) | ((((unsigned int)iqtab[(u0 >> 8) & 15u]) & 255u) << 8) | ((((unsigned int)iqtab[(u0 >> 16) & 15u]) & 255u) << 16) | ((((unsigned int)iqtab[(u0 >> 24) & 15u]) & 255u) << 24)),
                         (((((unsigned int)iqtab[(u1 >> 0) & 15u]) & 255u) << 0) | ((((unsigned int)iqtab[(u1 >> 8) & 15u]) & 255u) << 8) | ((((unsigned int)iqtab[(u1 >> 16) & 15u]) & 255u) << 16) | ((((unsigned int)iqtab[(u1 >> 24) & 15u]) & 255u) << 24)),
                         (((((unsigned int)iqtab[(u2 >> 0) & 15u]) & 255u) << 0) | ((((unsigned int)iqtab[(u2 >> 8) & 15u]) & 255u) << 8) | ((((unsigned int)iqtab[(u2 >> 16) & 15u]) & 255u) << 16) | ((((unsigned int)iqtab[(u2 >> 24) & 15u]) & 255u) << 24)),
                         (((((unsigned int)iqtab[(u3 >> 0) & 15u]) & 255u) << 0) | ((((unsigned int)iqtab[(u3 >> 8) & 15u]) & 255u) << 8) | ((((unsigned int)iqtab[(u3 >> 16) & 15u]) & 255u) << 16) | ((((unsigned int)iqtab[(u3 >> 24) & 15u]) & 255u) << 24)));
            k_vstore4u_a(Wsh, sr * 9 + s1 * 2 + 1,
                         (((((unsigned int)iqtab[(u0 >> 4) & 15u]) & 255u) << 0) | ((((unsigned int)iqtab[(u0 >> 12) & 15u]) & 255u) << 8) | ((((unsigned int)iqtab[(u0 >> 20) & 15u]) & 255u) << 16) | ((((unsigned int)iqtab[(u0 >> 28) & 15u]) & 255u) << 24)),
                         (((((unsigned int)iqtab[(u1 >> 4) & 15u]) & 255u) << 0) | ((((unsigned int)iqtab[(u1 >> 12) & 15u]) & 255u) << 8) | ((((unsigned int)iqtab[(u1 >> 20) & 15u]) & 255u) << 16) | ((((unsigned int)iqtab[(u1 >> 28) & 15u]) & 255u) << 24)),
                         (((((unsigned int)iqtab[(u2 >> 4) & 15u]) & 255u) << 0) | ((((unsigned int)iqtab[(u2 >> 12) & 15u]) & 255u) << 8) | ((((unsigned int)iqtab[(u2 >> 20) & 15u]) & 255u) << 16) | ((((unsigned int)iqtab[(u2 >> 28) & 15u]) & 255u) << 24)),
                         (((((unsigned int)iqtab[(u3 >> 4) & 15u]) & 255u) << 0) | ((((unsigned int)iqtab[(u3 >> 12) & 15u]) & 255u) << 8) | ((((unsigned int)iqtab[(u3 >> 20) & 15u]) & 255u) << 16) | ((((unsigned int)iqtab[(u3 >> 28) & 15u]) & 255u) << 24)));
            Wsa[s0 * 128 + sr] = df * (float)(sb0 - 32);
            Wsm[s0 * 128 + sr] = 0.0f;
            Wsa[s1 * 128 + sr] = df * (float)(sb1 - 32);
            Wsm[s1 * 128 + sr] = 0.0f;
            if (lid < 64) {
                int t = lid >> 1;
                int half = lid & 1;
                int xrow = s_xrow[t];
                int xb = xrow * subn + (kc >> 5) + 2 * half;
                unsigned int x0;
                unsigned int x1;
                unsigned int x2;
                unsigned int x3;
                unsigned int x4;
                unsigned int x5;
                unsigned int x6;
                unsigned int x7;
                unsigned int x8;
                unsigned int x9;
                unsigned int x10;
                unsigned int x11;
                unsigned int x12;
                unsigned int x13;
                unsigned int x14;
                unsigned int x15;
                int xu4 = ((xrow * K + kc) >> 4) + half * 4;
                k_vload4u_a(Xq, xu4, x0, x1, x2, x3);
                k_vload4u_a(Xq, xu4 + 1, x4, x5, x6, x7);
                k_vload4u_a(Xq, xu4 + 2, x8, x9, x10, x11);
                k_vload4u_a(Xq, xu4 + 3, x12, x13, x14, x15);
                k_vstore4u_a(Xsh, t * 9 + (2 * half) * 2, x0, x1, x2, x3);
                k_vstore4u_a(Xsh, t * 9 + (2 * half) * 2 + 1, x4, x5, x6, x7);
                k_vstore4u_a(Xsh, t * 9 + (2 * half + 1) * 2, x8, x9, x10, x11);
                k_vstore4u_a(Xsh, t * 9 + (2 * half + 1) * 2 + 1, x12, x13, x14, x15);
                Asc[(2 * half) * 32 + t] = Xs[xb];
                Axs[(2 * half) * 32 + t] = Xsum[xb];
                Asc[(2 * half + 1) * 32 + t] = Xs[xb + 1];
                Axs[(2 * half + 1) * 32 + t] = Xsum[xb + 1];
            }
            BARRIER();
            ACE_LOOP_UNROLL_N(1)
            for (int s = 0; s < 4; ++s) {
                int t0 = g8 * 4;
                unsigned int x00;
                unsigned int x01;
                unsigned int x02;
                unsigned int x03;
                unsigned int x04;
                unsigned int x05;
                unsigned int x06;
                unsigned int x07;
                unsigned int x10;
                unsigned int x11;
                unsigned int x12;
                unsigned int x13;
                unsigned int x14;
                unsigned int x15;
                unsigned int x16;
                unsigned int x17;
                unsigned int x20;
                unsigned int x21;
                unsigned int x22;
                unsigned int x23;
                unsigned int x24;
                unsigned int x25;
                unsigned int x26;
                unsigned int x27;
                unsigned int x30;
                unsigned int x31;
                unsigned int x32;
                unsigned int x33;
                unsigned int x34;
                unsigned int x35;
                unsigned int x36;
                unsigned int x37;
                k_vload4u_a(Xsh, (t0 + 0) * 9 + s * 2, x00, x01, x02, x03);
                k_vload4u_a(Xsh, (t0 + 0) * 9 + s * 2 + 1, x04, x05, x06, x07);
                k_vload4u_a(Xsh, (t0 + 1) * 9 + s * 2, x10, x11, x12, x13);
                k_vload4u_a(Xsh, (t0 + 1) * 9 + s * 2 + 1, x14, x15, x16, x17);
                k_vload4u_a(Xsh, (t0 + 2) * 9 + s * 2, x20, x21, x22, x23);
                k_vload4u_a(Xsh, (t0 + 2) * 9 + s * 2 + 1, x24, x25, x26, x27);
                k_vload4u_a(Xsh, (t0 + 3) * 9 + s * 2, x30, x31, x32, x33);
                k_vload4u_a(Xsh, (t0 + 3) * 9 + s * 2 + 1, x34, x35, x36, x37);
                float sx0 = Asc[s * 32 + t0 + 0];
                float xs0 = Axs[s * 32 + t0 + 0];
                float sx1 = Asc[s * 32 + t0 + 1];
                float xs1 = Axs[s * 32 + t0 + 1];
                float sx2 = Asc[s * 32 + t0 + 2];
                float xs2 = Axs[s * 32 + t0 + 2];
                float sx3 = Asc[s * 32 + t0 + 3];
                float xs3 = Axs[s * 32 + t0 + 3];
                {
                    int row = lane + 0;
                    unsigned int w0;
                    unsigned int w1;
                    unsigned int w2;
                    unsigned int w3;
                    unsigned int w4;
                    unsigned int w5;
                    unsigned int w6;
                    unsigned int w7;
                    k_vload4u_a(Wsh, row * 9 + s * 2, w0, w1, w2, w3);
                    k_vload4u_a(Wsh, row * 9 + s * 2 + 1, w4, w5, w6, w7);
                    float wa = Wsa[s * 128 + row];
                    float wm = Wsm[s * 128 + row];
                    a0[0] = k_fma(sx0, k_fma(wa, (float)(k_dot4_i8(x00, w0, k_dot4_i8(x01, w1, k_dot4_i8(x02, w2, k_dot4_i8(x03, w3, k_dot4_i8(x04, w4, k_dot4_i8(x05, w5, k_dot4_i8(x06, w6, k_dot4_i8(x07, w7, 0))))))))), -wm * xs0), a0[0]);
                    a0[1] = k_fma(sx1, k_fma(wa, (float)(k_dot4_i8(x10, w0, k_dot4_i8(x11, w1, k_dot4_i8(x12, w2, k_dot4_i8(x13, w3, k_dot4_i8(x14, w4, k_dot4_i8(x15, w5, k_dot4_i8(x16, w6, k_dot4_i8(x17, w7, 0))))))))), -wm * xs1), a0[1]);
                    a0[2] = k_fma(sx2, k_fma(wa, (float)(k_dot4_i8(x20, w0, k_dot4_i8(x21, w1, k_dot4_i8(x22, w2, k_dot4_i8(x23, w3, k_dot4_i8(x24, w4, k_dot4_i8(x25, w5, k_dot4_i8(x26, w6, k_dot4_i8(x27, w7, 0))))))))), -wm * xs2), a0[2]);
                    a0[3] = k_fma(sx3, k_fma(wa, (float)(k_dot4_i8(x30, w0, k_dot4_i8(x31, w1, k_dot4_i8(x32, w2, k_dot4_i8(x33, w3, k_dot4_i8(x34, w4, k_dot4_i8(x35, w5, k_dot4_i8(x36, w6, k_dot4_i8(x37, w7, 0))))))))), -wm * xs3), a0[3]);
                }
                {
                    int row = lane + 32;
                    unsigned int w0;
                    unsigned int w1;
                    unsigned int w2;
                    unsigned int w3;
                    unsigned int w4;
                    unsigned int w5;
                    unsigned int w6;
                    unsigned int w7;
                    k_vload4u_a(Wsh, row * 9 + s * 2, w0, w1, w2, w3);
                    k_vload4u_a(Wsh, row * 9 + s * 2 + 1, w4, w5, w6, w7);
                    float wa = Wsa[s * 128 + row];
                    float wm = Wsm[s * 128 + row];
                    a1[0] = k_fma(sx0, k_fma(wa, (float)(k_dot4_i8(x00, w0, k_dot4_i8(x01, w1, k_dot4_i8(x02, w2, k_dot4_i8(x03, w3, k_dot4_i8(x04, w4, k_dot4_i8(x05, w5, k_dot4_i8(x06, w6, k_dot4_i8(x07, w7, 0))))))))), -wm * xs0), a1[0]);
                    a1[1] = k_fma(sx1, k_fma(wa, (float)(k_dot4_i8(x10, w0, k_dot4_i8(x11, w1, k_dot4_i8(x12, w2, k_dot4_i8(x13, w3, k_dot4_i8(x14, w4, k_dot4_i8(x15, w5, k_dot4_i8(x16, w6, k_dot4_i8(x17, w7, 0))))))))), -wm * xs1), a1[1]);
                    a1[2] = k_fma(sx2, k_fma(wa, (float)(k_dot4_i8(x20, w0, k_dot4_i8(x21, w1, k_dot4_i8(x22, w2, k_dot4_i8(x23, w3, k_dot4_i8(x24, w4, k_dot4_i8(x25, w5, k_dot4_i8(x26, w6, k_dot4_i8(x27, w7, 0))))))))), -wm * xs2), a1[2]);
                    a1[3] = k_fma(sx3, k_fma(wa, (float)(k_dot4_i8(x30, w0, k_dot4_i8(x31, w1, k_dot4_i8(x32, w2, k_dot4_i8(x33, w3, k_dot4_i8(x34, w4, k_dot4_i8(x35, w5, k_dot4_i8(x36, w6, k_dot4_i8(x37, w7, 0))))))))), -wm * xs3), a1[3]);
                }
                {
                    int row = lane + 64;
                    unsigned int w0;
                    unsigned int w1;
                    unsigned int w2;
                    unsigned int w3;
                    unsigned int w4;
                    unsigned int w5;
                    unsigned int w6;
                    unsigned int w7;
                    k_vload4u_a(Wsh, row * 9 + s * 2, w0, w1, w2, w3);
                    k_vload4u_a(Wsh, row * 9 + s * 2 + 1, w4, w5, w6, w7);
                    float wa = Wsa[s * 128 + row];
                    float wm = Wsm[s * 128 + row];
                    a2[0] = k_fma(sx0, k_fma(wa, (float)(k_dot4_i8(x00, w0, k_dot4_i8(x01, w1, k_dot4_i8(x02, w2, k_dot4_i8(x03, w3, k_dot4_i8(x04, w4, k_dot4_i8(x05, w5, k_dot4_i8(x06, w6, k_dot4_i8(x07, w7, 0))))))))), -wm * xs0), a2[0]);
                    a2[1] = k_fma(sx1, k_fma(wa, (float)(k_dot4_i8(x10, w0, k_dot4_i8(x11, w1, k_dot4_i8(x12, w2, k_dot4_i8(x13, w3, k_dot4_i8(x14, w4, k_dot4_i8(x15, w5, k_dot4_i8(x16, w6, k_dot4_i8(x17, w7, 0))))))))), -wm * xs1), a2[1]);
                    a2[2] = k_fma(sx2, k_fma(wa, (float)(k_dot4_i8(x20, w0, k_dot4_i8(x21, w1, k_dot4_i8(x22, w2, k_dot4_i8(x23, w3, k_dot4_i8(x24, w4, k_dot4_i8(x25, w5, k_dot4_i8(x26, w6, k_dot4_i8(x27, w7, 0))))))))), -wm * xs2), a2[2]);
                    a2[3] = k_fma(sx3, k_fma(wa, (float)(k_dot4_i8(x30, w0, k_dot4_i8(x31, w1, k_dot4_i8(x32, w2, k_dot4_i8(x33, w3, k_dot4_i8(x34, w4, k_dot4_i8(x35, w5, k_dot4_i8(x36, w6, k_dot4_i8(x37, w7, 0))))))))), -wm * xs3), a2[3]);
                }
                {
                    int row = lane + 96;
                    unsigned int w0;
                    unsigned int w1;
                    unsigned int w2;
                    unsigned int w3;
                    unsigned int w4;
                    unsigned int w5;
                    unsigned int w6;
                    unsigned int w7;
                    k_vload4u_a(Wsh, row * 9 + s * 2, w0, w1, w2, w3);
                    k_vload4u_a(Wsh, row * 9 + s * 2 + 1, w4, w5, w6, w7);
                    float wa = Wsa[s * 128 + row];
                    float wm = Wsm[s * 128 + row];
                    a3[0] = k_fma(sx0, k_fma(wa, (float)(k_dot4_i8(x00, w0, k_dot4_i8(x01, w1, k_dot4_i8(x02, w2, k_dot4_i8(x03, w3, k_dot4_i8(x04, w4, k_dot4_i8(x05, w5, k_dot4_i8(x06, w6, k_dot4_i8(x07, w7, 0))))))))), -wm * xs0), a3[0]);
                    a3[1] = k_fma(sx1, k_fma(wa, (float)(k_dot4_i8(x10, w0, k_dot4_i8(x11, w1, k_dot4_i8(x12, w2, k_dot4_i8(x13, w3, k_dot4_i8(x14, w4, k_dot4_i8(x15, w5, k_dot4_i8(x16, w6, k_dot4_i8(x17, w7, 0))))))))), -wm * xs1), a3[1]);
                    a3[2] = k_fma(sx2, k_fma(wa, (float)(k_dot4_i8(x20, w0, k_dot4_i8(x21, w1, k_dot4_i8(x22, w2, k_dot4_i8(x23, w3, k_dot4_i8(x24, w4, k_dot4_i8(x25, w5, k_dot4_i8(x26, w6, k_dot4_i8(x27, w7, 0))))))))), -wm * xs2), a3[2]);
                    a3[3] = k_fma(sx3, k_fma(wa, (float)(k_dot4_i8(x30, w0, k_dot4_i8(x31, w1, k_dot4_i8(x32, w2, k_dot4_i8(x33, w3, k_dot4_i8(x34, w4, k_dot4_i8(x35, w5, k_dot4_i8(x36, w6, k_dot4_i8(x37, w7, 0))))))))), -wm * xs3), a3[3]);
                }
            }            BARRIER();
        }

        ACE_LOOP_UNROLL
        for (int q = 0; q < 4; ++q) {
            int t = g8 * 4 + q;
            int p = s_pair[t];
            if (p >= 0) {
                int fa = n0 + lane;
                int fb = fa + 32;
                int o = p * 2 * N;
                Out[o + fa] = k_from_float(a0[q]);
                Out[o + N + fa] = k_from_float(a2[q]);
                Out[o + fb] = k_from_float(a1[q]);
                Out[o + N + fb] = k_from_float(a3[q]);
            }
        }
        BARRIER();
    }
}

)

ACE_KERNEL(ags_moe_dn_q5k_tl,
unsigned int ags_moe_dn_q5k_sm_tl(unsigned int h1, unsigned int h2, unsigned int h3, int j) {
    unsigned int sc = 0u;
    unsigned int mn = 0u;
    if (j < 4) {
        sc = (h1 >> (j * 8)) & 63u;
        mn = (h2 >> (j * 8)) & 63u;
    } else {
        int jj = j - 4;
        unsigned int a = (h3 >> (jj * 8)) & 255u;
        unsigned int b1 = (h1 >> (jj * 8)) & 255u;
        unsigned int b2 = (h2 >> (jj * 8)) & 255u;
        sc = (a & 15u) | ((b1 >> 6) << 4);
        mn = (a >> 4) | ((b2 >> 6) << 4);
    }
    return sc | (mn << 8);
}
void ags_moe_dn_q5k_tl(int M, int K, int N, int top_k, int fmt, int has_pair,
                        unsigned int* Xq, float* Xs, float* Xsum,
                        unsigned int* W0, unsigned int* W1, ACE_T* Out,
                        int e_begin, int e_end, int e_shift, int* group_buf) {
    ACE_SHARED(unsigned int, Wsh, 2560);
    ACE_SHARED(unsigned int, Xsh, 640);
    ACE_SHARED(float, Wsa, 256);
    ACE_SHARED(float, Wsm, 256);
    ACE_SHARED(float, Asc, 64);
    ACE_SHARED(float, Axs, 64);
    ACE_SHARED(int, s_pair, 32);
    ACE_SHARED(int, s_xrow, 32);

    int lid = LID;
    int bid = GID / BSIZE;
    int ngrp = N >> 7;
    int max_tiles = group_buf[131584];
    int tile_id = bid / ngrp;
    int ng = bid - tile_id * ngrp;
    if (tile_id >= max_tiles) return;
    int desc = group_buf[131600 + tile_id];
    int g = desc >> 16;
    int lt = desc & 65535;
    int ne = e_end - e_begin;
    if (g >= ne) return;
    int e = e_begin + g;
    int start = group_buf[g];
    int end_g = group_buf[g + 1];
    int base0 = start + lt * 32;
    int end = base0 + 32;
    if (end > end_g) end = end_g;
    if (base0 >= end) return;

    int n0 = ng * 128;
    int lane = lid & 31;
    int g8 = lid >> 5;
    int sr = lid >> 1;
    int sj = lid & 1;
    int subn = K >> 5;
    int nb = K >> 8;
    int nf = n0 + sr;
    int wrow_u4 = ((e - e_shift) * N + nf) * nb * 11;
    int nk = K >> 6;

    for (int base = base0; base < end; base += 32) {
        if (lid < 32) {
            int pos = base + lid;
            int p = -1;
            int xr = 0;
            if (pos < end) {
                p = group_buf[260 + pos];
                xr = p;
            } else {
                xr = 0;
            }
            s_pair[lid] = p;
            s_xrow[lid] = xr;
        }
        BARRIER();

        float a0[4];
        float a1[4];
        float a2[4];
        float a3[4];
        ACE_LOOP_UNROLL
        for (int q = 0; q < 4; ++q) {
            a0[q] = 0.0f;
            a1[q] = 0.0f;
            a2[q] = 0.0f;
            a3[q] = 0.0f;
        }

        for (int ki = 0; ki <= nk; ++ki) {
            // Stage ki-th chunk (ki==0 prologue, ki>=1 after computing ki-1).
            if (ki < nk) {
                int kc = ki * 64;
                int uoff = wrow_u4 + ((kc >> 8) * 11);
                unsigned int h0;
                unsigned int h1;
                unsigned int h2;
                unsigned int h3;
                float d;
                float dm;
                k_vload4u_a(W0, uoff, h0, h1, h2, h3);
                k_f16x2_to_f32(h0, d, dm);
                int jfull = ((kc >> 5) & 6) + sj;
                unsigned int sm = ags_moe_dn_q5k_sm_tl(h1, h2, h3, jfull);
                unsigned int u0;
                unsigned int u1;
                unsigned int u2;
                unsigned int u3;
                unsigned int u4;
                unsigned int u5;
                unsigned int u6;
                unsigned int u7;
                k_vload4u_a(W0, uoff + 1, u0, u1, u2, u3);
                k_vload4u_a(W0, uoff + 2, u4, u5, u6, u7);
                int cu4 = uoff + 3 + 2 * ((kc >> 6) & 3);
                unsigned int v0;
                unsigned int v1;
                unsigned int v2;
                unsigned int v3;
                unsigned int v4;
                unsigned int v5;
                unsigned int v6;
                unsigned int v7;
                k_vload4u_a(W0, cu4, v0, v1, v2, v3);
                k_vload4u_a(W0, cu4 + 1, v4, v5, v6, v7);
                unsigned int vh[8];
                unsigned int vl[8];
                vh[0] = u0; vh[1] = u1; vh[2] = u2; vh[3] = u3;
                vh[4] = u4; vh[5] = u5; vh[6] = u6; vh[7] = u7;
                vl[0] = v0; vl[1] = v1; vl[2] = v2; vl[3] = v3;
                vl[4] = v4; vl[5] = v5; vl[6] = v6; vl[7] = v7;
                int sh = sj * 4;
                unsigned int w0;
                unsigned int w1;
                unsigned int w2;
                unsigned int w3;
                unsigned int w4;
                unsigned int w5;
                unsigned int w6;
                unsigned int w7;
                w0 = ((vl[0] >> sh) & 0x0f0f0f0fu) | (((vh[0] >> jfull) & 0x01010101u) << 4);
                w1 = ((vl[1] >> sh) & 0x0f0f0f0fu) | (((vh[1] >> jfull) & 0x01010101u) << 4);
                w2 = ((vl[2] >> sh) & 0x0f0f0f0fu) | (((vh[2] >> jfull) & 0x01010101u) << 4);
                w3 = ((vl[3] >> sh) & 0x0f0f0f0fu) | (((vh[3] >> jfull) & 0x01010101u) << 4);
                w4 = ((vl[4] >> sh) & 0x0f0f0f0fu) | (((vh[4] >> jfull) & 0x01010101u) << 4);
                w5 = ((vl[5] >> sh) & 0x0f0f0f0fu) | (((vh[5] >> jfull) & 0x01010101u) << 4);
                w6 = ((vl[6] >> sh) & 0x0f0f0f0fu) | (((vh[6] >> jfull) & 0x01010101u) << 4);
                w7 = ((vl[7] >> sh) & 0x0f0f0f0fu) | (((vh[7] >> jfull) & 0x01010101u) << 4);
                k_vstore4u_a(Wsh, sr * 5 + sj * 2, w0, w1, w2, w3);
                k_vstore4u_a(Wsh, sr * 5 + sj * 2 + 1, w4, w5, w6, w7);
                int wi = sj * 128 + sr;
                Wsa[wi] = d * (float)(sm & 255u);
                Wsm[wi] = dm * (float)(sm >> 8);
                if (lid < 64) {
                    int t = lid >> 1;
                    int xrow = s_xrow[t];
                    int xb = xrow * subn + (kc >> 5) + sj;
                    unsigned int x0;
                    unsigned int x1;
                    unsigned int x2;
                    unsigned int x3;
                    unsigned int x4;
                    unsigned int x5;
                    unsigned int x6;
                    unsigned int x7;
                    int xu4 = ((xrow * K + kc) >> 4) + sj * 2;
                    k_vload4u_a(Xq, xu4, x0, x1, x2, x3);
                    k_vload4u_a(Xq, xu4 + 1, x4, x5, x6, x7);
                    k_vstore4u_a(Xsh, t * 5 + sj * 2, x0, x1, x2, x3);
                    k_vstore4u_a(Xsh, t * 5 + sj * 2 + 1, x4, x5, x6, x7);
                    Asc[sj * 32 + t] = Xs[xb];
                    Axs[sj * 32 + t] = Xsum[xb];
                }
                BARRIER();
            }

            if (ki < nk) {
                ACE_LOOP_UNROLL_N(1)
                for (int sjc = 0; sjc < 2; ++sjc) {
                    int t0 = g8 * 4;
                    unsigned int x0[8];
                    unsigned int x1[8];
                    unsigned int x2[8];
                    unsigned int x3[8];
                    k_vload4u_a(Xsh, t0 * 5 + sjc * 2, x0[0], x0[1], x0[2], x0[3]);
                    k_vload4u_a(Xsh, t0 * 5 + sjc * 2 + 1, x0[4], x0[5], x0[6], x0[7]);
                    k_vload4u_a(Xsh, (t0 + 1) * 5 + sjc * 2, x1[0], x1[1], x1[2], x1[3]);
                    k_vload4u_a(Xsh, (t0 + 1) * 5 + sjc * 2 + 1, x1[4], x1[5], x1[6], x1[7]);
                    k_vload4u_a(Xsh, (t0 + 2) * 5 + sjc * 2, x2[0], x2[1], x2[2], x2[3]);
                    k_vload4u_a(Xsh, (t0 + 2) * 5 + sjc * 2 + 1, x2[4], x2[5], x2[6], x2[7]);
                    k_vload4u_a(Xsh, (t0 + 3) * 5 + sjc * 2, x3[0], x3[1], x3[2], x3[3]);
                    k_vload4u_a(Xsh, (t0 + 3) * 5 + sjc * 2 + 1, x3[4], x3[5], x3[6], x3[7]);
                    float sx0 = Asc[sjc * 32 + t0];
                    float sx1 = Asc[sjc * 32 + t0 + 1];
                    float sx2 = Asc[sjc * 32 + t0 + 2];
                    float sx3 = Asc[sjc * 32 + t0 + 3];
                    float xs0 = Axs[sjc * 32 + t0];
                    float xs1 = Axs[sjc * 32 + t0 + 1];
                    float xs2 = Axs[sjc * 32 + t0 + 2];
                    float xs3 = Axs[sjc * 32 + t0 + 3];

                    int r0 = lane;
                    int r1 = lane + 32;
                    int r2 = lane + 64;
                    int r3 = lane + 96;
                    unsigned int w0[8];
                    unsigned int w1[8];
                    unsigned int w2[8];
                    unsigned int w3[8];
                    k_vload4u_a(Wsh, r0 * 5 + sjc * 2, w0[0], w0[1], w0[2], w0[3]);
                    k_vload4u_a(Wsh, r0 * 5 + sjc * 2 + 1, w0[4], w0[5], w0[6], w0[7]);
                    k_vload4u_a(Wsh, r1 * 5 + sjc * 2, w1[0], w1[1], w1[2], w1[3]);
                    k_vload4u_a(Wsh, r1 * 5 + sjc * 2 + 1, w1[4], w1[5], w1[6], w1[7]);
                    k_vload4u_a(Wsh, r2 * 5 + sjc * 2, w2[0], w2[1], w2[2], w2[3]);
                    k_vload4u_a(Wsh, r2 * 5 + sjc * 2 + 1, w2[4], w2[5], w2[6], w2[7]);
                    k_vload4u_a(Wsh, r3 * 5 + sjc * 2, w3[0], w3[1], w3[2], w3[3]);
                    k_vload4u_a(Wsh, r3 * 5 + sjc * 2 + 1, w3[4], w3[5], w3[6], w3[7]);

                    float wa0 = Wsa[sjc * 128 + r0];
                    float wm0 = Wsm[sjc * 128 + r0];
                    float wa1 = Wsa[sjc * 128 + r1];
                    float wm1 = Wsm[sjc * 128 + r1];
                    float wa2 = Wsa[sjc * 128 + r2];
                    float wm2 = Wsm[sjc * 128 + r2];
                    float wa3 = Wsa[sjc * 128 + r3];
                    float wm3 = Wsm[sjc * 128 + r3];

                    int sa0 = k_vdot4_i8(x0[0], x0[1], x0[2], x0[3], w0[0], w0[1], w0[2], w0[3]) + k_vdot4_i8(x0[4], x0[5], x0[6], x0[7], w0[4], w0[5], w0[6], w0[7]);
                    int sb0 = k_vdot4_i8(x1[0], x1[1], x1[2], x1[3], w0[0], w0[1], w0[2], w0[3]) + k_vdot4_i8(x1[4], x1[5], x1[6], x1[7], w0[4], w0[5], w0[6], w0[7]);
                    int sc0 = k_vdot4_i8(x2[0], x2[1], x2[2], x2[3], w0[0], w0[1], w0[2], w0[3]) + k_vdot4_i8(x2[4], x2[5], x2[6], x2[7], w0[4], w0[5], w0[6], w0[7]);
                    int sd0 = k_vdot4_i8(x3[0], x3[1], x3[2], x3[3], w0[0], w0[1], w0[2], w0[3]) + k_vdot4_i8(x3[4], x3[5], x3[6], x3[7], w0[4], w0[5], w0[6], w0[7]);
                    a0[0] = k_fma(sx0, wa0 * (float)sa0 - wm0 * xs0, a0[0]);
                    a0[1] = k_fma(sx1, wa0 * (float)sb0 - wm0 * xs1, a0[1]);
                    a0[2] = k_fma(sx2, wa0 * (float)sc0 - wm0 * xs2, a0[2]);
                    a0[3] = k_fma(sx3, wa0 * (float)sd0 - wm0 * xs3, a0[3]);

                    int sa1 = k_vdot4_i8(x0[0], x0[1], x0[2], x0[3], w1[0], w1[1], w1[2], w1[3]) + k_vdot4_i8(x0[4], x0[5], x0[6], x0[7], w1[4], w1[5], w1[6], w1[7]);
                    int sb1 = k_vdot4_i8(x1[0], x1[1], x1[2], x1[3], w1[0], w1[1], w1[2], w1[3]) + k_vdot4_i8(x1[4], x1[5], x1[6], x1[7], w1[4], w1[5], w1[6], w1[7]);
                    int sc1 = k_vdot4_i8(x2[0], x2[1], x2[2], x2[3], w1[0], w1[1], w1[2], w1[3]) + k_vdot4_i8(x2[4], x2[5], x2[6], x2[7], w1[4], w1[5], w1[6], w1[7]);
                    int sd1 = k_vdot4_i8(x3[0], x3[1], x3[2], x3[3], w1[0], w1[1], w1[2], w1[3]) + k_vdot4_i8(x3[4], x3[5], x3[6], x3[7], w1[4], w1[5], w1[6], w1[7]);
                    a1[0] = k_fma(sx0, wa1 * (float)sa1 - wm1 * xs0, a1[0]);
                    a1[1] = k_fma(sx1, wa1 * (float)sb1 - wm1 * xs1, a1[1]);
                    a1[2] = k_fma(sx2, wa1 * (float)sc1 - wm1 * xs2, a1[2]);
                    a1[3] = k_fma(sx3, wa1 * (float)sd1 - wm1 * xs3, a1[3]);

                    int sa2 = k_vdot4_i8(x0[0], x0[1], x0[2], x0[3], w2[0], w2[1], w2[2], w2[3]) + k_vdot4_i8(x0[4], x0[5], x0[6], x0[7], w2[4], w2[5], w2[6], w2[7]);
                    int sb2 = k_vdot4_i8(x1[0], x1[1], x1[2], x1[3], w2[0], w2[1], w2[2], w2[3]) + k_vdot4_i8(x1[4], x1[5], x1[6], x1[7], w2[4], w2[5], w2[6], w2[7]);
                    int sc2 = k_vdot4_i8(x2[0], x2[1], x2[2], x2[3], w2[0], w2[1], w2[2], w2[3]) + k_vdot4_i8(x2[4], x2[5], x2[6], x2[7], w2[4], w2[5], w2[6], w2[7]);
                    int sd2 = k_vdot4_i8(x3[0], x3[1], x3[2], x3[3], w2[0], w2[1], w2[2], w2[3]) + k_vdot4_i8(x3[4], x3[5], x3[6], x3[7], w2[4], w2[5], w2[6], w2[7]);
                    a2[0] = k_fma(sx0, wa2 * (float)sa2 - wm2 * xs0, a2[0]);
                    a2[1] = k_fma(sx1, wa2 * (float)sb2 - wm2 * xs1, a2[1]);
                    a2[2] = k_fma(sx2, wa2 * (float)sc2 - wm2 * xs2, a2[2]);
                    a2[3] = k_fma(sx3, wa2 * (float)sd2 - wm2 * xs3, a2[3]);

                    int sa3 = k_vdot4_i8(x0[0], x0[1], x0[2], x0[3], w3[0], w3[1], w3[2], w3[3]) + k_vdot4_i8(x0[4], x0[5], x0[6], x0[7], w3[4], w3[5], w3[6], w3[7]);
                    int sb3 = k_vdot4_i8(x1[0], x1[1], x1[2], x1[3], w3[0], w3[1], w3[2], w3[3]) + k_vdot4_i8(x1[4], x1[5], x1[6], x1[7], w3[4], w3[5], w3[6], w3[7]);
                    int sc3 = k_vdot4_i8(x2[0], x2[1], x2[2], x2[3], w3[0], w3[1], w3[2], w3[3]) + k_vdot4_i8(x2[4], x2[5], x2[6], x2[7], w3[4], w3[5], w3[6], w3[7]);
                    int sd3 = k_vdot4_i8(x3[0], x3[1], x3[2], x3[3], w3[0], w3[1], w3[2], w3[3]) + k_vdot4_i8(x3[4], x3[5], x3[6], x3[7], w3[4], w3[5], w3[6], w3[7]);
                    a3[0] = k_fma(sx0, wa3 * (float)sa3 - wm3 * xs0, a3[0]);
                    a3[1] = k_fma(sx1, wa3 * (float)sb3 - wm3 * xs1, a3[1]);
                    a3[2] = k_fma(sx2, wa3 * (float)sc3 - wm3 * xs2, a3[2]);
                    a3[3] = k_fma(sx3, wa3 * (float)sd3 - wm3 * xs3, a3[3]);
                }
            }
            if (ki < nk) BARRIER();
        }

        int stride = N;
        ACE_LOOP_UNROLL
        for (int q = 0; q < 4; ++q) {
            int t = g8 * 4 + q;
            int p = s_pair[t];
            if (p >= 0) {
                int o = p * N;
                Out[o + n0 + lane] = k_from_float(a0[q]);
                Out[o + n0 + lane + 32] = k_from_float(a1[q]);
                Out[o + n0 + lane + 64] = k_from_float(a2[q]);
                Out[o + n0 + lane + 96] = k_from_float(a3[q]);
            }
        }
        BARRIER();
    }
}
)

ACE_KERNEL(ags_moe_dn_q5k_pk,
unsigned int ags_moe_dn_q5k_sm(unsigned int h1, unsigned int h2, unsigned int h3, int j) {
    unsigned int sc = 0u;
    unsigned int mn = 0u;
    if (j < 4) {
        sc = (h1 >> (j * 8)) & 63u;
        mn = (h2 >> (j * 8)) & 63u;
    } else {
        int jj = j - 4;
        unsigned int a = (h3 >> (jj * 8)) & 255u;
        unsigned int b1 = (h1 >> (jj * 8)) & 255u;
        unsigned int b2 = (h2 >> (jj * 8)) & 255u;
        sc = (a & 15u) | ((b1 >> 6) << 4);
        mn = (a >> 4) | ((b2 >> 6) << 4);
    }
    return sc | (mn << 8);
}
void ags_moe_dn_q5k_pk(int M, int K, int N, int top_k, int fmt, int has_pair,
                        unsigned int* Xq, float* Xs, float* Xsum,
                        unsigned int* W0, unsigned int* W1, ACE_T* Out,
                        int e_begin, int e_end, int e_shift, int* group_buf) {
    ACE_SHARED(unsigned int, Wsh, 2560);
    ACE_SHARED(unsigned int, Xsh, 640);
    ACE_SHARED(float, Wsa, 256);
    ACE_SHARED(float, Wsm, 256);
    ACE_SHARED(float, Asc, 64);
    ACE_SHARED(float, Axs, 64);
    ACE_SHARED(int, s_pair, 32);
    ACE_SHARED(int, s_xrow, 32);

    int lid = LID;
    int bid = GID / BSIZE;
    int ngrp = N >> 7;
    int g = bid / ngrp;
    int ng = bid - g * ngrp;
    int ne = e_end - e_begin;
    if (g >= ne) return;
    int e = e_begin + g;
    int start = group_buf[g];
    int end = group_buf[g + 1];
    if (start >= end) return;

    int n0 = ng * 128;
    int lane = lid & 31;
    int g8 = lid >> 5;
    int sr = lid >> 1;
    int sj = lid & 1;
    int subn = K >> 5;
    int nb = K >> 8;
    int nf = n0 + sr;
    int wrow_u4 = ((e - e_shift) * N + nf) * nb * 11;
    int nk = K >> 6;

    for (int base = start; base < end; base += 32) {
        if (lid < 32) {
            int pos = base + lid;
            int p = -1;
            int xr = 0;
            if (pos < end) {
                p = group_buf[260 + pos];
                xr = p;
            } else {
                xr = 0;
            }
            s_pair[lid] = p;
            s_xrow[lid] = xr;
        }
        BARRIER();

        float a0[4];
        float a1[4];
        float a2[4];
        float a3[4];
        ACE_LOOP_UNROLL
        for (int q = 0; q < 4; ++q) {
            a0[q] = 0.0f;
            a1[q] = 0.0f;
            a2[q] = 0.0f;
            a3[q] = 0.0f;
        }

        for (int ki = 0; ki <= nk; ++ki) {
            // Stage ki-th chunk (ki==0 prologue, ki>=1 after computing ki-1).
            if (ki < nk) {
                int kc = ki * 64;
                int uoff = wrow_u4 + ((kc >> 8) * 11);
                unsigned int h0;
                unsigned int h1;
                unsigned int h2;
                unsigned int h3;
                float d;
                float dm;
                k_vload4u_a(W0, uoff, h0, h1, h2, h3);
                k_f16x2_to_f32(h0, d, dm);
                int jfull = ((kc >> 5) & 6) + sj;
                unsigned int sm = ags_moe_dn_q5k_sm(h1, h2, h3, jfull);
                unsigned int u0;
                unsigned int u1;
                unsigned int u2;
                unsigned int u3;
                unsigned int u4;
                unsigned int u5;
                unsigned int u6;
                unsigned int u7;
                k_vload4u_a(W0, uoff + 1, u0, u1, u2, u3);
                k_vload4u_a(W0, uoff + 2, u4, u5, u6, u7);
                int cu4 = uoff + 3 + 2 * ((kc >> 6) & 3);
                unsigned int v0;
                unsigned int v1;
                unsigned int v2;
                unsigned int v3;
                unsigned int v4;
                unsigned int v5;
                unsigned int v6;
                unsigned int v7;
                k_vload4u_a(W0, cu4, v0, v1, v2, v3);
                k_vload4u_a(W0, cu4 + 1, v4, v5, v6, v7);
                unsigned int vh[8];
                unsigned int vl[8];
                vh[0] = u0; vh[1] = u1; vh[2] = u2; vh[3] = u3;
                vh[4] = u4; vh[5] = u5; vh[6] = u6; vh[7] = u7;
                vl[0] = v0; vl[1] = v1; vl[2] = v2; vl[3] = v3;
                vl[4] = v4; vl[5] = v5; vl[6] = v6; vl[7] = v7;
                int sh = sj * 4;
                unsigned int w0;
                unsigned int w1;
                unsigned int w2;
                unsigned int w3;
                unsigned int w4;
                unsigned int w5;
                unsigned int w6;
                unsigned int w7;
                w0 = ((vl[0] >> sh) & 0x0f0f0f0fu) | (((vh[0] >> jfull) & 0x01010101u) << 4);
                w1 = ((vl[1] >> sh) & 0x0f0f0f0fu) | (((vh[1] >> jfull) & 0x01010101u) << 4);
                w2 = ((vl[2] >> sh) & 0x0f0f0f0fu) | (((vh[2] >> jfull) & 0x01010101u) << 4);
                w3 = ((vl[3] >> sh) & 0x0f0f0f0fu) | (((vh[3] >> jfull) & 0x01010101u) << 4);
                w4 = ((vl[4] >> sh) & 0x0f0f0f0fu) | (((vh[4] >> jfull) & 0x01010101u) << 4);
                w5 = ((vl[5] >> sh) & 0x0f0f0f0fu) | (((vh[5] >> jfull) & 0x01010101u) << 4);
                w6 = ((vl[6] >> sh) & 0x0f0f0f0fu) | (((vh[6] >> jfull) & 0x01010101u) << 4);
                w7 = ((vl[7] >> sh) & 0x0f0f0f0fu) | (((vh[7] >> jfull) & 0x01010101u) << 4);
                k_vstore4u_a(Wsh, sr * 5 + sj * 2, w0, w1, w2, w3);
                k_vstore4u_a(Wsh, sr * 5 + sj * 2 + 1, w4, w5, w6, w7);
                int wi = sj * 128 + sr;
                Wsa[wi] = d * (float)(sm & 255u);
                Wsm[wi] = dm * (float)(sm >> 8);
                if (lid < 64) {
                    int t = lid >> 1;
                    int xrow = s_xrow[t];
                    int xb = xrow * subn + (kc >> 5) + sj;
                    unsigned int x0;
                    unsigned int x1;
                    unsigned int x2;
                    unsigned int x3;
                    unsigned int x4;
                    unsigned int x5;
                    unsigned int x6;
                    unsigned int x7;
                    int xu4 = ((xrow * K + kc) >> 4) + sj * 2;
                    k_vload4u_a(Xq, xu4, x0, x1, x2, x3);
                    k_vload4u_a(Xq, xu4 + 1, x4, x5, x6, x7);
                    k_vstore4u_a(Xsh, t * 5 + sj * 2, x0, x1, x2, x3);
                    k_vstore4u_a(Xsh, t * 5 + sj * 2 + 1, x4, x5, x6, x7);
                    Asc[sj * 32 + t] = Xs[xb];
                    Axs[sj * 32 + t] = Xsum[xb];
                }
                BARRIER();
            }

            if (ki < nk) {
                ACE_LOOP_UNROLL_N(1)
                for (int sjc = 0; sjc < 2; ++sjc) {
                    int t0 = g8 * 4;
                    unsigned int x0[8];
                    unsigned int x1[8];
                    unsigned int x2[8];
                    unsigned int x3[8];
                    k_vload4u_a(Xsh, t0 * 5 + sjc * 2, x0[0], x0[1], x0[2], x0[3]);
                    k_vload4u_a(Xsh, t0 * 5 + sjc * 2 + 1, x0[4], x0[5], x0[6], x0[7]);
                    k_vload4u_a(Xsh, (t0 + 1) * 5 + sjc * 2, x1[0], x1[1], x1[2], x1[3]);
                    k_vload4u_a(Xsh, (t0 + 1) * 5 + sjc * 2 + 1, x1[4], x1[5], x1[6], x1[7]);
                    k_vload4u_a(Xsh, (t0 + 2) * 5 + sjc * 2, x2[0], x2[1], x2[2], x2[3]);
                    k_vload4u_a(Xsh, (t0 + 2) * 5 + sjc * 2 + 1, x2[4], x2[5], x2[6], x2[7]);
                    k_vload4u_a(Xsh, (t0 + 3) * 5 + sjc * 2, x3[0], x3[1], x3[2], x3[3]);
                    k_vload4u_a(Xsh, (t0 + 3) * 5 + sjc * 2 + 1, x3[4], x3[5], x3[6], x3[7]);
                    float sx0 = Asc[sjc * 32 + t0];
                    float sx1 = Asc[sjc * 32 + t0 + 1];
                    float sx2 = Asc[sjc * 32 + t0 + 2];
                    float sx3 = Asc[sjc * 32 + t0 + 3];
                    float xs0 = Axs[sjc * 32 + t0];
                    float xs1 = Axs[sjc * 32 + t0 + 1];
                    float xs2 = Axs[sjc * 32 + t0 + 2];
                    float xs3 = Axs[sjc * 32 + t0 + 3];

                    int r0 = lane;
                    int r1 = lane + 32;
                    int r2 = lane + 64;
                    int r3 = lane + 96;
                    unsigned int w0[8];
                    unsigned int w1[8];
                    unsigned int w2[8];
                    unsigned int w3[8];
                    k_vload4u_a(Wsh, r0 * 5 + sjc * 2, w0[0], w0[1], w0[2], w0[3]);
                    k_vload4u_a(Wsh, r0 * 5 + sjc * 2 + 1, w0[4], w0[5], w0[6], w0[7]);
                    k_vload4u_a(Wsh, r1 * 5 + sjc * 2, w1[0], w1[1], w1[2], w1[3]);
                    k_vload4u_a(Wsh, r1 * 5 + sjc * 2 + 1, w1[4], w1[5], w1[6], w1[7]);
                    k_vload4u_a(Wsh, r2 * 5 + sjc * 2, w2[0], w2[1], w2[2], w2[3]);
                    k_vload4u_a(Wsh, r2 * 5 + sjc * 2 + 1, w2[4], w2[5], w2[6], w2[7]);
                    k_vload4u_a(Wsh, r3 * 5 + sjc * 2, w3[0], w3[1], w3[2], w3[3]);
                    k_vload4u_a(Wsh, r3 * 5 + sjc * 2 + 1, w3[4], w3[5], w3[6], w3[7]);

                    float wa0 = Wsa[sjc * 128 + r0];
                    float wm0 = Wsm[sjc * 128 + r0];
                    float wa1 = Wsa[sjc * 128 + r1];
                    float wm1 = Wsm[sjc * 128 + r1];
                    float wa2 = Wsa[sjc * 128 + r2];
                    float wm2 = Wsm[sjc * 128 + r2];
                    float wa3 = Wsa[sjc * 128 + r3];
                    float wm3 = Wsm[sjc * 128 + r3];

                    int sa0 = k_vdot4_i8(x0[0], x0[1], x0[2], x0[3], w0[0], w0[1], w0[2], w0[3]) + k_vdot4_i8(x0[4], x0[5], x0[6], x0[7], w0[4], w0[5], w0[6], w0[7]);
                    int sb0 = k_vdot4_i8(x1[0], x1[1], x1[2], x1[3], w0[0], w0[1], w0[2], w0[3]) + k_vdot4_i8(x1[4], x1[5], x1[6], x1[7], w0[4], w0[5], w0[6], w0[7]);
                    int sc0 = k_vdot4_i8(x2[0], x2[1], x2[2], x2[3], w0[0], w0[1], w0[2], w0[3]) + k_vdot4_i8(x2[4], x2[5], x2[6], x2[7], w0[4], w0[5], w0[6], w0[7]);
                    int sd0 = k_vdot4_i8(x3[0], x3[1], x3[2], x3[3], w0[0], w0[1], w0[2], w0[3]) + k_vdot4_i8(x3[4], x3[5], x3[6], x3[7], w0[4], w0[5], w0[6], w0[7]);
                    a0[0] = k_fma(sx0, wa0 * (float)sa0 - wm0 * xs0, a0[0]);
                    a0[1] = k_fma(sx1, wa0 * (float)sb0 - wm0 * xs1, a0[1]);
                    a0[2] = k_fma(sx2, wa0 * (float)sc0 - wm0 * xs2, a0[2]);
                    a0[3] = k_fma(sx3, wa0 * (float)sd0 - wm0 * xs3, a0[3]);

                    int sa1 = k_vdot4_i8(x0[0], x0[1], x0[2], x0[3], w1[0], w1[1], w1[2], w1[3]) + k_vdot4_i8(x0[4], x0[5], x0[6], x0[7], w1[4], w1[5], w1[6], w1[7]);
                    int sb1 = k_vdot4_i8(x1[0], x1[1], x1[2], x1[3], w1[0], w1[1], w1[2], w1[3]) + k_vdot4_i8(x1[4], x1[5], x1[6], x1[7], w1[4], w1[5], w1[6], w1[7]);
                    int sc1 = k_vdot4_i8(x2[0], x2[1], x2[2], x2[3], w1[0], w1[1], w1[2], w1[3]) + k_vdot4_i8(x2[4], x2[5], x2[6], x2[7], w1[4], w1[5], w1[6], w1[7]);
                    int sd1 = k_vdot4_i8(x3[0], x3[1], x3[2], x3[3], w1[0], w1[1], w1[2], w1[3]) + k_vdot4_i8(x3[4], x3[5], x3[6], x3[7], w1[4], w1[5], w1[6], w1[7]);
                    a1[0] = k_fma(sx0, wa1 * (float)sa1 - wm1 * xs0, a1[0]);
                    a1[1] = k_fma(sx1, wa1 * (float)sb1 - wm1 * xs1, a1[1]);
                    a1[2] = k_fma(sx2, wa1 * (float)sc1 - wm1 * xs2, a1[2]);
                    a1[3] = k_fma(sx3, wa1 * (float)sd1 - wm1 * xs3, a1[3]);

                    int sa2 = k_vdot4_i8(x0[0], x0[1], x0[2], x0[3], w2[0], w2[1], w2[2], w2[3]) + k_vdot4_i8(x0[4], x0[5], x0[6], x0[7], w2[4], w2[5], w2[6], w2[7]);
                    int sb2 = k_vdot4_i8(x1[0], x1[1], x1[2], x1[3], w2[0], w2[1], w2[2], w2[3]) + k_vdot4_i8(x1[4], x1[5], x1[6], x1[7], w2[4], w2[5], w2[6], w2[7]);
                    int sc2 = k_vdot4_i8(x2[0], x2[1], x2[2], x2[3], w2[0], w2[1], w2[2], w2[3]) + k_vdot4_i8(x2[4], x2[5], x2[6], x2[7], w2[4], w2[5], w2[6], w2[7]);
                    int sd2 = k_vdot4_i8(x3[0], x3[1], x3[2], x3[3], w2[0], w2[1], w2[2], w2[3]) + k_vdot4_i8(x3[4], x3[5], x3[6], x3[7], w2[4], w2[5], w2[6], w2[7]);
                    a2[0] = k_fma(sx0, wa2 * (float)sa2 - wm2 * xs0, a2[0]);
                    a2[1] = k_fma(sx1, wa2 * (float)sb2 - wm2 * xs1, a2[1]);
                    a2[2] = k_fma(sx2, wa2 * (float)sc2 - wm2 * xs2, a2[2]);
                    a2[3] = k_fma(sx3, wa2 * (float)sd2 - wm2 * xs3, a2[3]);

                    int sa3 = k_vdot4_i8(x0[0], x0[1], x0[2], x0[3], w3[0], w3[1], w3[2], w3[3]) + k_vdot4_i8(x0[4], x0[5], x0[6], x0[7], w3[4], w3[5], w3[6], w3[7]);
                    int sb3 = k_vdot4_i8(x1[0], x1[1], x1[2], x1[3], w3[0], w3[1], w3[2], w3[3]) + k_vdot4_i8(x1[4], x1[5], x1[6], x1[7], w3[4], w3[5], w3[6], w3[7]);
                    int sc3 = k_vdot4_i8(x2[0], x2[1], x2[2], x2[3], w3[0], w3[1], w3[2], w3[3]) + k_vdot4_i8(x2[4], x2[5], x2[6], x2[7], w3[4], w3[5], w3[6], w3[7]);
                    int sd3 = k_vdot4_i8(x3[0], x3[1], x3[2], x3[3], w3[0], w3[1], w3[2], w3[3]) + k_vdot4_i8(x3[4], x3[5], x3[6], x3[7], w3[4], w3[5], w3[6], w3[7]);
                    a3[0] = k_fma(sx0, wa3 * (float)sa3 - wm3 * xs0, a3[0]);
                    a3[1] = k_fma(sx1, wa3 * (float)sb3 - wm3 * xs1, a3[1]);
                    a3[2] = k_fma(sx2, wa3 * (float)sc3 - wm3 * xs2, a3[2]);
                    a3[3] = k_fma(sx3, wa3 * (float)sd3 - wm3 * xs3, a3[3]);
                }
            }
            if (ki < nk) BARRIER();
        }

        int stride = N;
        ACE_LOOP_UNROLL
        for (int q = 0; q < 4; ++q) {
            int t = g8 * 4 + q;
            int p = s_pair[t];
            if (p >= 0) {
                int o = p * N;
                Out[o + n0 + lane] = k_from_float(a0[q]);
                Out[o + n0 + lane + 32] = k_from_float(a1[q]);
                Out[o + n0 + lane + 64] = k_from_float(a2[q]);
                Out[o + n0 + lane + 96] = k_from_float(a3[q]);
            }
        }
        BARRIER();
    }
}
)

ACE_KERNEL(ags_moe_gu_q5k_pk,
unsigned int ags_moe_q5kpk_sm(unsigned int h1, unsigned int h2, unsigned int h3, int j) {
    unsigned int sc = 0u;
    unsigned int mn = 0u;
    if (j < 4) {
        sc = (h1 >> (j * 8)) & 63u;
        mn = (h2 >> (j * 8)) & 63u;
    } else {
        int jj = j - 4;
        unsigned int a = (h3 >> (jj * 8)) & 255u;
        unsigned int b1 = (h1 >> (jj * 8)) & 255u;
        unsigned int b2 = (h2 >> (jj * 8)) & 255u;
        sc = (a & 15u) | ((b1 >> 6) << 4);
        mn = (a >> 4) | ((b2 >> 6) << 4);
    }
    return sc | (mn << 8);
}
void ags_moe_gu_q5k_pk(
    int M, int K, int N, int top_k, int fmt, int has_pair,
    unsigned int* Xq, float* Xs, float* Xsum,
    unsigned char* W0, unsigned char* W1, ACE_T* Out,
    int e_begin, int e_end, int e_shift, int* group_buf) {
    ACE_SHARED(unsigned int, Wsh, 4608);
    ACE_SHARED(unsigned int, Xsh, 1152);
    ACE_SHARED(float, Wsa, 512);
    ACE_SHARED(float, Wsm, 512);
    ACE_SHARED(float, Asc, 128);
    ACE_SHARED(float, Axs, 128);
    ACE_SHARED(int, s_pair, 32);
    ACE_SHARED(int, s_xrow, 32);
    int lid = LID;
    int bid = GID / BSIZE;
    int ngrp = N >> 6;
    int g = bid / ngrp;
    int ng = bid - g * ngrp;
    int ne = e_end - e_begin;
    if (g >= ne) return;
    int e = e_begin + g;
    int start = group_buf[g];
    int end = group_buf[g + 1];
    if (start >= end) return;
    int n0 = ng * 64;
    int lane = lid & 31;
    int g8 = lid >> 5;
    int sr = lid >> 1;
    int sj = lid & 1;
    int subn = K >> 5;
    int nb = K >> 8;
    int nf = n0 + sr;
    int use_up = 0;
    if (sr >= 64) {
        nf = n0 + (sr - 64);
        use_up = 1;
    }

    int wrow_u4 = ((e - e_shift) * N + nf) * nb * 11;
    int nk2 = K >> 7;
    for (int base = start; base < end; base += 32) {
        if (lid < 32) {
            int pos = base + lid;
            int p = -1;
            int xr = 0;
            if (pos < end) {
                p = group_buf[260 + pos];
                xr = p / top_k;
            } else {
                xr = group_buf[260 + start] / top_k;
            }
            s_pair[lid] = p;
            s_xrow[lid] = xr;
        }
        BARRIER();
        float a0[4];
        float a1[4];
        float a2[4];
        float a3[4];
        ACE_LOOP_UNROLL
        for (int q = 0; q < 4; ++q) {
            a0[q] = 0.0f;
            a1[q] = 0.0f;
            a2[q] = 0.0f;
            a3[q] = 0.0f;
        }
        ACE_LOOP_UNROLL_N(1)
        for (int ki2 = 0; ki2 < nk2; ++ki2) {
            int kc = ki2 * 128;
            int sb_u4 = wrow_u4 + (kc >> 8) * 11;
            unsigned int h0;
            unsigned int h1;
            unsigned int h2;
            unsigned int h3;
            if (use_up == 0) {
                k_vload4u_a(W0, sb_u4, h0, h1, h2, h3);
            } else {
                k_vload4u_a(W1, sb_u4, h0, h1, h2, h3);
            }
            float df;
            float dmf;
            k_f16x2_to_f32(h0, df, dmf);
            int jb = (kc >> 5) & 6;
            int j0 = jb + 2 * sj;
            int j1 = j0 + 1;
            int s0 = 2 * sj;
            int s1 = s0 + 1;
            unsigned int q0;
            unsigned int q1;
            unsigned int q2;
            unsigned int q3;
            unsigned int q4;
            unsigned int q5;
            unsigned int q6;
            unsigned int q7;
            int cu4 = sb_u4 + 3 + 2 * (j0 >> 1);
            if (use_up == 0) {
                k_vload4u_a(W0, sb_u4 + 1, q0, q1, q2, q3);
                k_vload4u_a(W0, sb_u4 + 2, q4, q5, q6, q7);
            } else {
                k_vload4u_a(W1, sb_u4 + 1, q0, q1, q2, q3);
                k_vload4u_a(W1, sb_u4 + 2, q4, q5, q6, q7);
            }
            unsigned int c0;
            unsigned int c1;
            unsigned int c2;
            unsigned int c3;
            unsigned int c4;
            unsigned int c5;
            unsigned int c6;
            unsigned int c7;
            if (use_up == 0) {
                k_vload4u_a(W0, cu4, c0, c1, c2, c3);
                k_vload4u_a(W0, cu4 + 1, c4, c5, c6, c7);
            } else {
                k_vload4u_a(W1, cu4, c0, c1, c2, c3);
                k_vload4u_a(W1, cu4 + 1, c4, c5, c6, c7);
            }
            k_vstore4u_a(Wsh, sr * 9 + s0 * 2,
                         (c0 & 0x0f0f0f0fu) | (((q0 >> j0) & 0x01010101u) << 4),
                         (c1 & 0x0f0f0f0fu) | (((q1 >> j0) & 0x01010101u) << 4),
                         (c2 & 0x0f0f0f0fu) | (((q2 >> j0) & 0x01010101u) << 4),
                         (c3 & 0x0f0f0f0fu) | (((q3 >> j0) & 0x01010101u) << 4));
            k_vstore4u_a(Wsh, sr * 9 + s0 * 2 + 1,
                         (c4 & 0x0f0f0f0fu) | (((q4 >> j0) & 0x01010101u) << 4),
                         (c5 & 0x0f0f0f0fu) | (((q5 >> j0) & 0x01010101u) << 4),
                         (c6 & 0x0f0f0f0fu) | (((q6 >> j0) & 0x01010101u) << 4),
                         (c7 & 0x0f0f0f0fu) | (((q7 >> j0) & 0x01010101u) << 4));
            k_vstore4u_a(Wsh, sr * 9 + s1 * 2,
                         ((c0 >> 4) & 0x0f0f0f0fu) | (((q0 >> j1) & 0x01010101u) << 4),
                         ((c1 >> 4) & 0x0f0f0f0fu) | (((q1 >> j1) & 0x01010101u) << 4),
                         ((c2 >> 4) & 0x0f0f0f0fu) | (((q2 >> j1) & 0x01010101u) << 4),
                         ((c3 >> 4) & 0x0f0f0f0fu) | (((q3 >> j1) & 0x01010101u) << 4));
            k_vstore4u_a(Wsh, sr * 9 + s1 * 2 + 1,
                         ((c4 >> 4) & 0x0f0f0f0fu) | (((q4 >> j1) & 0x01010101u) << 4),
                         ((c5 >> 4) & 0x0f0f0f0fu) | (((q5 >> j1) & 0x01010101u) << 4),
                         ((c6 >> 4) & 0x0f0f0f0fu) | (((q6 >> j1) & 0x01010101u) << 4),
                         ((c7 >> 4) & 0x0f0f0f0fu) | (((q7 >> j1) & 0x01010101u) << 4));
            {
                unsigned int sm0 = ags_moe_q5kpk_sm(h1, h2, h3, j0);
                unsigned int sm1 = ags_moe_q5kpk_sm(h1, h2, h3, j1);
                Wsa[s0 * 128 + sr] = df * (float)(sm0 & 255u);
                Wsm[s0 * 128 + sr] = dmf * (float)(sm0 >> 8);
                Wsa[s1 * 128 + sr] = df * (float)(sm1 & 255u);
                Wsm[s1 * 128 + sr] = dmf * (float)(sm1 >> 8);
            }
            if (lid < 64) {
                int t = lid >> 1;
                int half = lid & 1;
                int xrow = s_xrow[t];
                int xb = xrow * subn + (kc >> 5) + 2 * half;
                unsigned int x0;
                unsigned int x1;
                unsigned int x2;
                unsigned int x3;
                unsigned int x4;
                unsigned int x5;
                unsigned int x6;
                unsigned int x7;
                unsigned int x8;
                unsigned int x9;
                unsigned int x10;
                unsigned int x11;
                unsigned int x12;
                unsigned int x13;
                unsigned int x14;
                unsigned int x15;
                int xu4 = ((xrow * K + kc) >> 4) + half * 4;
                k_vload4u_a(Xq, xu4, x0, x1, x2, x3);
                k_vload4u_a(Xq, xu4 + 1, x4, x5, x6, x7);
                k_vload4u_a(Xq, xu4 + 2, x8, x9, x10, x11);
                k_vload4u_a(Xq, xu4 + 3, x12, x13, x14, x15);
                k_vstore4u_a(Xsh, t * 9 + (2 * half) * 2, x0, x1, x2, x3);
                k_vstore4u_a(Xsh, t * 9 + (2 * half) * 2 + 1, x4, x5, x6, x7);
                k_vstore4u_a(Xsh, t * 9 + (2 * half + 1) * 2, x8, x9, x10, x11);
                k_vstore4u_a(Xsh, t * 9 + (2 * half + 1) * 2 + 1, x12, x13, x14, x15);
                Asc[(2 * half) * 32 + t] = Xs[xb];
                Axs[(2 * half) * 32 + t] = Xsum[xb];
                Asc[(2 * half + 1) * 32 + t] = Xs[xb + 1];
                Axs[(2 * half + 1) * 32 + t] = Xsum[xb + 1];
            }
            BARRIER();
            ACE_LOOP_UNROLL_N(1)
            for (int s = 0; s < 4; ++s) {
                int t0 = g8 * 4;
                unsigned int x00;
                unsigned int x01;
                unsigned int x02;
                unsigned int x03;
                unsigned int x04;
                unsigned int x05;
                unsigned int x06;
                unsigned int x07;
                unsigned int x10;
                unsigned int x11;
                unsigned int x12;
                unsigned int x13;
                unsigned int x14;
                unsigned int x15;
                unsigned int x16;
                unsigned int x17;
                unsigned int x20;
                unsigned int x21;
                unsigned int x22;
                unsigned int x23;
                unsigned int x24;
                unsigned int x25;
                unsigned int x26;
                unsigned int x27;
                unsigned int x30;
                unsigned int x31;
                unsigned int x32;
                unsigned int x33;
                unsigned int x34;
                unsigned int x35;
                unsigned int x36;
                unsigned int x37;
                k_vload4u_a(Xsh, (t0 + 0) * 9 + s * 2, x00, x01, x02, x03);
                k_vload4u_a(Xsh, (t0 + 0) * 9 + s * 2 + 1, x04, x05, x06, x07);
                k_vload4u_a(Xsh, (t0 + 1) * 9 + s * 2, x10, x11, x12, x13);
                k_vload4u_a(Xsh, (t0 + 1) * 9 + s * 2 + 1, x14, x15, x16, x17);
                k_vload4u_a(Xsh, (t0 + 2) * 9 + s * 2, x20, x21, x22, x23);
                k_vload4u_a(Xsh, (t0 + 2) * 9 + s * 2 + 1, x24, x25, x26, x27);
                k_vload4u_a(Xsh, (t0 + 3) * 9 + s * 2, x30, x31, x32, x33);
                k_vload4u_a(Xsh, (t0 + 3) * 9 + s * 2 + 1, x34, x35, x36, x37);
                float sx0 = Asc[s * 32 + t0 + 0];
                float xs0 = Axs[s * 32 + t0 + 0];
                float sx1 = Asc[s * 32 + t0 + 1];
                float xs1 = Axs[s * 32 + t0 + 1];
                float sx2 = Asc[s * 32 + t0 + 2];
                float xs2 = Axs[s * 32 + t0 + 2];
                float sx3 = Asc[s * 32 + t0 + 3];
                float xs3 = Axs[s * 32 + t0 + 3];
                {
                    int row = lane + 0;
                    unsigned int w0;
                    unsigned int w1;
                    unsigned int w2;
                    unsigned int w3;
                    unsigned int w4;
                    unsigned int w5;
                    unsigned int w6;
                    unsigned int w7;
                    k_vload4u_a(Wsh, row * 9 + s * 2, w0, w1, w2, w3);
                    k_vload4u_a(Wsh, row * 9 + s * 2 + 1, w4, w5, w6, w7);
                    float wa = Wsa[s * 128 + row];
                    float wm = Wsm[s * 128 + row];
                    a0[0] = k_fma(sx0, k_fma(wa, (float)(k_dot4_i8(x00, w0, k_dot4_i8(x01, w1, k_dot4_i8(x02, w2, k_dot4_i8(x03, w3, k_dot4_i8(x04, w4, k_dot4_i8(x05, w5, k_dot4_i8(x06, w6, k_dot4_i8(x07, w7, 0))))))))), -wm * xs0), a0[0]);
                    a0[1] = k_fma(sx1, k_fma(wa, (float)(k_dot4_i8(x10, w0, k_dot4_i8(x11, w1, k_dot4_i8(x12, w2, k_dot4_i8(x13, w3, k_dot4_i8(x14, w4, k_dot4_i8(x15, w5, k_dot4_i8(x16, w6, k_dot4_i8(x17, w7, 0))))))))), -wm * xs1), a0[1]);
                    a0[2] = k_fma(sx2, k_fma(wa, (float)(k_dot4_i8(x20, w0, k_dot4_i8(x21, w1, k_dot4_i8(x22, w2, k_dot4_i8(x23, w3, k_dot4_i8(x24, w4, k_dot4_i8(x25, w5, k_dot4_i8(x26, w6, k_dot4_i8(x27, w7, 0))))))))), -wm * xs2), a0[2]);
                    a0[3] = k_fma(sx3, k_fma(wa, (float)(k_dot4_i8(x30, w0, k_dot4_i8(x31, w1, k_dot4_i8(x32, w2, k_dot4_i8(x33, w3, k_dot4_i8(x34, w4, k_dot4_i8(x35, w5, k_dot4_i8(x36, w6, k_dot4_i8(x37, w7, 0))))))))), -wm * xs3), a0[3]);
                }
                {
                    int row = lane + 32;
                    unsigned int w0;
                    unsigned int w1;
                    unsigned int w2;
                    unsigned int w3;
                    unsigned int w4;
                    unsigned int w5;
                    unsigned int w6;
                    unsigned int w7;
                    k_vload4u_a(Wsh, row * 9 + s * 2, w0, w1, w2, w3);
                    k_vload4u_a(Wsh, row * 9 + s * 2 + 1, w4, w5, w6, w7);
                    float wa = Wsa[s * 128 + row];
                    float wm = Wsm[s * 128 + row];
                    a1[0] = k_fma(sx0, k_fma(wa, (float)(k_dot4_i8(x00, w0, k_dot4_i8(x01, w1, k_dot4_i8(x02, w2, k_dot4_i8(x03, w3, k_dot4_i8(x04, w4, k_dot4_i8(x05, w5, k_dot4_i8(x06, w6, k_dot4_i8(x07, w7, 0))))))))), -wm * xs0), a1[0]);
                    a1[1] = k_fma(sx1, k_fma(wa, (float)(k_dot4_i8(x10, w0, k_dot4_i8(x11, w1, k_dot4_i8(x12, w2, k_dot4_i8(x13, w3, k_dot4_i8(x14, w4, k_dot4_i8(x15, w5, k_dot4_i8(x16, w6, k_dot4_i8(x17, w7, 0))))))))), -wm * xs1), a1[1]);
                    a1[2] = k_fma(sx2, k_fma(wa, (float)(k_dot4_i8(x20, w0, k_dot4_i8(x21, w1, k_dot4_i8(x22, w2, k_dot4_i8(x23, w3, k_dot4_i8(x24, w4, k_dot4_i8(x25, w5, k_dot4_i8(x26, w6, k_dot4_i8(x27, w7, 0))))))))), -wm * xs2), a1[2]);
                    a1[3] = k_fma(sx3, k_fma(wa, (float)(k_dot4_i8(x30, w0, k_dot4_i8(x31, w1, k_dot4_i8(x32, w2, k_dot4_i8(x33, w3, k_dot4_i8(x34, w4, k_dot4_i8(x35, w5, k_dot4_i8(x36, w6, k_dot4_i8(x37, w7, 0))))))))), -wm * xs3), a1[3]);
                }
                {
                    int row = lane + 64;
                    unsigned int w0;
                    unsigned int w1;
                    unsigned int w2;
                    unsigned int w3;
                    unsigned int w4;
                    unsigned int w5;
                    unsigned int w6;
                    unsigned int w7;
                    k_vload4u_a(Wsh, row * 9 + s * 2, w0, w1, w2, w3);
                    k_vload4u_a(Wsh, row * 9 + s * 2 + 1, w4, w5, w6, w7);
                    float wa = Wsa[s * 128 + row];
                    float wm = Wsm[s * 128 + row];
                    a2[0] = k_fma(sx0, k_fma(wa, (float)(k_dot4_i8(x00, w0, k_dot4_i8(x01, w1, k_dot4_i8(x02, w2, k_dot4_i8(x03, w3, k_dot4_i8(x04, w4, k_dot4_i8(x05, w5, k_dot4_i8(x06, w6, k_dot4_i8(x07, w7, 0))))))))), -wm * xs0), a2[0]);
                    a2[1] = k_fma(sx1, k_fma(wa, (float)(k_dot4_i8(x10, w0, k_dot4_i8(x11, w1, k_dot4_i8(x12, w2, k_dot4_i8(x13, w3, k_dot4_i8(x14, w4, k_dot4_i8(x15, w5, k_dot4_i8(x16, w6, k_dot4_i8(x17, w7, 0))))))))), -wm * xs1), a2[1]);
                    a2[2] = k_fma(sx2, k_fma(wa, (float)(k_dot4_i8(x20, w0, k_dot4_i8(x21, w1, k_dot4_i8(x22, w2, k_dot4_i8(x23, w3, k_dot4_i8(x24, w4, k_dot4_i8(x25, w5, k_dot4_i8(x26, w6, k_dot4_i8(x27, w7, 0))))))))), -wm * xs2), a2[2]);
                    a2[3] = k_fma(sx3, k_fma(wa, (float)(k_dot4_i8(x30, w0, k_dot4_i8(x31, w1, k_dot4_i8(x32, w2, k_dot4_i8(x33, w3, k_dot4_i8(x34, w4, k_dot4_i8(x35, w5, k_dot4_i8(x36, w6, k_dot4_i8(x37, w7, 0))))))))), -wm * xs3), a2[3]);
                }
                {
                    int row = lane + 96;
                    unsigned int w0;
                    unsigned int w1;
                    unsigned int w2;
                    unsigned int w3;
                    unsigned int w4;
                    unsigned int w5;
                    unsigned int w6;
                    unsigned int w7;
                    k_vload4u_a(Wsh, row * 9 + s * 2, w0, w1, w2, w3);
                    k_vload4u_a(Wsh, row * 9 + s * 2 + 1, w4, w5, w6, w7);
                    float wa = Wsa[s * 128 + row];
                    float wm = Wsm[s * 128 + row];
                    a3[0] = k_fma(sx0, k_fma(wa, (float)(k_dot4_i8(x00, w0, k_dot4_i8(x01, w1, k_dot4_i8(x02, w2, k_dot4_i8(x03, w3, k_dot4_i8(x04, w4, k_dot4_i8(x05, w5, k_dot4_i8(x06, w6, k_dot4_i8(x07, w7, 0))))))))), -wm * xs0), a3[0]);
                    a3[1] = k_fma(sx1, k_fma(wa, (float)(k_dot4_i8(x10, w0, k_dot4_i8(x11, w1, k_dot4_i8(x12, w2, k_dot4_i8(x13, w3, k_dot4_i8(x14, w4, k_dot4_i8(x15, w5, k_dot4_i8(x16, w6, k_dot4_i8(x17, w7, 0))))))))), -wm * xs1), a3[1]);
                    a3[2] = k_fma(sx2, k_fma(wa, (float)(k_dot4_i8(x20, w0, k_dot4_i8(x21, w1, k_dot4_i8(x22, w2, k_dot4_i8(x23, w3, k_dot4_i8(x24, w4, k_dot4_i8(x25, w5, k_dot4_i8(x26, w6, k_dot4_i8(x27, w7, 0))))))))), -wm * xs2), a3[2]);
                    a3[3] = k_fma(sx3, k_fma(wa, (float)(k_dot4_i8(x30, w0, k_dot4_i8(x31, w1, k_dot4_i8(x32, w2, k_dot4_i8(x33, w3, k_dot4_i8(x34, w4, k_dot4_i8(x35, w5, k_dot4_i8(x36, w6, k_dot4_i8(x37, w7, 0))))))))), -wm * xs3), a3[3]);
                }
            }            BARRIER();
        }

        ACE_LOOP_UNROLL
        for (int q = 0; q < 4; ++q) {
            int t = g8 * 4 + q;
            int p = s_pair[t];
            if (p >= 0) {
                int fa = n0 + lane;
                int fb = fa + 32;
                int o = p * 2 * N;
                Out[o + fa] = k_from_float(a0[q]);
                Out[o + N + fa] = k_from_float(a2[q]);
                Out[o + fb] = k_from_float(a1[q]);
                Out[o + N + fb] = k_from_float(a3[q]);
            }
        }
        BARRIER();
    }
}

)

ACE_KERNEL(ags_moe_gu_iq4xs_pk,
unsigned int ags_moe_iqpk_ld4(unsigned char* W, int off) {
    return ((const unsigned int*)W)[off >> 2];
}
void ags_moe_gu_iq4xs_pk(
    int M, int K, int N, int top_k, int fmt, int has_pair,
    unsigned int* Xq, float* Xs, float* Xsum,
    unsigned char* W0, unsigned char* W1, ACE_T* Out,
    int e_begin, int e_end, int e_shift, int* group_buf) {
    ACE_SHARED(unsigned int, Wsh, 4608);
    ACE_SHARED(unsigned int, Xsh, 1152);
    ACE_SHARED(float, Wsa, 512);
    ACE_SHARED(float, Wsm, 512);
    ACE_SHARED(float, Asc, 128);
    ACE_SHARED(float, Axs, 128);
    ACE_SHARED(int, s_pair, 32);
    ACE_SHARED(int, s_xrow, 32);
    int lid = LID;
    int bid = GID / BSIZE;
    int ngrp = N >> 6;
    int g = bid / ngrp;
    int ng = bid - g * ngrp;
    int ne = e_end - e_begin;
    if (g >= ne) return;
    int e = e_begin + g;
    int start = group_buf[g];
    int end = group_buf[g + 1];
    if (start >= end) return;
    int n0 = ng * 64;
    int lane = lid & 31;
    int g8 = lid >> 5;
    int sr = lid >> 1;
    int sj = lid & 1;
    int subn = K >> 5;
    int nb = K >> 8;
    int nf = n0 + sr;
    int use_up = 0;
    if (sr >= 64) {
        nf = n0 + (sr - 64);
        use_up = 1;
    }
    ACE_SHARED(int, iqtab, 16);
    if (lid == 0) {
        iqtab[0] = -127; iqtab[1] = -104; iqtab[2] = -83; iqtab[3] = -65;
        iqtab[4] = -49; iqtab[5] = -35; iqtab[6] = -22; iqtab[7] = -10;
        iqtab[8] = 1; iqtab[9] = 13; iqtab[10] = 25; iqtab[11] = 38;
        iqtab[12] = 53; iqtab[13] = 69; iqtab[14] = 89; iqtab[15] = 113;
    }
    int row_b0 = ((e - e_shift) * N + nf) * nb * 136 + 0;
    int nk2 = K >> 7;
    for (int base = start; base < end; base += 32) {
        if (lid < 32) {
            int pos = base + lid;
            int p = -1;
            int xr = 0;
            if (pos < end) {
                p = group_buf[260 + pos];
                xr = p / top_k;
            } else {
                xr = group_buf[260 + start] / top_k;
            }
            s_pair[lid] = p;
            s_xrow[lid] = xr;
        }
        BARRIER();
        float a0[4];
        float a1[4];
        float a2[4];
        float a3[4];
        ACE_LOOP_UNROLL
        for (int q = 0; q < 4; ++q) {
            a0[q] = 0.0f;
            a1[q] = 0.0f;
            a2[q] = 0.0f;
            a3[q] = 0.0f;
        }
        ACE_LOOP_UNROLL_N(1)
        for (int ki2 = 0; ki2 < nk2; ++ki2) {
            int kc = ki2 * 128;
            int jb = (kc >> 5) & 6;
            int j0 = jb + 2 * sj;
            int j1 = j0 + 1;
            int s0 = 2 * sj;
            int s1 = s0 + 1;
            int bo = row_b0 + (kc >> 8) * 136;
            unsigned int hd;
            unsigned int scb;
            unsigned int v0;
            unsigned int v1;
            unsigned int v2;
            unsigned int v3;
            unsigned int u0;
            unsigned int u1;
            unsigned int u2;
            unsigned int u3;
            if (use_up == 0) {
                hd = ags_moe_iqpk_ld4(W0, bo);
                scb = ags_moe_iqpk_ld4(W0, bo + 4);
                v0 = ags_moe_iqpk_ld4(W0, bo + 8 + j0 * 16);
                v1 = ags_moe_iqpk_ld4(W0, bo + 12 + j0 * 16);
                v2 = ags_moe_iqpk_ld4(W0, bo + 16 + j0 * 16);
                v3 = ags_moe_iqpk_ld4(W0, bo + 20 + j0 * 16);
                u0 = ags_moe_iqpk_ld4(W0, bo + 8 + j1 * 16);
                u1 = ags_moe_iqpk_ld4(W0, bo + 12 + j1 * 16);
                u2 = ags_moe_iqpk_ld4(W0, bo + 16 + j1 * 16);
                u3 = ags_moe_iqpk_ld4(W0, bo + 20 + j1 * 16);
            } else {
                hd = ags_moe_iqpk_ld4(W1, bo);
                scb = ags_moe_iqpk_ld4(W1, bo + 4);
                v0 = ags_moe_iqpk_ld4(W1, bo + 8 + j0 * 16);
                v1 = ags_moe_iqpk_ld4(W1, bo + 12 + j0 * 16);
                v2 = ags_moe_iqpk_ld4(W1, bo + 16 + j0 * 16);
                v3 = ags_moe_iqpk_ld4(W1, bo + 20 + j0 * 16);
                u0 = ags_moe_iqpk_ld4(W1, bo + 8 + j1 * 16);
                u1 = ags_moe_iqpk_ld4(W1, bo + 12 + j1 * 16);
                u2 = ags_moe_iqpk_ld4(W1, bo + 16 + j1 * 16);
                u3 = ags_moe_iqpk_ld4(W1, bo + 20 + j1 * 16);
            }
            float df = k_f16_to_f32((unsigned short)(hd & 0xFFFFu));
            int sh0 = (int)(hd >> 16);
            int sb0 = (int)((scb >> ((j0 & 1) * 4 + (j0 >> 1) * 8)) & 15u) | (((sh0 >> (2 * j0)) & 3) << 4);
            int sb1 = (int)((scb >> ((j1 & 1) * 4 + (j1 >> 1) * 8)) & 15u) | (((sh0 >> (2 * j1)) & 3) << 4);
            k_vstore4u_a(Wsh, sr * 9 + s0 * 2,
                         (((((unsigned int)iqtab[(v0 >> 0) & 15u]) & 255u) << 0) | ((((unsigned int)iqtab[(v0 >> 8) & 15u]) & 255u) << 8) | ((((unsigned int)iqtab[(v0 >> 16) & 15u]) & 255u) << 16) | ((((unsigned int)iqtab[(v0 >> 24) & 15u]) & 255u) << 24)),
                         (((((unsigned int)iqtab[(v1 >> 0) & 15u]) & 255u) << 0) | ((((unsigned int)iqtab[(v1 >> 8) & 15u]) & 255u) << 8) | ((((unsigned int)iqtab[(v1 >> 16) & 15u]) & 255u) << 16) | ((((unsigned int)iqtab[(v1 >> 24) & 15u]) & 255u) << 24)),
                         (((((unsigned int)iqtab[(v2 >> 0) & 15u]) & 255u) << 0) | ((((unsigned int)iqtab[(v2 >> 8) & 15u]) & 255u) << 8) | ((((unsigned int)iqtab[(v2 >> 16) & 15u]) & 255u) << 16) | ((((unsigned int)iqtab[(v2 >> 24) & 15u]) & 255u) << 24)),
                         (((((unsigned int)iqtab[(v3 >> 0) & 15u]) & 255u) << 0) | ((((unsigned int)iqtab[(v3 >> 8) & 15u]) & 255u) << 8) | ((((unsigned int)iqtab[(v3 >> 16) & 15u]) & 255u) << 16) | ((((unsigned int)iqtab[(v3 >> 24) & 15u]) & 255u) << 24)));
            k_vstore4u_a(Wsh, sr * 9 + s0 * 2 + 1,
                         (((((unsigned int)iqtab[(v0 >> 4) & 15u]) & 255u) << 0) | ((((unsigned int)iqtab[(v0 >> 12) & 15u]) & 255u) << 8) | ((((unsigned int)iqtab[(v0 >> 20) & 15u]) & 255u) << 16) | ((((unsigned int)iqtab[(v0 >> 28) & 15u]) & 255u) << 24)),
                         (((((unsigned int)iqtab[(v1 >> 4) & 15u]) & 255u) << 0) | ((((unsigned int)iqtab[(v1 >> 12) & 15u]) & 255u) << 8) | ((((unsigned int)iqtab[(v1 >> 20) & 15u]) & 255u) << 16) | ((((unsigned int)iqtab[(v1 >> 28) & 15u]) & 255u) << 24)),
                         (((((unsigned int)iqtab[(v2 >> 4) & 15u]) & 255u) << 0) | ((((unsigned int)iqtab[(v2 >> 12) & 15u]) & 255u) << 8) | ((((unsigned int)iqtab[(v2 >> 20) & 15u]) & 255u) << 16) | ((((unsigned int)iqtab[(v2 >> 28) & 15u]) & 255u) << 24)),
                         (((((unsigned int)iqtab[(v3 >> 4) & 15u]) & 255u) << 0) | ((((unsigned int)iqtab[(v3 >> 12) & 15u]) & 255u) << 8) | ((((unsigned int)iqtab[(v3 >> 20) & 15u]) & 255u) << 16) | ((((unsigned int)iqtab[(v3 >> 28) & 15u]) & 255u) << 24)));
            k_vstore4u_a(Wsh, sr * 9 + s1 * 2,
                         (((((unsigned int)iqtab[(u0 >> 0) & 15u]) & 255u) << 0) | ((((unsigned int)iqtab[(u0 >> 8) & 15u]) & 255u) << 8) | ((((unsigned int)iqtab[(u0 >> 16) & 15u]) & 255u) << 16) | ((((unsigned int)iqtab[(u0 >> 24) & 15u]) & 255u) << 24)),
                         (((((unsigned int)iqtab[(u1 >> 0) & 15u]) & 255u) << 0) | ((((unsigned int)iqtab[(u1 >> 8) & 15u]) & 255u) << 8) | ((((unsigned int)iqtab[(u1 >> 16) & 15u]) & 255u) << 16) | ((((unsigned int)iqtab[(u1 >> 24) & 15u]) & 255u) << 24)),
                         (((((unsigned int)iqtab[(u2 >> 0) & 15u]) & 255u) << 0) | ((((unsigned int)iqtab[(u2 >> 8) & 15u]) & 255u) << 8) | ((((unsigned int)iqtab[(u2 >> 16) & 15u]) & 255u) << 16) | ((((unsigned int)iqtab[(u2 >> 24) & 15u]) & 255u) << 24)),
                         (((((unsigned int)iqtab[(u3 >> 0) & 15u]) & 255u) << 0) | ((((unsigned int)iqtab[(u3 >> 8) & 15u]) & 255u) << 8) | ((((unsigned int)iqtab[(u3 >> 16) & 15u]) & 255u) << 16) | ((((unsigned int)iqtab[(u3 >> 24) & 15u]) & 255u) << 24)));
            k_vstore4u_a(Wsh, sr * 9 + s1 * 2 + 1,
                         (((((unsigned int)iqtab[(u0 >> 4) & 15u]) & 255u) << 0) | ((((unsigned int)iqtab[(u0 >> 12) & 15u]) & 255u) << 8) | ((((unsigned int)iqtab[(u0 >> 20) & 15u]) & 255u) << 16) | ((((unsigned int)iqtab[(u0 >> 28) & 15u]) & 255u) << 24)),
                         (((((unsigned int)iqtab[(u1 >> 4) & 15u]) & 255u) << 0) | ((((unsigned int)iqtab[(u1 >> 12) & 15u]) & 255u) << 8) | ((((unsigned int)iqtab[(u1 >> 20) & 15u]) & 255u) << 16) | ((((unsigned int)iqtab[(u1 >> 28) & 15u]) & 255u) << 24)),
                         (((((unsigned int)iqtab[(u2 >> 4) & 15u]) & 255u) << 0) | ((((unsigned int)iqtab[(u2 >> 12) & 15u]) & 255u) << 8) | ((((unsigned int)iqtab[(u2 >> 20) & 15u]) & 255u) << 16) | ((((unsigned int)iqtab[(u2 >> 28) & 15u]) & 255u) << 24)),
                         (((((unsigned int)iqtab[(u3 >> 4) & 15u]) & 255u) << 0) | ((((unsigned int)iqtab[(u3 >> 12) & 15u]) & 255u) << 8) | ((((unsigned int)iqtab[(u3 >> 20) & 15u]) & 255u) << 16) | ((((unsigned int)iqtab[(u3 >> 28) & 15u]) & 255u) << 24)));
            Wsa[s0 * 128 + sr] = df * (float)(sb0 - 32);
            Wsm[s0 * 128 + sr] = 0.0f;
            Wsa[s1 * 128 + sr] = df * (float)(sb1 - 32);
            Wsm[s1 * 128 + sr] = 0.0f;
            if (lid < 64) {
                int t = lid >> 1;
                int half = lid & 1;
                int xrow = s_xrow[t];
                int xb = xrow * subn + (kc >> 5) + 2 * half;
                unsigned int x0;
                unsigned int x1;
                unsigned int x2;
                unsigned int x3;
                unsigned int x4;
                unsigned int x5;
                unsigned int x6;
                unsigned int x7;
                unsigned int x8;
                unsigned int x9;
                unsigned int x10;
                unsigned int x11;
                unsigned int x12;
                unsigned int x13;
                unsigned int x14;
                unsigned int x15;
                int xu4 = ((xrow * K + kc) >> 4) + half * 4;
                k_vload4u_a(Xq, xu4, x0, x1, x2, x3);
                k_vload4u_a(Xq, xu4 + 1, x4, x5, x6, x7);
                k_vload4u_a(Xq, xu4 + 2, x8, x9, x10, x11);
                k_vload4u_a(Xq, xu4 + 3, x12, x13, x14, x15);
                k_vstore4u_a(Xsh, t * 9 + (2 * half) * 2, x0, x1, x2, x3);
                k_vstore4u_a(Xsh, t * 9 + (2 * half) * 2 + 1, x4, x5, x6, x7);
                k_vstore4u_a(Xsh, t * 9 + (2 * half + 1) * 2, x8, x9, x10, x11);
                k_vstore4u_a(Xsh, t * 9 + (2 * half + 1) * 2 + 1, x12, x13, x14, x15);
                Asc[(2 * half) * 32 + t] = Xs[xb];
                Axs[(2 * half) * 32 + t] = Xsum[xb];
                Asc[(2 * half + 1) * 32 + t] = Xs[xb + 1];
                Axs[(2 * half + 1) * 32 + t] = Xsum[xb + 1];
            }
            BARRIER();
            ACE_LOOP_UNROLL_N(1)
            for (int s = 0; s < 4; ++s) {
                int t0 = g8 * 4;
                unsigned int x00;
                unsigned int x01;
                unsigned int x02;
                unsigned int x03;
                unsigned int x04;
                unsigned int x05;
                unsigned int x06;
                unsigned int x07;
                unsigned int x10;
                unsigned int x11;
                unsigned int x12;
                unsigned int x13;
                unsigned int x14;
                unsigned int x15;
                unsigned int x16;
                unsigned int x17;
                unsigned int x20;
                unsigned int x21;
                unsigned int x22;
                unsigned int x23;
                unsigned int x24;
                unsigned int x25;
                unsigned int x26;
                unsigned int x27;
                unsigned int x30;
                unsigned int x31;
                unsigned int x32;
                unsigned int x33;
                unsigned int x34;
                unsigned int x35;
                unsigned int x36;
                unsigned int x37;
                k_vload4u_a(Xsh, (t0 + 0) * 9 + s * 2, x00, x01, x02, x03);
                k_vload4u_a(Xsh, (t0 + 0) * 9 + s * 2 + 1, x04, x05, x06, x07);
                k_vload4u_a(Xsh, (t0 + 1) * 9 + s * 2, x10, x11, x12, x13);
                k_vload4u_a(Xsh, (t0 + 1) * 9 + s * 2 + 1, x14, x15, x16, x17);
                k_vload4u_a(Xsh, (t0 + 2) * 9 + s * 2, x20, x21, x22, x23);
                k_vload4u_a(Xsh, (t0 + 2) * 9 + s * 2 + 1, x24, x25, x26, x27);
                k_vload4u_a(Xsh, (t0 + 3) * 9 + s * 2, x30, x31, x32, x33);
                k_vload4u_a(Xsh, (t0 + 3) * 9 + s * 2 + 1, x34, x35, x36, x37);
                float sx0 = Asc[s * 32 + t0 + 0];
                float xs0 = Axs[s * 32 + t0 + 0];
                float sx1 = Asc[s * 32 + t0 + 1];
                float xs1 = Axs[s * 32 + t0 + 1];
                float sx2 = Asc[s * 32 + t0 + 2];
                float xs2 = Axs[s * 32 + t0 + 2];
                float sx3 = Asc[s * 32 + t0 + 3];
                float xs3 = Axs[s * 32 + t0 + 3];
                {
                    int row = lane + 0;
                    unsigned int w0;
                    unsigned int w1;
                    unsigned int w2;
                    unsigned int w3;
                    unsigned int w4;
                    unsigned int w5;
                    unsigned int w6;
                    unsigned int w7;
                    k_vload4u_a(Wsh, row * 9 + s * 2, w0, w1, w2, w3);
                    k_vload4u_a(Wsh, row * 9 + s * 2 + 1, w4, w5, w6, w7);
                    float wa = Wsa[s * 128 + row];
                    float wm = Wsm[s * 128 + row];
                    a0[0] = k_fma(sx0, k_fma(wa, (float)(k_dot4_i8(x00, w0, k_dot4_i8(x01, w1, k_dot4_i8(x02, w2, k_dot4_i8(x03, w3, k_dot4_i8(x04, w4, k_dot4_i8(x05, w5, k_dot4_i8(x06, w6, k_dot4_i8(x07, w7, 0))))))))), -wm * xs0), a0[0]);
                    a0[1] = k_fma(sx1, k_fma(wa, (float)(k_dot4_i8(x10, w0, k_dot4_i8(x11, w1, k_dot4_i8(x12, w2, k_dot4_i8(x13, w3, k_dot4_i8(x14, w4, k_dot4_i8(x15, w5, k_dot4_i8(x16, w6, k_dot4_i8(x17, w7, 0))))))))), -wm * xs1), a0[1]);
                    a0[2] = k_fma(sx2, k_fma(wa, (float)(k_dot4_i8(x20, w0, k_dot4_i8(x21, w1, k_dot4_i8(x22, w2, k_dot4_i8(x23, w3, k_dot4_i8(x24, w4, k_dot4_i8(x25, w5, k_dot4_i8(x26, w6, k_dot4_i8(x27, w7, 0))))))))), -wm * xs2), a0[2]);
                    a0[3] = k_fma(sx3, k_fma(wa, (float)(k_dot4_i8(x30, w0, k_dot4_i8(x31, w1, k_dot4_i8(x32, w2, k_dot4_i8(x33, w3, k_dot4_i8(x34, w4, k_dot4_i8(x35, w5, k_dot4_i8(x36, w6, k_dot4_i8(x37, w7, 0))))))))), -wm * xs3), a0[3]);
                }
                {
                    int row = lane + 32;
                    unsigned int w0;
                    unsigned int w1;
                    unsigned int w2;
                    unsigned int w3;
                    unsigned int w4;
                    unsigned int w5;
                    unsigned int w6;
                    unsigned int w7;
                    k_vload4u_a(Wsh, row * 9 + s * 2, w0, w1, w2, w3);
                    k_vload4u_a(Wsh, row * 9 + s * 2 + 1, w4, w5, w6, w7);
                    float wa = Wsa[s * 128 + row];
                    float wm = Wsm[s * 128 + row];
                    a1[0] = k_fma(sx0, k_fma(wa, (float)(k_dot4_i8(x00, w0, k_dot4_i8(x01, w1, k_dot4_i8(x02, w2, k_dot4_i8(x03, w3, k_dot4_i8(x04, w4, k_dot4_i8(x05, w5, k_dot4_i8(x06, w6, k_dot4_i8(x07, w7, 0))))))))), -wm * xs0), a1[0]);
                    a1[1] = k_fma(sx1, k_fma(wa, (float)(k_dot4_i8(x10, w0, k_dot4_i8(x11, w1, k_dot4_i8(x12, w2, k_dot4_i8(x13, w3, k_dot4_i8(x14, w4, k_dot4_i8(x15, w5, k_dot4_i8(x16, w6, k_dot4_i8(x17, w7, 0))))))))), -wm * xs1), a1[1]);
                    a1[2] = k_fma(sx2, k_fma(wa, (float)(k_dot4_i8(x20, w0, k_dot4_i8(x21, w1, k_dot4_i8(x22, w2, k_dot4_i8(x23, w3, k_dot4_i8(x24, w4, k_dot4_i8(x25, w5, k_dot4_i8(x26, w6, k_dot4_i8(x27, w7, 0))))))))), -wm * xs2), a1[2]);
                    a1[3] = k_fma(sx3, k_fma(wa, (float)(k_dot4_i8(x30, w0, k_dot4_i8(x31, w1, k_dot4_i8(x32, w2, k_dot4_i8(x33, w3, k_dot4_i8(x34, w4, k_dot4_i8(x35, w5, k_dot4_i8(x36, w6, k_dot4_i8(x37, w7, 0))))))))), -wm * xs3), a1[3]);
                }
                {
                    int row = lane + 64;
                    unsigned int w0;
                    unsigned int w1;
                    unsigned int w2;
                    unsigned int w3;
                    unsigned int w4;
                    unsigned int w5;
                    unsigned int w6;
                    unsigned int w7;
                    k_vload4u_a(Wsh, row * 9 + s * 2, w0, w1, w2, w3);
                    k_vload4u_a(Wsh, row * 9 + s * 2 + 1, w4, w5, w6, w7);
                    float wa = Wsa[s * 128 + row];
                    float wm = Wsm[s * 128 + row];
                    a2[0] = k_fma(sx0, k_fma(wa, (float)(k_dot4_i8(x00, w0, k_dot4_i8(x01, w1, k_dot4_i8(x02, w2, k_dot4_i8(x03, w3, k_dot4_i8(x04, w4, k_dot4_i8(x05, w5, k_dot4_i8(x06, w6, k_dot4_i8(x07, w7, 0))))))))), -wm * xs0), a2[0]);
                    a2[1] = k_fma(sx1, k_fma(wa, (float)(k_dot4_i8(x10, w0, k_dot4_i8(x11, w1, k_dot4_i8(x12, w2, k_dot4_i8(x13, w3, k_dot4_i8(x14, w4, k_dot4_i8(x15, w5, k_dot4_i8(x16, w6, k_dot4_i8(x17, w7, 0))))))))), -wm * xs1), a2[1]);
                    a2[2] = k_fma(sx2, k_fma(wa, (float)(k_dot4_i8(x20, w0, k_dot4_i8(x21, w1, k_dot4_i8(x22, w2, k_dot4_i8(x23, w3, k_dot4_i8(x24, w4, k_dot4_i8(x25, w5, k_dot4_i8(x26, w6, k_dot4_i8(x27, w7, 0))))))))), -wm * xs2), a2[2]);
                    a2[3] = k_fma(sx3, k_fma(wa, (float)(k_dot4_i8(x30, w0, k_dot4_i8(x31, w1, k_dot4_i8(x32, w2, k_dot4_i8(x33, w3, k_dot4_i8(x34, w4, k_dot4_i8(x35, w5, k_dot4_i8(x36, w6, k_dot4_i8(x37, w7, 0))))))))), -wm * xs3), a2[3]);
                }
                {
                    int row = lane + 96;
                    unsigned int w0;
                    unsigned int w1;
                    unsigned int w2;
                    unsigned int w3;
                    unsigned int w4;
                    unsigned int w5;
                    unsigned int w6;
                    unsigned int w7;
                    k_vload4u_a(Wsh, row * 9 + s * 2, w0, w1, w2, w3);
                    k_vload4u_a(Wsh, row * 9 + s * 2 + 1, w4, w5, w6, w7);
                    float wa = Wsa[s * 128 + row];
                    float wm = Wsm[s * 128 + row];
                    a3[0] = k_fma(sx0, k_fma(wa, (float)(k_dot4_i8(x00, w0, k_dot4_i8(x01, w1, k_dot4_i8(x02, w2, k_dot4_i8(x03, w3, k_dot4_i8(x04, w4, k_dot4_i8(x05, w5, k_dot4_i8(x06, w6, k_dot4_i8(x07, w7, 0))))))))), -wm * xs0), a3[0]);
                    a3[1] = k_fma(sx1, k_fma(wa, (float)(k_dot4_i8(x10, w0, k_dot4_i8(x11, w1, k_dot4_i8(x12, w2, k_dot4_i8(x13, w3, k_dot4_i8(x14, w4, k_dot4_i8(x15, w5, k_dot4_i8(x16, w6, k_dot4_i8(x17, w7, 0))))))))), -wm * xs1), a3[1]);
                    a3[2] = k_fma(sx2, k_fma(wa, (float)(k_dot4_i8(x20, w0, k_dot4_i8(x21, w1, k_dot4_i8(x22, w2, k_dot4_i8(x23, w3, k_dot4_i8(x24, w4, k_dot4_i8(x25, w5, k_dot4_i8(x26, w6, k_dot4_i8(x27, w7, 0))))))))), -wm * xs2), a3[2]);
                    a3[3] = k_fma(sx3, k_fma(wa, (float)(k_dot4_i8(x30, w0, k_dot4_i8(x31, w1, k_dot4_i8(x32, w2, k_dot4_i8(x33, w3, k_dot4_i8(x34, w4, k_dot4_i8(x35, w5, k_dot4_i8(x36, w6, k_dot4_i8(x37, w7, 0))))))))), -wm * xs3), a3[3]);
                }
            }            BARRIER();
        }

        ACE_LOOP_UNROLL
        for (int q = 0; q < 4; ++q) {
            int t = g8 * 4 + q;
            int p = s_pair[t];
            if (p >= 0) {
                int fa = n0 + lane;
                int fb = fa + 32;
                int o = p * 2 * N;
                Out[o + fa] = k_from_float(a0[q]);
                Out[o + N + fa] = k_from_float(a2[q]);
                Out[o + fb] = k_from_float(a1[q]);
                Out[o + N + fb] = k_from_float(a3[q]);
            }
        }
        BARRIER();
    }
}

)

ACE_KERNEL(ags_moe_expert_dp4a_tiled,
unsigned int ags_moe_t_ld4(unsigned char* W, int off) {
    return (unsigned int)((int)W[off] | ((int)W[off + 1] << 8) |
                          ((int)W[off + 2] << 16) | ((int)W[off + 3] << 24));
}
unsigned int ags_moe_t_ld4a(unsigned char* W, int off) {
    return ((const unsigned int*)W)[off >> 2];
}
unsigned int ags_moe_t_ld4u(unsigned char* W, int off) {
    int rem = off & 3;
    if (rem == 0) return ((const unsigned int*)W)[off >> 2];
    if (rem == 2) {
        int aoff = (off - 2) >> 2;
        unsigned int a = ((const unsigned int*)W)[aoff];
        unsigned int b = ((const unsigned int*)W)[aoff + 1];
        return (a >> 16) | (b << 16);
    }
    return ags_moe_t_ld4(W, off);
}
unsigned int ags_moe_t_q4k_word(unsigned char* W, int base, int j, int w) {
    unsigned int v = ags_moe_t_ld4a(W, base + 16 + 32 * (j >> 1) + w * 4);
    if ((j & 1) != 0) return (v >> 4) & 0x0f0f0f0fu;
    return v & 0x0f0f0f0fu;
}
unsigned int ags_moe_t_q5k_word(unsigned char* W, int base, int j, int w) {
    unsigned int vl = ags_moe_t_ld4a(W, base + 48 + 32 * (j >> 1) + w * 4);
    unsigned int vh = ags_moe_t_ld4a(W, base + 16 + w * 4);
    unsigned int low = vl & 0x0f0f0f0fu;
    if ((j & 1) != 0) low = (vl >> 4) & 0x0f0f0f0fu;
    unsigned int hi = ((vh >> j) & 0x01010101u) << 4;
    return low | hi;
}
unsigned int ags_moe_t_q6k_word(unsigned char* W, int base, int j, int h, int w) {
    int nseg = j >> 2;
    int seg = j & 3;
    unsigned int vl = ags_moe_t_ld4u(
        W, base + nseg * 64 + (seg & 1) * 32 + h * 16 + w * 4);
    unsigned int vh = ags_moe_t_ld4u(W, base + 128 + nseg * 32 + h * 16 + w * 4);
    unsigned int low = (vl >> ((seg >> 1) * 4)) & 0x0f0f0f0fu;
    unsigned int hi = ((vh >> (seg * 2)) & 0x03030303u) << 4;
    unsigned int q = low | hi;
    return (q + 0x60606060u) ^ 0x80808080u;
}
unsigned int ags_moe_t_iq_word(unsigned char* W, int base, int j, int w, int hi,
                               int* tab) {
    unsigned int v = ags_moe_t_ld4a(W, base + 8 + j * 16 + w * 4);
    if (hi != 0) v = (v >> 4) & 0x0f0f0f0fu;
    else v = v & 0x0f0f0f0fu;
    unsigned int b0 = v & 15u;
    unsigned int b1 = (v >> 8) & 15u;
    unsigned int b2 = (v >> 16) & 15u;
    unsigned int b3 = (v >> 24) & 15u;
    unsigned int r0 = ((unsigned int)tab[b0]) & 255u;
    unsigned int r1 = ((unsigned int)tab[b1]) & 255u;
    unsigned int r2 = ((unsigned int)tab[b2]) & 255u;
    unsigned int r3 = ((unsigned int)tab[b3]) & 255u;
    return r0 | (r1 << 8) | (r2 << 16) | (r3 << 24);
}
void ags_moe_expert_dp4a_tiled(int M, int K, int N, int top_k, int fmt, int has_pair,
                               unsigned char* Xq, float* Xs, float* Xsum,
                               unsigned char* W0, unsigned char* W1, ACE_T* Out,
                               int e_begin, int e_end, int e_shift, int* group_buf) {
    // Unified shared storage:
    //   Wsh: gate[0..255] + up[256..511] vector slots for has_pair, or
    //        down[0..511] (64 rows) for has_pair == 0 (2048 words = 8 KiB).
    //   WA/WB/WM: 256 (row, sub-block) scales per kind (1 KiB each).
    ACE_SHARED(int, Wsh, 2048);
    ACE_SHARED(float, WA, 256);
    ACE_SHARED(float, WB, 256);
    ACE_SHARED(float, WM, 256);
    ACE_SHARED(int, Xsh, 1024);
    ACE_SHARED(float, Xsc, 128);
    ACE_SHARED(float, Xsumc, 128);
    ACE_SHARED(int, iqtab, 16);
    int lid = LID;
    int bid = GID / BSIZE;
    int ne = e_end - e_begin;
    int rowtile = 32;
    if (has_pair == 0) rowtile = 64;
    int ngrp = (N + rowtile - 1) / rowtile;
    int g = bid / ngrp;
    int ng = bid - g * ngrp;
    if (g >= ne) return;
    int e = e_begin + g;
    int start = group_buf[g];
    int end = group_buf[g + 1];
    if (start >= end) return;
    if (lid == 0) {
        iqtab[0] = -127; iqtab[1] = -104; iqtab[2] = -83; iqtab[3] = -65;
        iqtab[4] = -49; iqtab[5] = -35; iqtab[6] = -22; iqtab[7] = -10;
        iqtab[8] = 1; iqtab[9] = 13; iqtab[10] = 25; iqtab[11] = 38;
        iqtab[12] = 53; iqtab[13] = 69; iqtab[14] = 89; iqtab[15] = 113;
    }
    BARRIER();
    int n0 = ng * rowtile;
    int nb = K >> 8;
    int subn = K >> 5;
    int bsize = 210;
    if (fmt == 2) bsize = 144;
    else if (fmt == 3) bsize = 176;
    else if (fmt == 6) bsize = 136;
    int stride = N;
    if (has_pair != 0) stride = 2 * N;
    int rg = lid >> 4;
    int tg = lid & 15;
    for (int base = start; base < end; base += 32) {
        int cnt = end - base;
        if (cnt > 32) cnt = 32;
        float g00 = 0.0f;
        float g01 = 0.0f;
        float g10 = 0.0f;
        float g11 = 0.0f;
        float u00 = 0.0f;
        float u01 = 0.0f;
        float u10 = 0.0f;
        float u11 = 0.0f;
        float d20 = 0.0f;
        float d21 = 0.0f;
        float d30 = 0.0f;
        float d31 = 0.0f;
        for (int kc = 0; kc < K; kc += 128) {
            int ksb0 = kc >> 5;
            int task = lid & 127;
            int wr = task >> 2;
            int sbw = task & 3;
            int sbg = ksb0 + sbw;
            int blk = sbg >> 3;
            int j = sbg & 7;
            if (lid < 128) {
                int wn0 = n0 + wr;
                float wa = 0.0f;
                float wb = 0.0f;
                float wm = 0.0f;
                unsigned int w0 = 0;
                unsigned int w1 = 0;
                unsigned int w2 = 0;
                unsigned int w3 = 0;
                unsigned int w4 = 0;
                unsigned int w5 = 0;
                unsigned int w6 = 0;
                unsigned int w7 = 0;
                if (wn0 < N) {
                    int wgr = (e - e_shift) * N + wn0;
                    int wbase = (wgr * nb + blk) * bsize;
                    if (fmt == 2 || fmt == 3) {
                        float d0 = k_f16_to_f32((unsigned short)((int)W0[wbase] |
                                                ((int)W0[wbase + 1] << 8)));
                        float dm = k_f16_to_f32((unsigned short)((int)W0[wbase + 2] |
                                                ((int)W0[wbase + 3] << 8)));
                        int sc = 0;
                        int mn = 0;
                        if (j < 4) {
                            sc = ((int)W0[wbase + 4 + j]) & 63;
                            mn = ((int)W0[wbase + 8 + j]) & 63;
                        } else {
                            sc = (((int)W0[wbase + 8 + j]) & 15) |
                                 ((((int)W0[wbase + j]) >> 6) << 4);
                            mn = (((int)W0[wbase + 8 + j]) >> 4) |
                                 ((((int)W0[wbase + 4 + j]) >> 6) << 4);
                        }
                        wa = d0 * (float)sc;
                        wb = wa;
                        wm = dm * (float)mn;
                        if (fmt == 2) {
                            w0 = ags_moe_t_q4k_word(W0, wbase, j, 0);
                            w1 = ags_moe_t_q4k_word(W0, wbase, j, 1);
                            w2 = ags_moe_t_q4k_word(W0, wbase, j, 2);
                            w3 = ags_moe_t_q4k_word(W0, wbase, j, 3);
                            w4 = ags_moe_t_q4k_word(W0, wbase, j, 4);
                            w5 = ags_moe_t_q4k_word(W0, wbase, j, 5);
                            w6 = ags_moe_t_q4k_word(W0, wbase, j, 6);
                            w7 = ags_moe_t_q4k_word(W0, wbase, j, 7);
                        } else {
                            w0 = ags_moe_t_q5k_word(W0, wbase, j, 0);
                            w1 = ags_moe_t_q5k_word(W0, wbase, j, 1);
                            w2 = ags_moe_t_q5k_word(W0, wbase, j, 2);
                            w3 = ags_moe_t_q5k_word(W0, wbase, j, 3);
                            w4 = ags_moe_t_q5k_word(W0, wbase, j, 4);
                            w5 = ags_moe_t_q5k_word(W0, wbase, j, 5);
                            w6 = ags_moe_t_q5k_word(W0, wbase, j, 6);
                            w7 = ags_moe_t_q5k_word(W0, wbase, j, 7);
                        }
                    } else if (fmt == 4) {
                        int nseg = j >> 2;
                        int seg = j & 3;
                        float d0 = k_f16_to_f32((unsigned short)((int)W0[wbase + 208] |
                                                ((int)W0[wbase + 209] << 8)));
                        int sc0 = (((int)W0[wbase + 192 + nseg * 8 + seg * 2]) ^ 128) - 128;
                        int sc1 = (((int)W0[wbase + 192 + nseg * 8 + seg * 2 + 1]) ^ 128) - 128;
                        wa = d0 * (float)sc0;
                        wb = d0 * (float)sc1;
                        wm = 0.0f;
                        w0 = ags_moe_t_q6k_word(W0, wbase, j, 0, 0);
                        w1 = ags_moe_t_q6k_word(W0, wbase, j, 0, 1);
                        w2 = ags_moe_t_q6k_word(W0, wbase, j, 0, 2);
                        w3 = ags_moe_t_q6k_word(W0, wbase, j, 0, 3);
                        w4 = ags_moe_t_q6k_word(W0, wbase, j, 1, 0);
                        w5 = ags_moe_t_q6k_word(W0, wbase, j, 1, 1);
                        w6 = ags_moe_t_q6k_word(W0, wbase, j, 1, 2);
                        w7 = ags_moe_t_q6k_word(W0, wbase, j, 1, 3);
                    } else {
                        float d0 = k_f16_to_f32((unsigned short)((int)W0[wbase] |
                                                ((int)W0[wbase + 1] << 8)));
                        int sh0 = (int)W0[wbase + 2] | ((int)W0[wbase + 3] << 8);
                        int sbyte0 = (int)W0[wbase + 4 + (j >> 1)];
                        int sl0 = (sbyte0 >> ((j & 1) * 4)) & 15;
                        int ls0 = sl0 | (((sh0 >> (2 * j)) & 3) << 4);
                        float dl0 = d0 * (float)(ls0 - 32);
                        wa = dl0;
                        wb = dl0;
                        wm = 0.0f;
                        w0 = ags_moe_t_iq_word(W0, wbase, j, 0, 0, iqtab);
                        w1 = ags_moe_t_iq_word(W0, wbase, j, 1, 0, iqtab);
                        w2 = ags_moe_t_iq_word(W0, wbase, j, 2, 0, iqtab);
                        w3 = ags_moe_t_iq_word(W0, wbase, j, 3, 0, iqtab);
                        w4 = ags_moe_t_iq_word(W0, wbase, j, 0, 1, iqtab);
                        w5 = ags_moe_t_iq_word(W0, wbase, j, 1, 1, iqtab);
                        w6 = ags_moe_t_iq_word(W0, wbase, j, 2, 1, iqtab);
                        w7 = ags_moe_t_iq_word(W0, wbase, j, 3, 1, iqtab);
                    }
                }
                if (has_pair != 0) {
                    int sidx = sbw * 32 + wr;
                    WA[sidx] = wa;
                    WB[sidx] = wb;
                    WM[sidx] = wm;
                    k_vstore4u_a(Wsh, sbw * 64 + wr, w0, w1, w2, w3);
                    k_vstore4u_a(Wsh, sbw * 64 + 32 + wr, w4, w5, w6, w7);
                } else {
                    // Down path: lid 0..127 covers rows 0..31, and the
                    // lid>=128 branch below covers rows 32..63.
                    int sidx = sbw * 64 + wr;
                    WA[sidx] = wa;
                    WB[sidx] = wb;
                    WM[sidx] = wm;
                    k_vstore4u_a(Wsh, sbw * 128 + wr, w0, w1, w2, w3);
                    k_vstore4u_a(Wsh, sbw * 128 + 64 + wr, w4, w5, w6, w7);
                }
            } else {
                if (has_pair != 0) {
                    int wn0 = n0 + wr;
                    float wa = 0.0f;
                    float wb = 0.0f;
                    float wm = 0.0f;
                    unsigned int w0 = 0;
                    unsigned int w1 = 0;
                    unsigned int w2 = 0;
                    unsigned int w3 = 0;
                    unsigned int w4 = 0;
                    unsigned int w5 = 0;
                    unsigned int w6 = 0;
                    unsigned int w7 = 0;
                    if (wn0 < N) {
                        int wgr = (e - e_shift) * N + wn0;
                        int wbase = (wgr * nb + blk) * bsize;
                        if (fmt == 2 || fmt == 3) {
                            float d0 = k_f16_to_f32((unsigned short)((int)W1[wbase] |
                                                    ((int)W1[wbase + 1] << 8)));
                            float dm = k_f16_to_f32((unsigned short)((int)W1[wbase + 2] |
                                                    ((int)W1[wbase + 3] << 8)));
                            int sc = 0;
                            int mn = 0;
                            if (j < 4) {
                                sc = ((int)W1[wbase + 4 + j]) & 63;
                                mn = ((int)W1[wbase + 8 + j]) & 63;
                            } else {
                                sc = (((int)W1[wbase + 8 + j]) & 15) |
                                     ((((int)W1[wbase + j]) >> 6) << 4);
                                mn = (((int)W1[wbase + 8 + j]) >> 4) |
                                     ((((int)W1[wbase + 4 + j]) >> 6) << 4);
                            }
                            wa = d0 * (float)sc;
                            wb = wa;
                            wm = dm * (float)mn;
                            if (fmt == 2) {
                                w0 = ags_moe_t_q4k_word(W1, wbase, j, 0);
                                w1 = ags_moe_t_q4k_word(W1, wbase, j, 1);
                                w2 = ags_moe_t_q4k_word(W1, wbase, j, 2);
                                w3 = ags_moe_t_q4k_word(W1, wbase, j, 3);
                                w4 = ags_moe_t_q4k_word(W1, wbase, j, 4);
                                w5 = ags_moe_t_q4k_word(W1, wbase, j, 5);
                                w6 = ags_moe_t_q4k_word(W1, wbase, j, 6);
                                w7 = ags_moe_t_q4k_word(W1, wbase, j, 7);
                            } else {
                                w0 = ags_moe_t_q5k_word(W1, wbase, j, 0);
                                w1 = ags_moe_t_q5k_word(W1, wbase, j, 1);
                                w2 = ags_moe_t_q5k_word(W1, wbase, j, 2);
                                w3 = ags_moe_t_q5k_word(W1, wbase, j, 3);
                                w4 = ags_moe_t_q5k_word(W1, wbase, j, 4);
                                w5 = ags_moe_t_q5k_word(W1, wbase, j, 5);
                                w6 = ags_moe_t_q5k_word(W1, wbase, j, 6);
                                w7 = ags_moe_t_q5k_word(W1, wbase, j, 7);
                            }
                        } else if (fmt == 4) {
                            int nseg = j >> 2;
                            int seg = j & 3;
                            float d0 = k_f16_to_f32((unsigned short)((int)W1[wbase + 208] |
                                                    ((int)W1[wbase + 209] << 8)));
                            int sc0 = (((int)W1[wbase + 192 + nseg * 8 + seg * 2]) ^ 128) - 128;
                            int sc1 = (((int)W1[wbase + 192 + nseg * 8 + seg * 2 + 1]) ^ 128) - 128;
                            wa = d0 * (float)sc0;
                            wb = d0 * (float)sc1;
                            wm = 0.0f;
                            w0 = ags_moe_t_q6k_word(W1, wbase, j, 0, 0);
                            w1 = ags_moe_t_q6k_word(W1, wbase, j, 0, 1);
                            w2 = ags_moe_t_q6k_word(W1, wbase, j, 0, 2);
                            w3 = ags_moe_t_q6k_word(W1, wbase, j, 0, 3);
                            w4 = ags_moe_t_q6k_word(W1, wbase, j, 1, 0);
                            w5 = ags_moe_t_q6k_word(W1, wbase, j, 1, 1);
                            w6 = ags_moe_t_q6k_word(W1, wbase, j, 1, 2);
                            w7 = ags_moe_t_q6k_word(W1, wbase, j, 1, 3);
                        } else {
                            float d0 = k_f16_to_f32((unsigned short)((int)W1[wbase] |
                                                    ((int)W1[wbase + 1] << 8)));
                            int sh0 = (int)W1[wbase + 2] | ((int)W1[wbase + 3] << 8);
                            int sbyte0 = (int)W1[wbase + 4 + (j >> 1)];
                            int sl0 = (sbyte0 >> ((j & 1) * 4)) & 15;
                            int ls0 = sl0 | (((sh0 >> (2 * j)) & 3) << 4);
                            float dl0 = d0 * (float)(ls0 - 32);
                            wa = dl0;
                            wb = dl0;
                            wm = 0.0f;
                            w0 = ags_moe_t_iq_word(W1, wbase, j, 0, 0, iqtab);
                            w1 = ags_moe_t_iq_word(W1, wbase, j, 1, 0, iqtab);
                            w2 = ags_moe_t_iq_word(W1, wbase, j, 2, 0, iqtab);
                            w3 = ags_moe_t_iq_word(W1, wbase, j, 3, 0, iqtab);
                            w4 = ags_moe_t_iq_word(W1, wbase, j, 0, 1, iqtab);
                            w5 = ags_moe_t_iq_word(W1, wbase, j, 1, 1, iqtab);
                            w6 = ags_moe_t_iq_word(W1, wbase, j, 2, 1, iqtab);
                            w7 = ags_moe_t_iq_word(W1, wbase, j, 3, 1, iqtab);
                        }
                    }
                    int sidx = 128 + sbw * 32 + wr;
                    WA[sidx] = wa;
                    WB[sidx] = wb;
                    WM[sidx] = wm;
                    k_vstore4u_a(Wsh, 256 + sbw * 64 + wr, w0, w1, w2, w3);
                    k_vstore4u_a(Wsh, 256 + sbw * 64 + 32 + wr, w4, w5, w6, w7);
                } else {
                    int wr2 = wr + 32;
                    int wn0 = n0 + wr2;
                    float wa = 0.0f;
                    float wb = 0.0f;
                    float wm = 0.0f;
                    unsigned int w0 = 0;
                    unsigned int w1 = 0;
                    unsigned int w2 = 0;
                    unsigned int w3 = 0;
                    unsigned int w4 = 0;
                    unsigned int w5 = 0;
                    unsigned int w6 = 0;
                    unsigned int w7 = 0;
                    if (wn0 < N) {
                        int wgr = (e - e_shift) * N + wn0;
                        int wbase = (wgr * nb + blk) * bsize;
                        if (fmt == 2 || fmt == 3) {
                            float d0 = k_f16_to_f32((unsigned short)((int)W0[wbase] |
                                                    ((int)W0[wbase + 1] << 8)));
                            float dm = k_f16_to_f32((unsigned short)((int)W0[wbase + 2] |
                                                    ((int)W0[wbase + 3] << 8)));
                            int sc = 0;
                            int mn = 0;
                            if (j < 4) {
                                sc = ((int)W0[wbase + 4 + j]) & 63;
                                mn = ((int)W0[wbase + 8 + j]) & 63;
                            } else {
                                sc = (((int)W0[wbase + 8 + j]) & 15) |
                                     ((((int)W0[wbase + j]) >> 6) << 4);
                                mn = (((int)W0[wbase + 8 + j]) >> 4) |
                                     ((((int)W0[wbase + 4 + j]) >> 6) << 4);
                            }
                            wa = d0 * (float)sc;
                            wb = wa;
                            wm = dm * (float)mn;
                            if (fmt == 2) {
                                w0 = ags_moe_t_q4k_word(W0, wbase, j, 0);
                                w1 = ags_moe_t_q4k_word(W0, wbase, j, 1);
                                w2 = ags_moe_t_q4k_word(W0, wbase, j, 2);
                                w3 = ags_moe_t_q4k_word(W0, wbase, j, 3);
                                w4 = ags_moe_t_q4k_word(W0, wbase, j, 4);
                                w5 = ags_moe_t_q4k_word(W0, wbase, j, 5);
                                w6 = ags_moe_t_q4k_word(W0, wbase, j, 6);
                                w7 = ags_moe_t_q4k_word(W0, wbase, j, 7);
                            } else {
                                w0 = ags_moe_t_q5k_word(W0, wbase, j, 0);
                                w1 = ags_moe_t_q5k_word(W0, wbase, j, 1);
                                w2 = ags_moe_t_q5k_word(W0, wbase, j, 2);
                                w3 = ags_moe_t_q5k_word(W0, wbase, j, 3);
                                w4 = ags_moe_t_q5k_word(W0, wbase, j, 4);
                                w5 = ags_moe_t_q5k_word(W0, wbase, j, 5);
                                w6 = ags_moe_t_q5k_word(W0, wbase, j, 6);
                                w7 = ags_moe_t_q5k_word(W0, wbase, j, 7);
                            }
                        } else if (fmt == 4) {
                            int nseg = j >> 2;
                            int seg = j & 3;
                            float d0 = k_f16_to_f32((unsigned short)((int)W0[wbase + 208] |
                                                    ((int)W0[wbase + 209] << 8)));
                            int sc0 = (((int)W0[wbase + 192 + nseg * 8 + seg * 2]) ^ 128) - 128;
                            int sc1 = (((int)W0[wbase + 192 + nseg * 8 + seg * 2 + 1]) ^ 128) - 128;
                            wa = d0 * (float)sc0;
                            wb = d0 * (float)sc1;
                            wm = 0.0f;
                            w0 = ags_moe_t_q6k_word(W0, wbase, j, 0, 0);
                            w1 = ags_moe_t_q6k_word(W0, wbase, j, 0, 1);
                            w2 = ags_moe_t_q6k_word(W0, wbase, j, 0, 2);
                            w3 = ags_moe_t_q6k_word(W0, wbase, j, 0, 3);
                            w4 = ags_moe_t_q6k_word(W0, wbase, j, 1, 0);
                            w5 = ags_moe_t_q6k_word(W0, wbase, j, 1, 1);
                            w6 = ags_moe_t_q6k_word(W0, wbase, j, 1, 2);
                            w7 = ags_moe_t_q6k_word(W0, wbase, j, 1, 3);
                        } else {
                            float d0 = k_f16_to_f32((unsigned short)((int)W0[wbase] |
                                                    ((int)W0[wbase + 1] << 8)));
                            int sh0 = (int)W0[wbase + 2] | ((int)W0[wbase + 3] << 8);
                            int sbyte0 = (int)W0[wbase + 4 + (j >> 1)];
                            int sl0 = (sbyte0 >> ((j & 1) * 4)) & 15;
                            int ls0 = sl0 | (((sh0 >> (2 * j)) & 3) << 4);
                            float dl0 = d0 * (float)(ls0 - 32);
                            wa = dl0;
                            wb = dl0;
                            wm = 0.0f;
                            w0 = ags_moe_t_iq_word(W0, wbase, j, 0, 0, iqtab);
                            w1 = ags_moe_t_iq_word(W0, wbase, j, 1, 0, iqtab);
                            w2 = ags_moe_t_iq_word(W0, wbase, j, 2, 0, iqtab);
                            w3 = ags_moe_t_iq_word(W0, wbase, j, 3, 0, iqtab);
                            w4 = ags_moe_t_iq_word(W0, wbase, j, 0, 1, iqtab);
                            w5 = ags_moe_t_iq_word(W0, wbase, j, 1, 1, iqtab);
                            w6 = ags_moe_t_iq_word(W0, wbase, j, 2, 1, iqtab);
                            w7 = ags_moe_t_iq_word(W0, wbase, j, 3, 1, iqtab);
                        }
                    }
                    int sidx = sbw * 64 + wr2;
                    WA[sidx] = wa;
                    WB[sidx] = wb;
                    WM[sidx] = wm;
                    k_vstore4u_a(Wsh, sbw * 128 + wr2, w0, w1, w2, w3);
                    k_vstore4u_a(Wsh, sbw * 128 + 64 + wr2, w4, w5, w6, w7);
                }
            }
            // Stage one 16-byte half of one (token, sub-block) activation:
            // 32 tokens x 4 sub-blocks x 2 halves = 256 threads.
            int atok = lid >> 3;
            int asb = (lid >> 1) & 3;
            int ahalf = lid & 1;
            unsigned int x0 = 0;
            unsigned int x1 = 0;
            unsigned int x2 = 0;
            unsigned int x3 = 0;
            if (atok < cnt) {
                int p = group_buf[260 + base + atok];
                int xrow = p;
                if (has_pair != 0) xrow = p / top_k;
                int vi = xrow * (K >> 4) + (kc >> 4) + asb * 2 + ahalf;
                k_vload4u_a(Xq, vi, x0, x1, x2, x3);
                if (ahalf == 0) {
                    int sidx = xrow * subn + ksb0 + asb;
                    Xsc[asb * 32 + atok] = Xs[sidx];
                    Xsumc[asb * 32 + atok] = Xsum[sidx];
                }
            } else if (ahalf == 0) {
                Xsc[asb * 32 + atok] = 0.0f;
                Xsumc[asb * 32 + atok] = 0.0f;
            }
            k_vstore4u_a(Xsh, asb * 64 + ahalf * 32 + atok, x0, x1, x2, x3);
            BARRIER();
            if (has_pair != 0) {
                int row0 = rg * 2;
                int row1 = row0 + 1;
                ACE_LOOP_UNROLL_N(1)
                for (int sb = 0; sb < 4; ++sb) {
                    int sidx0 = sb * 32 + row0;
                    int sidx1 = sb * 32 + row1;
                    float gsa0 = WA[sidx0];
                    float gsb0 = WB[sidx0];
                    float gm0 = WM[sidx0];
                    float gsa1 = WA[sidx1];
                    float gsb1 = WB[sidx1];
                    float gm1 = WM[sidx1];
                    float usa0 = WA[128 + sidx0];
                    float usb0 = WB[128 + sidx0];
                    float um0 = WM[128 + sidx0];
                    float usa1 = WA[128 + sidx1];
                    float usb1 = WB[128 + sidx1];
                    float um1 = WM[128 + sidx1];
                    unsigned int wg00;
                    unsigned int wg01;
                    unsigned int wg02;
                    unsigned int wg03;
                    unsigned int wg04;
                    unsigned int wg05;
                    unsigned int wg06;
                    unsigned int wg07;
                    unsigned int wg10;
                    unsigned int wg11;
                    unsigned int wg12;
                    unsigned int wg13;
                    unsigned int wg14;
                    unsigned int wg15;
                    unsigned int wg16;
                    unsigned int wg17;
                    unsigned int wu00;
                    unsigned int wu01;
                    unsigned int wu02;
                    unsigned int wu03;
                    unsigned int wu04;
                    unsigned int wu05;
                    unsigned int wu06;
                    unsigned int wu07;
                    unsigned int wu10;
                    unsigned int wu11;
                    unsigned int wu12;
                    unsigned int wu13;
                    unsigned int wu14;
                    unsigned int wu15;
                    unsigned int wu16;
                    unsigned int wu17;
                    k_vload4u_a(Wsh, sb * 64 + row0, wg00, wg01, wg02, wg03);
                    k_vload4u_a(Wsh, sb * 64 + 32 + row0, wg04, wg05, wg06, wg07);
                    k_vload4u_a(Wsh, sb * 64 + row1, wg10, wg11, wg12, wg13);
                    k_vload4u_a(Wsh, sb * 64 + 32 + row1, wg14, wg15, wg16, wg17);
                    k_vload4u_a(Wsh, 256 + sb * 64 + row0, wu00, wu01, wu02, wu03);
                    k_vload4u_a(Wsh, 256 + sb * 64 + 32 + row0, wu04, wu05, wu06, wu07);
                    k_vload4u_a(Wsh, 256 + sb * 64 + row1, wu10, wu11, wu12, wu13);
                    k_vload4u_a(Wsh, 256 + sb * 64 + 32 + row1, wu14, wu15, wu16, wu17);
                    if (tg < cnt) {
                        int xi = sb * 64 + tg;
                        unsigned int x0;
                        unsigned int x1;
                        unsigned int x2;
                        unsigned int x3;
                        unsigned int x4;
                        unsigned int x5;
                        unsigned int x6;
                        unsigned int x7;
                        k_vload4u_a(Xsh, xi, x0, x1, x2, x3);
                        k_vload4u_a(Xsh, xi + 32, x4, x5, x6, x7);
                        float xs = Xsc[sb * 32 + tg];
                        float xsum = Xsumc[sb * 32 + tg];
                        int d0 = k_vdot4_i8(x0, x1, x2, x3, wg00, wg01, wg02, wg03);
                        int d1 = k_vdot4_i8(x4, x5, x6, x7, wg04, wg05, wg06, wg07);
                        g00 += xs * (gsa0 * (float)d0 + gsb0 * (float)d1 - gm0 * xsum);
                        d0 = k_vdot4_i8(x0, x1, x2, x3, wg10, wg11, wg12, wg13);
                        d1 = k_vdot4_i8(x4, x5, x6, x7, wg14, wg15, wg16, wg17);
                        g10 += xs * (gsa1 * (float)d0 + gsb1 * (float)d1 - gm1 * xsum);
                        d0 = k_vdot4_i8(x0, x1, x2, x3, wu00, wu01, wu02, wu03);
                        d1 = k_vdot4_i8(x4, x5, x6, x7, wu04, wu05, wu06, wu07);
                        u00 += xs * (usa0 * (float)d0 + usb0 * (float)d1 - um0 * xsum);
                        d0 = k_vdot4_i8(x0, x1, x2, x3, wu10, wu11, wu12, wu13);
                        d1 = k_vdot4_i8(x4, x5, x6, x7, wu14, wu15, wu16, wu17);
                        u10 += xs * (usa1 * (float)d0 + usb1 * (float)d1 - um1 * xsum);
                    }
                    if (tg + 16 < cnt) {
                        int xi = sb * 64 + tg + 16;
                        unsigned int x0;
                        unsigned int x1;
                        unsigned int x2;
                        unsigned int x3;
                        unsigned int x4;
                        unsigned int x5;
                        unsigned int x6;
                        unsigned int x7;
                        k_vload4u_a(Xsh, xi, x0, x1, x2, x3);
                        k_vload4u_a(Xsh, xi + 32, x4, x5, x6, x7);
                        float xs = Xsc[sb * 32 + tg + 16];
                        float xsum = Xsumc[sb * 32 + tg + 16];
                        int d0 = k_vdot4_i8(x0, x1, x2, x3, wg00, wg01, wg02, wg03);
                        int d1 = k_vdot4_i8(x4, x5, x6, x7, wg04, wg05, wg06, wg07);
                        g01 += xs * (gsa0 * (float)d0 + gsb0 * (float)d1 - gm0 * xsum);
                        d0 = k_vdot4_i8(x0, x1, x2, x3, wg10, wg11, wg12, wg13);
                        d1 = k_vdot4_i8(x4, x5, x6, x7, wg14, wg15, wg16, wg17);
                        g11 += xs * (gsa1 * (float)d0 + gsb1 * (float)d1 - gm1 * xsum);
                        d0 = k_vdot4_i8(x0, x1, x2, x3, wu00, wu01, wu02, wu03);
                        d1 = k_vdot4_i8(x4, x5, x6, x7, wu04, wu05, wu06, wu07);
                        u01 += xs * (usa0 * (float)d0 + usb0 * (float)d1 - um0 * xsum);
                        d0 = k_vdot4_i8(x0, x1, x2, x3, wu10, wu11, wu12, wu13);
                        d1 = k_vdot4_i8(x4, x5, x6, x7, wu14, wu15, wu16, wu17);
                        u11 += xs * (usa1 * (float)d0 + usb1 * (float)d1 - um1 * xsum);
                    }
                }
            } else {
                int row0 = rg * 4;
                int row1 = row0 + 1;
                int row2 = row0 + 2;
                int row3 = row0 + 3;
                ACE_LOOP_UNROLL_N(1)
                for (int sb = 0; sb < 4; ++sb) {
                    int sidx0 = sb * 64 + row0;
                    int sidx1 = sb * 64 + row1;
                    int sidx2 = sb * 64 + row2;
                    int sidx3 = sb * 64 + row3;
                    float sa0 = WA[sidx0];
                    float sb0 = WB[sidx0];
                    float sm0 = WM[sidx0];
                    float sa1 = WA[sidx1];
                    float sb1 = WB[sidx1];
                    float sm1 = WM[sidx1];
                    float sa2 = WA[sidx2];
                    float sb2 = WB[sidx2];
                    float sm2 = WM[sidx2];
                    float sa3 = WA[sidx3];
                    float sb3 = WB[sidx3];
                    float sm3 = WM[sidx3];
                    unsigned int w00;
                    unsigned int w01;
                    unsigned int w02;
                    unsigned int w03;
                    unsigned int w04;
                    unsigned int w05;
                    unsigned int w06;
                    unsigned int w07;
                    unsigned int w10;
                    unsigned int w11;
                    unsigned int w12;
                    unsigned int w13;
                    unsigned int w14;
                    unsigned int w15;
                    unsigned int w16;
                    unsigned int w17;
                    unsigned int w20;
                    unsigned int w21;
                    unsigned int w22;
                    unsigned int w23;
                    unsigned int w24;
                    unsigned int w25;
                    unsigned int w26;
                    unsigned int w27;
                    unsigned int w30;
                    unsigned int w31;
                    unsigned int w32;
                    unsigned int w33;
                    unsigned int w34;
                    unsigned int w35;
                    unsigned int w36;
                    unsigned int w37;
                    k_vload4u_a(Wsh, sb * 128 + row0, w00, w01, w02, w03);
                    k_vload4u_a(Wsh, sb * 128 + 64 + row0, w04, w05, w06, w07);
                    k_vload4u_a(Wsh, sb * 128 + row1, w10, w11, w12, w13);
                    k_vload4u_a(Wsh, sb * 128 + 64 + row1, w14, w15, w16, w17);
                    k_vload4u_a(Wsh, sb * 128 + row2, w20, w21, w22, w23);
                    k_vload4u_a(Wsh, sb * 128 + 64 + row2, w24, w25, w26, w27);
                    k_vload4u_a(Wsh, sb * 128 + row3, w30, w31, w32, w33);
                    k_vload4u_a(Wsh, sb * 128 + 64 + row3, w34, w35, w36, w37);
                    if (tg < cnt) {
                        int xi = sb * 64 + tg;
                        unsigned int x0;
                        unsigned int x1;
                        unsigned int x2;
                        unsigned int x3;
                        unsigned int x4;
                        unsigned int x5;
                        unsigned int x6;
                        unsigned int x7;
                        k_vload4u_a(Xsh, xi, x0, x1, x2, x3);
                        k_vload4u_a(Xsh, xi + 32, x4, x5, x6, x7);
                        float xs = Xsc[sb * 32 + tg];
                        float xsum = Xsumc[sb * 32 + tg];
                        int d0 = k_vdot4_i8(x0, x1, x2, x3, w00, w01, w02, w03);
                        int d1 = k_vdot4_i8(x4, x5, x6, x7, w04, w05, w06, w07);
                        g00 += xs * (sa0 * (float)d0 + sb0 * (float)d1 - sm0 * xsum);
                        d0 = k_vdot4_i8(x0, x1, x2, x3, w10, w11, w12, w13);
                        d1 = k_vdot4_i8(x4, x5, x6, x7, w14, w15, w16, w17);
                        g10 += xs * (sa1 * (float)d0 + sb1 * (float)d1 - sm1 * xsum);
                        d0 = k_vdot4_i8(x0, x1, x2, x3, w20, w21, w22, w23);
                        d1 = k_vdot4_i8(x4, x5, x6, x7, w24, w25, w26, w27);
                        g01 += xs * (sa2 * (float)d0 + sb2 * (float)d1 - sm2 * xsum);
                        d0 = k_vdot4_i8(x0, x1, x2, x3, w30, w31, w32, w33);
                        d1 = k_vdot4_i8(x4, x5, x6, x7, w34, w35, w36, w37);
                        g11 += xs * (sa3 * (float)d0 + sb3 * (float)d1 - sm3 * xsum);
                    }
                    if (tg + 16 < cnt) {
                        int xi = sb * 64 + tg + 16;
                        unsigned int x0;
                        unsigned int x1;
                        unsigned int x2;
                        unsigned int x3;
                        unsigned int x4;
                        unsigned int x5;
                        unsigned int x6;
                        unsigned int x7;
                        k_vload4u_a(Xsh, xi, x0, x1, x2, x3);
                        k_vload4u_a(Xsh, xi + 32, x4, x5, x6, x7);
                        float xs = Xsc[sb * 32 + tg + 16];
                        float xsum = Xsumc[sb * 32 + tg + 16];
                        int d0 = k_vdot4_i8(x0, x1, x2, x3, w00, w01, w02, w03);
                        int d1 = k_vdot4_i8(x4, x5, x6, x7, w04, w05, w06, w07);
                        d20 += xs * (sa0 * (float)d0 + sb0 * (float)d1 - sm0 * xsum);
                        d0 = k_vdot4_i8(x0, x1, x2, x3, w10, w11, w12, w13);
                        d1 = k_vdot4_i8(x4, x5, x6, x7, w14, w15, w16, w17);
                        d30 += xs * (sa1 * (float)d0 + sb1 * (float)d1 - sm1 * xsum);
                        d0 = k_vdot4_i8(x0, x1, x2, x3, w20, w21, w22, w23);
                        d1 = k_vdot4_i8(x4, x5, x6, x7, w24, w25, w26, w27);
                        d21 += xs * (sa2 * (float)d0 + sb2 * (float)d1 - sm2 * xsum);
                        d0 = k_vdot4_i8(x0, x1, x2, x3, w30, w31, w32, w33);
                        d1 = k_vdot4_i8(x4, x5, x6, x7, w34, w35, w36, w37);
                        d31 += xs * (sa3 * (float)d0 + sb3 * (float)d1 - sm3 * xsum);
                    }
                }
            }
            BARRIER();
        }
        if (has_pair != 0) {
            int row0 = rg * 2;
            int row1 = row0 + 1;
            int nrow0 = n0 + row0;
            int nrow1 = n0 + row1;
            if (tg < cnt) {
                int p = group_buf[260 + base + tg];
                if (nrow0 < N) {
                    Out[p * stride + nrow0] = k_from_float(g00);
                    Out[p * stride + N + nrow0] = k_from_float(u00);
                }
                if (nrow1 < N) {
                    Out[p * stride + nrow1] = k_from_float(g10);
                    Out[p * stride + N + nrow1] = k_from_float(u10);
                }
            }
            if (tg + 16 < cnt) {
                int p = group_buf[260 + base + tg + 16];
                if (nrow0 < N) {
                    Out[p * stride + nrow0] = k_from_float(g01);
                    Out[p * stride + N + nrow0] = k_from_float(u01);
                }
                if (nrow1 < N) {
                    Out[p * stride + nrow1] = k_from_float(g11);
                    Out[p * stride + N + nrow1] = k_from_float(u11);
                }
            }
        } else {
            int row0 = rg * 4;
            int row1 = row0 + 1;
            int row2 = row0 + 2;
            int row3 = row0 + 3;
            int nrow0 = n0 + row0;
            int nrow1 = n0 + row1;
            int nrow2 = n0 + row2;
            int nrow3 = n0 + row3;
            if (tg < cnt) {
                int p = group_buf[260 + base + tg];
                if (nrow0 < N) Out[p * stride + nrow0] = k_from_float(g00);
                if (nrow1 < N) Out[p * stride + nrow1] = k_from_float(g10);
                if (nrow2 < N) Out[p * stride + nrow2] = k_from_float(g01);
                if (nrow3 < N) Out[p * stride + nrow3] = k_from_float(g11);
            }
            if (tg + 16 < cnt) {
                int p = group_buf[260 + base + tg + 16];
                if (nrow0 < N) Out[p * stride + nrow0] = k_from_float(d20);
                if (nrow1 < N) Out[p * stride + nrow1] = k_from_float(d30);
                if (nrow2 < N) Out[p * stride + nrow2] = k_from_float(d21);
                if (nrow3 < N) Out[p * stride + nrow3] = k_from_float(d31);
            }
        }
    }
}
)

#ifndef AGSERVE_KERNELS_ONLY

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
            if (e > 512 || topk > 64) {
                return Status::Error(StatusCode::kInvalidArgument,
                                     "mixture_of_experts: router expects E <= 512, top_k <= 64");
            }
            // perm (expert id -> physical slot remap) is optional. The Vulkan
            // backend rejects null buffer handles and turns buffer params into
            // always-live SSBOs, so alias perm to idx (same element type) when
            // absent; has_perm = 0 keeps the kernel from ever reading it.
            int has_perm = a->perm ? 1 : 0;
            void* args[] = {&m, &e, &topk, AceBuffer(a->router_logits),
                            AceBuffer(a->shared_logits), AceBuffer(a->idx),
                            AceBuffer(a->weights), AceBuffer(a->sg),
                            a->perm ? AceBuffer(a->perm) : AceBuffer(a->idx),
                            &has_perm};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0,
                           sizeof(int)};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_router(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(m) * 256, 256, args, sizes, 10);
        } else if (a->kind == 1) {
            // Build the expert-grouped token list and run the grouped prefill
            // path for M > 1 when the full expert set is resident on this
            // device (single-device or an expert-range slice).
            auto launch_group = [&]() -> ace_error_t {
                void* gargs[] = {&m, &topk, &e_begin, &e_end, AceBuffer(a->idx),
                                 AceBuffer(a->moe_scratch)};
                int gsizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), 0, 0};
                int ne_loc = e_end - e_begin;
                ace_error_t ge = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_group(),
                                                   ACE_DTYPE_FLOAT32,
                                                   static_cast<size_t>(ne_loc) * 256, 256,
                                                   gargs, gsizes, 6);
                if (ge != ACE_OK) return ge;
                return LaunchKernelAsync(dev, stream, _ace_get_ags_moe_group_scat(),
                                         ACE_DTYPE_FLOAT32,
                                         static_cast<size_t>(ne_loc) * 256, 256,
                                         gargs, gsizes, 6);
            };
            bool can_group = (m > 1 && e <= 256 && e_begin >= 0 && e_end > e_begin &&
                              m * topk < 130000 &&
                              slot_count == 0 && a->moe_scratch != nullptr &&
                              (fmt_gu == 2 || fmt_gu == 3 || fmt_gu == 4 || fmt_gu == 6) &&
                              (d % 256) == 0 && (inter % 32) == 0);
            if (can_group) {
                // Partial expert slices (hot/cold split): zero gu rows for
                // pairs routed to a peer device (grouped kernels only write
                // this slice's pairs).
                if (slot_count != 0 || e_begin != 0 || e_end != e) {
                    int zwidth = 2 * inter;
                    int ztotal = m * topk * zwidth;
                    void* zargs[] = {&ztotal, &zwidth, &e_begin, &e_end,
                                     AceBuffer(a->idx),
                                     a->expert_slots ? AceBuffer(a->expert_slots)
                                                     : AceBuffer(a->idx),
                                     &slot_count, AceBuffer(a->gu)};
                    int zsizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                                    0, 0, sizeof(int), 0};
                    err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_slice_zero(),
                                            ACE_DTYPE_FLOAT32,
                                            static_cast<size_t>(ztotal), 256, zargs,
                                            zsizes, 8);
                    if (err != ACE_OK) return CheckAce(err, "moe slice zero gu");
                }
                bool dp4a = (m >= 16) && (a->xq && a->xs && a->xsum) && (d <= 8192) &&
                            (fmt_gu == 2 || fmt_gu == 3 || fmt_gu == 4 || fmt_gu == 6);
                auto qtime0 = std::chrono::steady_clock::now();
                if (dp4a) {
                    void* qargs[] = {&m, &d, AceBuffer(a->x), AceBuffer(a->xq),
                                     AceBuffer(a->xs), AceBuffer(a->xsum)};
                    int qsizes[] = {sizeof(int), sizeof(int), 0, 0, 0, 0};
                    err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_quant_i8(),
                                            ACE_DTYPE_FLOAT32,
                                            static_cast<size_t>(m) * (d >> 5), 256,
                                            qargs, qsizes, 6);
                    if (err != ACE_OK) return CheckAce(err, "moe quant act");
                }
                if (std::getenv("Q4_MOE_TIMING")) {
                    double qms = std::chrono::duration<double, std::milli>(
                                     std::chrono::steady_clock::now() - qtime0).count();
                    std::fprintf(stderr, "[moegu] quant %.3fms\n", qms);
                }
                auto qtime1 = std::chrono::steady_clock::now();
                err = launch_group();
                if (err != ACE_OK) return CheckAce(err, "moe group");
                if (std::getenv("Q4_MOE_TIMING")) {
                    double qms = std::chrono::duration<double, std::milli>(
                                     std::chrono::steady_clock::now() - qtime1).count();
                    std::fprintf(stderr, "[moegu] group %.3fms\n", qms);
                }
                int ne = e_end - e_begin;
                if (dp4a) {
                    int has_pair = 1;
                    void* dargs[] = {&m, &d, &inter, &topk, &fmt_gu, &has_pair,
                                     AceBuffer(a->xq), AceBuffer(a->xs), AceBuffer(a->xsum),
                                     AceBuffer(a->w_gate_exps), AceBuffer(a->w_up_exps),
                                     AceBuffer(a->gu), &e_begin, &e_end, &e_shift,
                                     AceBuffer(a->moe_scratch)};
                    int dsizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                                    sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0,
                                    sizeof(int), sizeof(int), sizeof(int), 0};
                    auto qtime2 = std::chrono::steady_clock::now();
                    // Above the crossover batch size the shared-memory tiled
                    // kernel (one expert x 32-row tile, 32-token tiles, weights
                    // decoded once per token tile) beats the 8-token dp4a
                    // kernel; below it the 8-token kernel avoids masked token
                    // lanes when few tokens route to each expert.
                    static const bool no_moe_tl = std::getenv("Q4_MOE_NO_TL") != nullptr;
                    static const bool no_tl_gu5 = std::getenv("Q4_MOE_NO_TL_GU5") != nullptr;
                    static const bool no_tl_iq = std::getenv("Q4_MOE_NO_TL_IQ") != nullptr;
                    if (fmt_gu == 2 && (inter % 64) == 0 && (d % 128) == 0 && m >= 32 && !no_moe_tl) {
                        size_t max_tiles = static_cast<size_t>(m * topk) / 32 + static_cast<size_t>(ne);
                        err = LaunchKernelAsync(dev, stream,
                                                _ace_get_ags_moe_gu_q4k_tl(),
                                                ACE_DTYPE_FLOAT32,
                                                max_tiles * static_cast<size_t>(inter >> 6) * 256,
                                                256, dargs, dsizes, 16);
                    } else if (fmt_gu == 2 && (inter % 64) == 0 && (d % 128) == 0 && m >= 32) {
                        err = LaunchKernelAsync(dev, stream,
                                                _ace_get_ags_moe_gu_q4k_pk(),
                                                ACE_DTYPE_FLOAT32,
                                                static_cast<size_t>(ne) * (inter >> 6) * 256,
                                                256, dargs, dsizes, 16);
                    } else if (fmt_gu == 3 && (inter % 64) == 0 && (d % 128) == 0 && m >= 32 && !no_moe_tl && !no_tl_gu5) {
                        size_t max_tiles = static_cast<size_t>(m * topk) / 32 + static_cast<size_t>(ne);
                        err = LaunchKernelAsync(dev, stream,
                                                _ace_get_ags_moe_gu_q5k_tl(),
                                                ACE_DTYPE_FLOAT32,
                                                max_tiles * static_cast<size_t>(inter >> 6) * 256,
                                                256, dargs, dsizes, 16);
                    } else if (fmt_gu == 3 && (inter % 64) == 0 && (d % 128) == 0 && m >= 32) {
                        err = LaunchKernelAsync(dev, stream,
                                                _ace_get_ags_moe_gu_q5k_pk(),
                                                ACE_DTYPE_FLOAT32,
                                                static_cast<size_t>(ne) * (inter >> 6) * 256,
                                                256, dargs, dsizes, 16);
                    } else if (fmt_gu == 6 && (inter % 64) == 0 && (d % 128) == 0 && m >= 32 && !no_moe_tl && !no_tl_iq) {
                        size_t max_tiles = static_cast<size_t>(m * topk) / 32 + static_cast<size_t>(ne);
                        err = LaunchKernelAsync(dev, stream,
                                                _ace_get_ags_moe_gu_iq4xs_tl(),
                                                ACE_DTYPE_FLOAT32,
                                                max_tiles * static_cast<size_t>(inter >> 6) * 256,
                                                256, dargs, dsizes, 16);
                    } else if (fmt_gu == 6 && (inter % 64) == 0 && (d % 128) == 0 && m >= 32) {
                        err = LaunchKernelAsync(dev, stream,
                                                _ace_get_ags_moe_gu_iq4xs_pk(),
                                                ACE_DTYPE_FLOAT32,
                                                static_cast<size_t>(ne) * (inter >> 6) * 256,
                                                256, dargs, dsizes, 16);
                    } else if (m >= 384) {
                        err = LaunchKernelAsync(dev, stream,
                                                _ace_get_ags_moe_expert_dp4a_tiled(),
                                                ACE_DTYPE_FLOAT32,
                                                static_cast<size_t>(ne) * ((inter + 31) / 32) * 256,
                                                256, dargs, dsizes, 16);
                    } else {
                        err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_expert_dp4a(),
                                                ACE_DTYPE_FLOAT32,
                                                static_cast<size_t>(ne) * ((inter + 31) / 32) * 256,
                                                256, dargs, dsizes, 16);
                    }
                    if (std::getenv("Q4_MOE_TIMING")) {
                        double qms = std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now() - qtime2).count();
                        std::fprintf(stderr, "[moegu] expert %.3fms\n", qms);
                    }
                    return CheckAce(err, "moe expert gu dp4a");
                }
                int Rg = 32;
                int lanes = 8;
                int grouped = 1;
                void* margs[] = {&m, &d, &inter, &topk, &fmt_gu, AceBuffer(a->x),
                                 AceBuffer(a->idx), AceBuffer(a->w_gate_exps),
                                 AceBuffer(a->w_up_exps), AceBuffer(a->gu),
                                 &e_begin, &e_end, &e_shift, AceBuffer(a->idx),
                                 &slot_count, &Rg, &lanes, &grouped,
                                 AceBuffer(a->moe_scratch)};
                int msizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                                0, 0, 0, 0, 0, sizeof(int), sizeof(int), sizeof(int), 0,
                                sizeof(int), sizeof(int), sizeof(int), sizeof(int), 0};
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_expert_gu_merged(),
                                        ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(ne) * (inter / 32) * 256, 256,
                                        margs, msizes, 19);
                return CheckAce(err, "moe expert gu grouped");
            }
            // Split-K on GPU devices only for large batches (long prefill);
            // decode (small m) is memory-bound and stays single-pass.
            int split = 1;
            if (a->moe_scratch && a->moe_split_threshold > 0 && !IsCpuDevice(dev)) {
                split = MoeSplitFor(static_cast<int64_t>(m) * topk * inter,
                                    a->moe_split_threshold, kMoeSplitMaxGu);
                // Keep the fixed-size split scratch in bounds (gu writes
                // m*topk*2*inter*split partials).
                int64_t total_out = static_cast<int64_t>(m) * topk * 2 * inter;
                while (split > 1 && total_out * split > agserve::core::kMoeScratchFloats) split >>= 1;
                if (split < 2) split = 1;
            }
            // expert_slots / moe_scratch may be null (no slot list; split==1
            // disables the scratch path). Vulkan rejects null buffer handles,
            // so alias them to live buffers of the same element type; the
            // kernel guards both with slot_count / split and never reads or
            // writes the aliases.
            void* args[] = {&m, &d, &inter, &topk, &fmt_gu, AceBuffer(a->x), AceBuffer(a->idx),
                            AceBuffer(a->w_gate_exps), AceBuffer(a->w_up_exps), AceBuffer(a->gu),
                            &e_begin, &e_end, &e_shift,
                            a->expert_slots ? AceBuffer(a->expert_slots) : AceBuffer(a->idx),
                            &slot_count, &split,
                            a->moe_scratch ? AceBuffer(a->moe_scratch) : AceBuffer(a->gu)};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                           0, 0, 0, 0, 0, sizeof(int), sizeof(int), sizeof(int), 0, sizeof(int),
                           sizeof(int), 0};
            // Decode (m=1) gate/up GEMV uses the coalesced K-parallel merged
            // kernel: R rows of one (t,k) share one activation LDS load and
            // 256/R lanes read consecutive 32-element weight sub-blocks.
            // R is chosen purely from (fmt, inter) by ags_moe_gu_merged_r, so
            // no device-specific logic is needed here.
            int R = ags_moe_gu_merged_r(fmt_gu, inter);
            if (m == 1 && split == 1 && (d % 32) == 0 &&
                (fmt_gu == 2 || fmt_gu == 3 || fmt_gu == 4 || fmt_gu == 6)) {
                int lanes = 256 / R;
                int grouped = 0;
                void* margs[] = {&m, &d, &inter, &topk, &fmt_gu, AceBuffer(a->x),
                                 AceBuffer(a->idx), AceBuffer(a->w_gate_exps),
                                 AceBuffer(a->w_up_exps), AceBuffer(a->gu),
                                 &e_begin, &e_end, &e_shift,
                                 a->expert_slots ? AceBuffer(a->expert_slots) : AceBuffer(a->idx),
                                 &slot_count, &R, &lanes, &grouped,
                                 a->moe_scratch ? AceBuffer(a->moe_scratch) : AceBuffer(a->idx)};
                int msizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                                0, 0, 0, 0, 0, sizeof(int), sizeof(int), sizeof(int), 0,
                                sizeof(int), sizeof(int), sizeof(int), sizeof(int), 0};
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_expert_gu_merged(),
                                        ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(m) * topk * (inter / R) * 256, 256,
                                        margs, msizes, 19);
            } else {
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_expert_gu(), ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(m) * topk * inter * split, 128,
                                        args, sizes, 17);
            }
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
            auto launch_group = [&]() -> ace_error_t {
                void* gargs[] = {&m, &topk, &e_begin, &e_end, AceBuffer(a->idx),
                                 AceBuffer(a->moe_scratch)};
                int gsizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), 0, 0};
                int ne_loc = e_end - e_begin;
                ace_error_t ge = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_group(),
                                                   ACE_DTYPE_FLOAT32,
                                                   static_cast<size_t>(ne_loc) * 256, 256,
                                                   gargs, gsizes, 6);
                if (ge != ACE_OK) return ge;
                return LaunchKernelAsync(dev, stream, _ace_get_ags_moe_group_scat(),
                                         ACE_DTYPE_FLOAT32,
                                         static_cast<size_t>(ne_loc) * 256, 256,
                                         gargs, gsizes, 6);
            };
            bool can_group = (m > 1 && e <= 256 && e_begin >= 0 && e_end > e_begin &&
                              m * topk < 130000 &&
                              slot_count == 0 && a->moe_scratch != nullptr &&
                              (fmt_down == 3 || fmt_down == 4) &&
                              (inter % 256) == 0 && (d % 32) == 0);
            if (can_group) {
                // Partial expert slices (hot/cold split): zero ye rows for
                // pairs routed to a peer device before this slice writes its
                // own pairs, so the merge can sum both devices' partials.
                if (slot_count != 0 || e_begin != 0 || e_end != e) {
                    int zwidth = d;
                    int ztotal = m * topk * zwidth;
                    void* zargs[] = {&ztotal, &zwidth, &e_begin, &e_end,
                                     AceBuffer(a->idx),
                                     a->expert_slots ? AceBuffer(a->expert_slots)
                                                     : AceBuffer(a->idx),
                                     &slot_count, AceBuffer(a->ye)};
                    int zsizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                                    0, 0, sizeof(int), 0};
                    err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_slice_zero(),
                                            ACE_DTYPE_FLOAT32,
                                            static_cast<size_t>(ztotal), 256, zargs,
                                            zsizes, 8);
                    if (err != ACE_OK) return CheckAce(err, "moe slice zero ye");
                }
                bool dp4a = (m >= 16) && (a->xq && a->xs && a->xsum) &&
                            (fmt_down == 3 || fmt_down == 4) && (inter <= 8192);
                int pairs = m * topk;
                if (dp4a) {
                    void* qargs[] = {&pairs, &inter, AceBuffer(a->act), AceBuffer(a->xq),
                                     AceBuffer(a->xs), AceBuffer(a->xsum)};
                    int qsizes[] = {sizeof(int), sizeof(int), 0, 0, 0, 0};
                    err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_quant_i8(),
                                            ACE_DTYPE_FLOAT32,
                                            static_cast<size_t>(pairs) * (inter >> 5), 256,
                                            qargs, qsizes, 6);
                    if (err != ACE_OK) return CheckAce(err, "moe quant act down");
                }
                err = launch_group();
                if (err != ACE_OK) return CheckAce(err, "moe group");
                int ne = e_end - e_begin;
                if (dp4a) {
                    int has_pair = 0;
                    void* dargs[] = {&m, &inter, &d, &topk, &fmt_down, &has_pair,
                                     AceBuffer(a->xq), AceBuffer(a->xs), AceBuffer(a->xsum),
                                     AceBuffer(a->w_down_exps), AceBuffer(a->w_down_exps),
                                     AceBuffer(a->ye), &e_begin, &e_end, &e_shift,
                                     AceBuffer(a->moe_scratch)};
                    int dsizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                                    sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0,
                                    sizeof(int), sizeof(int), sizeof(int), 0};
                    static const bool no_moe_tl_dn = std::getenv("Q4_MOE_NO_TL") != nullptr;
                    static const bool no_tl_dn5 = std::getenv("Q4_MOE_NO_TL_DN5") != nullptr;
                    if (fmt_down == 3 && (d % 128) == 0 && m >= 32 && !no_moe_tl_dn && !no_tl_dn5) {
                        size_t max_tiles = static_cast<size_t>(m * topk) / 32 + static_cast<size_t>(ne);
                        err = LaunchKernelAsync(dev, stream,
                                                _ace_get_ags_moe_dn_q5k_tl(),
                                                ACE_DTYPE_FLOAT32,
                                                max_tiles * static_cast<size_t>(d >> 7) * 256,
                                                256, dargs, dsizes, 16);
                    } else if (fmt_down == 3 && (d % 128) == 0 && m >= 32) {
                        err = LaunchKernelAsync(dev, stream,
                                                _ace_get_ags_moe_dn_q5k_pk(),
                                                ACE_DTYPE_FLOAT32,
                                                static_cast<size_t>(ne) * (d >> 7) * 256,
                                                256, dargs, dsizes, 16);
                    } else if (m >= 384) {
                        err = LaunchKernelAsync(dev, stream,
                                                _ace_get_ags_moe_expert_dp4a_tiled(),
                                                ACE_DTYPE_FLOAT32,
                                                static_cast<size_t>(ne) * ((d + 63) / 64) * 256,
                                                256, dargs, dsizes, 16);
                    } else {
                        err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_expert_dp4a(),
                                                ACE_DTYPE_FLOAT32,
                                                static_cast<size_t>(ne) * ((d + 31) / 32) * 256,
                                                256, dargs, dsizes, 16);
                    }
                    return CheckAce(err, "moe expert down dp4a");
                }
                int Rg = 32;
                int lanes = 8;
                int grouped = 1;
                void* margs[] = {&m, &d, &inter, &topk, &fmt_down, AceBuffer(a->act),
                                 AceBuffer(a->idx), AceBuffer(a->w_down_exps), AceBuffer(a->ye),
                                 &e_begin, &e_end, &e_shift, AceBuffer(a->idx),
                                 &slot_count, &Rg, &lanes, &grouped,
                                 AceBuffer(a->moe_scratch)};
                int msizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                                0, 0, 0, 0, sizeof(int), sizeof(int), sizeof(int), 0,
                                sizeof(int), sizeof(int), sizeof(int), sizeof(int), 0};
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_expert_down_merged(),
                                        ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(ne) * (d / 32) * 256, 256,
                                        margs, msizes, 18);
                return CheckAce(err, "moe expert down grouped");
            }
            // Split-K on GPU devices only for large batches (long prefill);
            // decode (small m) is memory-bound and stays single-pass.
            int split = 1;
            if (a->moe_scratch && a->moe_split_threshold > 0 && !IsCpuDevice(dev)) {
                split = MoeSplitFor(static_cast<int64_t>(m) * topk * d,
                                    a->moe_split_threshold, kMoeSplitMaxDown);
                int64_t total_out = static_cast<int64_t>(m) * topk * d;
                while (split > 1 && total_out * split > agserve::core::kMoeScratchFloats) split >>= 1;
                if (split < 2) split = 1;
            }
            // Same null-handle aliasing as the gu path above.
            void* args[] = {&m, &d, &inter, &topk, &fmt_down, AceBuffer(a->act),
                            AceBuffer(a->idx), AceBuffer(a->w_down_exps), AceBuffer(a->ye),
                            &e_begin, &e_end, &e_shift,
                            a->expert_slots ? AceBuffer(a->expert_slots) : AceBuffer(a->idx),
                            &slot_count, &split,
                            a->moe_scratch ? AceBuffer(a->moe_scratch) : AceBuffer(a->ye)};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                           0, 0, 0, 0, sizeof(int), sizeof(int), sizeof(int), 0, sizeof(int),
                           sizeof(int), 0};
            static const bool no_q5k_pair = std::getenv("Q4_MOE_NO_Q5K_PAIR") != nullptr;
            if (!no_q5k_pair && m == 1 && split == 1 && fmt_down == 3 &&
                (d % 64) == 0 && (inter % 64) == 0 && inter <= 1024) {
                void* pargs[] = {&d, &inter, &topk, AceBuffer(a->act),
                                 AceBuffer(a->idx), AceBuffer(a->w_down_exps), AceBuffer(a->ye),
                                 &e_begin, &e_end, &e_shift,
                                 a->expert_slots ? AceBuffer(a->expert_slots) : AceBuffer(a->idx),
                                 &slot_count};
                int psizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0,
                                sizeof(int), sizeof(int), sizeof(int), 0, sizeof(int)};
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_down_q5k_pair(),
                                        ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(topk * (d / 64)) * 256, 256,
                                        pargs, psizes, 12);
                return CheckAce(err, "moe down q5k pair");
            }
            int Rd = ags_moe_down_merged_r(fmt_down, d);
            if (m == 1 && split == 1 && (d % Rd) == 0 &&
                (fmt_down == 3 || fmt_down == 4)) {
                int lanes = 256 / Rd;
                int grouped = 0;
                void* margs[] = {&m, &d, &inter, &topk, &fmt_down, AceBuffer(a->act),
                                 AceBuffer(a->idx), AceBuffer(a->w_down_exps), AceBuffer(a->ye),
                                 &e_begin, &e_end, &e_shift,
                                 a->expert_slots ? AceBuffer(a->expert_slots) : AceBuffer(a->idx),
                                 &slot_count, &Rd, &lanes, &grouped,
                                 a->moe_scratch ? AceBuffer(a->moe_scratch) : AceBuffer(a->idx)};
                int msizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                                0, 0, 0, 0, sizeof(int), sizeof(int), sizeof(int), 0,
                                sizeof(int), sizeof(int), sizeof(int), sizeof(int), 0};
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_expert_down_merged(),
                                        ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(m) * topk * (d / Rd) * 256, 256,
                                        margs, msizes, 18);
            } else {
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_expert_down(), ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(m) * topk * d * split, 128,
                                        args, sizes, 16);
            }
            if (err == ACE_OK && split > 1) {
                int total_out = m * topk * d;
                void* rargs[] = {&total_out, &split, AceBuffer(a->moe_scratch), AceBuffer(a->ye)};
                int rsizes[] = {sizeof(int), sizeof(int), 0, 0};
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_reduce(), ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(total_out), 256, rargs, rsizes, 4);
            }
        } else if (a->kind == 4) {
            // ye_other (peer-device partial sums) is optional; the kernel
            // takes an explicit has_other flag instead of a null test (see
            // ags_moe_merge in moe_kernels.h). Alias to ye when absent.
            int has_other = a->ye_other ? 1 : 0;
            void* args[] = {&m, &d, &topk, AceBuffer(a->ye),
                            a->ye_other ? AceBuffer(a->ye_other) : AceBuffer(a->ye),
                            &has_other, AceBuffer(a->weights), AceBuffer(a->shared_y),
                            AceBuffer(a->sg), AceBuffer(a->y)};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, sizeof(int), 0, 0, 0, 0};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_merge(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(m) * d, 256, args, sizes, 10);
        } else if (a->kind == 5) {
            // Fused quantized gate/up + SwiGLU decode (m=1) writing act directly.
            bool ok_fmt = (fmt_gu == 6 && (d % 32) == 0 && (inter % 16) == 0);
            bool ok_q4k = (fmt_gu == 2 && (d % 256) == 0 && d <= 2048 && (inter % 32) == 0);
            if (m != 1 || !(ok_fmt || ok_q4k) ||
                !a->x || !a->idx || !a->w_gate_exps || !a->w_up_exps || !a->act) {
                return Status::Error(StatusCode::kInvalidArgument,
                                     "mixture_of_experts: fused gu used with unsupported shape");
            }
            void* fargs[] = {&d, &inter, &topk, AceBuffer(a->x), AceBuffer(a->idx),
                             AceBuffer(a->w_gate_exps), AceBuffer(a->w_up_exps), AceBuffer(a->act),
                             &e_begin, &e_end, &e_shift,
                             a->expert_slots ? AceBuffer(a->expert_slots) : AceBuffer(a->idx),
                             &slot_count};
            int fsizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0,
                            sizeof(int), sizeof(int), sizeof(int), 0, sizeof(int)};
            if (fmt_gu == 2) {
                static const bool no_g64 = std::getenv("Q4_MOE_NO_Q4K_G64") != nullptr;
                if (!no_g64 && (d % 256) == 0 && (inter % 8) == 0) {
                    int ncta = topk * (inter / 8);
                    err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_gu_act_q4k_g64(), ACE_DTYPE_FLOAT32,
                                            static_cast<size_t>(ncta) * 256, 256, fargs, fsizes, 13);
                } else {
                    int ncta = topk * (inter / 32);
                    err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_gu_act_q4k(), ACE_DTYPE_FLOAT32,
                                            static_cast<size_t>(ncta) * 256, 256, fargs, fsizes, 13);
                }
            } else {
                int ncta = topk * (inter / 16);
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_gu_act_iq4s(), ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(ncta) * 256, 256, fargs, fsizes, 13);
            }
        } else {
            return Status::Error(StatusCode::kInvalidArgument, "mixture_of_experts: unknown kind");
        }
        return CheckAce(err, "mixture_of_experts");
    }
};

}  // namespace

AGSERVE_REGISTER_MODULE(MixtureOfExpertsModule)

#endif  // AGSERVE_KERNELS_ONLY
