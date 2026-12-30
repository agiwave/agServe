// Mixture-of-Experts AgCompute kernels, extracted verbatim from
// mixture_of_experts_module.cpp for standalone benchmarking (see gemm_kernels.h).
#pragma once

#include <ace.h>

// `has_perm` flags the optional expert-id -> physical-slot remap `perm`
// (multi-GPU hot/cold sharding). Like ags_moe_merge's has_other, presence
// is an explicit int flag rather than a null test: the Vulkan backend
// declares buffer params as always-live SSBOs and rejects null handles.
// Callers without a remap pass has_perm = 0 and alias perm to another
// live int buffer; the kernel then never reads it.
ACE_KERNEL(ags_moe_router,
    void ags_moe_router(int M, int E, int top_k, ACE_T* logits, ACE_T* shared_logits,
                        int* idx, ACE_T* weights, ACE_T* sg, int* perm, int has_perm) {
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
            if (has_perm != 0 && k < nk) slot = perm[e];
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
            float x0 = k_to_float(x[k0 + u + 0]);
            float x1 = k_to_float(x[k0 + u + 1]);
            float x2 = k_to_float(x[k0 + u + 2]);
            float x3 = k_to_float(x[k0 + u + 3]);
            sx += x0 + x1 + x2 + x3;
            sq += x0 * (float)(((v >> shift) & 15))
                + x1 * (float)(((v >> (8 + shift)) & 15))
                + x2 * (float)(((v >> (16 + shift)) & 15))
                + x3 * (float)(((v >> (24 + shift)) & 15));
        }
        return d * (float)sc * sq - dmin * (float)mn * sx;
    }
    float ags_moe_dot32(int fmt, unsigned char* Wq, int row, int nb, int K, int k0,
                        ACE_T* x, float* tab) {
        if (fmt == 2) return ags_moe_q4k_dot32(Wq, row, nb, K, k0, x);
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
                    sq += k_to_float(x[k0 + u + j]) * ags_moe_iq4nl_value(idx0, tab)
                        + k_to_float(x[k0 + u + j + 16]) * ags_moe_iq4nl_value(idx1, tab);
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
                float x0 = k_to_float(x[k0 + u + 0]);
                float x1 = k_to_float(x[k0 + u + 1]);
                float x2 = k_to_float(x[k0 + u + 2]);
                float x3 = k_to_float(x[k0 + u + 3]);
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
                float x0 = k_to_float(x[k0 + u + 0]);
                float x1 = k_to_float(x[k0 + u + 1]);
                float x2 = k_to_float(x[k0 + u + 2]);
                float x3 = k_to_float(x[k0 + u + 3]);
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
                                  int R, int lanes) {
        ACE_SHARED(ACE_T, xcache, 2048);
        ACE_SHARED(float, part, 512);
        ACE_SHARED(float, iq4tab, 16);
        int lid = LID;
        if (lid == 0) {
            iq4tab[0] = -127.0f; iq4tab[1] = -104.0f; iq4tab[2] = -83.0f; iq4tab[3] = -65.0f;
            iq4tab[4] = -49.0f;  iq4tab[5] = -35.0f;  iq4tab[6] = -22.0f; iq4tab[7] = -10.0f;
            iq4tab[8] = 1.0f;    iq4tab[9] = 13.0f;   iq4tab[10] = 25.0f; iq4tab[11] = 38.0f;
            iq4tab[12] = 53.0f;  iq4tab[13] = 69.0f;  iq4tab[14] = 89.0f; iq4tab[15] = 113.0f;
        }
        int bid = GID / BSIZE;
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
                    ag += ags_moe_dot32(fmt, w_gate, row, nb, D, k0, xcache, iq4tab);
                    au += ags_moe_dot32(fmt, w_up, row, nb, D, k0, xcache, iq4tab);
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
                             ACE_T* x) {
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
                float x0 = k_to_float(x[k0 + u + 0]);
                float x1 = k_to_float(x[k0 + u + 1]);
                float x2 = k_to_float(x[k0 + u + 2]);
                float x3 = k_to_float(x[k0 + u + 3]);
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
                float x0 = k_to_float(x[k0 + u + 0]);
                float x1 = k_to_float(x[k0 + u + 1]);
                float x2 = k_to_float(x[k0 + u + 2]);
                float x3 = k_to_float(x[k0 + u + 3]);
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
                                    int R, int lanes) {
        ACE_SHARED(ACE_T, acache, 512);
        ACE_SHARED(float, part, 256);
        int lid = LID;
        int bid = GID / BSIZE;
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
                    acc += ags_moe_down_dot32(fmt, w_down, row, nb, inter, sb << 5, acache);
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
