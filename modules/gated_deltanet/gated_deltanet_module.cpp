// Gated DeltaNet mixer module (Qwen4 linear-attention layers).
// All compute runs through AgCompute kernels; state layouts are paged by
// sequence slot so one forward batch may mix prefill chunks and decode steps.
#include <ace.h>
#include <ace_compile_config.h>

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

// Tiled prefill variant of ags_gdn_prep_conv (tap == 4, C % 4 == 0).
// Each CTA stages a 16-token x 256-column window of qkv (with the 3-token
// halo) in shared memory once, so every input row is loaded from global
// memory once per window instead of four times per output element, and each
// thread produces 16 outputs without per-element division / index lookups.
ACE_KERNEL(ags_gdn_prep_conv_tile,
    void ags_gdn_prep_conv_tile(int M, int C, ACE_T* qkv, ACE_T* conv_w, ACE_T* hist,
                                int* token_state_slot, int* token_local, ACE_T* h) {
        ACE_SHARED(float, qsh, 4864);
        int lid = LID;
        int bid = GID / BSIZE;
        int nct = (C + 255) / 256;
        int bm = bid / nct;
        int bc = bid - bm * nct;
        int b0 = bm * 16;
        int c0 = bc * 256;
        for (int idx = lid; idx < 1216; idx += 256) {
            int r = idx >> 6;
            int q = idx & 63;
            int gr = b0 - 3 + r;
            int gc = c0 + q * 4;
            float a0 = 0.0f;
            float a1 = 0.0f;
            float a2 = 0.0f;
            float a3 = 0.0f;
            if (gr >= 0 && gr < M) {
                if (gc + 3 < C) {
                    k_vload4f_a(qkv, (gr * C + gc) >> 2, a0, a1, a2, a3);
                } else {
                    if (gc < C) a0 = k_to_float(qkv[gr * C + gc]);
                    if (gc + 1 < C) a1 = k_to_float(qkv[gr * C + gc + 1]);
                    if (gc + 2 < C) a2 = k_to_float(qkv[gr * C + gc + 2]);
                }
            }
            int off = r * 256 + q * 4;
            qsh[off] = a0;
            qsh[off + 1] = a1;
            qsh[off + 2] = a2;
            qsh[off + 3] = a3;
        }
        BARRIER();
        int c = c0 + lid;
        if (c < C) {
            float w0 = k_to_float(conv_w[c * 4 + 0]);
            float w1 = k_to_float(conv_w[c * 4 + 1]);
            float w2 = k_to_float(conv_w[c * 4 + 2]);
            float w3 = k_to_float(conv_w[c * 4 + 3]);
            for (int t = 0; t < 16; ++t) {
                int gt = b0 + t;
                if (gt < M) {
                    int slot = (int)token_state_slot[gt];
                    int local = (int)token_local[gt];
                    float x0;
                    if (local >= 3) {
                        x0 = qsh[t * 256 + lid];
                    } else {
                        x0 = k_to_float(hist[slot * C * 3 + c * 3 + local]);
                    }
                    float x1;
                    if (local >= 2) {
                        x1 = qsh[(t + 1) * 256 + lid];
                    } else {
                        x1 = k_to_float(hist[slot * C * 3 + c * 3 + local + 1]);
                    }
                    float x2;
                    if (local >= 1) {
                        x2 = qsh[(t + 2) * 256 + lid];
                    } else {
                        x2 = k_to_float(hist[slot * C * 3 + c * 3 + local + 2]);
                    }
                    float x3 = qsh[(t + 3) * 256 + lid];
                    float sum = 0.0f;
                    sum += x0 * w0;
                    sum += x1 * w1;
                    sum += x2 * w2;
                    sum += x3 * w3;
                    h[gt * C + c] = k_from_float(sum / (1.0f + kexp(-sum)));
                }
            }
        }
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
        ACE_SHARED(float, pkv, 256);
        ACE_SHARED(float, poq, 256);
        ACE_SHARED(float, pqk, 256);
        ACE_SHARED(float, kq, 512);
        int bid = GID / BSIZE;
        int lid = LID;
        int cpb = BSIZE >> 2;
        int col_blocks = S / cpb;
        int s = bid / (hv * col_blocks);
        int rem = bid - s * (hv * col_blocks);
        int head = rem / col_blocks;
        int cb = rem - head * col_blocks;
        if (s >= nb) return;
        int col_sub = lid & (cpb - 1);
        int row_grp = lid / cpb;
        int col = cb * cpb + col_sub;
        int slot = (int)seq_state_slot[s];
        int start = (int)seq_tok_start[s];
        int count = (int)seq_tok_count[s];
        int qh = head % hk;
        int st = slot * state_stride;
        int rbase = row_grp * 32;
        float sreg[32];
        for (int j = 0; j < 32; ++j) {
            sreg[j] = k_to_float(state[st + ((rbase + j) * hv + head) * S + col]);
        }
        float inv_sqrt = krsqrt((float)S);
        int is_k = (lid >> 5) ^ 1;
        int l4 = lid & 31;
        {
            int o0 = start * C + qh * S + is_k * (hk * S) + l4 * 4;
            float a0; float a1; float a2; float a3;
            k_vload4f_a(h, o0 >> 2, a0, a1, a2, a3);
            k_vstore4f_a(kq, lid, a0, a1, a2, a3);
        }
        float gc = k_to_float(gate_e[start * hv + head]);
        float bc = k_to_float(beta_e[start * hv + head]);
        float vc = k_to_float(h[start * C + 2 * hk * S + head * S + col]);
        BARRIER();
        for (int i = 0; i < count; ++i) {
            int buf = i & 1;
            int kb = buf * 64 + (rbase >> 2);
            float g = kexp(gc);
            float kreg[32];
            float qreg[32];
            k_vload4f_a(kq, kb + 0, kreg[0], kreg[1], kreg[2], kreg[3]);
            k_vload4f_a(kq, kb + 1, kreg[4], kreg[5], kreg[6], kreg[7]);
            k_vload4f_a(kq, kb + 2, kreg[8], kreg[9], kreg[10], kreg[11]);
            k_vload4f_a(kq, kb + 3, kreg[12], kreg[13], kreg[14], kreg[15]);
            k_vload4f_a(kq, kb + 4, kreg[16], kreg[17], kreg[18], kreg[19]);
            k_vload4f_a(kq, kb + 5, kreg[20], kreg[21], kreg[22], kreg[23]);
            k_vload4f_a(kq, kb + 6, kreg[24], kreg[25], kreg[26], kreg[27]);
            k_vload4f_a(kq, kb + 7, kreg[28], kreg[29], kreg[30], kreg[31]);
            k_vload4f_a(kq, kb + 32, qreg[0], qreg[1], qreg[2], qreg[3]);
            k_vload4f_a(kq, kb + 33, qreg[4], qreg[5], qreg[6], qreg[7]);
            k_vload4f_a(kq, kb + 34, qreg[8], qreg[9], qreg[10], qreg[11]);
            k_vload4f_a(kq, kb + 35, qreg[12], qreg[13], qreg[14], qreg[15]);
            k_vload4f_a(kq, kb + 36, qreg[16], qreg[17], qreg[18], qreg[19]);
            k_vload4f_a(kq, kb + 37, qreg[20], qreg[21], qreg[22], qreg[23]);
            k_vload4f_a(kq, kb + 38, qreg[24], qreg[25], qreg[26], qreg[27]);
            k_vload4f_a(kq, kb + 39, qreg[28], qreg[29], qreg[30], qreg[31]);
            float a_kv0 = 0.0f;
            float a_kv1 = 0.0f;
            float a_kv2 = 0.0f;
            float a_kv3 = 0.0f;
            float a_oq0 = 0.0f;
            float a_oq1 = 0.0f;
            float a_oq2 = 0.0f;
            float a_oq3 = 0.0f;
            float a_qk0 = 0.0f;
            float a_qk1 = 0.0f;
            float a_qk2 = 0.0f;
            float a_qk3 = 0.0f;
            ACE_LOOP_UNROLL
            for (int j = 0; j < 32; j += 4) {
                a_kv0 = k_fma(sreg[j], kreg[j], a_kv0);
                a_oq0 = k_fma(sreg[j], qreg[j], a_oq0);
                a_qk0 = k_fma(qreg[j], kreg[j], a_qk0);
                a_kv1 = k_fma(sreg[j + 1], kreg[j + 1], a_kv1);
                a_oq1 = k_fma(sreg[j + 1], qreg[j + 1], a_oq1);
                a_qk1 = k_fma(qreg[j + 1], kreg[j + 1], a_qk1);
                a_kv2 = k_fma(sreg[j + 2], kreg[j + 2], a_kv2);
                a_oq2 = k_fma(sreg[j + 2], qreg[j + 2], a_oq2);
                a_qk2 = k_fma(qreg[j + 2], kreg[j + 2], a_qk2);
                a_kv3 = k_fma(sreg[j + 3], kreg[j + 3], a_kv3);
                a_oq3 = k_fma(sreg[j + 3], qreg[j + 3], a_oq3);
                a_qk3 = k_fma(qreg[j + 3], kreg[j + 3], a_qk3);
            }
            float a_kv = (a_kv0 + a_kv1) + (a_kv2 + a_kv3);
            float a_oq = (a_oq0 + a_oq1) + (a_oq2 + a_oq3);
            float a_qk = (a_qk0 + a_qk1) + (a_qk2 + a_qk3);
            int tn = start + i + 1;
            if (tn >= start + count) tn = start + i;
            float a0; float a1; float a2; float a3;
            int o0 = tn * C + qh * S + is_k * (hk * S) + l4 * 4;
            k_vload4f_a(h, o0 >> 2, a0, a1, a2, a3);
            float gn_raw = k_to_float(gate_e[tn * hv + head]);
            float bn = k_to_float(beta_e[tn * hv + head]);
            float vn = k_to_float(h[tn * C + 2 * hk * S + head * S + col]);
            int pb = buf * 128 + col_sub * 4 + row_grp;
            pkv[pb] = a_kv; poq[pb] = a_oq; pqk[pb] = a_qk;
            BARRIER();
            int rbv = buf * 32 + col_sub;
            float kv0; float kv1; float kv2; float kv3;
            float oq0; float oq1; float oq2; float oq3;
            float qk0; float qk1; float qk2; float qk3;
            k_vload4f_a(pkv, rbv, kv0, kv1, kv2, kv3);
            k_vload4f_a(poq, rbv, oq0, oq1, oq2, oq3);
            k_vload4f_a(pqk, rbv, qk0, qk1, qk2, qk3);
            float kv = (kv0 + kv1) + (kv2 + kv3);
            float oq = (oq0 + oq1) + (oq2 + oq3);
            float qk = (qk0 + qk1) + (qk2 + qk3);
            float dlt = (vc - g * kv) * bc;
            if (row_grp == 0) {
                oc[((start + i) * hv + head) * S + col] = k_from_float((g * oq + qk * dlt) * inv_sqrt);
            }
            for (int j = 0; j < 32; ++j) {
                sreg[j] = k_fma(g, sreg[j], kreg[j] * dlt);
            }
            gc = gn_raw; bc = bn; vc = vn;
            k_vstore4f_a(kq, ((buf ^ 1) * 64) + lid, a0, a1, a2, a3);
            BARRIER();
        }
        for (int j = 0; j < 32; ++j) {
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


ACE_KERNEL(ags_gdn_prep_state,
void ags_gdn_prep_state(int C, int hv, int hk, int S, float eps, int state_stride,
                        ACE_T* qkv, ACE_T* conv_w, ACE_T* hist, ACE_T* ba,
                        ACE_T* dt_bias, ACE_T* ssm_a, int* token_state_slot,
                        int* seq_state_slot, ACE_T* state, ACE_T* oc) {
    ACE_SHARED(float, qsh, 128);
    ACE_SHARED(float, ksh, 128);
    ACE_SHARED(float, vsh, 16);
    ACE_SHARED(float, red, 128);
    ACE_SHARED(float, pkv, 64);
    ACE_SHARED(float, poq, 64);
    ACE_SHARED(float, pqk, 64);
    ACE_SHARED(float, gb, 2);
    int lid = LID;
    int bid = GID / BSIZE;
    int col_blocks = S / 16;
    int head = bid / col_blocks;
    int cb = bid - head * col_blocks;
    int slot = token_state_slot[0];
    int qh = head % hk;
    int qbase = qh * S;
    int kbase = hk * S + qh * S;
    int vbase = 2 * hk * S + head * S + cb * 16;
    for (int i = lid; i < S; i += BSIZE) {
        int cq = qbase + i;
        int ck = kbase + i;
        float sq = 0.0f;
        float sk = 0.0f;
        for (int kk = 0; kk < 3; ++kk) {
            sq += k_to_float(hist[slot * C * 3 + cq * 3 + kk]) * k_to_float(conv_w[cq * 4 + kk]);
            sk += k_to_float(hist[slot * C * 3 + ck * 3 + kk]) * k_to_float(conv_w[ck * 4 + kk]);
        }
        sq += k_to_float(qkv[cq]) * k_to_float(conv_w[cq * 4 + 3]);
        sk += k_to_float(qkv[ck]) * k_to_float(conv_w[ck * 4 + 3]);
        qsh[i] = sq / (1.0f + kexp(-sq));
        ksh[i] = sk / (1.0f + kexp(-sk));
    }
    if (lid < 16) {
        int cv = vbase + lid;
        float sv = k_to_float(qkv[cv]) * k_to_float(conv_w[cv * 4 + 3]);
        for (int kk = 0; kk < 3; ++kk) {
            sv += k_to_float(hist[slot * C * 3 + cv * 3 + kk]) * k_to_float(conv_w[cv * 4 + kk]);
        }
        vsh[lid] = sv / (1.0f + kexp(-sv));
    }
    if (lid == 0) {
        float b = k_to_float(ba[head]);
        float a = k_to_float(ba[hv + head]);
        float v = a + k_to_float(dt_bias[head]);
        float sp = v;
        if (v <= 20.0f) {
            sp = klog(1.0f + kexp(v));
        }
        gb[0] = kexp(sp * k_to_float(ssm_a[head]));
        gb[1] = 1.0f / (1.0f + kexp(-b));
    }
    BARRIER();
    float s0 = 0.0f;
    float s1 = 0.0f;
    for (int i = lid; i < S; i += BSIZE) {
        s0 += qsh[i] * qsh[i];
        s1 += ksh[i] * ksh[i];
    }
    red[lid] = s0;
    red[64 + lid] = s1;
    BARRIER();
    for (int st = 32; st > 0; st >>= 1) {
        if (lid < st) {
            red[lid] += red[lid + st];
            red[64 + lid] += red[64 + lid + st];
        }
        BARRIER();
    }
    float scaleq = krsqrt(red[0] + eps);
    float scalek = krsqrt(red[64] + eps);
    for (int i = lid; i < S; i += BSIZE) {
        qsh[i] = qsh[i] * scaleq;
        ksh[i] = ksh[i] * scalek;
    }
    BARRIER();
    int col_sub = lid & 15;
    int row_grp = lid >> 4;
    int col = cb * 16 + col_sub;
    int rbase = row_grp * 32;
    int st0 = seq_state_slot[0] * state_stride;
    float sreg[32];
    for (int j = 0; j < 32; ++j) {
        sreg[j] = k_to_float(state[st0 + ((rbase + j) * hv + head) * S + col]);
    }
    float a_kv = 0.0f;
    float a_oq = 0.0f;
    float a_qk = 0.0f;
    ACE_LOOP_UNROLL
    for (int j = 0; j < 32; ++j) {
        float kvv = ksh[rbase + j];
        float qvv = qsh[rbase + j];
        a_kv = k_fma(sreg[j], kvv, a_kv);
        a_oq = k_fma(sreg[j], qvv, a_oq);
        a_qk = k_fma(qvv, kvv, a_qk);
    }
    int pb = col_sub * 4 + row_grp;
    pkv[pb] = a_kv;
    poq[pb] = a_oq;
    pqk[pb] = a_qk;
    BARRIER();
    float kv0;
    float kv1;
    float kv2;
    float kv3;
    float oq0;
    float oq1;
    float oq2;
    float oq3;
    float qk0;
    float qk1;
    float qk2;
    float qk3;
    k_vload4f_a(pkv, col_sub, kv0, kv1, kv2, kv3);
    k_vload4f_a(poq, col_sub, oq0, oq1, oq2, oq3);
    k_vload4f_a(pqk, col_sub, qk0, qk1, qk2, qk3);
    float kv = (kv0 + kv1) + (kv2 + kv3);
    float oq = (oq0 + oq1) + (oq2 + oq3);
    float qk = (qk0 + qk1) + (qk2 + qk3);
    float g = gb[0];
    float beta = gb[1];
    float dlt = (vsh[col_sub] - g * kv) * beta;
    float inv_sqrt = krsqrt((float)S);
    if (row_grp == 0) {
        oc[head * S + col] = k_from_float((g * oq + qk * dlt) * inv_sqrt);
    }
    for (int j = 0; j < 32; ++j) {
        sreg[j] = k_fma(g, sreg[j], ksh[rbase + j] * dlt);
        state[st0 + ((rbase + j) * hv + head) * S + col] = k_from_float(sreg[j]);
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
            if (tap == 4 && (c % 4) == 0 && m >= 16) {
                int nct = (c + 255) / 256;
                int nbm = (m + 15) / 16;
                void* targs[] = {&m, &c, AceBuffer(a->qkv), AceBuffer(a->conv_w),
                                 AceBuffer(a->hist), AceBuffer(a->token_state_slot),
                                 AceBuffer(a->token_local), AceBuffer(a->h)};
                int tsizes[] = {sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0};
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_gdn_prep_conv_tile(),
                                        ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(nbm) * nct * 256, 256,
                                        targs, tsizes, 8);
            } else {
                void* args[] = {&m, &c, &tap, AceBuffer(a->qkv), AceBuffer(a->conv_w),
                                AceBuffer(a->hist), AceBuffer(a->token_state_slot),
                                AceBuffer(a->token_local), AceBuffer(a->h)};
                int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0};
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_gdn_prep_conv(), ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(m) * c, 256, args, sizes, 9);
            }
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
                // 4 row-groups x 32 rows/thread mapping: 64-thread CTA is a multiple of
                // both 32- and 64-lane hardware waves; cross-lane reduction uses LDS+BARRIER.
                int blk_wv = 64;
                int cpb = blk_wv / 4;
                static bool wv_cfg_done = false;
                if (!wv_cfg_done) {
                    wv_cfg_done = true;
                    if (agserve::modules::DeviceProps(dev).type == ACE_DEVICE_HIP) {
                        ace_compile_config_t wv_cfg = ace_compile_default();
                        wv_cfg.max_threads = 384;
                        ace_kernel_set_config(_ace_get_ags_gdn_state_step_wv(), &wv_cfg);
                    }
                }
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_gdn_state_step_wv(), ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(n_batch_seqs) * hv * (s / cpb) * blk_wv, blk_wv,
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
        } else if (a->kind == 6) {  // fused decode: conv+l2+gates+state step
            if (m != 1 || s > 128 || (s % 16) != 0) {
                return Status::Error(StatusCode::kInvalidArgument,
                                     "gated_deltanet: decode fused expects m=1 and s<=128, s%16==0");
            }
            int st_stride = state_stride;
            void* args[] = {&c, &hv, &hk, &s, &eps, &st_stride,
                            AceBuffer(a->qkv), AceBuffer(a->conv_w), AceBuffer(a->hist),
                            AceBuffer(a->ba), AceBuffer(a->dt_bias), AceBuffer(a->ssm_a),
                            AceBuffer(a->token_state_slot), AceBuffer(a->seq_state_slot),
                            AceBuffer(a->state), AceBuffer(a->oc)};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(float),
                           sizeof(int), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_gdn_prep_state(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(hv) * (s / 16) * 64, 64, args, sizes, 16);
        } else {
            return Status::Error(StatusCode::kInvalidArgument, "gated_deltanet: unknown kind");
        }
        return CheckAce(err, "gated_deltanet");
    }
};

}  // namespace

AGSERVE_REGISTER_MODULE(GatedDeltaNetModule)
