// Sparse QSA attention + indexer module (Qwen4 full-attention layers).
// Paged KV is FP16 with layout [block][kv_head][page_size][head_dim];
// indexer state is FP32 per sequence slot (tail / dead / pooled keys).
#include <ace.h>

#include "agserve/core/backend/ace_bridge.h"
#include "agserve/core/module.h"
#include "agserve/core/op.h"
#include "agserve/core/registry.h"

ACE_KERNEL(ags_qsa_prep_qk,
    void ags_qsa_prep_qk(int M, int n_head, int kv_heads, int D, int n_rot,
                         float eps, ACE_T* q_full, ACE_T* k_raw, ACE_T* q_norm, ACE_T* k_norm,
                         ACE_T* cos_tab, ACE_T* sin_tab, int* positions, ACE_T* q, ACE_T* k,
                         int* mrope_table, int* mrope_base) {
        int gid = GID;
        int total_heads = n_head + kv_heads;
        if (gid >= M * total_heads) return;
        int t = gid / total_heads;
        int h = gid - t * total_heads;
        int base;
        int off;
        ACE_T* src;
        if (h < n_head) {
            base = t * n_head * 2 * D + h * 2 * D;
            off = t * n_head * D + h * D;
            src = q_full;
        } else {
            int kh = h - n_head;
            base = t * kv_heads * D + kh * D;
            off = t * kv_heads * D + kh * D;
            src = k_raw;
        }
        float ss = 0.0f;
        for (int d = 0; d < D; ++d) {
            float v = k_to_float(src[base + d]);
            ss += v * v;
        }
        float scale = krsqrt(ss / (float)D + eps);
        for (int d = 0; d < n_rot; ++d) {
            int pair = d % (n_rot / 2);
            float g0;
            float g1;
            if (h < n_head) {
                g0 = k_to_float(q_norm[pair]);
                g1 = k_to_float(q_norm[pair + n_rot / 2]);
            } else {
                g0 = k_to_float(k_norm[pair]);
                g1 = k_to_float(k_norm[pair + n_rot / 2]);
            }
            float a = k_to_float(src[base + pair]) * scale * g0;
            float z = k_to_float(src[base + pair + n_rot / 2]) * scale * g1;
            int mp = (int)positions[t];
            if (mrope_table != 0) {
                int mb = mrope_base[t];
                if (mb >= 0) mp = mrope_table[(mb + mp) * 3 + (pair % 3)];
            }
            float c = k_to_float(cos_tab[mp * (n_rot / 2) + pair]);
            float s = k_to_float(sin_tab[mp * (n_rot / 2) + pair]);
            float y;
            if (d < n_rot / 2) {
                y = a * c - z * s;
            } else {
                y = a * s + z * c;
            }
            if (h < n_head) {
                q[off + d] = k_from_float(y);
            } else {
                k[off + d] = k_from_float(y);
            }
        }
        for (int d = n_rot; d < D; ++d) {
            float gv;
            if (h < n_head) {
                gv = k_to_float(q_norm[d]);
            } else {
                gv = k_to_float(k_norm[d]);
            }
            float y = k_to_float(src[base + d]) * scale * gv;
            if (h < n_head) {
                q[off + d] = k_from_float(y);
            } else {
                k[off + d] = k_from_float(y);
            }
        }
    }
)

ACE_KERNEL(ags_qsa_prep_idx_q,
    void ags_qsa_prep_idx_q(int M, int idx_heads, int idx_dim, int n_rot,
                            float eps, ACE_T* idx_q_raw, ACE_T* idx_q_norm,
                            ACE_T* cos_tab, ACE_T* sin_tab, int* positions, ACE_T* idx_q,
                            int* mrope_table, int* mrope_base) {
        ACE_SHARED(float, work, 128);
        int lid = LID;
        int bid = GID / BSIZE;
        if (bid >= M * idx_heads) return;
        int t = bid / idx_heads;
        int base = bid * idx_dim;
        float ss = 0.0f;
        for (int d = lid; d < idx_dim; d += BSIZE) {
            float v = k_to_float(idx_q_raw[base + d]);
            ss += v * v;
        }
        k_reduce_sum(ss, work);
        float scale = krsqrt(work[0] / (float)idx_dim + eps);
        int half_rot = n_rot / 2;
        int pos = (int)positions[t];
        for (int d = lid; d < idx_dim; d += BSIZE) {
            if (d < n_rot) {
                int pair = d % half_rot;
                float a = k_to_float(idx_q_raw[base + pair]) * scale * k_to_float(idx_q_norm[pair]);
                float z = k_to_float(idx_q_raw[base + pair + half_rot]) * scale *
                          k_to_float(idx_q_norm[pair + half_rot]);
                int mp = pos;
                if (mrope_table != 0) {
                    int mb = mrope_base[t];
                    if (mb >= 0) mp = mrope_table[(mb + mp) * 3 + (pair % 3)];
                }
                float c = k_to_float(cos_tab[mp * half_rot + pair]);
                float s = k_to_float(sin_tab[mp * half_rot + pair]);
                float y;
                if (d < half_rot) {
                    y = a * c - z * s;
                } else {
                    y = a * s + z * c;
                }
                idx_q[base + d] = k_from_float(y);
            } else {
                idx_q[base + d] = k_from_float(k_to_float(idx_q_raw[base + d]) * scale *
                                               k_to_float(idx_q_norm[d]));
            }
        }
    }
)

ACE_KERNEL(ags_qsa_kv_append,
    void ags_qsa_kv_append(int M, int kv_heads, int D, int block_size, int max_blocks,
                           ACE_T* k_in, ACE_T* v_in, int* block_table, int* seq_ids, int* positions,
                           unsigned short* k_cache, unsigned short* v_cache) {
        int gid = GID;
        if (gid >= M * kv_heads * D) return;
        int d = gid % D;
        int rem = gid / D;
        int h = rem % kv_heads;
        int t = rem / kv_heads;
        int pos = (int)positions[t];
        int seq = (int)seq_ids[t];
        int page = block_table[seq * max_blocks + pos / block_size];
        int row = (page * kv_heads + h) * block_size + (pos % block_size);
        k_cache[row * D + d] = k_f32_to_f16(k_to_float(k_in[gid]));
        v_cache[row * D + d] = k_f32_to_f16(k_to_float(v_in[gid]));
    }
)

ACE_KERNEL(ags_qsa_index_append,
    void ags_qsa_index_append(int M, int idx_dim, int idx_block, int state_stride,
                              int tail_offset, ACE_T* idx_k_raw, int* token_state_slot,
                              int* token_local, int* positions, ACE_T* state, ACE_T* mean_out) {
        int gid = GID;
        if (gid >= M * idx_dim) return;
        int t = gid / idx_dim;
        int d = gid - t * idx_dim;
        int pos = (int)positions[t];
        int slot = (int)token_state_slot[t];
        int local = (int)token_local[t];
        int slot_base = slot * state_stride + tail_offset;
        float incoming = k_f16_to_f32(k_f32_to_f16(k_to_float(idx_k_raw[gid])));
        int sl = pos % idx_block;
        if (sl < idx_block - 1) {
            state[slot_base + sl * idx_dim + d] = k_from_float(incoming);
        }
        if (pos == 0 || sl == idx_block - 1) {
            float sum;
            if (pos == 0) {
                sum = (((incoming + incoming) + incoming) + incoming);
            } else {
                // Average the idx_block keys of this block. Keys from earlier
                // tokens in the same batch wave are read directly from
                // idx_k_raw (the corresponding tail slots may not be written
                // yet because all tokens of the wave run concurrently); keys
                // from earlier waves come from the saved tail state.
                sum = incoming;
                for (int j = 0; j < idx_block - 1; ++j) {
                    int back = idx_block - 1 - j;
                    float kk;
                    if (local >= back) {
                        kk = k_to_float(idx_k_raw[(t - back) * idx_dim + d]);
                    } else {
                        kk = k_to_float(state[slot_base + j * idx_dim + d]);
                    }
                    sum += kk;
                }
            }
            mean_out[gid] = k_from_float(0.25f * sum);
        }
    }
)

// Per-token kernel for block-boundary index keys: one 128-thread block per
// token, so all block-boundary tokens of the chunk run in parallel instead of
// being scanned serially by a single block per sequence. Writes the pooled
// key row for block-boundary tokens and the dead-key row for position 0.
// The final dead-key copy into the trailing pooled slot is done by
// ags_qsa_index_fill so no cross-block ordering is needed here.
ACE_KERNEL(ags_qsa_index_final,
    void ags_qsa_index_final(int M, int idx_dim, int idx_block, int n_rot,
                             int state_stride, int dead_offset,
                             int pooled_offset, int pooled_stride, float eps,
                             ACE_T* mean_in, ACE_T* idx_k_norm, ACE_T* cos_tab,
                             ACE_T* sin_tab, int* token_state_slot, int* positions,
                             ACE_T* state, int* mrope_table, int* mrope_base) {
        ACE_SHARED(float, red, 128);
        int t = GID / BSIZE;
        int lid = LID;
        if (t >= M) return;
        int pos = (int)positions[t];
        int sl = pos % idx_block;
        int is_zero = 0;
        if (pos == 0) is_zero = 1;
        int is_bound = 0;
        if (sl == idx_block - 1) is_bound = 1;
        if (is_zero == 0 && is_bound == 0) return;
        int slot = (int)token_state_slot[t];
        int slot_base = slot * state_stride;
        int mean_base = t * idx_dim;
        float ss = 0.0f;
        for (int d = lid; d < idx_dim; d += BSIZE) {
            float v = k_to_float(mean_in[mean_base + d]);
            ss += v * v;
        }
        red[lid] = ss;
        BARRIER();
        for (int st = BSIZE / 2; st > 0; st >>= 1) {
            if (lid < st) red[lid] += red[lid + st];
            BARRIER();
        }
        float scale = krsqrt(red[0] / (float)idx_dim + eps);
        int b = pos / idx_block;
        int rope_pos = pos - sl;
        if (is_zero == 1 && is_bound == 0) {
            for (int d = lid; d < idx_dim; d += BSIZE) {
                float y;
                if (d < n_rot) {
                    int pair = d % (n_rot / 2);
                    float a = k_to_float(mean_in[mean_base + pair]) * scale *
                              k_to_float(idx_k_norm[pair]);
                    float z = k_to_float(mean_in[mean_base + pair + n_rot / 2]) * scale *
                              k_to_float(idx_k_norm[pair + n_rot / 2]);
                    int mp = rope_pos;
                    if (mrope_table != 0) {
                        int mb = mrope_base[t];
                        if (mb >= 0) mp = mrope_table[(mb + mp) * 3 + (pair % 3)];
                    }
                    float c = k_to_float(cos_tab[mp * (n_rot / 2) + pair]);
                    float sn = k_to_float(sin_tab[mp * (n_rot / 2) + pair]);
                    if (d < n_rot / 2) {
                        y = a * c - z * sn;
                    } else {
                        y = a * sn + z * c;
                    }
                } else {
                    y = k_to_float(mean_in[mean_base + d]) * scale * k_to_float(idx_k_norm[d]);
                }
                state[slot_base + dead_offset + d] = k_from_float(y);
            }
        } else {
            for (int d = lid; d < idx_dim; d += BSIZE) {
                float y;
                if (d < n_rot) {
                    int pair = d % (n_rot / 2);
                    float a = k_to_float(mean_in[mean_base + pair]) * scale *
                              k_to_float(idx_k_norm[pair]);
                    float z = k_to_float(mean_in[mean_base + pair + n_rot / 2]) * scale *
                              k_to_float(idx_k_norm[pair + n_rot / 2]);
                    int mp = rope_pos;
                    if (mrope_table != 0) {
                        int mb = mrope_base[t];
                        if (mb >= 0) mp = mrope_table[(mb + mp) * 3 + (pair % 3)];
                    }
                    float c = k_to_float(cos_tab[mp * (n_rot / 2) + pair]);
                    float sn = k_to_float(sin_tab[mp * (n_rot / 2) + pair]);
                    if (d < n_rot / 2) {
                        y = a * c - z * sn;
                    } else {
                        y = a * sn + z * c;
                    }
                } else {
                    y = k_to_float(mean_in[mean_base + d]) * scale * k_to_float(idx_k_norm[d]);
                }
                state[slot_base + pooled_offset + b * pooled_stride + d] = k_from_float(y);
                if (is_zero == 1) {
                    state[slot_base + dead_offset + d] = k_from_float(y);
                }
            }
        }
    }
)

// Per-sequence tail fill: a single block per sequence copies the dead key
// into the one pooled slot that is not overwritten by any block-boundary
// token of this chunk (or into pooled[0] when the chunk only holds position 0).
ACE_KERNEL(ags_qsa_index_fill,
    void ags_qsa_index_fill(int n_batch_seqs, int idx_dim, int idx_block,
                            int state_stride, int dead_offset, int pooled_offset,
                            int pooled_stride, int* seq_state_slot,
                            int* seq_tok_start, int* seq_tok_count,
                            int* positions, ACE_T* state) {
        int s = GID / BSIZE;
        int lid = LID;
        if (s >= n_batch_seqs) return;
        int count = (int)seq_tok_count[s];
        if (count <= 0) return;
        int start = (int)seq_tok_start[s];
        int slot = (int)seq_state_slot[s];
        int first_pos = (int)positions[start];
        int last_pos = (int)positions[start + count - 1];
        int b_last = -1;
        if (last_pos >= idx_block - 1) {
            b_last = (last_pos - (idx_block - 1)) / idx_block;
            int bpos = b_last * idx_block + (idx_block - 1);
            if (bpos < first_pos) b_last = -1;
        }
        int dst_b = -1;
        if (b_last >= 0) {
            dst_b = b_last + 1;
        } else if (first_pos == 0) {
            dst_b = 0;
        }
        if (dst_b < 0) return;
        int slot_base = slot * state_stride;
        int dst_base = slot_base + pooled_offset + dst_b * pooled_stride;
        int src_base = slot_base + dead_offset;
        for (int d = lid; d < idx_dim; d += BSIZE) {
            state[dst_base + d] = state[src_base + d];
        }
    }
)

ACE_KERNEL(ags_qsa_block_scores,
    void ags_qsa_block_scores(int M, int idx_heads, int idx_dim, int idx_block,
                              int max_blocks, int state_stride, int pooled_offset,
                              int pooled_stride, ACE_T* idx_q, int* token_state_slot,
                              int* positions, ACE_T* state, ACE_T* scores) {
        int lid = LID;
        int bid = GID / BSIZE;
        int nb = max_blocks + 1;
        if (bid >= M) return;
        // Fallback for non-standard indexer head counts/dims: original scalar path.
        if (idx_heads != 4 || idx_dim != 128) {
            int pos_f = (int)positions[bid];
            int n_kv_f = pos_f + 1;
            int n_bid_f = n_kv_f / idx_block;
            int slot_f = (int)token_state_slot[bid];
            for (int b = lid; b <= max_blocks; b += BSIZE) {
                if (b > n_bid_f) {
                    scores[bid * nb + b] = k_from_float(-1.0e30f);
                } else {
                    int pooled_base = slot_f * state_stride + pooled_offset + b * pooled_stride;
                    float score = 0.0f;
                    for (int h = 0; h < idx_heads; ++h) {
                        int qbase = bid * idx_heads * idx_dim + h * idx_dim;
                        float dot = 0.0f;
                        for (int d = 0; d < idx_dim; ++d) {
                            dot += k_to_float(state[pooled_base + d]) * k_to_float(idx_q[qbase + d]);
                        }
                        if (dot > 0.0f) score += dot;
                    }
                    if (b == n_bid_f && (n_kv_f % idx_block) != 0) score += 1.0e9f;
                    scores[bid * nb + b] = k_from_float(score);
                }
            }
            return;
        }
        // Fast path (4 heads x 128 dim): one 256-thread workgroup per token.
        // Stage pooled block-index keys (32 blocks per tile, row stride 132 floats
        // = 33 float4 units) and the token indexer query into LDS via coalesced
        // vector loads, then compute per-(block, head) dot products from LDS.
        ACE_SHARED(float, qsh, 512);
        ACE_SHARED(float, psh, 4224);
        ACE_SHARED(float, part, 128);
        int pos = (int)positions[bid];
        int n_kv = pos + 1;
        int n_bid = n_kv / idx_block;
        int slot = (int)token_state_slot[bid];
        for (int i = lid; i < 128; i += 256) {
            float a0 = 0.0f; float a1 = 0.0f; float a2 = 0.0f; float a3 = 0.0f;
            k_vload4f(idx_q + bid * (idx_heads * idx_dim), i, a0, a1, a2, a3);
            qsh[i * 4] = a0;
            qsh[i * 4 + 1] = a1;
            qsh[i * 4 + 2] = a2;
            qsh[i * 4 + 3] = a3;
        }
        BARRIER();
        for (int b0 = 0; b0 <= n_bid; b0 += 32) {
            for (int i = 0; i < 4; ++i) {
                int l4 = i * 256 + lid;
                int bb = l4 >> 5;
                int c4 = l4 & 31;
                int b = b0 + bb;
                float a0 = 0.0f; float a1 = 0.0f; float a2 = 0.0f; float a3 = 0.0f;
                if (b <= n_bid) {
                    k_vload4f(state + slot * state_stride + pooled_offset + b * pooled_stride,
                              c4, a0, a1, a2, a3);
                }
                int base = (bb * 33 + c4) * 4;
                psh[base] = a0;
                psh[base + 1] = a1;
                psh[base + 2] = a2;
                psh[base + 3] = a3;
            }
            BARRIER();
            if (lid < 128) {
                int bb = lid >> 2;
                int h = lid & 3;
                int pi4 = bb * 33;
                int qi4 = h * 32;
                float s0 = 0.0f; float s1 = 0.0f; float s2 = 0.0f; float s3 = 0.0f;
                for (int c = 0; c < 32; ++c) {
                    float p0 = 0.0f; float p1 = 0.0f; float p2 = 0.0f; float p3 = 0.0f;
                    float q0 = 0.0f; float q1 = 0.0f; float q2 = 0.0f; float q3 = 0.0f;
                    k_vload4f_a(psh, pi4 + c, p0, p1, p2, p3);
                    k_vload4f_a(qsh, qi4 + c, q0, q1, q2, q3);
                    s0 += p0 * q0;
                    s1 += p1 * q1;
                    s2 += p2 * q2;
                    s3 += p3 * q3;
                }
                part[lid] = (s0 + s1) + (s2 + s3);
            }
            BARRIER();
            if (lid < 32) {
                int b = b0 + lid;
                if (b <= max_blocks) {
                    if (b > n_bid) {
                        scores[bid * nb + b] = k_from_float(-1.0e30f);
                    } else {
                        float score = 0.0f;
                        float d0 = part[lid * 4];
                        float d1 = part[lid * 4 + 1];
                        float d2 = part[lid * 4 + 2];
                        float d3 = part[lid * 4 + 3];
                        if (d0 > 0.0f) score += d0;
                        if (d1 > 0.0f) score += d1;
                        if (d2 > 0.0f) score += d2;
                        if (d3 > 0.0f) score += d3;
                        if (b == n_bid && (n_kv % idx_block) != 0) score += 1.0e9f;
                        scores[bid * nb + b] = k_from_float(score);
                    }
                }
            }
            BARRIER();
        }
    }
)

ACE_KERNEL(ags_qsa_select,
    void ags_qsa_select(int M, int idx_block, int idx_top_k, int max_blocks,
                        int width_cap, int* positions, ACE_T* scores, int* ids, int* n_ids) {
        int t = GID;
        if (t >= M) return;
        int n_kv = (int)positions[t] + 1;
        int width = idx_top_k + idx_block - 1;
        if (width > n_kv) width = n_kv;
        if (width > width_cap) width = width_cap;
        n_ids[t] = width;
        int score_base = t * (max_blocks + 1);
        int out_base = t * width_cap;
        if (width == n_kv) {
            for (int j = 0; j < width; ++j) ids[out_base + j] = j;
            return;
        }
        unsigned int thr = 0u;
        for (int bit = 31; bit >= 0; --bit) {
            unsigned int cand = thr | (1u << bit);
            int cnt = 0;
            for (int j = 0; j < n_kv; ++j) {
                float s = k_to_float(scores[score_base + j / idx_block]) + 0.0f;
                unsigned int key;
                if (s != s) {
                    key = 0u;
                } else {
                    unsigned int b = k_f32_to_u32_bits(s);
                    if ((b & 0x80000000u) != 0u) {
                        key = ~b;
                    } else {
                        key = b | 0x80000000u;
                    }
                }
                if (key >= cand) cnt++;
            }
            if (cnt >= width) thr = cand;
        }
        int c_gt = 0;
        for (int j = 0; j < n_kv; ++j) {
            float s = k_to_float(scores[score_base + j / idx_block]) + 0.0f;
            unsigned int key;
            if (s != s) {
                key = 0u;
            } else {
                unsigned int b = k_f32_to_u32_bits(s);
                if ((b & 0x80000000u) != 0u) {
                    key = ~b;
                } else {
                    key = b | 0x80000000u;
                }
            }
            if (key > thr) c_gt++;
        }
        int budget = width - c_gt;
        int eq = 0;
        int w = 0;
        for (int j = 0; j < n_kv; ++j) {
            float s = k_to_float(scores[score_base + j / idx_block]) + 0.0f;
            unsigned int key;
            if (s != s) {
                key = 0u;
            } else {
                unsigned int b = k_f32_to_u32_bits(s);
                if ((b & 0x80000000u) != 0u) {
                    key = ~b;
                } else {
                    key = b | 0x80000000u;
                }
            }
            if (key > thr) {
                ids[out_base + w] = j;
                w++;
            } else if (key == thr && eq < budget) {
                eq++;
                ids[out_base + w] = j;
                w++;
            }
        }
    }
)

// Parallel top-k threshold selection for QSA. One 256-thread block per token:
// the 32-bit-order threshold search and the greater/equal counts are reduced
// across the block; each lane then owns a contiguous slice of positions and
// emits selected ids in ascending order with a shared prefix sum (preserving
// the exact tie order of the original serial kernel).
ACE_KERNEL(ags_qsa_select_fast,
    void ags_qsa_select_fast(int M, int idx_block, int idx_top_k, int max_blocks,
                             int width_cap, int* positions, ACE_T* scores, int* ids,
                             int* n_ids) {
        ACE_SHARED(int, sh_cnt, 256);
        ACE_SHARED(int, sh_gt, 256);
        ACE_SHARED(int, sh_eq, 256);
        int lid = LID;
        int bid = GID / BSIZE;
        if (bid >= M) return;
        int t = bid;
        int n_kv = (int)positions[t] + 1;
        int width = idx_top_k + idx_block - 1;
        if (width > n_kv) width = n_kv;
        if (width > width_cap) width = width_cap;
        if (lid == 0) n_ids[t] = width;
        int score_base = t * (max_blocks + 1);
        int out_base = t * width_cap;
        if (width == n_kv) {
            for (int j = lid; j < width; j += BSIZE) ids[out_base + j] = j;
            return;
        }
        unsigned int thr = 0u;
        for (int bit = 31; bit >= 0; --bit) {
            unsigned int cand = thr | (1u << bit);
            int cnt = 0;
            for (int j = lid; j < n_kv; j += BSIZE) {
                float s = k_to_float(scores[score_base + j / idx_block]) + 0.0f;
                unsigned int key;
                if (s != s) {
                    key = 0u;
                } else {
                    unsigned int b = k_f32_to_u32_bits(s);
                    if ((b & 0x80000000u) != 0u) {
                        key = ~b;
                    } else {
                        key = b | 0x80000000u;
                    }
                }
                if (key >= cand) cnt++;
            }
            sh_cnt[lid] = cnt;
            BARRIER();
            if (lid == 0) {
                int sum = 0;
                for (int i = 0; i < 256; ++i) sum += sh_cnt[i];
                if (sum >= width) sh_cnt[0] = 1;
                else sh_cnt[0] = 0;
            }
            BARRIER();
            if (sh_cnt[0] != 0) thr = cand;
            BARRIER();
        }
        int chunk = (n_kv + BSIZE - 1) / BSIZE;
        int start = lid * chunk;
        int end = start + chunk;
        if (end > n_kv) end = n_kv;
        int cg = 0;
        int ce = 0;
        for (int j = start; j < end; ++j) {
            float s = k_to_float(scores[score_base + j / idx_block]) + 0.0f;
            unsigned int key;
            if (s != s) {
                key = 0u;
            } else {
                unsigned int b = k_f32_to_u32_bits(s);
                if ((b & 0x80000000u) != 0u) {
                    key = ~b;
                } else {
                    key = b | 0x80000000u;
                }
            }
            if (key > thr) cg++;
            else if (key == thr) ce++;
        }
        sh_gt[lid] = cg;
        sh_eq[lid] = ce;
        BARRIER();
        if (lid == 0) {
            int sg = 0;
            int se = 0;
            for (int i = 0; i < 256; ++i) {
                int g = sh_gt[i];
                int e = sh_eq[i];
                sh_gt[i] = sg;
                sh_eq[i] = se;
                sg += g;
                se += e;
            }
            sh_cnt[0] = width - sg;
        }
        BARRIER();
        int budget = sh_cnt[0];
        int eq_before = sh_eq[lid];
        int eq_sel = eq_before;
        if (eq_sel > budget) eq_sel = budget;
        int w = sh_gt[lid] + eq_sel;
        int local_eq = 0;
        for (int j = start; j < end; ++j) {
            float s = k_to_float(scores[score_base + j / idx_block]) + 0.0f;
            unsigned int key;
            if (s != s) {
                key = 0u;
            } else {
                unsigned int b = k_f32_to_u32_bits(s);
                if ((b & 0x80000000u) != 0u) {
                    key = ~b;
                } else {
                    key = b | 0x80000000u;
                }
            }
            if (key > thr) {
                ids[out_base + w] = j;
                w++;
            } else if (key == thr && eq_before + local_eq < budget) {
                local_eq++;
                ids[out_base + w] = j;
                w++;
            }
        }
    }
)

ACE_KERNEL(ags_qsa_attend_scores_serial,
    void ags_qsa_attend_scores_serial(int M, int n_head, int D, int kv_heads,
                               int block_size, int max_blocks, int width_cap,
                               ACE_T* q, unsigned short* k_cache, int* ids, int* n_ids,
                               int* block_table, int* seq_ids, ACE_T* attn_w) {
        int gid = GID;
        if (gid >= M * n_head) return;
        int t = gid / n_head;
        int h = gid - t * n_head;
        int kv = h / (n_head / kv_heads);
        int seq = (int)seq_ids[t];
        int count = (int)n_ids[t];
        int wbase = gid * width_cap;
        int idbase = t * width_cap;
        int qbase = gid * D;
        float scale = 1.0f / ksqrt((float)D);
        float mx = -1.0e30f;
        for (int j = 0; j < count; ++j) {
            int cell = (int)ids[idbase + j];
            int page = block_table[seq * max_blocks + cell / block_size];
            int row = (page * kv_heads + kv) * block_size + (cell % block_size);
            float dot = 0.0f;
            for (int d = 0; d < D; ++d) {
                dot += k_to_float(q[qbase + d]) *
                       k_f16_to_f32(k_cache[row * D + d]);
            }
            float sc = dot * scale;
            attn_w[wbase + j] = k_from_float(sc);
            if (sc > mx) mx = sc;
        }
        float sum = 0.0f;
        for (int j = 0; j < count; ++j) {
            float e = kexp(k_to_float(attn_w[wbase + j]) - mx);
            attn_w[wbase + j] = k_from_float(e);
            sum += e;
        }
        float inv = 1.0f / sum;
        for (int j = 0; j < count; ++j) {
            attn_w[wbase + j] = k_from_float(k_to_float(attn_w[wbase + j]) * inv);
        }
    }
)

// Cooperative attend_scores for D <= 256: one 256-thread block per
// (token, q-head). Eight groups of 32 lanes compute eight keys in parallel
// with coalesced K reads; the q head is cached in shared memory. Softmax is
// done with block-wide tree reductions.
ACE_KERNEL(ags_qsa_attend_scores,
    void ags_qsa_attend_scores(int M, int n_head, int D, int kv_heads,
                               int block_size, int max_blocks, int width_cap,
                               ACE_T* q, unsigned short* k_cache, int* ids, int* n_ids,
                               int* block_table, int* seq_ids, ACE_T* attn_w) {
        ACE_SHARED(float, qsh, 256);
        ACE_SHARED(float, part, 256);
        ACE_SHARED(float, red, 256);
        int lid = LID;
        int gid = GID / BSIZE;
        if (gid >= M * n_head) return;
        int t = gid / n_head;
        int h = gid - t * n_head;
        int kv = h / (n_head / kv_heads);
        int seq = (int)seq_ids[t];
        int count = (int)n_ids[t];
        int wbase = gid * width_cap;
        int idbase = t * width_cap;
        int qbase = gid * D;
        if (lid < D) qsh[lid] = k_to_float(q[qbase + lid]);
        BARRIER();
        int grp = lid >> 5;
        int lane = lid & 31;
        float scale = 1.0f / ksqrt((float)D);
        for (int jb = 0; jb < count; jb += 8) {
            int j = jb + grp;
            float p = 0.0f;
            if (j < count) {
                int cell = (int)ids[idbase + j];
                int page = block_table[seq * max_blocks + cell / block_size];
                int row = (page * kv_heads + kv) * block_size + (cell % block_size);
                int kbase = row * D;
                for (int d = lane; d < D; d += 32) {
                    p += qsh[d] * k_f16_to_f32(k_cache[kbase + d]);
                }
            }
            part[lid] = p;
            BARRIER();
            if (lane == 0 && j < count) {
                float sum = 0.0f;
                int pb = grp * 32;
                for (int l = 0; l < 32; ++l) sum += part[pb + l];
                attn_w[wbase + j] = k_from_float(sum * scale);
            }
            BARRIER();
        }
        float lmax = -1.0e30f;
        for (int j = lid; j < count; j += BSIZE) {
            float sc = k_to_float(attn_w[wbase + j]);
            if (sc > lmax) lmax = sc;
        }
        red[lid] = lmax;
        BARRIER();
        for (int st = 128; st > 0; st >>= 1) {
            if (lid < st) {
                float v = red[lid + st];
                if (v > red[lid]) red[lid] = v;
            }
            BARRIER();
        }
        float mx = red[0];
        BARRIER();
        float lsum = 0.0f;
        for (int j = lid; j < count; j += BSIZE) {
            float e = kexp(k_to_float(attn_w[wbase + j]) - mx);
            attn_w[wbase + j] = k_from_float(e);
            lsum += e;
        }
        red[lid] = lsum;
        BARRIER();
        for (int st = 128; st > 0; st >>= 1) {
            if (lid < st) red[lid] += red[lid + st];
            BARRIER();
        }
        float inv = 1.0f / red[0];
        for (int j = lid; j < count; j += BSIZE) {
            attn_w[wbase + j] = k_from_float(k_to_float(attn_w[wbase + j]) * inv);
        }
    }
)

// Grouped attend_scores for Qwen4 QSA (D=256, 8 q-heads per kv-head). One
// 256-thread block handles one (token, kv_head) and all 8 sharing q-heads.
// Each group of 32 lanes handles one key per iteration and loads the KV row
// once for all 8 heads; outputs are double-buffered in shared memory so only
// one barrier per 8 keys is needed. Softmax is done per q-head group.
ACE_KERNEL(ags_qsa_prep_qk_wv,
    void ags_qsa_prep_qk_wv(int M, int n_head, int kv_heads, int D, int n_rot,
                            float eps, ACE_T* q_full, ACE_T* k_raw, ACE_T* q_norm, ACE_T* k_norm,
                            ACE_T* cos_tab, ACE_T* sin_tab, int* positions, ACE_T* q, ACE_T* k,
                            int* mrope_table, int* mrope_base) {
        ACE_SHARED(float, red, 64);
        int bid = GID / BSIZE;
        int lid = LID;
        int bsz = BSIZE;
        int total_heads = n_head + kv_heads;
        if (bid >= M * total_heads) return;
        int t = bid / total_heads;
        int h = bid - t * total_heads;
        int base;
        int off;
        if (h < n_head) {
            base = t * n_head * 2 * D + h * 2 * D;
            off = t * n_head * D + h * D;
        } else {
            int kh = h - n_head;
            base = t * kv_heads * D + kh * D;
            off = t * kv_heads * D + kh * D;
        }
        float ss = 0.0f;
        for (int d = lid; d < D; d += bsz) {
            float v = 0.0f;
            if (h < n_head) v = k_to_float(q_full[base + d]);
            else v = k_to_float(k_raw[base + d]);
            ss += v * v;
        }
        red[lid] = ss;
        BARRIER();
        for (int s = bsz >> 1; s > 0; s >>= 1) {
            if (lid < s) red[lid] += red[lid + s];
            BARRIER();
        }
        float scale = krsqrt(red[0] / (float)D + eps);
        int hrot = n_rot >> 1;
        for (int pair = lid; pair < hrot; pair += bsz) {
            float x0;
            float x1;
            float g0;
            float g1;
            if (h < n_head) {
                x0 = k_to_float(q_full[base + pair]);
                x1 = k_to_float(q_full[base + pair + hrot]);
                g0 = k_to_float(q_norm[pair]);
                g1 = k_to_float(q_norm[pair + hrot]);
            } else {
                x0 = k_to_float(k_raw[base + pair]);
                x1 = k_to_float(k_raw[base + pair + hrot]);
                g0 = k_to_float(k_norm[pair]);
                g1 = k_to_float(k_norm[pair + hrot]);
            }
            float a = x0 * scale * g0;
            float z = x1 * scale * g1;
            int mp = (int)positions[t];
            if (mrope_table != 0) {
                int mb = mrope_base[t];
                if (mb >= 0) mp = mrope_table[(mb + mp) * 3 + (pair % 3)];
            }
            float c = k_to_float(cos_tab[mp * hrot + pair]);
            float s = k_to_float(sin_tab[mp * hrot + pair]);
            float y0 = a * c - z * s;
            float y1 = a * s + z * c;
            if (h < n_head) {
                q[off + pair] = k_from_float(y0);
                q[off + pair + hrot] = k_from_float(y1);
            } else {
                k[off + pair] = k_from_float(y0);
                k[off + pair + hrot] = k_from_float(y1);
            }
        }
        for (int d = n_rot + lid; d < D; d += bsz) {
            float xv;
            float gv;
            if (h < n_head) {
                xv = k_to_float(q_full[base + d]);
                gv = k_to_float(q_norm[d]);
            } else {
                xv = k_to_float(k_raw[base + d]);
                gv = k_to_float(k_norm[d]);
            }
            float y = xv * scale * gv;
            if (h < n_head) q[off + d] = k_from_float(y);
            else k[off + d] = k_from_float(y);
        }
    }
)

// Prefill grouped QSA scores (D=256, 8 q-heads per kv-head): preloads key rows
// in 64-key tiles into LDS, prefetches next-tile rows concurrently, and reduces
// 8-head partials with a low-conflict LDS layout. Pure LDS reduction and double
// buffering keep CPU/Vulkan execution race-free without shuffle primitives.
ACE_KERNEL(ags_qsa_attend_scores_g8_v2,
void ags_qsa_attend_scores_g8_v2(int M, int n_head, int D, int kv_heads,
                                     int block_size, int max_blocks, int width_cap,
                                     ACE_T* q, unsigned int* k_cache, int* ids, int* n_ids,
                                     int* block_table, int* seq_ids, ACE_T* attn_w) {
        ACE_SHARED(float, part, 5248);
        ACE_SHARED(unsigned int, Qsh, 1536);
        ACE_SHARED(float, red, 544);
        int lid = LID;
        int bid = GID / BSIZE;
        int t = bid / kv_heads;
        int kv = bid - t * kv_heads;
        if (t >= M) return;
        int qh0 = kv * 8;
        int seq = (int)seq_ids[t];
        int count = (int)n_ids[t];
        int idbase = t * width_cap;
        int qrow = (t * n_head + qh0) * D;
        int lane16 = lid & 15;
        int grp16 = lid >> 4;
        float scale = 1.0f / ksqrt((float)D);
        {
            int h = lid >> 5;
            int u = lid & 31;
            int l16 = u >> 1;
            int half = u & 1;
            float f0; float f1; float f2; float f3; float f4; float f5; float f6; float f7;
            k_vload4f(q, (qrow >> 2) + h * (D >> 2) + l16 * 4 + half * 2, f0, f1, f2, f3);
            k_vload4f(q, (qrow >> 2) + h * (D >> 2) + l16 * 4 + half * 2 + 1, f4, f5, f6, f7);
            unsigned int p0 = (unsigned int)k_f32_to_f16(k_to_float(f0)) | ((unsigned int)k_f32_to_f16(k_to_float(f1)) << 16);
            unsigned int p1 = (unsigned int)k_f32_to_f16(k_to_float(f2)) | ((unsigned int)k_f32_to_f16(k_to_float(f3)) << 16);
            unsigned int p2 = (unsigned int)k_f32_to_f16(k_to_float(f4)) | ((unsigned int)k_f32_to_f16(k_to_float(f5)) << 16);
            unsigned int p3 = (unsigned int)k_f32_to_f16(k_to_float(f6)) | ((unsigned int)k_f32_to_f16(k_to_float(f7)) << 16);
            k_vstore4u(Qsh, h * 48 + l16 * 3 + half, p0, p1, p2, p3);
        }
        BARRIER();
        int r0 = 0;
        if (grp16 < count) {
            int cell = (int)ids[idbase + grp16];
            int page = (int)block_table[seq * max_blocks + cell / block_size];
            r0 = (page * kv_heads + kv) * block_size + (cell % block_size);
        }
        unsigned int kA0; unsigned int kA1; unsigned int kA2; unsigned int kA3;
        unsigned int kA4; unsigned int kA5; unsigned int kA6; unsigned int kA7;
        k_vload4u(k_cache, r0 * 32 + lane16 * 2, kA0, kA1, kA2, kA3);
        k_vload4u(k_cache, r0 * 32 + lane16 * 2 + 1, kA4, kA5, kA6, kA7);
        unsigned int kB0 = 0u; unsigned int kB1 = 0u; unsigned int kB2 = 0u; unsigned int kB3 = 0u;
        unsigned int kB4 = 0u; unsigned int kB5 = 0u; unsigned int kB6 = 0u; unsigned int kB7 = 0u;
        float tmax = -1.0e30f;
        for (int tb = 0; tb < count; tb += 32) {
        int nrg0 = 0;
        if ((tb + 16) + grp16 < count) {
            int cell = (int)ids[idbase + (tb + 16) + grp16];
            int page = (int)block_table[seq * max_blocks + cell / block_size];
            nrg0 = (page * kv_heads + kv) * block_size + (cell % block_size);
        }
        float p0_0 = 0.0f;
        float p0_1 = 0.0f;
        float p0_2 = 0.0f;
        float p0_3 = 0.0f;
        float p0_4 = 0.0f;
        float p0_5 = 0.0f;
        float p0_6 = 0.0f;
        float p0_7 = 0.0f;
        {
            unsigned int q0; unsigned int q1; unsigned int q2; unsigned int q3;
            unsigned int q4; unsigned int q5; unsigned int q6; unsigned int q7;
            k_vload4u(Qsh, 0 * 48 + lane16 * 3, q0, q1, q2, q3);
            k_vload4u(Qsh, 0 * 48 + lane16 * 3 + 1, q4, q5, q6, q7);
            p0_0 = k_f16x2_dot(kA0, q0, p0_0);
            p0_0 = k_f16x2_dot(kA1, q1, p0_0);
            p0_0 = k_f16x2_dot(kA2, q2, p0_0);
            p0_0 = k_f16x2_dot(kA3, q3, p0_0);
            p0_0 = k_f16x2_dot(kA4, q4, p0_0);
            p0_0 = k_f16x2_dot(kA5, q5, p0_0);
            p0_0 = k_f16x2_dot(kA6, q6, p0_0);
            p0_0 = k_f16x2_dot(kA7, q7, p0_0);
        }
        {
            unsigned int q0; unsigned int q1; unsigned int q2; unsigned int q3;
            unsigned int q4; unsigned int q5; unsigned int q6; unsigned int q7;
            k_vload4u(Qsh, 1 * 48 + lane16 * 3, q0, q1, q2, q3);
            k_vload4u(Qsh, 1 * 48 + lane16 * 3 + 1, q4, q5, q6, q7);
            p0_1 = k_f16x2_dot(kA0, q0, p0_1);
            p0_1 = k_f16x2_dot(kA1, q1, p0_1);
            p0_1 = k_f16x2_dot(kA2, q2, p0_1);
            p0_1 = k_f16x2_dot(kA3, q3, p0_1);
            p0_1 = k_f16x2_dot(kA4, q4, p0_1);
            p0_1 = k_f16x2_dot(kA5, q5, p0_1);
            p0_1 = k_f16x2_dot(kA6, q6, p0_1);
            p0_1 = k_f16x2_dot(kA7, q7, p0_1);
        }
        {
            unsigned int q0; unsigned int q1; unsigned int q2; unsigned int q3;
            unsigned int q4; unsigned int q5; unsigned int q6; unsigned int q7;
            k_vload4u(Qsh, 2 * 48 + lane16 * 3, q0, q1, q2, q3);
            k_vload4u(Qsh, 2 * 48 + lane16 * 3 + 1, q4, q5, q6, q7);
            p0_2 = k_f16x2_dot(kA0, q0, p0_2);
            p0_2 = k_f16x2_dot(kA1, q1, p0_2);
            p0_2 = k_f16x2_dot(kA2, q2, p0_2);
            p0_2 = k_f16x2_dot(kA3, q3, p0_2);
            p0_2 = k_f16x2_dot(kA4, q4, p0_2);
            p0_2 = k_f16x2_dot(kA5, q5, p0_2);
            p0_2 = k_f16x2_dot(kA6, q6, p0_2);
            p0_2 = k_f16x2_dot(kA7, q7, p0_2);
        }
        {
            unsigned int q0; unsigned int q1; unsigned int q2; unsigned int q3;
            unsigned int q4; unsigned int q5; unsigned int q6; unsigned int q7;
            k_vload4u(Qsh, 3 * 48 + lane16 * 3, q0, q1, q2, q3);
            k_vload4u(Qsh, 3 * 48 + lane16 * 3 + 1, q4, q5, q6, q7);
            p0_3 = k_f16x2_dot(kA0, q0, p0_3);
            p0_3 = k_f16x2_dot(kA1, q1, p0_3);
            p0_3 = k_f16x2_dot(kA2, q2, p0_3);
            p0_3 = k_f16x2_dot(kA3, q3, p0_3);
            p0_3 = k_f16x2_dot(kA4, q4, p0_3);
            p0_3 = k_f16x2_dot(kA5, q5, p0_3);
            p0_3 = k_f16x2_dot(kA6, q6, p0_3);
            p0_3 = k_f16x2_dot(kA7, q7, p0_3);
        }
        {
            unsigned int q0; unsigned int q1; unsigned int q2; unsigned int q3;
            unsigned int q4; unsigned int q5; unsigned int q6; unsigned int q7;
            k_vload4u(Qsh, 4 * 48 + lane16 * 3, q0, q1, q2, q3);
            k_vload4u(Qsh, 4 * 48 + lane16 * 3 + 1, q4, q5, q6, q7);
            p0_4 = k_f16x2_dot(kA0, q0, p0_4);
            p0_4 = k_f16x2_dot(kA1, q1, p0_4);
            p0_4 = k_f16x2_dot(kA2, q2, p0_4);
            p0_4 = k_f16x2_dot(kA3, q3, p0_4);
            p0_4 = k_f16x2_dot(kA4, q4, p0_4);
            p0_4 = k_f16x2_dot(kA5, q5, p0_4);
            p0_4 = k_f16x2_dot(kA6, q6, p0_4);
            p0_4 = k_f16x2_dot(kA7, q7, p0_4);
        }
        {
            unsigned int q0; unsigned int q1; unsigned int q2; unsigned int q3;
            unsigned int q4; unsigned int q5; unsigned int q6; unsigned int q7;
            k_vload4u(Qsh, 5 * 48 + lane16 * 3, q0, q1, q2, q3);
            k_vload4u(Qsh, 5 * 48 + lane16 * 3 + 1, q4, q5, q6, q7);
            p0_5 = k_f16x2_dot(kA0, q0, p0_5);
            p0_5 = k_f16x2_dot(kA1, q1, p0_5);
            p0_5 = k_f16x2_dot(kA2, q2, p0_5);
            p0_5 = k_f16x2_dot(kA3, q3, p0_5);
            p0_5 = k_f16x2_dot(kA4, q4, p0_5);
            p0_5 = k_f16x2_dot(kA5, q5, p0_5);
            p0_5 = k_f16x2_dot(kA6, q6, p0_5);
            p0_5 = k_f16x2_dot(kA7, q7, p0_5);
        }
        {
            unsigned int q0; unsigned int q1; unsigned int q2; unsigned int q3;
            unsigned int q4; unsigned int q5; unsigned int q6; unsigned int q7;
            k_vload4u(Qsh, 6 * 48 + lane16 * 3, q0, q1, q2, q3);
            k_vload4u(Qsh, 6 * 48 + lane16 * 3 + 1, q4, q5, q6, q7);
            p0_6 = k_f16x2_dot(kA0, q0, p0_6);
            p0_6 = k_f16x2_dot(kA1, q1, p0_6);
            p0_6 = k_f16x2_dot(kA2, q2, p0_6);
            p0_6 = k_f16x2_dot(kA3, q3, p0_6);
            p0_6 = k_f16x2_dot(kA4, q4, p0_6);
            p0_6 = k_f16x2_dot(kA5, q5, p0_6);
            p0_6 = k_f16x2_dot(kA6, q6, p0_6);
            p0_6 = k_f16x2_dot(kA7, q7, p0_6);
        }
        {
            unsigned int q0; unsigned int q1; unsigned int q2; unsigned int q3;
            unsigned int q4; unsigned int q5; unsigned int q6; unsigned int q7;
            k_vload4u(Qsh, 7 * 48 + lane16 * 3, q0, q1, q2, q3);
            k_vload4u(Qsh, 7 * 48 + lane16 * 3 + 1, q4, q5, q6, q7);
            p0_7 = k_f16x2_dot(kA0, q0, p0_7);
            p0_7 = k_f16x2_dot(kA1, q1, p0_7);
            p0_7 = k_f16x2_dot(kA2, q2, p0_7);
            p0_7 = k_f16x2_dot(kA3, q3, p0_7);
            p0_7 = k_f16x2_dot(kA4, q4, p0_7);
            p0_7 = k_f16x2_dot(kA5, q5, p0_7);
            p0_7 = k_f16x2_dot(kA6, q6, p0_7);
            p0_7 = k_f16x2_dot(kA7, q7, p0_7);
        }
        k_vload4u(k_cache, nrg0 * 32 + lane16 * 2, kB0, kB1, kB2, kB3);
        k_vload4u(k_cache, nrg0 * 32 + lane16 * 2 + 1, kB4, kB5, kB6, kB7);
        int pb0 = 0 * 2624 + grp16 * 20 + lane16;
        part[pb0 + 0] = p0_0;
        part[pb0 + 328] = p0_1;
        part[pb0 + 656] = p0_2;
        part[pb0 + 984] = p0_3;
        part[pb0 + 1312] = p0_4;
        part[pb0 + 1640] = p0_5;
        part[pb0 + 1968] = p0_6;
        part[pb0 + 2296] = p0_7;
        BARRIER();
        if (lid < 128) {
            int hh = lid >> 4;
            int kk = lid & 15;
            int j = tb + (0) + kk;
            if (j < count) {
                int f4i = 0 * 656 + hh * 82 + kk * 5;
                float v0; float v1; float v2; float v3;
                float s = 0.0f;
                k_vload4f(part, f4i + 0, v0, v1, v2, v3);
                s += (v0 + v1) + (v2 + v3);
                k_vload4f(part, f4i + 1, v0, v1, v2, v3);
                s += (v0 + v1) + (v2 + v3);
                k_vload4f(part, f4i + 2, v0, v1, v2, v3);
                s += (v0 + v1) + (v2 + v3);
                k_vload4f(part, f4i + 3, v0, v1, v2, v3);
                s += (v0 + v1) + (v2 + v3);
                float sc = s * scale;
                attn_w[(t * n_head + qh0 + hh) * width_cap + j] = k_from_float(sc);
                if (sc > tmax) tmax = sc;
            }
        }
        int nrg1 = 0;
        if ((tb + 32) + grp16 < count) {
            int cell = (int)ids[idbase + (tb + 32) + grp16];
            int page = (int)block_table[seq * max_blocks + cell / block_size];
            nrg1 = (page * kv_heads + kv) * block_size + (cell % block_size);
        }
        float p1_0 = 0.0f;
        float p1_1 = 0.0f;
        float p1_2 = 0.0f;
        float p1_3 = 0.0f;
        float p1_4 = 0.0f;
        float p1_5 = 0.0f;
        float p1_6 = 0.0f;
        float p1_7 = 0.0f;
        {
            unsigned int q0; unsigned int q1; unsigned int q2; unsigned int q3;
            unsigned int q4; unsigned int q5; unsigned int q6; unsigned int q7;
            k_vload4u(Qsh, 0 * 48 + lane16 * 3, q0, q1, q2, q3);
            k_vload4u(Qsh, 0 * 48 + lane16 * 3 + 1, q4, q5, q6, q7);
            p1_0 = k_f16x2_dot(kB0, q0, p1_0);
            p1_0 = k_f16x2_dot(kB1, q1, p1_0);
            p1_0 = k_f16x2_dot(kB2, q2, p1_0);
            p1_0 = k_f16x2_dot(kB3, q3, p1_0);
            p1_0 = k_f16x2_dot(kB4, q4, p1_0);
            p1_0 = k_f16x2_dot(kB5, q5, p1_0);
            p1_0 = k_f16x2_dot(kB6, q6, p1_0);
            p1_0 = k_f16x2_dot(kB7, q7, p1_0);
        }
        {
            unsigned int q0; unsigned int q1; unsigned int q2; unsigned int q3;
            unsigned int q4; unsigned int q5; unsigned int q6; unsigned int q7;
            k_vload4u(Qsh, 1 * 48 + lane16 * 3, q0, q1, q2, q3);
            k_vload4u(Qsh, 1 * 48 + lane16 * 3 + 1, q4, q5, q6, q7);
            p1_1 = k_f16x2_dot(kB0, q0, p1_1);
            p1_1 = k_f16x2_dot(kB1, q1, p1_1);
            p1_1 = k_f16x2_dot(kB2, q2, p1_1);
            p1_1 = k_f16x2_dot(kB3, q3, p1_1);
            p1_1 = k_f16x2_dot(kB4, q4, p1_1);
            p1_1 = k_f16x2_dot(kB5, q5, p1_1);
            p1_1 = k_f16x2_dot(kB6, q6, p1_1);
            p1_1 = k_f16x2_dot(kB7, q7, p1_1);
        }
        {
            unsigned int q0; unsigned int q1; unsigned int q2; unsigned int q3;
            unsigned int q4; unsigned int q5; unsigned int q6; unsigned int q7;
            k_vload4u(Qsh, 2 * 48 + lane16 * 3, q0, q1, q2, q3);
            k_vload4u(Qsh, 2 * 48 + lane16 * 3 + 1, q4, q5, q6, q7);
            p1_2 = k_f16x2_dot(kB0, q0, p1_2);
            p1_2 = k_f16x2_dot(kB1, q1, p1_2);
            p1_2 = k_f16x2_dot(kB2, q2, p1_2);
            p1_2 = k_f16x2_dot(kB3, q3, p1_2);
            p1_2 = k_f16x2_dot(kB4, q4, p1_2);
            p1_2 = k_f16x2_dot(kB5, q5, p1_2);
            p1_2 = k_f16x2_dot(kB6, q6, p1_2);
            p1_2 = k_f16x2_dot(kB7, q7, p1_2);
        }
        {
            unsigned int q0; unsigned int q1; unsigned int q2; unsigned int q3;
            unsigned int q4; unsigned int q5; unsigned int q6; unsigned int q7;
            k_vload4u(Qsh, 3 * 48 + lane16 * 3, q0, q1, q2, q3);
            k_vload4u(Qsh, 3 * 48 + lane16 * 3 + 1, q4, q5, q6, q7);
            p1_3 = k_f16x2_dot(kB0, q0, p1_3);
            p1_3 = k_f16x2_dot(kB1, q1, p1_3);
            p1_3 = k_f16x2_dot(kB2, q2, p1_3);
            p1_3 = k_f16x2_dot(kB3, q3, p1_3);
            p1_3 = k_f16x2_dot(kB4, q4, p1_3);
            p1_3 = k_f16x2_dot(kB5, q5, p1_3);
            p1_3 = k_f16x2_dot(kB6, q6, p1_3);
            p1_3 = k_f16x2_dot(kB7, q7, p1_3);
        }
        {
            unsigned int q0; unsigned int q1; unsigned int q2; unsigned int q3;
            unsigned int q4; unsigned int q5; unsigned int q6; unsigned int q7;
            k_vload4u(Qsh, 4 * 48 + lane16 * 3, q0, q1, q2, q3);
            k_vload4u(Qsh, 4 * 48 + lane16 * 3 + 1, q4, q5, q6, q7);
            p1_4 = k_f16x2_dot(kB0, q0, p1_4);
            p1_4 = k_f16x2_dot(kB1, q1, p1_4);
            p1_4 = k_f16x2_dot(kB2, q2, p1_4);
            p1_4 = k_f16x2_dot(kB3, q3, p1_4);
            p1_4 = k_f16x2_dot(kB4, q4, p1_4);
            p1_4 = k_f16x2_dot(kB5, q5, p1_4);
            p1_4 = k_f16x2_dot(kB6, q6, p1_4);
            p1_4 = k_f16x2_dot(kB7, q7, p1_4);
        }
        {
            unsigned int q0; unsigned int q1; unsigned int q2; unsigned int q3;
            unsigned int q4; unsigned int q5; unsigned int q6; unsigned int q7;
            k_vload4u(Qsh, 5 * 48 + lane16 * 3, q0, q1, q2, q3);
            k_vload4u(Qsh, 5 * 48 + lane16 * 3 + 1, q4, q5, q6, q7);
            p1_5 = k_f16x2_dot(kB0, q0, p1_5);
            p1_5 = k_f16x2_dot(kB1, q1, p1_5);
            p1_5 = k_f16x2_dot(kB2, q2, p1_5);
            p1_5 = k_f16x2_dot(kB3, q3, p1_5);
            p1_5 = k_f16x2_dot(kB4, q4, p1_5);
            p1_5 = k_f16x2_dot(kB5, q5, p1_5);
            p1_5 = k_f16x2_dot(kB6, q6, p1_5);
            p1_5 = k_f16x2_dot(kB7, q7, p1_5);
        }
        {
            unsigned int q0; unsigned int q1; unsigned int q2; unsigned int q3;
            unsigned int q4; unsigned int q5; unsigned int q6; unsigned int q7;
            k_vload4u(Qsh, 6 * 48 + lane16 * 3, q0, q1, q2, q3);
            k_vload4u(Qsh, 6 * 48 + lane16 * 3 + 1, q4, q5, q6, q7);
            p1_6 = k_f16x2_dot(kB0, q0, p1_6);
            p1_6 = k_f16x2_dot(kB1, q1, p1_6);
            p1_6 = k_f16x2_dot(kB2, q2, p1_6);
            p1_6 = k_f16x2_dot(kB3, q3, p1_6);
            p1_6 = k_f16x2_dot(kB4, q4, p1_6);
            p1_6 = k_f16x2_dot(kB5, q5, p1_6);
            p1_6 = k_f16x2_dot(kB6, q6, p1_6);
            p1_6 = k_f16x2_dot(kB7, q7, p1_6);
        }
        {
            unsigned int q0; unsigned int q1; unsigned int q2; unsigned int q3;
            unsigned int q4; unsigned int q5; unsigned int q6; unsigned int q7;
            k_vload4u(Qsh, 7 * 48 + lane16 * 3, q0, q1, q2, q3);
            k_vload4u(Qsh, 7 * 48 + lane16 * 3 + 1, q4, q5, q6, q7);
            p1_7 = k_f16x2_dot(kB0, q0, p1_7);
            p1_7 = k_f16x2_dot(kB1, q1, p1_7);
            p1_7 = k_f16x2_dot(kB2, q2, p1_7);
            p1_7 = k_f16x2_dot(kB3, q3, p1_7);
            p1_7 = k_f16x2_dot(kB4, q4, p1_7);
            p1_7 = k_f16x2_dot(kB5, q5, p1_7);
            p1_7 = k_f16x2_dot(kB6, q6, p1_7);
            p1_7 = k_f16x2_dot(kB7, q7, p1_7);
        }
        k_vload4u(k_cache, nrg1 * 32 + lane16 * 2, kA0, kA1, kA2, kA3);
        k_vload4u(k_cache, nrg1 * 32 + lane16 * 2 + 1, kA4, kA5, kA6, kA7);
        int pb1 = 1 * 2624 + grp16 * 20 + lane16;
        part[pb1 + 0] = p1_0;
        part[pb1 + 328] = p1_1;
        part[pb1 + 656] = p1_2;
        part[pb1 + 984] = p1_3;
        part[pb1 + 1312] = p1_4;
        part[pb1 + 1640] = p1_5;
        part[pb1 + 1968] = p1_6;
        part[pb1 + 2296] = p1_7;
        BARRIER();
        if (lid < 128) {
            int hh = lid >> 4;
            int kk = lid & 15;
            int j = tb + (16) + kk;
            if (j < count) {
                int f4i = 1 * 656 + hh * 82 + kk * 5;
                float v0; float v1; float v2; float v3;
                float s = 0.0f;
                k_vload4f(part, f4i + 0, v0, v1, v2, v3);
                s += (v0 + v1) + (v2 + v3);
                k_vload4f(part, f4i + 1, v0, v1, v2, v3);
                s += (v0 + v1) + (v2 + v3);
                k_vload4f(part, f4i + 2, v0, v1, v2, v3);
                s += (v0 + v1) + (v2 + v3);
                k_vload4f(part, f4i + 3, v0, v1, v2, v3);
                s += (v0 + v1) + (v2 + v3);
                float sc = s * scale;
                attn_w[(t * n_head + qh0 + hh) * width_cap + j] = k_from_float(sc);
                if (sc > tmax) tmax = sc;
            }
        }
        }
        BARRIER();
        if (lid < 128) {
            int th = lid >> 4;
            int tk = lid & 15;
            red[th * 20 + tk] = tmax;
        }
        BARRIER();
        if (lid < 8) {
            int th = lid;
            float mx = red[th * 20];
            for (int k = 1; k < 16; ++k) { float v = red[th * 20 + k]; if (v > mx) mx = v; }
            red[160 + th] = mx;
        }
        BARRIER();
        int h = lid >> 5;
        int ln = lid & 31;
        float mx = red[160 + h];
        int wb = (t * n_head + qh0 + h) * width_cap;
        float lsum = 0.0f;
        for (int j = ln; j < count; j += 32) {
            float e = kexp(k_to_float(attn_w[wb + j]) - mx);
            attn_w[wb + j] = k_from_float(e);
            lsum += e;
        }
        red[256 + h * 33 + ln] = lsum;
        BARRIER();
        if (lid < 8) {
            int th = lid;
            float s = 0.0f;
            for (int l = 0; l < 32; ++l) s += red[256 + th * 33 + l];
            red[160 + th] = 1.0f / s;
        }
        BARRIER();
        float inv = red[160 + h];
        for (int j = ln; j < count; j += 32) {
            attn_w[wb + j] = k_from_float(k_to_float(attn_w[wb + j]) * inv);
        }
    }
)

// Prefill grouped QSA apply (D=256, 8 q-heads per kv-head): stages key row
// indices and the 8 attention-weight rows for 32-key tiles through double
// buffered LDS so inner loop reads coalesce and pointer-chasing is overlapped.
ACE_KERNEL(ags_qsa_attend_apply_g8_v2,
void ags_qsa_attend_apply_g8_v2(int M, int n_head, int D, int kv_heads,
                                    int block_size, int max_blocks, int width_cap,
                                    ACE_T* q_full, unsigned int* v_cache, int* ids, int* n_ids,
                                    ACE_T* attn_w, int* block_table, int* seq_ids, ACE_T* out) {
        ACE_SHARED(int, row_l, 128);
        ACE_SHARED(float, w_l, 1056);
        int lid = LID;
        int bid = GID / BSIZE;
        int grp = lid >> 5;
        int lane = lid & 31;
        int task0 = bid * 2;
        int task_max = M * kv_heads;
        if (task0 >= task_max) return;
        int task_g = task0 + grp;
        int ta = task0 / kv_heads;
        int t1 = ta;
        if (task0 + 1 < task_max) t1 = (task0 + 1) / kv_heads;
        int t = task_g / kv_heads;
        int kva = task0 - ta * kv_heads;
        int kv_b = 0;
        if (task0 + 1 < task_max) kv_b = (task0 + 1) - t1 * kv_heads;
        int kv_g = task_g - t * kv_heads;
        int count_a = (int)n_ids[ta];
        int count_b = (int)n_ids[t1];
        int cmax = count_a;
        if (count_b > cmax) cmax = count_b;
        int seq_a = (int)seq_ids[ta];
        int seq_b = (int)seq_ids[t1];
        int idbase_a = ta * width_cap;
        int idbase_b = t1 * width_cap;
        int qh0_a = kva * 8;
        int qh0_b = kv_b * 8;
        int qh0 = kv_g * 8;
        float a00 = 0.0f;
        float a01 = 0.0f;
        float a02 = 0.0f;
        float a03 = 0.0f;
        float a04 = 0.0f;
        float a05 = 0.0f;
        float a06 = 0.0f;
        float a07 = 0.0f;
        float a10 = 0.0f;
        float a11 = 0.0f;
        float a12 = 0.0f;
        float a13 = 0.0f;
        float a14 = 0.0f;
        float a15 = 0.0f;
        float a16 = 0.0f;
        float a17 = 0.0f;
        float a20 = 0.0f;
        float a21 = 0.0f;
        float a22 = 0.0f;
        float a23 = 0.0f;
        float a24 = 0.0f;
        float a25 = 0.0f;
        float a26 = 0.0f;
        float a27 = 0.0f;
        float a30 = 0.0f;
        float a31 = 0.0f;
        float a32 = 0.0f;
        float a33 = 0.0f;
        float a34 = 0.0f;
        float a35 = 0.0f;
        float a36 = 0.0f;
        float a37 = 0.0f;
        float a40 = 0.0f;
        float a41 = 0.0f;
        float a42 = 0.0f;
        float a43 = 0.0f;
        float a44 = 0.0f;
        float a45 = 0.0f;
        float a46 = 0.0f;
        float a47 = 0.0f;
        float a50 = 0.0f;
        float a51 = 0.0f;
        float a52 = 0.0f;
        float a53 = 0.0f;
        float a54 = 0.0f;
        float a55 = 0.0f;
        float a56 = 0.0f;
        float a57 = 0.0f;
        float a60 = 0.0f;
        float a61 = 0.0f;
        float a62 = 0.0f;
        float a63 = 0.0f;
        float a64 = 0.0f;
        float a65 = 0.0f;
        float a66 = 0.0f;
        float a67 = 0.0f;
        float a70 = 0.0f;
        float a71 = 0.0f;
        float a72 = 0.0f;
        float a73 = 0.0f;
        float a74 = 0.0f;
        float a75 = 0.0f;
        float a76 = 0.0f;
        float a77 = 0.0f;
        {
            int gs = lid >> 5;
            int k = lid & 31;
            int cnt_s = count_b;
            if (gs == 0) cnt_s = count_a;
            int r = 0;
            if (k < cnt_s) {
                int idb = idbase_b; int sb = seq_b; int kvi = kv_b;
                if (gs == 0) { idb = idbase_a; sb = seq_a; kvi = kva; }
                int cell = (int)ids[idb + k];
                int page = (int)block_table[sb * max_blocks + cell / block_size];
                r = (page * kv_heads + kvi) * block_size + (cell % block_size);
            }
            row_l[lid] = r;
            for (int h = 0; h < 8; ++h) {
                float wv = 0.0f;
                if (k < cnt_s) {
                    int wb0 = (ta * n_head + qh0_a + h) * width_cap;
                    if (gs != 0) wb0 = (t1 * n_head + qh0_b + h) * width_cap;
                    wv = k_to_float(attn_w[wb0 + k]);
                }
                w_l[gs * 264 + h * 33 + k] = wv;
            }
        }
        BARRIER();
        int par = 0;
        for (int jb = 0; jb < cmax; jb += 32) {
            int jn_local = lid & 31;
            int gs = lid >> 5;
            int cnt_side = count_b;
            if (gs == 0) cnt_side = count_a;
            int nrow = 0;
            if (jb + 32 + jn_local < cnt_side) {
                int jn = jb + 32 + jn_local;
                int sb_i = seq_b; int idb = idbase_b; int kvi = kv_b;
                if (gs == 0) { sb_i = seq_a; idb = idbase_a; kvi = kva; }
                int cell = (int)ids[idb + jn];
                int page = (int)block_table[sb_i * max_blocks + cell / block_size];
                nrow = (page * kv_heads + kvi) * block_size + (cell % block_size);
            }
            float nw0 = 0.0f; float nw1 = 0.0f; float nw2 = 0.0f; float nw3 = 0.0f;
            float nw4 = 0.0f; float nw5 = 0.0f; float nw6 = 0.0f; float nw7 = 0.0f;
            if (jb + 32 + jn_local < cnt_side) {
                int k = jb + 32 + jn_local;
                int wbA = (ta * n_head + qh0_a) * width_cap + k;
                int wbB = (t1 * n_head + qh0_b) * width_cap + k;
                int wb = wbB;
                if (gs == 0) wb = wbA;
                nw0 = k_to_float(attn_w[wb]); nw1 = k_to_float(attn_w[wb + width_cap]);
                nw2 = k_to_float(attn_w[wb + 2*width_cap]); nw3 = k_to_float(attn_w[wb + 3*width_cap]);
                nw4 = k_to_float(attn_w[wb + 4*width_cap]); nw5 = k_to_float(attn_w[wb + 5*width_cap]);
                nw6 = k_to_float(attn_w[wb + 6*width_cap]); nw7 = k_to_float(attn_w[wb + 7*width_cap]);
            }
            ACE_LOOP_UNROLL
            for (int kk = 0; kk < 32; ++kk) {
                int row = row_l[par * 64 + grp * 32 + kk];
                unsigned int r0; unsigned int r1; unsigned int r2; unsigned int r3;
                k_vload4u(v_cache, row * 32 + lane, r0, r1, r2, r3);
                float v0; float v1; float v2; float v3; float v4; float v5; float v6; float v7;
                k_f16x2_to_f32(r0, v0, v1); k_f16x2_to_f32(r1, v2, v3);
                k_f16x2_to_f32(r2, v4, v5); k_f16x2_to_f32(r3, v6, v7);
                int wb = par * 528 + grp * 264 + kk;
                float w0 = w_l[wb]; float w1 = w_l[wb + 33]; float w2 = w_l[wb + 66]; float w3 = w_l[wb + 99];
                float w4 = w_l[wb + 132]; float w5 = w_l[wb + 165]; float w6 = w_l[wb + 198]; float w7 = w_l[wb + 231];
                a00 += w0 * v0; a01 += w0 * v1; a02 += w0 * v2; a03 += w0 * v3; a04 += w0 * v4; a05 += w0 * v5; a06 += w0 * v6; a07 += w0 * v7;
                a10 += w1 * v0; a11 += w1 * v1; a12 += w1 * v2; a13 += w1 * v3; a14 += w1 * v4; a15 += w1 * v5; a16 += w1 * v6; a17 += w1 * v7;
                a20 += w2 * v0; a21 += w2 * v1; a22 += w2 * v2; a23 += w2 * v3; a24 += w2 * v4; a25 += w2 * v5; a26 += w2 * v6; a27 += w2 * v7;
                a30 += w3 * v0; a31 += w3 * v1; a32 += w3 * v2; a33 += w3 * v3; a34 += w3 * v4; a35 += w3 * v5; a36 += w3 * v6; a37 += w3 * v7;
                a40 += w4 * v0; a41 += w4 * v1; a42 += w4 * v2; a43 += w4 * v3; a44 += w4 * v4; a45 += w4 * v5; a46 += w4 * v6; a47 += w4 * v7;
                a50 += w5 * v0; a51 += w5 * v1; a52 += w5 * v2; a53 += w5 * v3; a54 += w5 * v4; a55 += w5 * v5; a56 += w5 * v6; a57 += w5 * v7;
                a60 += w6 * v0; a61 += w6 * v1; a62 += w6 * v2; a63 += w6 * v3; a64 += w6 * v4; a65 += w6 * v5; a66 += w6 * v6; a67 += w6 * v7;
                a70 += w7 * v0; a71 += w7 * v1; a72 += w7 * v2; a73 += w7 * v3; a74 += w7 * v4; a75 += w7 * v5; a76 += w7 * v6; a77 += w7 * v7;
            }
            row_l[(par ^ 1) * 64 + lid] = nrow;
            {
                int ob = (par ^ 1) * 528 + gs * 264 + jn_local;
                w_l[ob] = nw0; w_l[ob + 33] = nw1; w_l[ob + 66] = nw2; w_l[ob + 99] = nw3;
                w_l[ob + 132] = nw4; w_l[ob + 165] = nw5; w_l[ob + 198] = nw6; w_l[ob + 231] = nw7;
            }
            BARRIER();
            par ^= 1;
        }
        if (task_g < task_max) {
            {
                int gb = t * n_head * (D >> 1) + (qh0 + 0) * (D >> 1) + (D >> 2) + lane * 2;
                float g0; float g1; float g2; float g3; float g4; float g5; float g6; float g7;
                k_vload4f(q_full, gb, g0, g1, g2, g3);
                k_vload4f(q_full, gb + 1, g4, g5, g6, g7);
                int ob = (t * n_head + qh0 + 0) * D + lane * 8;
                out[ob + 0] = k_from_float(k_f16_to_f32(k_f32_to_f16(a00 / (1.0f + kexp(-g0)))));
                out[ob + 1] = k_from_float(k_f16_to_f32(k_f32_to_f16(a01 / (1.0f + kexp(-g1)))));
                out[ob + 2] = k_from_float(k_f16_to_f32(k_f32_to_f16(a02 / (1.0f + kexp(-g2)))));
                out[ob + 3] = k_from_float(k_f16_to_f32(k_f32_to_f16(a03 / (1.0f + kexp(-g3)))));
                out[ob + 4] = k_from_float(k_f16_to_f32(k_f32_to_f16(a04 / (1.0f + kexp(-g4)))));
                out[ob + 5] = k_from_float(k_f16_to_f32(k_f32_to_f16(a05 / (1.0f + kexp(-g5)))));
                out[ob + 6] = k_from_float(k_f16_to_f32(k_f32_to_f16(a06 / (1.0f + kexp(-g6)))));
                out[ob + 7] = k_from_float(k_f16_to_f32(k_f32_to_f16(a07 / (1.0f + kexp(-g7)))));
            }
            {
                int gb = t * n_head * (D >> 1) + (qh0 + 1) * (D >> 1) + (D >> 2) + lane * 2;
                float g0; float g1; float g2; float g3; float g4; float g5; float g6; float g7;
                k_vload4f(q_full, gb, g0, g1, g2, g3);
                k_vload4f(q_full, gb + 1, g4, g5, g6, g7);
                int ob = (t * n_head + qh0 + 1) * D + lane * 8;
                out[ob + 0] = k_from_float(k_f16_to_f32(k_f32_to_f16(a10 / (1.0f + kexp(-g0)))));
                out[ob + 1] = k_from_float(k_f16_to_f32(k_f32_to_f16(a11 / (1.0f + kexp(-g1)))));
                out[ob + 2] = k_from_float(k_f16_to_f32(k_f32_to_f16(a12 / (1.0f + kexp(-g2)))));
                out[ob + 3] = k_from_float(k_f16_to_f32(k_f32_to_f16(a13 / (1.0f + kexp(-g3)))));
                out[ob + 4] = k_from_float(k_f16_to_f32(k_f32_to_f16(a14 / (1.0f + kexp(-g4)))));
                out[ob + 5] = k_from_float(k_f16_to_f32(k_f32_to_f16(a15 / (1.0f + kexp(-g5)))));
                out[ob + 6] = k_from_float(k_f16_to_f32(k_f32_to_f16(a16 / (1.0f + kexp(-g6)))));
                out[ob + 7] = k_from_float(k_f16_to_f32(k_f32_to_f16(a17 / (1.0f + kexp(-g7)))));
            }
            {
                int gb = t * n_head * (D >> 1) + (qh0 + 2) * (D >> 1) + (D >> 2) + lane * 2;
                float g0; float g1; float g2; float g3; float g4; float g5; float g6; float g7;
                k_vload4f(q_full, gb, g0, g1, g2, g3);
                k_vload4f(q_full, gb + 1, g4, g5, g6, g7);
                int ob = (t * n_head + qh0 + 2) * D + lane * 8;
                out[ob + 0] = k_from_float(k_f16_to_f32(k_f32_to_f16(a20 / (1.0f + kexp(-g0)))));
                out[ob + 1] = k_from_float(k_f16_to_f32(k_f32_to_f16(a21 / (1.0f + kexp(-g1)))));
                out[ob + 2] = k_from_float(k_f16_to_f32(k_f32_to_f16(a22 / (1.0f + kexp(-g2)))));
                out[ob + 3] = k_from_float(k_f16_to_f32(k_f32_to_f16(a23 / (1.0f + kexp(-g3)))));
                out[ob + 4] = k_from_float(k_f16_to_f32(k_f32_to_f16(a24 / (1.0f + kexp(-g4)))));
                out[ob + 5] = k_from_float(k_f16_to_f32(k_f32_to_f16(a25 / (1.0f + kexp(-g5)))));
                out[ob + 6] = k_from_float(k_f16_to_f32(k_f32_to_f16(a26 / (1.0f + kexp(-g6)))));
                out[ob + 7] = k_from_float(k_f16_to_f32(k_f32_to_f16(a27 / (1.0f + kexp(-g7)))));
            }
            {
                int gb = t * n_head * (D >> 1) + (qh0 + 3) * (D >> 1) + (D >> 2) + lane * 2;
                float g0; float g1; float g2; float g3; float g4; float g5; float g6; float g7;
                k_vload4f(q_full, gb, g0, g1, g2, g3);
                k_vload4f(q_full, gb + 1, g4, g5, g6, g7);
                int ob = (t * n_head + qh0 + 3) * D + lane * 8;
                out[ob + 0] = k_from_float(k_f16_to_f32(k_f32_to_f16(a30 / (1.0f + kexp(-g0)))));
                out[ob + 1] = k_from_float(k_f16_to_f32(k_f32_to_f16(a31 / (1.0f + kexp(-g1)))));
                out[ob + 2] = k_from_float(k_f16_to_f32(k_f32_to_f16(a32 / (1.0f + kexp(-g2)))));
                out[ob + 3] = k_from_float(k_f16_to_f32(k_f32_to_f16(a33 / (1.0f + kexp(-g3)))));
                out[ob + 4] = k_from_float(k_f16_to_f32(k_f32_to_f16(a34 / (1.0f + kexp(-g4)))));
                out[ob + 5] = k_from_float(k_f16_to_f32(k_f32_to_f16(a35 / (1.0f + kexp(-g5)))));
                out[ob + 6] = k_from_float(k_f16_to_f32(k_f32_to_f16(a36 / (1.0f + kexp(-g6)))));
                out[ob + 7] = k_from_float(k_f16_to_f32(k_f32_to_f16(a37 / (1.0f + kexp(-g7)))));
            }
            {
                int gb = t * n_head * (D >> 1) + (qh0 + 4) * (D >> 1) + (D >> 2) + lane * 2;
                float g0; float g1; float g2; float g3; float g4; float g5; float g6; float g7;
                k_vload4f(q_full, gb, g0, g1, g2, g3);
                k_vload4f(q_full, gb + 1, g4, g5, g6, g7);
                int ob = (t * n_head + qh0 + 4) * D + lane * 8;
                out[ob + 0] = k_from_float(k_f16_to_f32(k_f32_to_f16(a40 / (1.0f + kexp(-g0)))));
                out[ob + 1] = k_from_float(k_f16_to_f32(k_f32_to_f16(a41 / (1.0f + kexp(-g1)))));
                out[ob + 2] = k_from_float(k_f16_to_f32(k_f32_to_f16(a42 / (1.0f + kexp(-g2)))));
                out[ob + 3] = k_from_float(k_f16_to_f32(k_f32_to_f16(a43 / (1.0f + kexp(-g3)))));
                out[ob + 4] = k_from_float(k_f16_to_f32(k_f32_to_f16(a44 / (1.0f + kexp(-g4)))));
                out[ob + 5] = k_from_float(k_f16_to_f32(k_f32_to_f16(a45 / (1.0f + kexp(-g5)))));
                out[ob + 6] = k_from_float(k_f16_to_f32(k_f32_to_f16(a46 / (1.0f + kexp(-g6)))));
                out[ob + 7] = k_from_float(k_f16_to_f32(k_f32_to_f16(a47 / (1.0f + kexp(-g7)))));
            }
            {
                int gb = t * n_head * (D >> 1) + (qh0 + 5) * (D >> 1) + (D >> 2) + lane * 2;
                float g0; float g1; float g2; float g3; float g4; float g5; float g6; float g7;
                k_vload4f(q_full, gb, g0, g1, g2, g3);
                k_vload4f(q_full, gb + 1, g4, g5, g6, g7);
                int ob = (t * n_head + qh0 + 5) * D + lane * 8;
                out[ob + 0] = k_from_float(k_f16_to_f32(k_f32_to_f16(a50 / (1.0f + kexp(-g0)))));
                out[ob + 1] = k_from_float(k_f16_to_f32(k_f32_to_f16(a51 / (1.0f + kexp(-g1)))));
                out[ob + 2] = k_from_float(k_f16_to_f32(k_f32_to_f16(a52 / (1.0f + kexp(-g2)))));
                out[ob + 3] = k_from_float(k_f16_to_f32(k_f32_to_f16(a53 / (1.0f + kexp(-g3)))));
                out[ob + 4] = k_from_float(k_f16_to_f32(k_f32_to_f16(a54 / (1.0f + kexp(-g4)))));
                out[ob + 5] = k_from_float(k_f16_to_f32(k_f32_to_f16(a55 / (1.0f + kexp(-g5)))));
                out[ob + 6] = k_from_float(k_f16_to_f32(k_f32_to_f16(a56 / (1.0f + kexp(-g6)))));
                out[ob + 7] = k_from_float(k_f16_to_f32(k_f32_to_f16(a57 / (1.0f + kexp(-g7)))));
            }
            {
                int gb = t * n_head * (D >> 1) + (qh0 + 6) * (D >> 1) + (D >> 2) + lane * 2;
                float g0; float g1; float g2; float g3; float g4; float g5; float g6; float g7;
                k_vload4f(q_full, gb, g0, g1, g2, g3);
                k_vload4f(q_full, gb + 1, g4, g5, g6, g7);
                int ob = (t * n_head + qh0 + 6) * D + lane * 8;
                out[ob + 0] = k_from_float(k_f16_to_f32(k_f32_to_f16(a60 / (1.0f + kexp(-g0)))));
                out[ob + 1] = k_from_float(k_f16_to_f32(k_f32_to_f16(a61 / (1.0f + kexp(-g1)))));
                out[ob + 2] = k_from_float(k_f16_to_f32(k_f32_to_f16(a62 / (1.0f + kexp(-g2)))));
                out[ob + 3] = k_from_float(k_f16_to_f32(k_f32_to_f16(a63 / (1.0f + kexp(-g3)))));
                out[ob + 4] = k_from_float(k_f16_to_f32(k_f32_to_f16(a64 / (1.0f + kexp(-g4)))));
                out[ob + 5] = k_from_float(k_f16_to_f32(k_f32_to_f16(a65 / (1.0f + kexp(-g5)))));
                out[ob + 6] = k_from_float(k_f16_to_f32(k_f32_to_f16(a66 / (1.0f + kexp(-g6)))));
                out[ob + 7] = k_from_float(k_f16_to_f32(k_f32_to_f16(a67 / (1.0f + kexp(-g7)))));
            }
            {
                int gb = t * n_head * (D >> 1) + (qh0 + 7) * (D >> 1) + (D >> 2) + lane * 2;
                float g0; float g1; float g2; float g3; float g4; float g5; float g6; float g7;
                k_vload4f(q_full, gb, g0, g1, g2, g3);
                k_vload4f(q_full, gb + 1, g4, g5, g6, g7);
                int ob = (t * n_head + qh0 + 7) * D + lane * 8;
                out[ob + 0] = k_from_float(k_f16_to_f32(k_f32_to_f16(a70 / (1.0f + kexp(-g0)))));
                out[ob + 1] = k_from_float(k_f16_to_f32(k_f32_to_f16(a71 / (1.0f + kexp(-g1)))));
                out[ob + 2] = k_from_float(k_f16_to_f32(k_f32_to_f16(a72 / (1.0f + kexp(-g2)))));
                out[ob + 3] = k_from_float(k_f16_to_f32(k_f32_to_f16(a73 / (1.0f + kexp(-g3)))));
                out[ob + 4] = k_from_float(k_f16_to_f32(k_f32_to_f16(a74 / (1.0f + kexp(-g4)))));
                out[ob + 5] = k_from_float(k_f16_to_f32(k_f32_to_f16(a75 / (1.0f + kexp(-g5)))));
                out[ob + 6] = k_from_float(k_f16_to_f32(k_f32_to_f16(a76 / (1.0f + kexp(-g6)))));
                out[ob + 7] = k_from_float(k_f16_to_f32(k_f32_to_f16(a77 / (1.0f + kexp(-g7)))));
            }
        }
    }
)


ACE_KERNEL(ags_qsa_attend_apply_g8_v2_dec,
void ags_qsa_attend_apply_g8_v2_dec(int M, int n_head, int D, int kv_heads,
                                    int block_size, int max_blocks, int width_cap,
                                    ACE_T* q_full, unsigned short* v_cache, int* ids, int* n_ids,
                                    ACE_T* attn_w, int* block_table, int* seq_ids, ACE_T* out) {
        // D == 256 and n_head == kv_heads * 8. One block per (token, kv head,
        // 32-dim chunk); BSIZE/32 lane groups split the selected ids and each
        // lane owns one output dimension of the chunk for all 8 query heads.
        ACE_SHARED(float, part, 4096);
        int lid = LID;
        int bid = GID / BSIZE;
        int ntask = M * kv_heads * 8;
        if (bid >= ntask) return;
        int ngrp = BSIZE / 32;
        int chunk = bid & 7;
        int bidv = bid >> 3;
        int kv = bidv % kv_heads;
        int t = bidv / kv_heads;
        int lane = lid & 31;
        int grp = lid >> 5;
        int seq = (int)seq_ids[t];
        int count = (int)n_ids[t];
        int idbase = t * width_cap;
        int qh0 = kv * 8;
        int dim = chunk * 32 + lane;
        int per = (count + ngrp - 1) / ngrp;
        int k0 = grp * per;
        int k1 = k0 + per;
        if (k1 > count) k1 = count;
        int wbase0 = (t * n_head + qh0) * width_cap;
        float a0 = 0.0f;
        float a1 = 0.0f;
        float a2 = 0.0f;
        float a3 = 0.0f;
        float a4 = 0.0f;
        float a5 = 0.0f;
        float a6 = 0.0f;
        float a7 = 0.0f;
        for (int k = k0; k < k1; ++k) {
            int cell = (int)ids[idbase + k];
            int page = (int)block_table[seq * max_blocks + cell / block_size];
            int row = (page * kv_heads + kv) * block_size + (cell % block_size);
            float vv = k_f16_to_f32(v_cache[row * D + dim]);
            float w0 = k_to_float(attn_w[wbase0 + k]);
            float w1 = k_to_float(attn_w[wbase0 + width_cap + k]);
            float w2 = k_to_float(attn_w[wbase0 + 2 * width_cap + k]);
            float w3 = k_to_float(attn_w[wbase0 + 3 * width_cap + k]);
            float w4 = k_to_float(attn_w[wbase0 + 4 * width_cap + k]);
            float w5 = k_to_float(attn_w[wbase0 + 5 * width_cap + k]);
            float w6 = k_to_float(attn_w[wbase0 + 6 * width_cap + k]);
            float w7 = k_to_float(attn_w[wbase0 + 7 * width_cap + k]);
            a0 += w0 * vv;
            a1 += w1 * vv;
            a2 += w2 * vv;
            a3 += w3 * vv;
            a4 += w4 * vv;
            a5 += w5 * vv;
            a6 += w6 * vv;
            a7 += w7 * vv;
        }
        int pbase = grp * 256 + lane;
        part[pbase + 0] = a0;
        part[pbase + 32] = a1;
        part[pbase + 64] = a2;
        part[pbase + 96] = a3;
        part[pbase + 128] = a4;
        part[pbase + 160] = a5;
        part[pbase + 192] = a6;
        part[pbase + 224] = a7;
        BARRIER();
        if (lid < 256) {
            int h = lid >> 5;
            int dl = lid & 31;
            float s = 0.0f;
            for (int g = 0; g < ngrp; ++g) {
                s += part[g * 256 + h * 32 + dl];
            }
            int d2 = chunk * 32 + dl;
            int hrow = (t * n_head + qh0 + h) * 2 * D;
            float gval = k_to_float(q_full[hrow + D + d2]);
            float res = s / (1.0f + kexp(-gval));
            out[(t * n_head + qh0 + h) * D + d2] =
                k_from_float(k_f16_to_f32(k_f32_to_f16(res)));
        }
    }
)


ACE_KERNEL(ags_qsa_attend_scores_g8,
    void ags_qsa_attend_scores_g8(int M, int n_head, int D, int kv_heads,
                                  int block_size, int max_blocks, int width_cap,
                                  ACE_T* q, unsigned int* k_cache, int* ids, int* n_ids,
                                  int* block_table, int* seq_ids, ACE_T* attn_w) {
        ACE_SHARED(float, part, 4096);
        ACE_SHARED(float, red, 512);
        int lid = LID;
        int bid = GID / BSIZE;
        int t = bid / kv_heads;
        int kv = bid - t * kv_heads;
        if (t >= M) return;
        int qh0 = kv * 8;
        int seq = (int)seq_ids[t];
        int count = (int)n_ids[t];
        int idbase = t * width_cap;
        int qrow = (t * n_head + qh0) * D;
        int grp = lid >> 5;
        int lane = lid & 31;
        float scale = 1.0f / ksqrt((float)D);
        /* Preload the 8 dims owned by this lane for all 8 q-heads into
         * registers once per block; the key loop otherwise re-read the
         * same 64 q values from shared memory on every key. */
        int qs = D >> 2;
        int qb = (qrow >> 2) + lane * 2;
        float q00; float q01; float q02; float q03; float q04; float q05; float q06; float q07;
        float q10; float q11; float q12; float q13; float q14; float q15; float q16; float q17;
        float q20; float q21; float q22; float q23; float q24; float q25; float q26; float q27;
        float q30; float q31; float q32; float q33; float q34; float q35; float q36; float q37;
        float q40; float q41; float q42; float q43; float q44; float q45; float q46; float q47;
        float q50; float q51; float q52; float q53; float q54; float q55; float q56; float q57;
        float q60; float q61; float q62; float q63; float q64; float q65; float q66; float q67;
        float q70; float q71; float q72; float q73; float q74; float q75; float q76; float q77;
        k_vload4f(q, qb + 0 * qs, q00, q01, q02, q03);
        k_vload4f(q, qb + 0 * qs + 1, q04, q05, q06, q07);
        k_vload4f(q, qb + 1 * qs, q10, q11, q12, q13);
        k_vload4f(q, qb + 1 * qs + 1, q14, q15, q16, q17);
        k_vload4f(q, qb + 2 * qs, q20, q21, q22, q23);
        k_vload4f(q, qb + 2 * qs + 1, q24, q25, q26, q27);
        k_vload4f(q, qb + 3 * qs, q30, q31, q32, q33);
        k_vload4f(q, qb + 3 * qs + 1, q34, q35, q36, q37);
        k_vload4f(q, qb + 4 * qs, q40, q41, q42, q43);
        k_vload4f(q, qb + 4 * qs + 1, q44, q45, q46, q47);
        k_vload4f(q, qb + 5 * qs, q50, q51, q52, q53);
        k_vload4f(q, qb + 5 * qs + 1, q54, q55, q56, q57);
        k_vload4f(q, qb + 6 * qs, q60, q61, q62, q63);
        k_vload4f(q, qb + 6 * qs + 1, q64, q65, q66, q67);
        k_vload4f(q, qb + 7 * qs, q70, q71, q72, q73);
        k_vload4f(q, qb + 7 * qs + 1, q74, q75, q76, q77);
        int par = 0;
        for (int jb = 0; jb < count; jb += 8) {
            int j = jb + grp;
            float p0 = 0.0f;
            float p1 = 0.0f;
            float p2 = 0.0f;
            float p3 = 0.0f;
            float p4 = 0.0f;
            float p5 = 0.0f;
            float p6 = 0.0f;
            float p7 = 0.0f;
            if (j < count) {
                int cell = (int)ids[idbase + j];
                int page = block_table[seq * max_blocks + cell / block_size];
                int row = (page * kv_heads + kv) * block_size + (cell % block_size);
                unsigned int a0;
                unsigned int a1;
                unsigned int a2;
                unsigned int a3;
                k_vload4u(k_cache, row * 32 + lane, a0, a1, a2, a3);
                float k0;
                float k1;
                float k2;
                float k3;
                float k4;
                float k5;
                float k6;
                float k7;
                k_f16x2_to_f32(a0, k0, k1);
                k_f16x2_to_f32(a1, k2, k3);
                k_f16x2_to_f32(a2, k4, k5);
                k_f16x2_to_f32(a3, k6, k7);
                p0 = k0 * q00 + k1 * q01 + k2 * q02 + k3 * q03 +
                     k4 * q04 + k5 * q05 + k6 * q06 + k7 * q07;
                p1 = k0 * q10 + k1 * q11 + k2 * q12 + k3 * q13 +
                     k4 * q14 + k5 * q15 + k6 * q16 + k7 * q17;
                p2 = k0 * q20 + k1 * q21 + k2 * q22 + k3 * q23 +
                     k4 * q24 + k5 * q25 + k6 * q26 + k7 * q27;
                p3 = k0 * q30 + k1 * q31 + k2 * q32 + k3 * q33 +
                     k4 * q34 + k5 * q35 + k6 * q36 + k7 * q37;
                p4 = k0 * q40 + k1 * q41 + k2 * q42 + k3 * q43 +
                     k4 * q44 + k5 * q45 + k6 * q46 + k7 * q47;
                p5 = k0 * q50 + k1 * q51 + k2 * q52 + k3 * q53 +
                     k4 * q54 + k5 * q55 + k6 * q56 + k7 * q57;
                p6 = k0 * q60 + k1 * q61 + k2 * q62 + k3 * q63 +
                     k4 * q64 + k5 * q65 + k6 * q66 + k7 * q67;
                p7 = k0 * q70 + k1 * q71 + k2 * q72 + k3 * q73 +
                     k4 * q74 + k5 * q75 + k6 * q76 + k7 * q77;
            }
            int pb = par * 2048 + (grp * 8) * 32 + lane;
            part[pb] = p0;
            part[pb + 32] = p1;
            part[pb + 64] = p2;
            part[pb + 96] = p3;
            part[pb + 128] = p4;
            part[pb + 160] = p5;
            part[pb + 192] = p6;
            part[pb + 224] = p7;
            BARRIER();
            if (lane < 8 && j < count) {
                int rb = par * 2048 + grp * 256 + lane * 32;
                float sum = 0.0f;
                for (int l = 0; l < 32; ++l) sum += part[rb + l];
                attn_w[((t * n_head + qh0 + lane) * width_cap) + j] = k_from_float(sum * scale);
            }
            par = par ^ 1;
        }
        BARRIER();
        int h = lid >> 5;
        int ln = lid & 31;
        float lmax = -1.0e30f;
        int wb = (t * n_head + qh0 + h) * width_cap;
        for (int j = ln; j < count; j += 32) {
            float sc = k_to_float(attn_w[wb + j]);
            if (sc > lmax) lmax = sc;
        }
        red[lid] = lmax;
        BARRIER();
        if (ln == 0) {
            float mx = red[h * 32];
            for (int l = 1; l < 32; ++l) {
                float v = red[h * 32 + l];
                if (v > mx) mx = v;
            }
            red[h * 32] = mx;
        }
        BARRIER();
        float mx = red[h * 32];
        float lsum = 0.0f;
        for (int j = ln; j < count; j += 32) {
            float e = kexp(k_to_float(attn_w[wb + j]) - mx);
            attn_w[wb + j] = k_from_float(e);
            lsum += e;
        }
        red[256 + lid] = lsum;
        BARRIER();
        if (ln == 0) {
            float sum = red[256 + h * 32];
            for (int l = 1; l < 32; ++l) sum += red[256 + h * 32 + l];
            red[256 + h * 32] = 1.0f / sum;
        }
        BARRIER();
        float inv = red[256 + h * 32];
        for (int j = ln; j < count; j += 32) {
            attn_w[wb + j] = k_from_float(k_to_float(attn_w[wb + j]) * inv);
        }
    }
)

// Grouped attend_apply for Qwen4 QSA (D=256, 8 q-heads per kv-head). One
// 64-thread block handles two (token, kv_head) tasks (one 32-lane group each);
// each lane owns 8 V dims and processes all 8 sharing q-heads, so the V row
// is loaded once with a 16-byte vector load and the 8 attention weights are
// shared by all 8 dims of that lane.
ACE_KERNEL(ags_qsa_attend_apply_g8,
    void ags_qsa_attend_apply_g8(int M, int n_head, int D, int kv_heads,
                                  int block_size, int max_blocks, int width_cap,
                                  ACE_T* q_full, unsigned int* v_cache, int* ids, int* n_ids,
                                  ACE_T* attn_w, int* block_table, int* seq_ids, ACE_T* out) {
        int lid = LID;
        int bid = GID / BSIZE;
        int grp = lid >> 5;
        int lane = lid & 31;
        int task = bid * 2 + grp;
        if (task >= M * kv_heads) return;
        int t = task / kv_heads;
        int kv = task - t * kv_heads;
        int qh0 = kv * 8;
        int seq = (int)seq_ids[t];
        int count = (int)n_ids[t];
        int idbase = t * width_cap;
        int wbase = (t * n_head + qh0) * width_cap;
        float a00 = 0.0f; float a01 = 0.0f; float a02 = 0.0f; float a03 = 0.0f; float a04 = 0.0f; float a05 = 0.0f; float a06 = 0.0f; float a07 = 0.0f;
        float a10 = 0.0f; float a11 = 0.0f; float a12 = 0.0f; float a13 = 0.0f; float a14 = 0.0f; float a15 = 0.0f; float a16 = 0.0f; float a17 = 0.0f;
        float a20 = 0.0f; float a21 = 0.0f; float a22 = 0.0f; float a23 = 0.0f; float a24 = 0.0f; float a25 = 0.0f; float a26 = 0.0f; float a27 = 0.0f;
        float a30 = 0.0f; float a31 = 0.0f; float a32 = 0.0f; float a33 = 0.0f; float a34 = 0.0f; float a35 = 0.0f; float a36 = 0.0f; float a37 = 0.0f;
        float a40 = 0.0f; float a41 = 0.0f; float a42 = 0.0f; float a43 = 0.0f; float a44 = 0.0f; float a45 = 0.0f; float a46 = 0.0f; float a47 = 0.0f;
        float a50 = 0.0f; float a51 = 0.0f; float a52 = 0.0f; float a53 = 0.0f; float a54 = 0.0f; float a55 = 0.0f; float a56 = 0.0f; float a57 = 0.0f;
        float a60 = 0.0f; float a61 = 0.0f; float a62 = 0.0f; float a63 = 0.0f; float a64 = 0.0f; float a65 = 0.0f; float a66 = 0.0f; float a67 = 0.0f;
        float a70 = 0.0f; float a71 = 0.0f; float a72 = 0.0f; float a73 = 0.0f; float a74 = 0.0f; float a75 = 0.0f; float a76 = 0.0f; float a77 = 0.0f;
        for (int j = 0; j < count; ++j) {
            int cell = (int)ids[idbase + j];
            int page = block_table[seq * max_blocks + cell / block_size];
            int row = (page * kv_heads + kv) * block_size + (cell % block_size);
            unsigned int r0;
            unsigned int r1;
            unsigned int r2;
            unsigned int r3;
            k_vload4u(v_cache, row * 32 + lane, r0, r1, r2, r3);
            float v0;
            float v1;
            float v2;
            float v3;
            float v4;
            float v5;
            float v6;
            float v7;
            k_f16x2_to_f32(r0, v0, v1);
            k_f16x2_to_f32(r1, v2, v3);
            k_f16x2_to_f32(r2, v4, v5);
            k_f16x2_to_f32(r3, v6, v7);
            int wb = wbase + j;
            float w0 = k_to_float(attn_w[wb]);
            float w1 = k_to_float(attn_w[wb + 1 * width_cap]);
            float w2 = k_to_float(attn_w[wb + 2 * width_cap]);
            float w3 = k_to_float(attn_w[wb + 3 * width_cap]);
            float w4 = k_to_float(attn_w[wb + 4 * width_cap]);
            float w5 = k_to_float(attn_w[wb + 5 * width_cap]);
            float w6 = k_to_float(attn_w[wb + 6 * width_cap]);
            float w7 = k_to_float(attn_w[wb + 7 * width_cap]);
            a00 += w0 * v0; a01 += w0 * v1; a02 += w0 * v2; a03 += w0 * v3; a04 += w0 * v4; a05 += w0 * v5; a06 += w0 * v6; a07 += w0 * v7;
            a10 += w1 * v0; a11 += w1 * v1; a12 += w1 * v2; a13 += w1 * v3; a14 += w1 * v4; a15 += w1 * v5; a16 += w1 * v6; a17 += w1 * v7;
            a20 += w2 * v0; a21 += w2 * v1; a22 += w2 * v2; a23 += w2 * v3; a24 += w2 * v4; a25 += w2 * v5; a26 += w2 * v6; a27 += w2 * v7;
            a30 += w3 * v0; a31 += w3 * v1; a32 += w3 * v2; a33 += w3 * v3; a34 += w3 * v4; a35 += w3 * v5; a36 += w3 * v6; a37 += w3 * v7;
            a40 += w4 * v0; a41 += w4 * v1; a42 += w4 * v2; a43 += w4 * v3; a44 += w4 * v4; a45 += w4 * v5; a46 += w4 * v6; a47 += w4 * v7;
            a50 += w5 * v0; a51 += w5 * v1; a52 += w5 * v2; a53 += w5 * v3; a54 += w5 * v4; a55 += w5 * v5; a56 += w5 * v6; a57 += w5 * v7;
            a60 += w6 * v0; a61 += w6 * v1; a62 += w6 * v2; a63 += w6 * v3; a64 += w6 * v4; a65 += w6 * v5; a66 += w6 * v6; a67 += w6 * v7;
            a70 += w7 * v0; a71 += w7 * v1; a72 += w7 * v2; a73 += w7 * v3; a74 += w7 * v4; a75 += w7 * v5; a76 += w7 * v6; a77 += w7 * v7;
        }
        {
            int gb = t * n_head * (D >> 1) + (qh0 + 0) * (D >> 1) + (D >> 2) + lane * 2;
            float g0;
            float g1;
            float g2;
            float g3;
            float g4;
            float g5;
            float g6;
            float g7;
            k_vload4f(q_full, gb, g0, g1, g2, g3);
            k_vload4f(q_full, gb + 1, g4, g5, g6, g7);
            int ob = (t * n_head + qh0 + 0) * D + lane * 8;
            float z0 = a00 / (1.0f + kexp(-g0));
            out[ob + 0] = k_from_float(k_f16_to_f32(k_f32_to_f16(z0)));
            float z1 = a01 / (1.0f + kexp(-g1));
            out[ob + 1] = k_from_float(k_f16_to_f32(k_f32_to_f16(z1)));
            float z2 = a02 / (1.0f + kexp(-g2));
            out[ob + 2] = k_from_float(k_f16_to_f32(k_f32_to_f16(z2)));
            float z3 = a03 / (1.0f + kexp(-g3));
            out[ob + 3] = k_from_float(k_f16_to_f32(k_f32_to_f16(z3)));
            float z4 = a04 / (1.0f + kexp(-g4));
            out[ob + 4] = k_from_float(k_f16_to_f32(k_f32_to_f16(z4)));
            float z5 = a05 / (1.0f + kexp(-g5));
            out[ob + 5] = k_from_float(k_f16_to_f32(k_f32_to_f16(z5)));
            float z6 = a06 / (1.0f + kexp(-g6));
            out[ob + 6] = k_from_float(k_f16_to_f32(k_f32_to_f16(z6)));
            float z7 = a07 / (1.0f + kexp(-g7));
            out[ob + 7] = k_from_float(k_f16_to_f32(k_f32_to_f16(z7)));
        }
        {
            int gb = t * n_head * (D >> 1) + (qh0 + 1) * (D >> 1) + (D >> 2) + lane * 2;
            float g0;
            float g1;
            float g2;
            float g3;
            float g4;
            float g5;
            float g6;
            float g7;
            k_vload4f(q_full, gb, g0, g1, g2, g3);
            k_vload4f(q_full, gb + 1, g4, g5, g6, g7);
            int ob = (t * n_head + qh0 + 1) * D + lane * 8;
            float z0 = a10 / (1.0f + kexp(-g0));
            out[ob + 0] = k_from_float(k_f16_to_f32(k_f32_to_f16(z0)));
            float z1 = a11 / (1.0f + kexp(-g1));
            out[ob + 1] = k_from_float(k_f16_to_f32(k_f32_to_f16(z1)));
            float z2 = a12 / (1.0f + kexp(-g2));
            out[ob + 2] = k_from_float(k_f16_to_f32(k_f32_to_f16(z2)));
            float z3 = a13 / (1.0f + kexp(-g3));
            out[ob + 3] = k_from_float(k_f16_to_f32(k_f32_to_f16(z3)));
            float z4 = a14 / (1.0f + kexp(-g4));
            out[ob + 4] = k_from_float(k_f16_to_f32(k_f32_to_f16(z4)));
            float z5 = a15 / (1.0f + kexp(-g5));
            out[ob + 5] = k_from_float(k_f16_to_f32(k_f32_to_f16(z5)));
            float z6 = a16 / (1.0f + kexp(-g6));
            out[ob + 6] = k_from_float(k_f16_to_f32(k_f32_to_f16(z6)));
            float z7 = a17 / (1.0f + kexp(-g7));
            out[ob + 7] = k_from_float(k_f16_to_f32(k_f32_to_f16(z7)));
        }
        {
            int gb = t * n_head * (D >> 1) + (qh0 + 2) * (D >> 1) + (D >> 2) + lane * 2;
            float g0;
            float g1;
            float g2;
            float g3;
            float g4;
            float g5;
            float g6;
            float g7;
            k_vload4f(q_full, gb, g0, g1, g2, g3);
            k_vload4f(q_full, gb + 1, g4, g5, g6, g7);
            int ob = (t * n_head + qh0 + 2) * D + lane * 8;
            float z0 = a20 / (1.0f + kexp(-g0));
            out[ob + 0] = k_from_float(k_f16_to_f32(k_f32_to_f16(z0)));
            float z1 = a21 / (1.0f + kexp(-g1));
            out[ob + 1] = k_from_float(k_f16_to_f32(k_f32_to_f16(z1)));
            float z2 = a22 / (1.0f + kexp(-g2));
            out[ob + 2] = k_from_float(k_f16_to_f32(k_f32_to_f16(z2)));
            float z3 = a23 / (1.0f + kexp(-g3));
            out[ob + 3] = k_from_float(k_f16_to_f32(k_f32_to_f16(z3)));
            float z4 = a24 / (1.0f + kexp(-g4));
            out[ob + 4] = k_from_float(k_f16_to_f32(k_f32_to_f16(z4)));
            float z5 = a25 / (1.0f + kexp(-g5));
            out[ob + 5] = k_from_float(k_f16_to_f32(k_f32_to_f16(z5)));
            float z6 = a26 / (1.0f + kexp(-g6));
            out[ob + 6] = k_from_float(k_f16_to_f32(k_f32_to_f16(z6)));
            float z7 = a27 / (1.0f + kexp(-g7));
            out[ob + 7] = k_from_float(k_f16_to_f32(k_f32_to_f16(z7)));
        }
        {
            int gb = t * n_head * (D >> 1) + (qh0 + 3) * (D >> 1) + (D >> 2) + lane * 2;
            float g0;
            float g1;
            float g2;
            float g3;
            float g4;
            float g5;
            float g6;
            float g7;
            k_vload4f(q_full, gb, g0, g1, g2, g3);
            k_vload4f(q_full, gb + 1, g4, g5, g6, g7);
            int ob = (t * n_head + qh0 + 3) * D + lane * 8;
            float z0 = a30 / (1.0f + kexp(-g0));
            out[ob + 0] = k_from_float(k_f16_to_f32(k_f32_to_f16(z0)));
            float z1 = a31 / (1.0f + kexp(-g1));
            out[ob + 1] = k_from_float(k_f16_to_f32(k_f32_to_f16(z1)));
            float z2 = a32 / (1.0f + kexp(-g2));
            out[ob + 2] = k_from_float(k_f16_to_f32(k_f32_to_f16(z2)));
            float z3 = a33 / (1.0f + kexp(-g3));
            out[ob + 3] = k_from_float(k_f16_to_f32(k_f32_to_f16(z3)));
            float z4 = a34 / (1.0f + kexp(-g4));
            out[ob + 4] = k_from_float(k_f16_to_f32(k_f32_to_f16(z4)));
            float z5 = a35 / (1.0f + kexp(-g5));
            out[ob + 5] = k_from_float(k_f16_to_f32(k_f32_to_f16(z5)));
            float z6 = a36 / (1.0f + kexp(-g6));
            out[ob + 6] = k_from_float(k_f16_to_f32(k_f32_to_f16(z6)));
            float z7 = a37 / (1.0f + kexp(-g7));
            out[ob + 7] = k_from_float(k_f16_to_f32(k_f32_to_f16(z7)));
        }
        {
            int gb = t * n_head * (D >> 1) + (qh0 + 4) * (D >> 1) + (D >> 2) + lane * 2;
            float g0;
            float g1;
            float g2;
            float g3;
            float g4;
            float g5;
            float g6;
            float g7;
            k_vload4f(q_full, gb, g0, g1, g2, g3);
            k_vload4f(q_full, gb + 1, g4, g5, g6, g7);
            int ob = (t * n_head + qh0 + 4) * D + lane * 8;
            float z0 = a40 / (1.0f + kexp(-g0));
            out[ob + 0] = k_from_float(k_f16_to_f32(k_f32_to_f16(z0)));
            float z1 = a41 / (1.0f + kexp(-g1));
            out[ob + 1] = k_from_float(k_f16_to_f32(k_f32_to_f16(z1)));
            float z2 = a42 / (1.0f + kexp(-g2));
            out[ob + 2] = k_from_float(k_f16_to_f32(k_f32_to_f16(z2)));
            float z3 = a43 / (1.0f + kexp(-g3));
            out[ob + 3] = k_from_float(k_f16_to_f32(k_f32_to_f16(z3)));
            float z4 = a44 / (1.0f + kexp(-g4));
            out[ob + 4] = k_from_float(k_f16_to_f32(k_f32_to_f16(z4)));
            float z5 = a45 / (1.0f + kexp(-g5));
            out[ob + 5] = k_from_float(k_f16_to_f32(k_f32_to_f16(z5)));
            float z6 = a46 / (1.0f + kexp(-g6));
            out[ob + 6] = k_from_float(k_f16_to_f32(k_f32_to_f16(z6)));
            float z7 = a47 / (1.0f + kexp(-g7));
            out[ob + 7] = k_from_float(k_f16_to_f32(k_f32_to_f16(z7)));
        }
        {
            int gb = t * n_head * (D >> 1) + (qh0 + 5) * (D >> 1) + (D >> 2) + lane * 2;
            float g0;
            float g1;
            float g2;
            float g3;
            float g4;
            float g5;
            float g6;
            float g7;
            k_vload4f(q_full, gb, g0, g1, g2, g3);
            k_vload4f(q_full, gb + 1, g4, g5, g6, g7);
            int ob = (t * n_head + qh0 + 5) * D + lane * 8;
            float z0 = a50 / (1.0f + kexp(-g0));
            out[ob + 0] = k_from_float(k_f16_to_f32(k_f32_to_f16(z0)));
            float z1 = a51 / (1.0f + kexp(-g1));
            out[ob + 1] = k_from_float(k_f16_to_f32(k_f32_to_f16(z1)));
            float z2 = a52 / (1.0f + kexp(-g2));
            out[ob + 2] = k_from_float(k_f16_to_f32(k_f32_to_f16(z2)));
            float z3 = a53 / (1.0f + kexp(-g3));
            out[ob + 3] = k_from_float(k_f16_to_f32(k_f32_to_f16(z3)));
            float z4 = a54 / (1.0f + kexp(-g4));
            out[ob + 4] = k_from_float(k_f16_to_f32(k_f32_to_f16(z4)));
            float z5 = a55 / (1.0f + kexp(-g5));
            out[ob + 5] = k_from_float(k_f16_to_f32(k_f32_to_f16(z5)));
            float z6 = a56 / (1.0f + kexp(-g6));
            out[ob + 6] = k_from_float(k_f16_to_f32(k_f32_to_f16(z6)));
            float z7 = a57 / (1.0f + kexp(-g7));
            out[ob + 7] = k_from_float(k_f16_to_f32(k_f32_to_f16(z7)));
        }
        {
            int gb = t * n_head * (D >> 1) + (qh0 + 6) * (D >> 1) + (D >> 2) + lane * 2;
            float g0;
            float g1;
            float g2;
            float g3;
            float g4;
            float g5;
            float g6;
            float g7;
            k_vload4f(q_full, gb, g0, g1, g2, g3);
            k_vload4f(q_full, gb + 1, g4, g5, g6, g7);
            int ob = (t * n_head + qh0 + 6) * D + lane * 8;
            float z0 = a60 / (1.0f + kexp(-g0));
            out[ob + 0] = k_from_float(k_f16_to_f32(k_f32_to_f16(z0)));
            float z1 = a61 / (1.0f + kexp(-g1));
            out[ob + 1] = k_from_float(k_f16_to_f32(k_f32_to_f16(z1)));
            float z2 = a62 / (1.0f + kexp(-g2));
            out[ob + 2] = k_from_float(k_f16_to_f32(k_f32_to_f16(z2)));
            float z3 = a63 / (1.0f + kexp(-g3));
            out[ob + 3] = k_from_float(k_f16_to_f32(k_f32_to_f16(z3)));
            float z4 = a64 / (1.0f + kexp(-g4));
            out[ob + 4] = k_from_float(k_f16_to_f32(k_f32_to_f16(z4)));
            float z5 = a65 / (1.0f + kexp(-g5));
            out[ob + 5] = k_from_float(k_f16_to_f32(k_f32_to_f16(z5)));
            float z6 = a66 / (1.0f + kexp(-g6));
            out[ob + 6] = k_from_float(k_f16_to_f32(k_f32_to_f16(z6)));
            float z7 = a67 / (1.0f + kexp(-g7));
            out[ob + 7] = k_from_float(k_f16_to_f32(k_f32_to_f16(z7)));
        }
        {
            int gb = t * n_head * (D >> 1) + (qh0 + 7) * (D >> 1) + (D >> 2) + lane * 2;
            float g0;
            float g1;
            float g2;
            float g3;
            float g4;
            float g5;
            float g6;
            float g7;
            k_vload4f(q_full, gb, g0, g1, g2, g3);
            k_vload4f(q_full, gb + 1, g4, g5, g6, g7);
            int ob = (t * n_head + qh0 + 7) * D + lane * 8;
            float z0 = a70 / (1.0f + kexp(-g0));
            out[ob + 0] = k_from_float(k_f16_to_f32(k_f32_to_f16(z0)));
            float z1 = a71 / (1.0f + kexp(-g1));
            out[ob + 1] = k_from_float(k_f16_to_f32(k_f32_to_f16(z1)));
            float z2 = a72 / (1.0f + kexp(-g2));
            out[ob + 2] = k_from_float(k_f16_to_f32(k_f32_to_f16(z2)));
            float z3 = a73 / (1.0f + kexp(-g3));
            out[ob + 3] = k_from_float(k_f16_to_f32(k_f32_to_f16(z3)));
            float z4 = a74 / (1.0f + kexp(-g4));
            out[ob + 4] = k_from_float(k_f16_to_f32(k_f32_to_f16(z4)));
            float z5 = a75 / (1.0f + kexp(-g5));
            out[ob + 5] = k_from_float(k_f16_to_f32(k_f32_to_f16(z5)));
            float z6 = a76 / (1.0f + kexp(-g6));
            out[ob + 6] = k_from_float(k_f16_to_f32(k_f32_to_f16(z6)));
            float z7 = a77 / (1.0f + kexp(-g7));
            out[ob + 7] = k_from_float(k_f16_to_f32(k_f32_to_f16(z7)));
        }
    }
)

ACE_KERNEL(ags_qsa_attend_apply,
    void ags_qsa_attend_apply(int M, int n_head, int D, int kv_heads,
                              int block_size, int max_blocks, int width_cap,
                              ACE_T* q_full, unsigned short* v_cache, int* ids, int* n_ids,
                              ACE_T* attn_w, int* block_table, int* seq_ids, ACE_T* out) {
        int gid = GID;
        if (gid >= M * n_head * D) return;
        int d = gid % D;
        int rem = gid / D;
        int h = rem % n_head;
        int t = rem / n_head;
        int kv = h / (n_head / kv_heads);
        int seq = (int)seq_ids[t];
        int count = (int)n_ids[t];
        int wbase = (t * n_head + h) * width_cap;
        int idbase = t * width_cap;
        float acc = 0.0f;
        for (int j = 0; j < count; ++j) {
            int cell = (int)ids[idbase + j];
            int page = block_table[seq * max_blocks + cell / block_size];
            int row = (page * kv_heads + kv) * block_size + (cell % block_size);
            acc += k_to_float(attn_w[wbase + j]) *
                   k_f16_to_f32(v_cache[row * D + d]);
        }
        int gate_idx = t * n_head * 2 * D + h * 2 * D + D + d;
        float g = k_to_float(q_full[gate_idx]);
        float gated = acc / (1.0f + kexp(-g));
        out[gid] = k_from_float(k_f16_to_f32(k_f32_to_f16(gated)));
    }
)

#ifndef AGSERVE_KERNELS_ONLY

namespace {

using agserve::core::ComputeModule;
using agserve::core::ModuleInfo;
using agserve::core::OpCall;
using agserve::core::OpCode;
using agserve::core::SparseAttentionArgs;
using agserve::core::Status;
using agserve::core::StatusCode;
using agserve::modules::AceBuffer;
using agserve::modules::AceDevice;
using agserve::modules::CheckAce;
using agserve::modules::LaunchKernelAsync;

class SparseAttentionModule final : public ComputeModule {
public:
    ModuleInfo info() const override {
        return ModuleInfo{"sparse_attention", "sparse_attention", {OpCode::kSparseAttention}};
    }

    Status Execute(const OpCall& call) override {
        if (call.op != OpCode::kSparseAttention) {
            return Status::Error(StatusCode::kInvalidArgument, "sparse_attention: unexpected op");
        }
        const auto* a = static_cast<const SparseAttentionArgs*>(call.args);
        if (!a || a->m <= 0) {
            return Status::Error(StatusCode::kInvalidArgument, "sparse_attention: invalid args");
        }
        int m = static_cast<int>(a->m);
        int nh = static_cast<int>(a->n_head);
        int nkv = static_cast<int>(a->kv_heads);
        int d = static_cast<int>(a->head_dim);
        int ih = static_cast<int>(a->idx_heads);
        int id = static_cast<int>(a->idx_dim);
        int ib = static_cast<int>(a->idx_block);
        int topk = static_cast<int>(a->idx_top_k);
        int nrot = static_cast<int>(a->n_rot);
        int bs = static_cast<int>(a->block_size);
        int mb = static_cast<int>(a->max_blocks);
        int wc = static_cast<int>(a->width_cap);
        int ss = static_cast<int>(a->state_stride);
        int to = static_cast<int>(a->tail_offset);
        int d_o = static_cast<int>(a->dead_offset);
        int po = static_cast<int>(a->pooled_offset);
        int ps = static_cast<int>(a->pooled_stride);
        float eps = a->eps;
        ace_device_t dev = AceDevice(call.device);
        void* stream = call.stream;
        ace_error_t err = ACE_ERROR;

        switch (a->kind) {
            case 0: {  // prep_qk
                void* args[] = {&m, &nh, &nkv, &d, &nrot, &eps, AceBuffer(a->q_full),
                                AceBuffer(a->k_raw), AceBuffer(a->q_norm), AceBuffer(a->k_norm),
                                AceBuffer(a->cos_table), AceBuffer(a->sin_table),
                                AceBuffer(a->positions), AceBuffer(a->q), AceBuffer(a->k),
                                AceBuffer(a->mrope_table), AceBuffer(a->mrope_base)};
                int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                               sizeof(float), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
                int ws = (int)agserve::modules::DeviceProps(dev).warp_size;
                int blk = (ws == 32) ? 32 : 64;
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_qsa_prep_qk_wv(), ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(m) * (nh + nkv) * blk, blk, args, sizes, 17);
                break;
            }
            case 1: {  // prep_idx_q
                void* args[] = {&m, &ih, &id, &nrot, &eps, AceBuffer(a->idx_q_raw),
                                AceBuffer(a->idx_q_norm), AceBuffer(a->cos_table),
                                AceBuffer(a->sin_table), AceBuffer(a->positions), AceBuffer(a->idx_q),
                                AceBuffer(a->mrope_table), AceBuffer(a->mrope_base)};
                int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(float),
                               0, 0, 0, 0, 0, 0, 0, 0};
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_qsa_prep_idx_q(), ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(m) * ih * 128, 128, args, sizes, 13);
                break;
            }
            case 2: {  // kv_append
                void* args[] = {&m, &nkv, &d, &bs, &mb, AceBuffer(a->k), AceBuffer(a->v_raw),
                                AceBuffer(a->block_table), AceBuffer(a->seq_ids),
                                AceBuffer(a->positions), AceBuffer(a->k_cache), AceBuffer(a->v_cache)};
                int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                               0, 0, 0, 0, 0, 0, 0};
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_qsa_kv_append(), ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(m) * nkv * d, 256, args, sizes, 12);
                break;
            }
            case 3: {  // index_append
                void* args[] = {&m, &id, &ib, &ss, &to, AceBuffer(a->idx_k_raw),
                                AceBuffer(a->token_state_slot), AceBuffer(a->token_local),
                                AceBuffer(a->positions),
                                AceBuffer(a->idx_state), AceBuffer(a->idx_mean)};
                int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                               0, 0, 0, 0, 0, 0};
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_qsa_index_append(), ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(m) * id, 256, args, sizes, 11);
                break;
            }
            case 4: {  // index_final
                int nb = static_cast<int>(a->n_batch_seqs);
                void* args[] = {&m, &id, &ib, &nrot, &ss, &d_o, &po, &ps, &eps,
                                AceBuffer(a->idx_mean), AceBuffer(a->idx_k_norm),
                                AceBuffer(a->cos_table), AceBuffer(a->sin_table),
                                AceBuffer(a->token_state_slot), AceBuffer(a->positions),
                                AceBuffer(a->idx_state), AceBuffer(a->mrope_table),
                                AceBuffer(a->mrope_base)};
                int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                               sizeof(int), sizeof(int), sizeof(int), sizeof(float),
                               0, 0, 0, 0, 0, 0, 0, 0, 0};
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_qsa_index_final(), ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(m) * 128, 128, args, sizes, 18);
                if (err == ACE_OK) {
                    void* fargs[] = {&nb, &id, &ib, &ss, &d_o, &po, &ps,
                                     AceBuffer(a->seq_state_slot),
                                     AceBuffer(a->seq_tok_start), AceBuffer(a->seq_tok_count),
                                     AceBuffer(a->positions), AceBuffer(a->idx_state)};
                    int fsizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                                    sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0};
                    err = LaunchKernelAsync(dev, stream, _ace_get_ags_qsa_index_fill(),
                                            ACE_DTYPE_FLOAT32,
                                            static_cast<size_t>(nb) * 128, 128, fargs, fsizes, 12);
                }
                break;
            }
            case 5: {  // block_scores
                void* args[] = {&m, &ih, &id, &ib, &mb, &ss, &po, &ps, AceBuffer(a->idx_q),
                                AceBuffer(a->token_state_slot), AceBuffer(a->positions),
                                AceBuffer(a->idx_state), AceBuffer(a->idx_scores)};
                int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                               sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0};
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_qsa_block_scores(), ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(m) * 256, 256, args, sizes, 13);
                break;
            }
            case 6: {  // select
                void* args[] = {&m, &ib, &topk, &mb, &wc, AceBuffer(a->positions),
                                AceBuffer(a->idx_scores), AceBuffer(a->ids), AceBuffer(a->n_ids)};
                int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                               0, 0, 0, 0};
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_qsa_select_fast(), ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(m) * 256, 256, args, sizes, 9);
                break;
            }
            case 7: {  // attend_scores
                void* args[] = {&m, &nh, &d, &nkv, &bs, &mb, &wc, AceBuffer(a->q),
                                AceBuffer(a->k_cache), AceBuffer(a->ids), AceBuffer(a->n_ids),
                                AceBuffer(a->block_table), AceBuffer(a->seq_ids),
                                AceBuffer(a->attn_w)};
                int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                               sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0, 0};
                if (d == 256 && nh == nkv * 8) {
                    err = LaunchKernelAsync(dev, stream, _ace_get_ags_qsa_attend_scores_g8_v2(),
                                            ACE_DTYPE_FLOAT32,
                                            static_cast<size_t>(m) * nkv * 256, 256,
                                            args, sizes, 14);
                } else if (d <= 256) {
                    err = LaunchKernelAsync(dev, stream, _ace_get_ags_qsa_attend_scores(),
                                            ACE_DTYPE_FLOAT32,
                                            static_cast<size_t>(m) * nh * 256, 256,
                                            args, sizes, 14);
                } else {
                    err = LaunchKernelAsync(dev, stream, _ace_get_ags_qsa_attend_scores_serial(),
                                            ACE_DTYPE_FLOAT32, static_cast<size_t>(m) * nh, 32,
                                            args, sizes, 14);
                }
                break;
            }
            case 8: {  // attend_apply
                void* args[] = {&m, &nh, &d, &nkv, &bs, &mb, &wc, AceBuffer(a->q_full),
                                AceBuffer(a->v_cache), AceBuffer(a->ids), AceBuffer(a->n_ids),
                                AceBuffer(a->attn_w), AceBuffer(a->block_table),
                                AceBuffer(a->seq_ids), AceBuffer(a->out)};
                int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                               sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0, 0, 0};
                if (d == 256 && nh == nkv * 8) {
                    if (m == 1) {
                        size_t tasks = static_cast<size_t>(m) * nkv * 8;
                        err = LaunchKernelAsync(dev, stream,
                                                _ace_get_ags_qsa_attend_apply_g8_v2_dec(),
                                                ACE_DTYPE_FLOAT32,
                                                tasks * 512, 512,
                                                args, sizes, 15);
                    } else {
                        size_t tasks = static_cast<size_t>(m) * nkv;
                        err = LaunchKernelAsync(dev, stream,
                                                _ace_get_ags_qsa_attend_apply_g8_v2(),
                                                ACE_DTYPE_FLOAT32,
                                                ((tasks + 1) / 2) * 64, 64,
                                                args, sizes, 15);
                    }
                } else {
                    err = LaunchKernelAsync(dev, stream, _ace_get_ags_qsa_attend_apply(),
                                            ACE_DTYPE_FLOAT32, static_cast<size_t>(m) * nh * d, 256,
                                            args, sizes, 15);
                }
                break;
            }
            default:
                return Status::Error(StatusCode::kInvalidArgument, "sparse_attention: unknown kind");
        }
        return CheckAce(err, "sparse_attention");
    }
};

}  // namespace

AGSERVE_REGISTER_MODULE(SparseAttentionModule)

#endif  // AGSERVE_KERNELS_ONLY
