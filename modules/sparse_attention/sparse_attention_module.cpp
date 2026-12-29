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
                         ACE_T* cos_tab, ACE_T* sin_tab, int* positions, ACE_T* q, ACE_T* k) {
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
            float c = k_to_float(cos_tab[positions[t] * (n_rot / 2) + pair]);
            float s = k_to_float(sin_tab[positions[t] * (n_rot / 2) + pair]);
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
                            ACE_T* cos_tab, ACE_T* sin_tab, int* positions, ACE_T* idx_q) {
        int gid = GID;
        if (gid >= M * idx_heads) return;
        int t = gid / idx_heads;
        int h = gid - t * idx_heads;
        int base = t * idx_heads * idx_dim + h * idx_dim;
        float ss = 0.0f;
        for (int d = 0; d < idx_dim; ++d) {
            float v = k_to_float(idx_q_raw[base + d]);
            ss += v * v;
        }
        float scale = krsqrt(ss / (float)idx_dim + eps);
        for (int d = 0; d < n_rot; ++d) {
            int pair = d % (n_rot / 2);
            float a = k_to_float(idx_q_raw[base + pair]) * scale * k_to_float(idx_q_norm[pair]);
            float z = k_to_float(idx_q_raw[base + pair + n_rot / 2]) * scale *
                      k_to_float(idx_q_norm[pair + n_rot / 2]);
            float c = k_to_float(cos_tab[positions[t] * (n_rot / 2) + pair]);
            float s = k_to_float(sin_tab[positions[t] * (n_rot / 2) + pair]);
            float y;
            if (d < n_rot / 2) {
                y = a * c - z * s;
            } else {
                y = a * s + z * c;
            }
            idx_q[base + d] = k_from_float(y);
        }
        for (int d = n_rot; d < idx_dim; ++d) {
            idx_q[base + d] = k_from_float(k_to_float(idx_q_raw[base + d]) * scale *
                                           k_to_float(idx_q_norm[d]));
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
                              int* positions, ACE_T* state, ACE_T* mean_out) {
        int gid = GID;
        if (gid >= M * idx_dim) return;
        int t = gid / idx_dim;
        int d = gid - t * idx_dim;
        int pos = (int)positions[t];
        int slot = (int)token_state_slot[t];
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
                sum = k_to_float(state[slot_base + d]);
                sum += k_to_float(state[slot_base + idx_dim + d]);
                sum += k_to_float(state[slot_base + 2 * idx_dim + d]);
                sum += incoming;
            }
            mean_out[gid] = k_from_float(0.25f * sum);
        }
    }
)

ACE_KERNEL(ags_qsa_index_final,
    void ags_qsa_index_final(int M, int idx_dim, int idx_block, int n_rot,
                             int state_stride, int tail_offset, int dead_offset,
                             int pooled_offset, int pooled_stride, float eps,
                             ACE_T* mean_in, ACE_T* idx_k_norm, ACE_T* cos_tab, ACE_T* sin_tab,
                             int* token_state_slot, int* positions, ACE_T* state) {
        int t = GID;
        if (t >= M) return;
        int pos = (int)positions[t];
        int sl = pos % idx_block;
        if (pos != 0 && sl != idx_block - 1) return;
        int slot = (int)token_state_slot[t];
        int slot_base = slot * state_stride;
        int mean_base = t * idx_dim;
        float ss = 0.0f;
        for (int d = 0; d < idx_dim; ++d) {
            float v = k_to_float(mean_in[mean_base + d]);
            ss += v * v;
        }
        float scale = krsqrt(ss / (float)idx_dim + eps);
        int b = pos / idx_block;
        int rope_pos;
        if (pos == 0) {
            rope_pos = 0;
        } else {
            rope_pos = pos - sl;
        }
        for (int d = 0; d < idx_dim; ++d) {
            float y;
            if (d < n_rot) {
                int pair = d % (n_rot / 2);
                float a = k_to_float(mean_in[mean_base + pair]) * scale *
                          k_to_float(idx_k_norm[pair]);
                float z = k_to_float(mean_in[mean_base + pair + n_rot / 2]) * scale *
                          k_to_float(idx_k_norm[pair + n_rot / 2]);
                float c = k_to_float(cos_tab[rope_pos * (n_rot / 2) + pair]);
                float s = k_to_float(sin_tab[rope_pos * (n_rot / 2) + pair]);
                if (d < n_rot / 2) {
                    y = a * c - z * s;
                } else {
                    y = a * s + z * c;
                }
            } else {
                y = k_to_float(mean_in[mean_base + d]) * scale * k_to_float(idx_k_norm[d]);
            }
            state[slot_base + pooled_offset + b * pooled_stride + d] = k_from_float(y);
            if (pos == 0) {
                state[slot_base + dead_offset + d] = k_from_float(y);
            } else {
                float dv = k_to_float(state[slot_base + dead_offset + d]);
                state[slot_base + pooled_offset + (b + 1) * pooled_stride + d] = k_from_float(dv);
            }
        }
    }
)

ACE_KERNEL(ags_qsa_block_scores,
    void ags_qsa_block_scores(int M, int idx_heads, int idx_dim, int idx_block,
                              int max_blocks, int state_stride, int pooled_offset,
                              int pooled_stride, ACE_T* idx_q, int* token_state_slot,
                              int* positions, ACE_T* state, ACE_T* scores) {
        int gid = GID;
        int nb = max_blocks + 1;
        if (gid >= M * nb) return;
        int t = gid / nb;
        int b = gid - t * nb;
        int pos = (int)positions[t];
        int n_kv = pos + 1;
        int n_bid = n_kv / idx_block;
        if (b > n_bid) {
            scores[gid] = k_from_float(-1.0e30f);
            return;
        }
        int slot = (int)token_state_slot[t];
        int pooled_base = slot * state_stride + pooled_offset + b * pooled_stride;
        float score = 0.0f;
        for (int h = 0; h < idx_heads; ++h) {
            int qbase = t * idx_heads * idx_dim + h * idx_dim;
            float dot = 0.0f;
            for (int d = 0; d < idx_dim; ++d) {
                dot += k_to_float(state[pooled_base + d]) * k_to_float(idx_q[qbase + d]);
            }
            if (dot > 0.0f) score += dot;
        }
        if (b == n_bid && (n_kv % idx_block) != 0) score += 1.0e9f;
        scores[gid] = k_from_float(score);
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

ACE_KERNEL(ags_qsa_attend_scores,
    void ags_qsa_attend_scores(int M, int n_head, int D, int kv_heads,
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
                                AceBuffer(a->positions), AceBuffer(a->q), AceBuffer(a->k)};
                int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                               sizeof(float), 0, 0, 0, 0, 0, 0, 0, 0, 0};
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_qsa_prep_qk(), ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(m) * (nh + nkv), 128, args, sizes, 15);
                break;
            }
            case 1: {  // prep_idx_q
                void* args[] = {&m, &ih, &id, &nrot, &eps, AceBuffer(a->idx_q_raw),
                                AceBuffer(a->idx_q_norm), AceBuffer(a->cos_table),
                                AceBuffer(a->sin_table), AceBuffer(a->positions), AceBuffer(a->idx_q)};
                int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(float),
                               0, 0, 0, 0, 0, 0};
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_qsa_prep_idx_q(), ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(m) * ih, 128, args, sizes, 11);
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
                                AceBuffer(a->token_state_slot), AceBuffer(a->positions),
                                AceBuffer(a->idx_state), AceBuffer(a->idx_mean)};
                int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                               0, 0, 0, 0, 0};
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_qsa_index_append(), ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(m) * id, 256, args, sizes, 10);
                break;
            }
            case 4: {  // index_final
                void* args[] = {&m, &id, &ib, &nrot, &ss, &to, &d_o, &po, &ps, &eps,
                                AceBuffer(a->idx_mean), AceBuffer(a->idx_k_norm),
                                AceBuffer(a->cos_table), AceBuffer(a->sin_table),
                                AceBuffer(a->token_state_slot), AceBuffer(a->positions),
                                AceBuffer(a->idx_state)};
                int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                               sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(float),
                               0, 0, 0, 0, 0, 0, 0};
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_qsa_index_final(), ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(m), 64, args, sizes, 17);
                break;
            }
            case 5: {  // block_scores
                void* args[] = {&m, &ih, &id, &ib, &mb, &ss, &po, &ps, AceBuffer(a->idx_q),
                                AceBuffer(a->token_state_slot), AceBuffer(a->positions),
                                AceBuffer(a->idx_state), AceBuffer(a->idx_scores)};
                int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                               sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0};
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_qsa_block_scores(), ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(m) * (mb + 1), 128, args, sizes, 13);
                break;
            }
            case 6: {  // select
                void* args[] = {&m, &ib, &topk, &mb, &wc, AceBuffer(a->positions),
                                AceBuffer(a->idx_scores), AceBuffer(a->ids), AceBuffer(a->n_ids)};
                int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                               0, 0, 0, 0};
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_qsa_select(), ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(m), 64, args, sizes, 9);
                break;
            }
            case 7: {  // attend_scores
                void* args[] = {&m, &nh, &d, &nkv, &bs, &mb, &wc, AceBuffer(a->q),
                                AceBuffer(a->k_cache), AceBuffer(a->ids), AceBuffer(a->n_ids),
                                AceBuffer(a->block_table), AceBuffer(a->seq_ids),
                                AceBuffer(a->attn_w)};
                int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                               sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0, 0};
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_qsa_attend_scores(),
                                        ACE_DTYPE_FLOAT32, static_cast<size_t>(m) * nh, 32,
                                        args, sizes, 14);
                break;
            }
            case 8: {  // attend_apply
                void* args[] = {&m, &nh, &d, &nkv, &bs, &mb, &wc, AceBuffer(a->q_full),
                                AceBuffer(a->v_cache), AceBuffer(a->ids), AceBuffer(a->n_ids),
                                AceBuffer(a->attn_w), AceBuffer(a->block_table),
                                AceBuffer(a->seq_ids), AceBuffer(a->out)};
                int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                               sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0, 0, 0};
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_qsa_attend_apply(),
                                        ACE_DTYPE_FLOAT32, static_cast<size_t>(m) * nh * d, 256,
                                        args, sizes, 15);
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
