// Attention module: causal paged GQA attention plus the paged KV append kernel
// owned by the attention compute architecture. Paged KV cache allocation and
// block management live in the runtime, not in the module layer.
#include <ace.h>

#include <cstdint>
#include <memory>

#include "agserve/core/backend/ace_bridge.h"
#include "agserve/core/module.h"
#include "agserve/core/op.h"
#include "agserve/core/registry.h"

// Append new K/V rows into the paged KV cache.
ACE_KERNEL(ags_paged_kv_append,
    void ags_paged_kv_append(int n_tokens, int n_kv_heads, int head_dim,
                             int block_size, int max_blocks, ACE_T* k_new, ACE_T* v_new,
                             ACE_T* k_cache, ACE_T* v_cache, int* seq_ids, int* positions,
                             int* block_table) {
        int total = n_tokens * n_kv_heads * head_dim;
        int gid = GID;
        if (gid >= total) return;
        int d = gid % head_dim;
        int t = gid / head_dim;
        int kvh = t % n_kv_heads;
        int m = t / n_kv_heads;
        int seq = seq_ids[m];
        int pos = positions[m];
        int bi = pos / block_size;
        int off = pos - bi * block_size;
        int block = block_table[seq * max_blocks + bi];
        int dst = ((block * block_size + off) * n_kv_heads + kvh) * head_dim + d;
        k_cache[dst] = k_new[gid];
        v_cache[dst] = v_new[gid];
    }
)

// Causal paged GQA attention over the paged KV cache.
ACE_KERNEL(ags_paged_attention,
    void ags_paged_attention(int n_tokens, int n_heads, int n_kv_heads, int head_dim,
                             int block_size, int max_blocks, float scale, ACE_T* q,
                             ACE_T* k_cache, ACE_T* v_cache, ACE_T* out, int* seq_ids,
                             int* positions, int* block_table) {
        int total = n_tokens * n_heads;
        int gid = GID;
        if (gid >= total) return;
        int h = gid % n_heads;
        int m = gid / n_heads;
        int seq = seq_ids[m];
        int pos = positions[m];
        int grp = n_heads / n_kv_heads;
        int kvh = h / grp;
        int qbase = (m * n_heads + h) * head_dim;
        float acc[256];
        for (int d = 0; d < head_dim; d++) acc[d] = 0.0f;
        float m_max = -1.0e30f;
        float l = 0.0f;
        for (int t = 0; t <= pos; t++) {
            int bi = t / block_size;
            int off = t - bi * block_size;
            int block = block_table[seq * max_blocks + bi];
            int kbase = ((block * block_size + off) * n_kv_heads + kvh) * head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; d++) {
                dot += k_to_float(q[qbase + d]) * k_to_float(k_cache[kbase + d]);
            }
            dot *= scale;
            if (dot > m_max) {
                float alpha = kexp(m_max - dot);
                l = l * alpha + 1.0f;
                for (int d = 0; d < head_dim; d++) {
                    acc[d] = acc[d] * alpha + k_to_float(v_cache[kbase + d]);
                }
                m_max = dot;
            } else {
                float wgt = kexp(dot - m_max);
                l += wgt;
                for (int d = 0; d < head_dim; d++) {
                    acc[d] += wgt * k_to_float(v_cache[kbase + d]);
                }
            }
        }
        float inv = 1.0f / l;
        for (int d = 0; d < head_dim; d++) {
            out[qbase + d] = k_from_float(acc[d] * inv);
        }
    }
)

namespace {

using agserve::core::ComputeModule;
using agserve::core::ModuleInfo;
using agserve::core::OpCall;
using agserve::core::OpCode;
using agserve::core::PagedAttentionArgs;
using agserve::core::PagedKVAppendArgs;
using agserve::core::Status;
using agserve::core::StatusCode;
using agserve::modules::AceBuffer;
using agserve::modules::AceDevice;
using agserve::modules::CheckAce;
using agserve::modules::LaunchKernelAsync;

class AttentionModule final : public ComputeModule {
public:
    ModuleInfo info() const override {
        return ModuleInfo{"attention", "attention",
                          {OpCode::kPagedAttention, OpCode::kPagedKVAppend}};
    }

    Status Execute(const OpCall& call) override {
        if (call.op == OpCode::kPagedKVAppend) return ExecuteKVAppend(call);
        if (call.op == OpCode::kPagedAttention) return ExecuteAttention(call);
        return Status::Error(StatusCode::kInvalidArgument, "attention module: unexpected op");
    }

private:
    Status ExecuteKVAppend(const OpCall& call) {
        const auto* args = static_cast<const PagedKVAppendArgs*>(call.args);
        if (!args || !args->k_new || !args->v_new || !args->k_cache || !args->v_cache ||
            !args->seq_ids || !args->positions || !args->block_table ||
            args->n_tokens <= 0 || args->n_kv_heads <= 0 || args->head_dim <= 0 ||
            args->block_size <= 0 || args->max_blocks <= 0) {
            return Status::Error(StatusCode::kInvalidArgument, "attention module: invalid kv args");
        }
        int n_tokens = static_cast<int>(args->n_tokens);
        int n_kv_heads = args->n_kv_heads;
        int head_dim = args->head_dim;
        int block_size = args->block_size;
        int max_blocks = args->max_blocks;
        void* kargs[] = {&n_tokens, &n_kv_heads, &head_dim, &block_size, &max_blocks,
                         AceBuffer(args->k_new), AceBuffer(args->v_new),
                         AceBuffer(args->k_cache), AceBuffer(args->v_cache),
                         AceBuffer(args->seq_ids), AceBuffer(args->positions),
                         AceBuffer(args->block_table)};
        int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                       0, 0, 0, 0, 0, 0, 0};
        size_t total = static_cast<size_t>(n_tokens) * static_cast<size_t>(n_kv_heads) *
                       static_cast<size_t>(head_dim);
        ace_error_t err = LaunchKernelAsync(AceDevice(call.device), call.stream,
                                       _ace_get_ags_paged_kv_append(), ACE_DTYPE_FLOAT32,
                                       total, 256, kargs, sizes, 12);
        return CheckAce(err, "paged_kv_append launch");
    }

    Status ExecuteAttention(const OpCall& call) {
        const auto* args = static_cast<const PagedAttentionArgs*>(call.args);
        if (!args || !args->q || !args->k_cache || !args->v_cache || !args->out ||
            !args->seq_ids || !args->positions || !args->block_table ||
            args->n_tokens <= 0 || args->n_heads <= 0 || args->n_kv_heads <= 0 ||
            args->head_dim <= 0 || args->head_dim > 256 || args->block_size <= 0 ||
            args->max_blocks <= 0) {
            return Status::Error(StatusCode::kInvalidArgument, "attention module: invalid args");
        }
        int n_tokens = static_cast<int>(args->n_tokens);
        int n_heads = args->n_heads;
        int n_kv_heads = args->n_kv_heads;
        int head_dim = args->head_dim;
        int block_size = args->block_size;
        int max_blocks = args->max_blocks;
        float scale = args->scale;
        void* kargs[] = {&n_tokens, &n_heads, &n_kv_heads, &head_dim, &block_size,
                         &max_blocks, &scale, AceBuffer(args->q), AceBuffer(args->k_cache),
                         AceBuffer(args->v_cache), AceBuffer(args->out),
                         AceBuffer(args->seq_ids), AceBuffer(args->positions),
                         AceBuffer(args->block_table)};
        int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                       sizeof(int), sizeof(float), 0, 0, 0, 0, 0, 0, 0};
        size_t total = static_cast<size_t>(n_tokens) * static_cast<size_t>(n_heads);
        ace_error_t err = LaunchKernelAsync(AceDevice(call.device), call.stream, _ace_get_ags_paged_attention(),
                                       ACE_DTYPE_FLOAT32, total, 256, kargs, sizes, 14);
        return CheckAce(err, "paged_attention launch");
    }
};

}  // namespace

AGSERVE_REGISTER_MODULE(AttentionModule)
