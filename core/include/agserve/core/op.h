#pragma once

#include <cstdint>

#include "agserve/core/types.h"

namespace agserve::core {

// Every compute capability is expressed as an operation code. A module
// declares the set of operations it implements in its ModuleInfo.
enum class OpCode : int32_t {
    kEmbedding = 1,
    kGemm = 2,
    kRMSNorm = 3,
    kRoPE = 4,
    kPagedAttention = 5,
    kPagedKVAppend = 6,
    kSwiGLU = 7,
    kAdd = 8,
};

inline const char* OpCodeName(OpCode op) {
    switch (op) {
        case OpCode::kEmbedding: return "embedding";
        case OpCode::kGemm: return "gemm";
        case OpCode::kRMSNorm: return "rmsnorm";
        case OpCode::kRoPE: return "rope";
        case OpCode::kPagedAttention: return "paged_attention";
        case OpCode::kPagedKVAppend: return "paged_kv_append";
        case OpCode::kSwiGLU: return "swiglu";
        case OpCode::kAdd: return "add";
        default: return "unknown";
    }
}

// All tensor operands are device buffers (opaque handles). Scalars are passed
// by value. Shapes use row-major conventions documented per operation.
//
// Gemm:  y[m, n] = sum_k x[m, k] * weight[n, k] + bias[n]
//        weight layout is row-major [N, K] with element format `format`.
struct GemmArgs {
    BufferHandle x = nullptr;       // F32 [m, k]
    BufferHandle weight = nullptr;  // `format` [n, k]
    BufferHandle bias = nullptr;    // F32 [n], must be non-null (zero buffer if absent)
    BufferHandle y = nullptr;       // F32 [m, n]
    BufferHandle scratch = nullptr; // F32 scratch for split-K path
    int64_t m = 0;
    int64_t n = 0;
    int64_t k = 0;
    int64_t scratch_elems = 0;
    QuantFormat format = QuantFormat::kF32;
};

// RMSNorm over the last dimension: y[r, j] = x[r, j] * weight[j] / rms(x[r]).
struct RMSNormArgs {
    BufferHandle x = nullptr;       // F32 [rows, dim]
    BufferHandle weight = nullptr;  // F32 [dim]
    BufferHandle y = nullptr;       // F32 [rows, dim]
    int64_t rows = 0;
    int64_t dim = 0;
    float eps = 1e-6f;
};

// Rotary position embedding applied in place to Q and K.
// cos_table/sin_table: F32 [max_pos, head_dim / 2], positions: I32 [n_tokens].
// mode: 0 = adjacent-pair (GGUF interleaved), 1 = half-split.
struct RoPEArgs {
    BufferHandle q = nullptr;          // F32 [n_tokens, n_heads, head_dim]
    BufferHandle k = nullptr;          // F32 [n_tokens, n_kv_heads, head_dim]
    BufferHandle cos_table = nullptr;  // F32 [max_pos, head_dim / 2]
    BufferHandle sin_table = nullptr;  // F32 [max_pos, head_dim / 2]
    BufferHandle positions = nullptr;  // I32 [n_tokens]
    int64_t n_tokens = 0;
    int32_t n_heads = 0;
    int32_t n_kv_heads = 0;
    int32_t head_dim = 0;
    int32_t mode = 0;
};

// Append K/V rows into the paged KV cache.
// block_table: I32 [n_seqs, max_blocks] (rows indexed by batch-local seq id).
struct PagedKVAppendArgs {
    BufferHandle k_new = nullptr;       // F32 [n_tokens, n_kv_heads, head_dim]
    BufferHandle v_new = nullptr;       // F32 [n_tokens, n_kv_heads, head_dim]
    BufferHandle k_cache = nullptr;     // F32 [num_blocks * block_size, n_kv_heads, head_dim]
    BufferHandle v_cache = nullptr;     // F32 [num_blocks * block_size, n_kv_heads, head_dim]
    BufferHandle seq_ids = nullptr;     // I32 [n_tokens]
    BufferHandle positions = nullptr;   // I32 [n_tokens]
    BufferHandle block_table = nullptr; // I32 [n_seqs, max_blocks]
    int64_t n_tokens = 0;
    int32_t n_kv_heads = 0;
    int32_t head_dim = 0;
    int32_t block_size = 0;
    int32_t max_blocks = 0;
};

// Causal paged GQA attention for a batch of query tokens.
// Each query token m attends to KV positions [0, positions[m]] of its sequence.
struct PagedAttentionArgs {
    BufferHandle q = nullptr;           // F32 [n_tokens, n_heads, head_dim]
    BufferHandle k_cache = nullptr;     // F32 paged cache (see PagedKVAppendArgs)
    BufferHandle v_cache = nullptr;     // F32 paged cache
    BufferHandle out = nullptr;         // F32 [n_tokens, n_heads, head_dim]
    BufferHandle seq_ids = nullptr;     // I32 [n_tokens]
    BufferHandle positions = nullptr;   // I32 [n_tokens]
    BufferHandle block_table = nullptr; // I32 [n_seqs, max_blocks]
    int64_t n_tokens = 0;
    int32_t n_heads = 0;
    int32_t n_kv_heads = 0;
    int32_t head_dim = 0;
    int32_t block_size = 0;
    int32_t max_blocks = 0;
    float scale = 0.0f;
};

// SwiGLU: out[i] = silu(gate[i]) * up[i].
struct SwiGLUArgs {
    BufferHandle gate = nullptr;  // F32 [n]
    BufferHandle up = nullptr;    // F32 [n]
    BufferHandle out = nullptr;   // F32 [n]
    int64_t n = 0;
};

// Elementwise add: out[i] = a[i] + b[i].
struct AddArgs {
    BufferHandle a = nullptr;    // F32 [n]
    BufferHandle b = nullptr;    // F32 [n]
    BufferHandle out = nullptr;  // F32 [n]
    int64_t n = 0;
};

// Token embedding lookup.
struct EmbeddingArgs {
    BufferHandle token_ids = nullptr;  // I32 [n_tokens]
    BufferHandle weight = nullptr;     // `format` [vocab, dim]
    BufferHandle out = nullptr;        // F32 [n_tokens, dim]
    int64_t n_tokens = 0;
    int64_t vocab = 0;
    int64_t dim = 0;
    QuantFormat format = QuantFormat::kF32;
};

// A unified module call: module implementations switch on `op` and interpret
// `args` as the matching parameter struct above.
struct OpCall {
    OpCode op = OpCode::kAdd;
    DeviceHandle device = nullptr;
    const void* args = nullptr;
};

}  // namespace agserve::core
