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
    kHyperConnection = 9,
    kGatedDeltaNet = 10,
    kSparseAttention = 11,
    kMixtureOfExperts = 12,
    kPerLayerEmbedding = 13,
    kGatherRows = 14,
    kDflashConv = 15,
    kDflashAttention = 16,
    kDflashRoPE = 17,
    kDflashKVStore = 18,
    kDflashTapPack = 19,
    kVisionLayerNorm = 20,
    kVisionGelu = 21,
    kVisionRoPE = 22,
    kVisionAttention = 23,
    kVisionEmbedOverride = 24,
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
        case OpCode::kHyperConnection: return "hyper_connection";
        case OpCode::kGatedDeltaNet: return "gated_deltanet";
        case OpCode::kSparseAttention: return "sparse_attention";
        case OpCode::kMixtureOfExperts: return "mixture_of_experts";
        case OpCode::kPerLayerEmbedding: return "per_layer_embedding";
        case OpCode::kGatherRows: return "gather_rows";
        case OpCode::kDflashConv: return "dflash_conv";
        case OpCode::kDflashAttention: return "dflash_attention";
        case OpCode::kDflashRoPE: return "dflash_rope";
        case OpCode::kDflashKVStore: return "dflash_kv_store";
        case OpCode::kDflashTapPack: return "dflash_tap_pack";
        case OpCode::kVisionLayerNorm: return "vision_layer_norm";
        case OpCode::kVisionGelu: return "vision_gelu";
        case OpCode::kVisionRoPE: return "vision_rope";
        case OpCode::kVisionAttention: return "vision_attention";
        case OpCode::kVisionEmbedOverride: return "vision_embed_override";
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
    // Optional second GEMM sharing x/k/format/bias, fused in one launch.
    BufferHandle weight2 = nullptr; // `format` [n2, k]
    BufferHandle y2 = nullptr;      // F32 [m, n2]
    int64_t n2 = 0;                 // 0 disables the fused pair path
    // Optional activation-quantization scratch for int8 dp4a prefill paths.
    // xq: I8 [m, k] per-32-element symmetric activation codes;
    // xs: F32 [m, k/32] per-block scales;
    // xsum: F32 [m, k/32] per-block code sums (for formats with a min term).
    // When null (or too small), the module falls back to the FP32 kernels.
    BufferHandle xq = nullptr;
    BufferHandle xs = nullptr;
    BufferHandle xsum = nullptr;
    // Non-zero when xq/xs/xsum already hold the int8 quantization of x for
    // this exact (x, m, k) produced by an earlier GEMM on the same stream;
    // the module then skips re-quantizing activations.
    int32_t xq_reuse = 0;
    // Optional decode epilogue on first output (row < n): 1 applies SiLU(v / ep_div).
    // When the module cannot fuse it into the main kernel, it applies it via a
    // follow-up kernel before returning so callers never need a second launch.
    int32_t ep_act = 0;
    int32_t ep_div = 1;
    // Optional third GEMM sharing x/k/format/bias (e.g. GDN/QSA input projections).
    BufferHandle weight3 = nullptr; // `format` [n3, k]
    BufferHandle y3 = nullptr;      // F32 [m, n3]
    int64_t n3 = 0;                 // 0 disables third matrix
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
    // Optional asynchronous execution stream (opaque handle created through
    // the backend bridge). nullptr means synchronous execution on the device's
    // default stream.
    void* stream = nullptr;
};

// Gather rows: dst[r, :] = src[idx[r], :].
struct GatherRowsArgs {
    BufferHandle src = nullptr;  // F32 [n_src_rows, dim]
    BufferHandle idx = nullptr;  // I32 [n_rows]
    BufferHandle dst = nullptr;  // F32 [n_rows, dim]
    int64_t n_rows = 0;
    int64_t dim = 0;
};


// ---------------------------------------------------------------------------
// Hyper-connection ops (gated residual streams).
// All buffers are F32. kind selects the sub-operation:
//   0 repeat : src[M, D] -> out[M, hc, D]
//   1 norm   : a=h[M, hc, D], b=weight[hc*D] -> out=hn[M, hc, D]
//   2 down_act: in/out t[M*rank], out[i]=silu(out[i]/hc)
//   3 mix    : a=u[M, hc, D], b=hn[M, hc, D] -> out=x[M, D]
//   4 inject : a=h[M, hc, D] (in/out), b=y[M, D], c=raw[M, hc]
//              h[c,d] += y[d] * 2*sigmoid(raw[c]/hc)
// ---------------------------------------------------------------------------
struct HyperConnectionArgs {
    BufferHandle a = nullptr;
    BufferHandle b = nullptr;
    BufferHandle c = nullptr;
    BufferHandle out = nullptr;
    int64_t m = 0;       // tokens
    int64_t d = 0;       // hidden size
    int64_t hc = 4;      // stream count
    int64_t rank = 0;    // low rank (down_act total elements derive from a/out size)
    float eps = 1e-6f;
    int32_t kind = 0;
    // Extra weight/bias handle for fused kinds (kind 5: norm weight; kind 6: bias).
    BufferHandle w_norm = nullptr;
};

// ---------------------------------------------------------------------------
// Gated delta-net mixer ops. kind selects the sub-operation:
//   0 prep      : qkv[M, conv_dim] + conv_w[conv_dim*4] + hist -> h[M, conv_dim]
//                 causal 4-tap conv then SiLU, plus L2 norm over the first
//                 (hk+hk)*s_dim channels (per s_dim-wide head).
//                 token_state_slot[M], token_local[M] identify per-sequence
//                 state/history; hist has layout [state_slot][hist_stride]
//                 (conv_dim*3 floats, channel-major [c*3+oldest..newest]).
//   1 hist_upd  : advances conv history from qkv using per-batch-sequence
//                 metadata (seq_state_slot, seq_tok_start, seq_tok_count).
//   2 gates     : ba[M, 2*hv] (beta first, alpha second), dt_bias[hv],
//                 ssm_a[hv] -> gate[M, hv], beta[M, hv]
//   3 state_step: h[M, conv_dim], z[M, hv*S], gate[M,hv], beta[M,hv],
//                 state[state_slot][state_stride] -> oc[M, hv*S]
//                 (grouped q/k pairing qh = head / (hv/hk)).
//   4 out_norm  : oc[M, hv*S], z[M, hv*S], norm[S] -> y[M, hv*S]
// ---------------------------------------------------------------------------
struct GatedDeltaNetArgs {
    BufferHandle qkv = nullptr;        // F32 [M, conv_dim] or h
    BufferHandle h = nullptr;          // F32 [M, conv_dim]
    BufferHandle z = nullptr;          // F32 [M, hv*S]
    BufferHandle oc = nullptr;         // F32 [M, hv*S]
    BufferHandle y = nullptr;          // F32 [M, hv*S]
    BufferHandle conv_w = nullptr;     // F32 [conv_dim * tap] or F16
    BufferHandle hist = nullptr;       // F32 [state_slot][hist_stride]
    BufferHandle state = nullptr;      // F32 [state_slot][state_stride]
    BufferHandle ba = nullptr;         // F32 [M, 2*hv]
    BufferHandle dt_bias = nullptr;    // F32 [hv]
    BufferHandle ssm_a = nullptr;      // F32 [hv]
    BufferHandle gate = nullptr;       // F32 [M, hv]
    BufferHandle beta = nullptr;       // F32 [M, hv]
    BufferHandle norm = nullptr;       // F32 [S]
    BufferHandle token_state_slot = nullptr;  // I32 [M]
    BufferHandle token_local = nullptr;       // I32 [M]
    BufferHandle seq_state_slot = nullptr;    // I32 [n_batch_seqs]
    BufferHandle seq_tok_start = nullptr;     // I32 [n_batch_seqs]
    BufferHandle seq_tok_count = nullptr;     // I32 [n_batch_seqs]
    int64_t m = 0;
    int64_t conv_dim = 0;
    int64_t hv = 32;
    int64_t hk = 16;
    int64_t s_dim = 128;
    int64_t hist_stride = 0;   // elements per state slot
    int64_t state_stride = 0;  // elements per state slot
    int64_t layer_offset = 0;  // element offset for this layer within a slot
    int64_t n_batch_seqs = 0;
    int32_t tap = 4;
    int32_t kind = 0;
    int32_t conv_f16 = 0;      // 1 if conv_w is F16
    float eps = 1e-6f;
};

// ---------------------------------------------------------------------------
// Sparse attention (QSA + indexer) ops. kind selects:
//   0 prep_qk      : normalize+rotate q and k from q_full / k_raw;
//                    out q[M, n_head, D], k[M, kv_heads, D]
//   1 prep_idx_q   : normalize+rotate indexer q -> idx_q[M, idx_heads, idx_dim]
//   2 kv_append    : append fp16 k/v to paged cache ([block][kv_head][bs][D])
//   3 index_append : raw indexer keys -> tail[3][idx_dim] + idx_mean[M, idx_dim]
//   4 index_final  : idx_mean -> pooled/dead keys (normalize + NEOX RoPE)
//   5 block_scores : per-token block scores into idx_scores[M, max_blocks+1]
//   6 select       : per-token weighted top-k -> ids[M, width_cap], n_ids[M]
//   7 attend_scores: softmax weights over selected cells -> attn_w[M, n_head, width_cap]
//   8 attend_apply : weighted V sum + sigmoid gate on q_full second half -> out[M, n_head*D]
// cos_table/sin_table are host-generated NEOX RoPE tables [max_pos, n_rot/2]
// with angle = pos * theta^(-2*i/n_rot) (freq exponent -i/32 for n_rot=64).
// ---------------------------------------------------------------------------
struct SparseAttentionArgs {
    BufferHandle q_full = nullptr;     // F32 [M, n_head*2*D]
    BufferHandle k_raw = nullptr;      // F32 [M, kv_heads*D]
    BufferHandle v_raw = nullptr;      // F32 [M, kv_heads*D]
    BufferHandle q_norm = nullptr;     // F32 [D]
    BufferHandle k_norm = nullptr;     // F32 [D]
    BufferHandle q = nullptr;          // F32 [M, n_head, D]
    BufferHandle k = nullptr;          // F32 [M, kv_heads, D]
    BufferHandle idx_q_raw = nullptr;  // F32 [M, idx_heads*idx_dim]
    BufferHandle idx_k_raw = nullptr;  // F32 [M, idx_dim]
    BufferHandle idx_q_norm = nullptr; // F32 [idx_dim]
    BufferHandle idx_k_norm = nullptr; // F32 [idx_dim]
    BufferHandle idx_q = nullptr;      // F32 [M, idx_heads, idx_dim]
    BufferHandle cos_table = nullptr;  // F32 [max_pos, n_rot/2]
    BufferHandle sin_table = nullptr;  // F32 [max_pos, n_rot/2]
    // Optional M-RoPE table: I32 [cells][3] (t, h, w) indexed by
    // mrope_base[t] + position; mrope_base[t] < 0 keeps the plain position.
    BufferHandle mrope_table = nullptr;
    BufferHandle mrope_base = nullptr;
    BufferHandle idx_mean = nullptr;   // F32 [M, idx_dim] scratch
    BufferHandle k_cache = nullptr;    // uint16 paged [block][kv_head][bs][D]
    BufferHandle v_cache = nullptr;
    BufferHandle block_table = nullptr;  // I32 [n_batch_seqs, max_blocks]
    BufferHandle positions = nullptr;    // I32 [M] absolute positions
    BufferHandle seq_ids = nullptr;      // I32 [M] batch-local seq slot
    BufferHandle token_state_slot = nullptr;  // I32 [M]
    BufferHandle token_local = nullptr;       // I32 [M]
    BufferHandle seq_state_slot = nullptr;    // I32 [n_batch_seqs]
    BufferHandle seq_tok_start = nullptr;     // I32 [n_batch_seqs]
    BufferHandle seq_tok_count = nullptr;     // I32 [n_batch_seqs]
    BufferHandle idx_state = nullptr;         // F32 [state_slot][state_stride]
    BufferHandle idx_scores = nullptr;        // F32 [M, max_blocks+1]
    BufferHandle attn_w = nullptr;            // F32 [M, n_head, width_cap]
    BufferHandle ids = nullptr;               // I32 [M, width_cap]
    BufferHandle n_ids = nullptr;             // I32 [M]
    BufferHandle out = nullptr;               // F32 [M, n_head*D]
    int64_t m = 0;
    int64_t n_head = 16;
    int64_t kv_heads = 2;
    int64_t head_dim = 256;
    int64_t idx_heads = 4;
    int64_t idx_dim = 128;
    int64_t idx_block = 4;
    int64_t idx_top_k = 2048;
    int64_t n_rot = 64;
    int64_t block_size = 16;
    int64_t max_blocks = 0;
    int64_t width_cap = 0;
    int64_t n_batch_seqs = 0;
    int64_t state_stride = 0;       // floats per state slot
    int64_t tail_offset = 0;        // floats
    int64_t dead_offset = 0;        // floats
    int64_t pooled_offset = 0;      // floats
    int64_t pooled_stride = 0;      // floats per pooled row (idx_dim)
    float eps = 1e-6f;
    int32_t kind = 0;
};

// ---------------------------------------------------------------------------
// MoE ops. kind selects:
//   0 router       : logits_packed[M, E + 1]? separate: router_logits[M,E] and
//                    shared_logits[M,1] -> idx[M, top_k], w[M, top_k], sg[M]
//   1 expert_gu    : x[M, D], idx[M, top_k], gate/up expert weights ->
//                    gu[M, top_k, 2*inter]
//   2 expert_act   : gu -> act[M, top_k, inter] (silu(gate)*up)
//   3 expert_down  : act[M, top_k, inter], down expert weights ->
//                    ye[M, top_k, D]
//   4 merge        : ye, w, sg, shared_y -> y[M, D]
// ---------------------------------------------------------------------------
struct MixtureOfExpertsArgs {
    BufferHandle x = nullptr;              // F32 [M, D]
    BufferHandle router_logits = nullptr;  // F32 [M, E]
    BufferHandle shared_logits = nullptr;  // F32 [M, 1]
    BufferHandle idx = nullptr;            // I32 [M, top_k]
    BufferHandle weights = nullptr;        // F32 [M, top_k]
    BufferHandle sg = nullptr;             // F32 [M]
    BufferHandle gu = nullptr;             // F32 [M, top_k, 2*inter]
    BufferHandle act = nullptr;            // F32 [M, top_k, inter]
    BufferHandle ye = nullptr;             // F32 [M, top_k, D]
    BufferHandle shared_y = nullptr;       // F32 [M, D]
    BufferHandle y = nullptr;              // F32 [M, D]
    BufferHandle w_gate_exps = nullptr;    // quantized [E*inter, D]
    BufferHandle w_up_exps = nullptr;      // quantized [E*inter, D]
    BufferHandle w_down_exps = nullptr;    // quantized [E*D, inter]
    BufferHandle perm = nullptr;           // optional I32 [E]: original expert id -> physical slot
    BufferHandle ye_other = nullptr;       // optional F32 [M, top_k, D]: results from peer device
    int64_t m = 0;
    int64_t d = 2048;
    int64_t inter = 512;
    int64_t n_experts = 256;
    int64_t top_k = 8;
    int32_t fmt_gu = 0;
    int32_t fmt_down = 0;
    int32_t expert_begin = 0;              // physical slot range owned by this slice [begin, end)
    int32_t expert_end = 256;
    int32_t expert_shift = 0;              // physical slot -> local row offset
    // When set, `expert_slots` (I32, [expert_count]) lists the expert ids this
    // slice computes; every other expert is skipped with a zero contribution.
    // Used for host-resident cold experts that stay outside VRAM.
    BufferHandle expert_slots = nullptr;
    int32_t expert_count = 0;
    int32_t kind = 0;
    // Split-K acceleration for the quantized expert GEMVs on GPU devices.
    // The expert GEMV behaves differently by batch size: decode (small m) is
    // memory-bound — the weight matrix dominates traffic, so a single pass
    // (no split) is best; long prefill (large m) has many work items but each
    // one still carries a long serial K-chain and the grid under-fills the
    // GPU, so splitting K shortens the chains and raises occupancy. The module
    // picks `split` from `m` via the kMoeSplit* thresholds; when split > 1 the
    // kernel writes per-slice partial sums into `moe_scratch` and a follow-up
    // reduce kernel folds them into gu/ye. null/0 disables the path.
    BufferHandle moe_scratch = nullptr;
    int32_t moe_split_threshold = 0; // split when items >= this (0 = off)
    // Optional activation-quantization scratch for the int8 dp4a grouped
    // prefill path (same layout as GemmArgs::xq/xs/xsum). Used sequentially:
    // kind 1 quantizes x [M,D], kind 3 quantizes act [M*top_k, inter].
    BufferHandle xq = nullptr;
    BufferHandle xs = nullptr;
    BufferHandle xsum = nullptr;
};

// Split-K tuning constants shared by the Qwen4 executor (buffer sizing) and
// the mixture-of-experts module (split decision). Decode (small m) is
// memory-bound: the weight matrix dominates traffic, so a single pass (split
// == 1) avoids re-reading block headers and activation vectors. Long prefill
// (large m) has enough work items that the grid is not the bottleneck, but
// each work item's serial K-reduction still limits occupancy, so splitting K
// multiplies work items and shortens each chain.
//
// `kMoeMaxChunkM` bounds a single expert-GEMV launch: long prefill batches
// are split into token chunks of at most this size (see Qwen4Executor's MoE
// path) so every launch stays <= kMoeMaxChunkM*top_k*max(2*inter, D) items,
// well below the ~31M-thread limit where Vulkan dispatches on some drivers
// lose the device (VkResult=-4, VK_ERROR_DEVICE_LOST). Chunking also keeps
// split-K off the prefill path entirely (chunked items stay below
// kMoeSplitThreshold), so the fixed scratch capacity (kMoeScratchFloats)
// is never exceeded.
inline constexpr int kMoeSplitThreshold = 65536;     // items >= this -> split (large-m prefill)
inline constexpr int kMoeSplitTarget = 32768;        // aim for this many work items after split
inline constexpr int kMoeSplitMaxGu = 8;             // gate/up D-dim split cap
inline constexpr int kMoeSplitMaxDown = 2;           // down inter-dim split cap
inline constexpr int64_t kMoeScratchFloats = 262144; // per-device scratch capacity
inline constexpr int kMoeMaxChunkM = 1024;           // max tokens per expert-GEMV launch

// ---------------------------------------------------------------------------
// Per-layer embedding (PLE) ops. kind selects:
//   0 gate_norm : ple_key[M, hc*D], h[M, hc*D], ple_val[M, D],
//                 norm_key[hc*D], norm_query[hc*D], norm_conv[hc*D]
//                 -> gv[M, hc*D], gvn[M, hc*D]
//   1 conv_add  : gvn, gv, conv_w (F16 [hc*D*4]), hist -> h += gv + silu(conv)
//   2 hist_upd  : advance ple history from gvn
// ---------------------------------------------------------------------------
struct PerLayerEmbeddingArgs {
    BufferHandle ple_key = nullptr;    // F32 [M, hc*D]
    BufferHandle h = nullptr;          // F32 [M, hc*D] (in/out for conv_add)
    BufferHandle ple_val = nullptr;    // F32 [M, D]
    BufferHandle norm_key = nullptr;   // F32 [hc*D]
    BufferHandle norm_query = nullptr; // F32 [hc*D]
    BufferHandle norm_conv = nullptr;  // F32 [hc*D]
    BufferHandle gv = nullptr;         // F32 [M, hc*D]
    BufferHandle gvn = nullptr;        // F32 [M, hc*D]
    BufferHandle conv_w = nullptr;     // F16 [hc*D*4]
    BufferHandle hist = nullptr;       // F32 [state_slot][hist_stride]
    BufferHandle token_state_slot = nullptr;
    BufferHandle token_local = nullptr;
    BufferHandle seq_state_slot = nullptr;
    BufferHandle seq_tok_start = nullptr;
    BufferHandle seq_tok_count = nullptr;
    // kind 3 (device-table gather): IQ4_NL table resident on the device,
    // per-token row ids [m * 16] (I32) and the gathered [m, d] F32 output.
    BufferHandle table = nullptr;
    BufferHandle rows = nullptr;
    BufferHandle emb = nullptr;
    int64_t m = 0;
    int64_t d = 2048;
    int64_t hc = 4;
    int64_t hist_stride = 0;
    int64_t n_batch_seqs = 0;
    int32_t kind = 0;
    float eps = 1e-6f;
};

// DFlash2 grouped dynamic convolution (kernel size 2, groups = dim / group_size):
// out[i, c] = sum_{o=0}^{ks-1, i>=o} (base[base_off + o*dim + c] +
//             dyn[i*dyn_stride + dyn_off + o*groups + g]) * x[(i-o)*dim + c]
// with g = c / group_size.
struct DflashConvArgs {
    BufferHandle x = nullptr;    // F32 [rows, dim]
    BufferHandle dyn = nullptr;  // F32 [rows, dyn_stride]
    BufferHandle base = nullptr; // F32 [2, ks, dim] flattened
    BufferHandle out = nullptr;  // F32 [rows, dim]
    int64_t rows = 0;
    int64_t dim = 0;
    int32_t kernel = 2;
    int32_t group_size = 16;
    int32_t dyn_stride = 0;
    int32_t dyn_off = 0;
    int32_t base_off = 0;
};

// DFlash2 draft block attention over a per-sequence ring context.
// q: F32 [rows, n_heads, head_dim], k_blk/v_blk: F32 [rows, n_kv_heads, head_dim],
// k_ring/v_ring: F32 [n_kv_heads, ring, head_dim] indexed by position % ring
// (ring must be a power of two), out: F32 [rows, n_heads, head_dim].
struct DflashAttentionArgs {
    BufferHandle q = nullptr;
    BufferHandle k_blk = nullptr;
    BufferHandle v_blk = nullptr;
    BufferHandle k_ring = nullptr;
    BufferHandle v_ring = nullptr;
    BufferHandle out = nullptr;
    int64_t rows = 0;
    int32_t n_heads = 0;
    int32_t n_kv_heads = 0;
    int32_t head_dim = 0;
    int32_t ring = 0;
    int32_t ctx_len = 0;
    int32_t window = 0;
    int32_t block_pos0 = 0;
    int32_t causal = 1;
};

// In-place half-split RoPE over [rows, heads, head_dim] with per-row tables
// cos_tab/sin_tab of shape [rows, head_dim/2].
struct DflashRoPEArgs {
    BufferHandle x = nullptr;
    BufferHandle cos_tab = nullptr;
    BufferHandle sin_tab = nullptr;
    int64_t rows = 0;
    int32_t heads = 0;
    int32_t head_dim = 0;
};

// Stores new context K/V rows into ring buffers at slot = position % ring.
struct DflashKVStoreArgs {
    BufferHandle k_new = nullptr;     // F32 [rows, n_kv_heads, head_dim]
    BufferHandle v_new = nullptr;
    BufferHandle k_ring = nullptr;    // F32 [n_kv_heads, ring, head_dim]
    BufferHandle v_ring = nullptr;
    BufferHandle positions = nullptr; // I32 [rows]
    int64_t rows = 0;
    int32_t n_kv_heads = 0;
    int32_t head_dim = 0;
    int32_t ring = 0;
};

// Packs tap planes [n_taps, src_rows, dim] rows [src_row0, src_row0+rows)
// into [rows, n_taps, dim].
struct DflashTapPackArgs {
    BufferHandle src = nullptr;
    BufferHandle dst = nullptr;
    int64_t rows = 0;
    int32_t n_taps = 0;
    int32_t dim = 0;
    int32_t src_rows = 0;
    int32_t src_row0 = 0;
};

// ---------------------------------------------------------------------------
// Vision encoder (Qwen3-VL style qwen3vl_merger tower) ops.
// ---------------------------------------------------------------------------
struct VisionLayerNormArgs {
    BufferHandle x = nullptr;       // F32 [rows, dim]
    BufferHandle y = nullptr;       // F32 [rows, dim]
    BufferHandle weight = nullptr;  // F32 [dim]
    BufferHandle bias = nullptr;    // F32 [dim]
    int64_t rows = 0;
    int64_t dim = 0;
    float eps = 1e-6f;
};

struct VisionGeluArgs {
    BufferHandle x = nullptr;  // F32 [n], in place
    int64_t n = 0;
};

// Half-split 2D rotary applied in place to the Q and K thirds of the fused
// qkv tensor [rows, 3*dim]. cos_tab/sin_tab: F32 [rows, head_dim/2].
struct VisionRoPEArgs {
    BufferHandle qkv = nullptr;
    BufferHandle cos_tab = nullptr;
    BufferHandle sin_tab = nullptr;
    int64_t rows = 0;
    int64_t dim = 0;
    int32_t heads = 0;
    int32_t head_dim = 0;
};

// Global bidirectional attention over a fused qkv tensor [rows, 3*dim];
// out: F32 [rows, dim].
struct VisionAttentionArgs {
    BufferHandle qkv = nullptr;
    BufferHandle out = nullptr;
    int64_t rows = 0;
    int32_t heads = 0;
    int32_t head_dim = 0;
    float scale = 0.0f;
};

// x[row, :] = override_data[rows_idx[row], :] when rows_idx[row] >= 0.
struct VisionEmbedOverrideArgs {
    BufferHandle x = nullptr;             // F32 [m, dim]
    BufferHandle override_data = nullptr; // F32 [n_rows, dim]
    BufferHandle rows_idx = nullptr;      // I32 [m]
    int64_t m = 0;
    int64_t dim = 0;
};

}  // namespace agserve::core
