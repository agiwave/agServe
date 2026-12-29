#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "ace_context.h"
#include "agserve/core/op.h"
#include "agserve/core/status.h"
#include "gguf.h"
#include "model.h"

namespace agserve::runtime {

// Lightweight Qwen4 metadata load: fills ModelConfig/Tokenizer/max_positions
// without uploading the (very large) quantized weights.
core::Result<std::unique_ptr<Model>> LoadQwen4Meta(
    const std::string& path, const std::vector<const AceDeviceRef*>& devices,
    int32_t requested_context, bool verbose);


// A raw tensor uploaded to a single device, keeping its GGUF quantization type.
struct Q4Tensor {
    std::unique_ptr<DeviceBuffer> buf;
    core::QuantFormat format = core::QuantFormat::kF32;
    uint32_t ggml_type = 0;
    int64_t rows = 0;  // logical output rows (N)
    int64_t cols = 0;  // logical inner dim (K)
};

struct Q4Layer {
    // Hyper-connection sub-weights.
    Q4Tensor hc_attn_norm, hc_attn_down, hc_attn_inject, hc_attn_up;
    Q4Tensor hc_ffn_norm, hc_ffn_down, hc_ffn_inject, hc_ffn_up;
    // Mixer weights.
    bool is_qsa = false;
    Q4Tensor attn_qkv, attn_gate, ssm_beta_alpha, ssm_conv1d, ssm_out;
    Q4Tensor ssm_a, ssm_dt_bias, ssm_norm;
    Q4Tensor attn_q, attn_k, attn_v, attn_output, attn_q_norm, attn_k_norm;
    Q4Tensor idx_q_proj, idx_k_proj, idx_q_norm, idx_k_norm;
    // MoE weights.
    Q4Tensor router, shared_logit_vec;
    Q4Tensor ffn_gate_exps, ffn_up_exps, ffn_down_exps;
    Q4Tensor ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
    // PLE (layer 1).
    Q4Tensor ple_conv1d, ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv;
};

struct Qwen4Config {
    int32_t n_layers = 40;
    int32_t hidden = 2048;
    int32_t hc = 4;
    int32_t hc_dim = 8192;
    int32_t hc_rank = 256;
    int32_t vocab = 248320;
    int32_t max_positions = 32768;
    float eps = 1e-6f;
    // GDN
    int32_t gdn_hv = 32;
    int32_t gdn_hk = 16;
    int32_t gdn_s = 128;
    int32_t gdn_conv_dim = 8192;
    int32_t gdn_tap = 4;
    // QSA
    int32_t qsa_heads = 16;
    int32_t qsa_kv_heads = 2;
    int32_t qsa_head_dim = 256;
    int32_t idx_heads = 4;
    int32_t idx_dim = 128;
    int32_t idx_block = 4;
    int32_t idx_top_k = 2048;
    int32_t n_rot = 64;
    // MoE
    int32_t n_experts = 256;
    int32_t top_k = 8;
    int32_t inter = 512;
    // PLE
    int32_t ple_layer = 1;
    int32_t ple_dim = 2048;
    int32_t ple_eos = 248044;
    std::vector<uint64_t> ple_multipliers;
    std::vector<uint64_t> ple_offsets;
    std::vector<uint64_t> ple_vocab_sizes;
};

// Qwen4 paged FP16 KV cache (only QSA layers), block layout
// [block][kv_head][block_size][head_dim].
class Qwen4KvCache {
public:
    core::Status Init(const AceDeviceRef& dev, int n_qsa_layers, int kv_heads,
                      int head_dim, int block_size, int num_blocks);
    int block_size() const { return block_size_; }
    int num_blocks() const { return num_blocks_; }
    int max_blocks_per_seq(int max_positions) const;
    int AllocBlock();
    void FreeBlock(int id);
    void Reset();
    const std::vector<std::unique_ptr<DeviceBuffer>>& Layers() const { return layers_; }

private:
    int block_size_ = 16;
    int num_blocks_ = 0;
    std::vector<std::unique_ptr<DeviceBuffer>> layers_;
    std::vector<int> free_blocks_;
};

// Loaded Qwen4 weights and shard reference (for host PLE embedding gather).
class Qwen4Model {
public:
    Qwen4Config cfg;
    std::shared_ptr<GgufCollection> collection;
    GgufTensorRef ple_embeddings;
    Q4Tensor token_embd;
    Q4Tensor output;
    Q4Tensor output_hc_norm, output_hc_down, output_hc_up;
    std::vector<Q4Layer> layers;
    std::unique_ptr<DeviceBuffer> rope_cos;
    std::unique_ptr<DeviceBuffer> rope_sin;
};

// Uploads the original quantized GGUF weights and builds PLE/RoPE tables.
core::Status LoadQwen4Runtime(const std::string& path, const AceDeviceRef& dev,
                              std::unique_ptr<Qwen4Model>* model, bool verbose);

// Per-sequence host-side PLE n-gram context. Device recurrent state lives in
// contiguous per-layer buffers owned by Qwen4Executor, indexed by state slot.
struct Qwen4SlotState {
    std::array<int32_t, 2> ple_ctx = {248044, 248044};
    bool in_use = false;
};

// Executes one Qwen4 forward batch through the self-registered compute modules.
class Qwen4Executor {
public:
    static core::Result<std::unique_ptr<Qwen4Executor>> Create(
        const Qwen4Model& model, const AceDeviceRef& dev, int max_tokens,
        int max_seqs, int max_blocks_per_seq, int kv_block_size,
        const Qwen4KvCache& kv);

    void ResetSlot(int slot);
    core::Status ForwardBatch(
        const std::vector<int32_t>& tokens,
        const std::vector<int32_t>& positions,
        const std::vector<int32_t>& seq_ids,
        const std::vector<int32_t>& sample_rows,
        const std::vector<int32_t>& state_slots,
        const std::vector<int32_t>& block_table_host,
        int n_batch_seqs,
        std::vector<Qwen4SlotState>& slots,
        std::vector<float>* logits_out);

    int32_t max_positions() const { return model_.cfg.max_positions; }

private:
    Qwen4Executor(const Qwen4Model& model, const AceDeviceRef& dev, const Qwen4KvCache& kv)
        : model_(model), dev_(dev), kv_(kv) {}

    struct Workspace {
        std::unique_ptr<DeviceBuffer> tokens, positions, seq_ids, block_table;
        std::unique_ptr<DeviceBuffer> token_state_slot, token_local;
        std::unique_ptr<DeviceBuffer> seq_state_slot, seq_tok_start, seq_tok_count;
        std::unique_ptr<DeviceBuffer> x, h, hn, t, u, raw, y, mixer_out;
        std::unique_ptr<DeviceBuffer> qkv, z, gdn_h, oc, gate, beta, ba;
        std::unique_ptr<DeviceBuffer> q_full, k_raw, v_raw, q, k;
        std::unique_ptr<DeviceBuffer> idx_q_raw, idx_k_raw, idx_q;
        std::unique_ptr<DeviceBuffer> idx_mean, idx_scores, ids, n_ids, attn_w;
        std::unique_ptr<DeviceBuffer> qsa_out;
        std::unique_ptr<DeviceBuffer> router_logits, shared_logits, moe_idx, moe_w, sg;
        std::unique_ptr<DeviceBuffer> gu, act, ye;
        std::unique_ptr<DeviceBuffer> sh_g, sh_u, sh_a, sh_y;
        std::unique_ptr<DeviceBuffer> ple_emb, ple_key, ple_val, ple_gv, ple_gvn;
        std::unique_ptr<DeviceBuffer> scratch, zero_bias, logits;
        // Persistent per-slot recurrent state (slot * stride layout).
        std::vector<std::unique_ptr<DeviceBuffer>> gdn_state;  // 30 layers
        std::vector<std::unique_ptr<DeviceBuffer>> gdn_hist;   // 30 layers
        std::vector<std::unique_ptr<DeviceBuffer>> idx_state;  // 10 QSA layers
        std::unique_ptr<DeviceBuffer> ple_hist;
    };

    const Qwen4Model& model_;
    const AceDeviceRef& dev_;
    const Qwen4KvCache& kv_;
    int max_tokens_ = 0;
    int max_seqs_ = 0;
    int max_blocks_per_seq_ = 0;
    int block_size_ = 16;
    int width_cap_ = 2051;
    int idx_state_stride_ = 0;
    int gdn_state_stride_ = 0;
    int gdn_hist_stride_ = 0;
    int ple_hist_stride_ = 0;
    int tail_offset_ = 0;
    int dead_offset_ = 0;
    int pooled_offset_ = 0;
    int pooled_stride_ = 0;
    std::vector<int> qsa_layers_;
    std::vector<int> gdn_layers_;
    std::vector<int> qsa_ord_;  // layer -> QSA layer ordinal (-1 for GDN)
    std::vector<int> gdn_ord_;  // layer -> GDN layer ordinal (-1 for QSA)
    Workspace ws_;

    core::Status Alloc(size_t bytes, std::unique_ptr<DeviceBuffer>* out);
    core::Status RunGemm(int m, int n, int k, const Q4Tensor& w,
                         const DeviceBuffer& x, DeviceBuffer* y);
    core::Status RunEmbed(int m, const DeviceBuffer& tokens, DeviceBuffer* out);
    core::Status CallOp(core::OpCode op, const void* args);
    core::Status PreparePleEmbeddings(const std::vector<int32_t>& tokens,
                                      const std::vector<int32_t>& state_slots,
                                      std::vector<Qwen4SlotState>& slots);
    core::Status RunHcSub(int m, const Q4Tensor& norm, const Q4Tensor& down,
                          const Q4Tensor& inject, const Q4Tensor& up,
                          DeviceBuffer* x_out);
    core::Status RunHcInject(int m, DeviceBuffer* h, const DeviceBuffer& y);
    core::Status RunGdn(int gdn_ord, int m);
    core::Status RunQsa(int qsa_ord, int m);
    core::Status RunMoe(int m, const Q4Layer& lw);
    core::Status RunPle(int m, const Q4Layer& lw);
    core::Status RunWave(int m, const std::vector<int32_t>& tokens,
                         const std::vector<int32_t>& positions,
                         const std::vector<int32_t>& state_slots,
                         std::vector<Qwen4SlotState>& slots);
};

}  // namespace agserve::runtime
