#pragma once

#include <algorithm>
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
    // Host-resident quantized bytes. Used when a tensor does not fit in the
    // per-device VRAM budget; the kernel then stages it per chunk (see
    // Qwen4Executor::WeightStaging).
    const uint8_t* host = nullptr;
    size_t host_bytes = 0;
    core::QuantFormat format = core::QuantFormat::kF32;
    uint32_t ggml_type = 0;
    int64_t rows = 0;  // logical output rows (N)
    int64_t cols = 0;  // logical inner dim (K)
    int device = 0;    // index into Qwen4Placement::devices
};

// A contiguous slice of expert weights placed on one device. Physical expert
// slots are [expert_begin, expert_end); local rows are (slot - expert_shift).
struct Q4ExpertSlice {
    int device = 0;
    int expert_begin = 0;
    int expert_end = 256;
    int expert_shift = 0;
    // Expert slots resident on this device (ascending). Empty means "every slot
    // in [expert_begin, expert_end)"; the rest are computed from host weights.
    std::vector<int32_t> slots;
    Q4Tensor gate, up, down;
};

// Qwen4 placement: dense weights + hot experts on devices[0]; in multi-device
// mode the cold device (default devices[1]) holds the cold experts (when the
// main device cannot hold the whole model) and the PLE device (default the
// last device: devices[1] for two devices, devices[2] for three) hosts the
// PLE layer weights, the PLE embedding table and the PLE recurrent state.
struct Qwen4Placement {
    enum class Mode { kSingle, kHotCold };
    Mode mode = Mode::kSingle;
    std::vector<const AceDeviceRef*> devices;
    int32_t hot_experts = 0;   // per layer on main device (0 = auto-fit VRAM)
    std::string expert_profile;  // STRP v1 ranked (layer, expert) list
    // Per-device VRAM budget in MiB (device index -> budget). A device with no
    // entry is treated as unlimited. Weights that do not fit stay host-resident
    // and are staged into the kernel in chunks. 0 disables the budget check.
    std::vector<size_t> vram_budget_mib;
    // Restrict loading to a half-open layer range [layer_begin, layer_begin+count).
    // Layers outside the range get no weights at all; used to exercise a subset
    // of the model inside a tight VRAM budget. Negative/empty means "all layers".
    int layer_begin = 0;
    int layer_count = -1;
    // Load only the requested expert slots per layer (0 = all). Combined with
    // expert_profile this keeps cold experts out of VRAM.
    int32_t expert_limit = 0;
    // Device roles for multi-device runs (indices into `devices`), -1 = auto:
    //   cold_device: cold-expert device (default 1 when multi-device);
    //   ple_device:  PLE device (default last device: 1 for two, 2 for three).
    // When the main device fits the full model (dense + all experts), the
    // experts are not split and the cold device only hosts PLE.
    int cold_device = -1;
    int ple_device = -1;
};

struct Q4Layer {
    int device = 0;  // owning device for layer placement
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
    std::vector<Q4ExpertSlice> expert_slices;  // 1 for single, 2 for hot/cold
    // True when the experts are split between the main and cold devices (two
    // slices); false for single-slice layers such as the MTP draft block.
    bool hot_cold = false;
    Q4Tensor ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
    // PLE (layer 1). Loaded on the PLE device (Q4Tensor::device).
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
    core::Status Init(const std::vector<const AceDeviceRef*>& layer_devs, int kv_heads,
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
    // Loaded layer range [layer_begin, layer_end); only layers inside it have
    // weights and are executed. layer_end <= layer_begin means "all layers"
    // ([0, cfg.n_layers)); the loader always fills both fields.
    int layer_begin = 0;
    int layer_end = 0;
    std::vector<std::unique_ptr<DeviceBuffer>> expert_perm;  // per layer I32 [E]
    // Host-side expert blobs for non-contiguous host-resident slices.
    std::vector<std::vector<uint8_t>> host_expert_blobs;
    std::unique_ptr<DeviceBuffer> rope_cos;
    std::unique_ptr<DeviceBuffer> rope_sin;
    // Resolved multi-device roles and PLE residency. `hot_cold_experts` is set
    // only when the experts are actually split across device 0 and
    // `cold_device`; when the main device holds the whole model, `cold_device`
    // is -1 and the second device only hosts PLE (`ple_device`).
    int ple_device = 0;             // index into placement.devices
    int cold_device = -1;           // index into placement.devices (-1 = no split)
    bool hot_cold_experts = false;  // experts split across main/cold devices
    // PLE embedding table (per_layer_token_embd.weight, IQ4_NL). When
    // ple_table_dev is set the whole table is resident on the PLE device and
    // gathered there; otherwise the table stays host-mmap resident and the
    // host gathers/dequantizes rows into the device `ple_emb` buffer.
    std::unique_ptr<DeviceBuffer> ple_table_dev;
    int64_t ple_table_rows = 0;
    int64_t ple_table_row_bytes = 0;
    int32_t ple_heads = 16;
    // MTP draft block (GGUF blk.<n_layers>.* + blk.<n_layers>.nextn.*). When
    // present it is appended to `layers` (index cfg.n_layers, is_qsa = true)
    // so the QSA/MoE/HC executors can run it unchanged; cfg.n_layers stays the
    // trunk layer count and the main wave never visits it.
    bool has_mtp = false;
    Q4Tensor mtp_enorm;        // F32 [hidden]  (pre_fc_norm_embedding)
    Q4Tensor mtp_hnorm;        // F32 [hc_dim]  (pre_fc_norm_hidden)
    Q4Tensor mtp_fc_emb;       // eh_proj column split [K=hidden, N=hidden]
    Q4Tensor mtp_fc_hid;       // eh_proj column split [K=hidden, N=hidden]
    Q4Tensor mtp_hc_head_norm; // F32 [hc_dim]
    Q4Tensor mtp_hc_head_down; // [K=hc_dim, N=hc_rank]
    Q4Tensor mtp_hc_head_up;   // [K=hc_rank, N=hc_dim]
};

// Uploads the original quantized GGUF weights and builds PLE/RoPE tables.
core::Status LoadQwen4Runtime(const std::string& path, const AceDeviceRef& dev,
                              std::unique_ptr<Qwen4Model>* model, bool verbose);
core::Status LoadQwen4Runtime(const std::string& path, const Qwen4Placement& place,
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
    static core::Result<std::unique_ptr<Qwen4Executor>> Create(
        const Qwen4Model& model, const Qwen4Placement& place, int max_tokens,
        int max_seqs, int max_blocks_per_seq, int kv_block_size,
        const Qwen4KvCache& kv);

    void ResetSlot(int slot);
    core::Status SetMropeTable(int slot, const std::vector<int32_t>& table);
    void ClearMropeSlot(int slot);
    core::Status ForwardBatch(
        const std::vector<int32_t>& tokens,
        const std::vector<int32_t>& positions,
        const std::vector<int32_t>& seq_ids,
        const std::vector<int32_t>& sample_rows,
        const std::vector<int32_t>& state_slots,
        const std::vector<int32_t>& block_table_host,
        int n_batch_seqs,
        std::vector<Qwen4SlotState>& slots,
        std::vector<float>* logits_out,
        const std::vector<int32_t>* embed_rows = nullptr,
        const std::vector<float>* embed_data = nullptr);

    int32_t max_positions() const { return model_.cfg.max_positions; }
    bool has_mtp() const { return model_.has_mtp; }

    // DFlash2 tap capture: stores the attention-input ("block-input") tensor
    // of each layer listed in `tap_layers` for every ForwardBatch row, in a
    // [n_taps, max_tokens, hidden] device buffer. Layer ids must be ascending
    // and unique. Disables capture when `tap_layers` is empty.
    core::Status EnableTapCapture(const std::vector<int32_t>& tap_layers);
    const DeviceBuffer* tap_buffer() const { return ws_.empty() ? nullptr : ws_[0].taps.get(); }
    int32_t tap_count() const { return tap_count_; }
    int32_t tap_max_rows() const { return max_tokens_; }
    // Draft-model helpers: target embedding lookup for `token_ids` and the
    // target LM head over `rows` hidden rows.
    core::Status EmbedIds(const DeviceBuffer& token_ids, int n_tokens, DeviceBuffer* out);
    core::Status OutputLogits(int rows, const DeviceBuffer& x, DeviceBuffer* logits);

    // One MTP draft step: given the target's 4-stream residual R at position
    // `pos` (row `row_in_h` of the last ForwardBatch hidden buffer) and the
    // token at `pos + 1`, writes the MTP layer KV at `pos` and returns the
    // draft logits for the token at `pos + 2`. `block_table_host` is the
    // sequence block table used for the MTP layer's own KV cache.
    core::Status MtpDraft(int32_t token, int32_t pos, int32_t state_slot,
                          const std::vector<int32_t>& block_table_host,
                          int row_in_h, std::vector<float>* logits_out,
                          bool compute_logits = true);
    // Same, but takes the residual from the MTP layer's own residual buffer
    // left by the previous MtpDraft call (chained drafts).
    core::Status MtpDraftChain(int32_t token, int32_t pos, int32_t state_slot,
                               const std::vector<int32_t>& block_table_host,
                               std::vector<float>* logits_out,
                               bool compute_logits = true);
    // Draft using the per-slot saved residual of the sequence's last processed
    // target token (captured by ForwardBatch). `saved_residual` selects the
    // snapshot copy taken by SnapshotSlot instead of the live one.
    core::Status MtpDraftSlot(int32_t token, int32_t pos, int32_t state_slot,
                              const std::vector<int32_t>& block_table_host,
                              bool saved_residual, std::vector<float>* logits_out,
                              bool compute_logits = true);
    // Snapshot/restore all persistent per-slot recurrent state (GDN
    // state/history, QSA indexer state, PLE history) plus the saved target
    // residual. Used to roll back speculative verify windows.
    core::Status SnapshotSlot(int slot);
    core::Status RestoreSlot(int slot);
    // Saves the last ForwardBatch hidden rows (target residual per token) so
    // that batched MTP prompt prefills can read them after w.h is reused.
    core::Status MtpSaveWaveHidden(int m);
    // Batched MTP prompt prefill: consumes `m` target residual rows from the
    // saved wave hidden starting at `wave_row_start` and advances the MTP
    // layer KV/indexer state at `positions[0..m)` using `tokens_next[0..m)`
    // (the prompt tokens at positions + 1). Produces no logits.
    core::Status MtpPrefill(int32_t state_slot, int wave_row_start,
                            const std::vector<int32_t>& tokens_next,
                            const std::vector<int32_t>& positions,
                            const std::vector<int32_t>& block_table_host);

private:
    Qwen4Executor(const Qwen4Model& model, const Qwen4Placement& place, const Qwen4KvCache& kv)
        : model_(model), place_(place), kv_(kv) {}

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
        std::unique_ptr<DeviceBuffer> router_logits, shared_logits, moe_idx;
        // Chunked expert-GEMV buffers (see Qwen4Executor::RunMoe): a long
        // prefill batch is processed in kMoeMaxChunkM-token chunks so no
        // single launch exceeds the ~31M-thread device-lost threshold.
        // moe_chunk_buf[0..4] = {moe_w, sg, gu, act, ye}, sized for
        // ceil(max_tokens/kMoeMaxChunkM)*kMoeMaxChunkM rows; chunk c lives at
        // row offset c*kMoeMaxChunkM and RunMoe builds per-chunk views with
        // ace_buffer_offset (the per-chunk MoE ops index buffers from 0).
        static constexpr int kMoeChunkBufs = 5;
        std::array<std::unique_ptr<DeviceBuffer>, kMoeChunkBufs> moe_chunk_buf;
        // Split-K partial-sum scratch for the quantized MoE expert GEMVs
        // (see core::kMoeScratchFloats). Shared by the gu and down split
        // kernels of one layer; stream order keeps them from overlapping.
        std::unique_ptr<DeviceBuffer> moe_scratch;
        std::unique_ptr<DeviceBuffer> sh_g, sh_u, sh_a, sh_y;
        std::unique_ptr<DeviceBuffer> ple_emb, ple_key, ple_val, ple_gv, ple_gvn;
        std::unique_ptr<DeviceBuffer> ple_rows;  // device-table gather row ids (I32 [M*16])
        std::unique_ptr<DeviceBuffer> scratch, zero_bias, logits, head_in;
        // Element capacity of `scratch` (split-K partials for dense GEMMs).
        int64_t scratch_floats = 0;
        // Int8 activation quantization scratch shared by dense dp4a GEMMs and
        // (later) grouped dp4a expert kernels. q bytes cover the largest K per
        // token (8192); scales/sums cover K/32 blocks per token.
        std::unique_ptr<DeviceBuffer> gemm_xq, gemm_xs, gemm_xsum;
        // Staging pool for host-resident weights that exceed the VRAM budget.
        // A kernel dispatch may read several host-resident weights at once (MoE
        // gate+up; PLE/GDN/QSA each stage four norm/conv tensors), so staging
        // cycles through a small pool instead of one shared scratch buffer.
        // Groups of simultaneously-needed weights are always staged by
        // consecutive WeightBuffer calls, and no dispatch needs more than
        // kWeightStagePool weights, so round-robin keeps them in distinct slots.
        static constexpr int kWeightStagePool = 4;
        std::unique_ptr<DeviceBuffer> weight_pool[kWeightStagePool];
        int weight_stage_idx = 0;
        std::unique_ptr<DeviceBuffer> int_stage;
        // Peer-device expert results for hot/cold merge (main device only).
        std::unique_ptr<DeviceBuffer> ye_other;
        // Persistent per-slot recurrent state (slot * stride layout).
        std::vector<std::unique_ptr<DeviceBuffer>> gdn_state;  // 30 layers
        std::vector<std::unique_ptr<DeviceBuffer>> gdn_hist;   // 30 layers
        std::vector<std::unique_ptr<DeviceBuffer>> idx_state;  // QSA layers (+MTP)
        std::unique_ptr<DeviceBuffer> ple_hist;
        // MTP scratch: residual copy, flat norm, embedding norm, embedding
        // projection, stream-gather/GEMM buffers, gather indices, wave hidden
        // save for prompt prefill, and the layer's own residual (kept across
        // chained draft steps). Sized for up to max_tokens rows.
        std::unique_ptr<DeviceBuffer> mtp_r, mtp_hn, mtp_en, mtp_e2, mtp_h2;
        std::unique_ptr<DeviceBuffer> mtp_h2a, mtp_gx, mtp_gidx, mtp_hsave;
        std::unique_ptr<DeviceBuffer> mtp_out;
        // Speculative decoding: per-slot target residual of the last processed
        // token, snapshot copy, and single-slot recurrent state backups.
        std::unique_ptr<DeviceBuffer> slot_resid, slot_resid_save;
        std::vector<std::unique_ptr<DeviceBuffer>> bak_gdn_state;
        std::vector<std::unique_ptr<DeviceBuffer>> bak_gdn_hist;
        std::vector<std::unique_ptr<DeviceBuffer>> bak_idx_state;
        std::unique_ptr<DeviceBuffer> bak_ple_hist;
        // DFlash2 tap capture buffer: [n_taps, max_tokens, hidden] F32.
        std::unique_ptr<DeviceBuffer> taps;
        // Multimodal support: per-slot M-RoPE table [max_seqs][max_positions][3]
        // and per-token table base offsets (I32 [max_tokens], <0 disables).
        std::unique_ptr<DeviceBuffer> mrope_table, mrope_base;
        // Per-token embedding overrides for image tokens (I32 [max_tokens]
        // row indices, F32 [max_tokens][hidden] override rows).
        std::unique_ptr<DeviceBuffer> embed_rows, embed_override;
    };

    const Qwen4Model& model_;
    Qwen4Placement place_;
    const Qwen4KvCache& kv_;
    int max_tokens_ = 0;
    int max_seqs_ = 0;
    int max_logit_rows_ = 0;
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
    std::vector<Workspace> ws_;
    int main_device_ = 0;
    int cold_device_ = 0;
    // Device index hosting PLE weights, workspace, table gather and state.
    int ple_dev_ = 0;

    const AceDeviceRef& Dev(int d) const { return *place_.devices[static_cast<size_t>(d)]; }
    core::Status Alloc(int dev, size_t bytes, std::unique_ptr<DeviceBuffer>* out);

    // Resolves the device buffer holding `w`'s quantized rows on device `dev`.
    // Resident weights are returned directly; host-resident ones are staged into
    // a per-device scratch buffer (uploaded once per call site) and that buffer
    // is returned instead.
    core::Status WeightBuffer(int dev, const Q4Tensor& w, const DeviceBuffer** out);
    // Uploads a small host int32 list into a per-device staging buffer.
    core::Status StagedInt32(int dev, const std::vector<int32_t>& values,
                             const DeviceBuffer** out);
    // Activation-quantization cache key for consecutive int8-dp4a GEMMs that
    // read the same input buffer on the same device.
    bool xq_valid_ = false;
    int xq_dev_ = -1;
    int xq_m_ = 0;
    int xq_k_ = 0;
    core::BufferHandle xq_x_ = nullptr;
    core::Status RunGemm(int m, int n, int k, const Q4Tensor& w,
                         const DeviceBuffer& x, DeviceBuffer* y);
    core::Status RunEmbed(int m, const DeviceBuffer& tokens, DeviceBuffer* out);
    core::Status CallOp(int dev, core::OpCode op, const void* args);
    core::Status PreparePleEmbeddings(const std::vector<int32_t>& tokens,
                                      const std::vector<int32_t>& state_slots,
                                      std::vector<Qwen4SlotState>& slots);
    core::Status RunHcSub(int m, const Q4Tensor& norm, const Q4Tensor& down,
                          const Q4Tensor& inject, const Q4Tensor& up,
                          DeviceBuffer* x_out, bool norm_done = false);
    core::Status RunHcInject(int m, DeviceBuffer* h, const DeviceBuffer& y,
                             const Q4Tensor* fuse_norm = nullptr,
                             DeviceBuffer* fuse_hn = nullptr);
    core::Status RunGdn(int gdn_ord, int m, int n_batch_seqs);
    core::Status RunQsa(int qsa_ord, int m, int n_batch_seqs);
    core::Status RunMoe(int m, const Q4Layer& lw);
    core::Status RunPle(int m, int n_batch_seqs, const Q4Layer& lw);
    core::Status RunMtpStep(int32_t token, int32_t pos, int32_t state_slot,
                            const std::vector<int32_t>& block_table_host,
                            const DeviceBuffer* r_row, bool compute_logits,
                            std::vector<float>* logits_out);
    // Runs the single MTP transformer layer (QSA + MoE) on ws_[0].h rows
    // [0, m) with the metadata already uploaded by the caller.
    core::Status RunMtpLayer(int m, int n_batch_seqs, const Q4Layer& lw);
    int mtp_qsa_ord_ = -1;
    std::vector<int32_t> tap_layers_;
    std::vector<int32_t> layer_tap_slot_;
    int tap_count_ = 0;
    std::vector<uint8_t> slot_has_mrope_;
    bool wave_use_mrope_ = false;
    core::Status RunWave(int m, const std::vector<int32_t>& tokens,
                         const std::vector<int32_t>& positions,
                         const std::vector<int32_t>& seq_ids_wave,
                         const std::vector<int32_t>& token_locals,
                         const std::vector<int32_t>& state_slots,
                         int n_batch_seqs,
                         const std::vector<int32_t>& seq_state_slots,
                         const std::vector<int32_t>& seq_tok_start,
                         const std::vector<int32_t>& seq_tok_count,
                         const std::vector<int32_t>& sample_rows_wave,
                         std::vector<Qwen4SlotState>& slots,
                         const std::vector<int32_t>& embed_rows,
                         const std::vector<float>& embed_override,
                         int embed_row_count);
};

}  // namespace agserve::runtime
