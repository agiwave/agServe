#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ace_context.h"
#include "agserve/core/op.h"
#include "agserve/core/status.h"

namespace agserve::runtime {

class Qwen4Executor;

// DFlash2 block drafter for Qwen4: loads a DF2P v1 pack (5-layer GQA draft
// model with grouped dynamic convolutions and a candidate selector), keeps a
// per-sequence ring of context K/V built from target "block-input" taps, and
// drafts a block of tokens after an anchor token.
class Dflash2Drafter {
public:
    static core::Result<std::unique_ptr<Dflash2Drafter>> Create(
        const std::string& pack_path, const AceDeviceRef& dev, Qwen4Executor& exec,
        int max_seqs, float conf_threshold);

    // Target layer ids (pack `taps`) mapped to the layer whose block input is
    // captured: block-input style captures layer target + 1.
    std::vector<int32_t> tap_layers() const;
    int tap_count() const { return static_cast<int>(taps_.size()); }
    int max_drafts() const { return block_ - 1; }
    int block_size() const { return block_; }

    void ResetSlot(int slot);

    // Records context K/V from the target tap buffer for positions
    // [pos0, pos0 + rows). `taps` layout is [n_taps, src_rows, hidden].
    core::Status RecordContext(int slot, const DeviceBuffer& taps, int src_row0, int rows,
                               int pos0);

    // Drafts up to `width` tokens after `anchor` at position s.
    core::Status Draft(int slot, int32_t anchor, int s, int width,
                       std::vector<int32_t>* drafts, std::vector<float>* probs);

    int ctx_len(int slot) const {
        return slot >= 0 && slot < static_cast<int>(slot_ctx_len_.size())
                   ? slot_ctx_len_[static_cast<size_t>(slot)]
                   : 0;
    }

private:
    struct Df2Tensor {
        std::unique_ptr<DeviceBuffer> buf;
        core::QuantFormat fmt = core::QuantFormat::kF32;
        int64_t rows = 0;
        int64_t cols = 0;
    };
    struct LayerW {
        Df2Tensor ln1, ln2, q_norm, k_norm;
        Df2Tensor base_attn, base_mlp;
        Df2Tensor q_proj, k_proj, v_proj, o_proj;
        Df2Tensor gate, up, down;
        Df2Tensor attn_kp, mlp_kp;
    };

    Dflash2Drafter(const AceDeviceRef& dev, Qwen4Executor& exec)
        : dev_(&dev), exec_(exec) {}

    core::Status CallOp(core::OpCode op, const void* args);
    core::Status Alloc(size_t bytes, std::unique_ptr<DeviceBuffer>* out);
    core::Status Gemm(int m, int n, int k, const Df2Tensor& w, const DeviceBuffer& x,
                      DeviceBuffer* y);
    core::Status RmsNorm(const DeviceBuffer& x, const DeviceBuffer& weight, DeviceBuffer* y,
                         int rows, int dim);
    core::Status Conv(const DeviceBuffer& x, const DeviceBuffer& dyn, const Df2Tensor& base,
                      DeviceBuffer* out, int rows, int dim, int dyn_off, int base_off);
    core::Status RoPE(const DeviceBuffer& x, const DeviceBuffer& cos_tab,
                      const DeviceBuffer& sin_tab, int rows, int heads);
    core::Status Add(const DeviceBuffer& a, const DeviceBuffer& b, DeviceBuffer* out, int n);
    core::Status SwiGLU(const DeviceBuffer& gate, const DeviceBuffer& up, DeviceBuffer* out,
                        int n);
    core::Status LoadPack(const std::string& path);
    void DequantCodebookRow(const std::vector<uint8_t>& raw, int token, float* out) const;
    void FillCosSin(const std::vector<int32_t>& positions, std::vector<float>* cosv,
                    std::vector<float>* sinv) const;

    const AceDeviceRef* dev_ = nullptr;
    Qwen4Executor& exec_;

    int hidden_ = 2048;
    int layers_n_ = 5;
    int nh_ = 16;
    int nkv_ = 2;
    int hd_ = 128;
    int inter_ = 6144;
    int window_ = 2048;
    int ring_ = 2048;
    float theta_ = 1e7f;
    float eps_ = 1e-6f;
    int block_ = 8;
    int conv_group_ = 16;
    int conv_kernel_ = 2;
    int mask_token_ = 248077;
    int rank_ = 256;
    int top_k_ = 16;
    int vocab_ = 248320;
    int causal_ = 1;
    std::vector<int32_t> taps_;
    int tap_rows_ = 0;
    float conf_ = 0.35f;

    Df2Tensor fc_, hidden_norm_, norm_, sel_hp_;
    std::vector<LayerW> layers_;
    std::vector<uint8_t> pred_raw_, succ_raw_;
    int codebook_dtype_ = 0;  // 0 = q4_0 rows, 1 = bf16 rows
    int64_t codebook_rows_ = 0;
    int64_t codebook_cols_ = 0;

    std::unique_ptr<DeviceBuffer> zero_bias_, scratch_;
    std::unique_ptr<DeviceBuffer> tokens_d_, positions_d_;
    std::unique_ptr<DeviceBuffer> cos_tab_, sin_tab_;
    // Context chunk buffers (chunks of up to kCtxChunk rows).
    static constexpr int kCtxChunk = 64;
    std::unique_ptr<DeviceBuffer> ctx_pack_, ctx_h_, ctx_hn_, ctx_k_, ctx_kn_, ctx_v_;
    // Draft block buffers (block_ = 8 rows).
    std::unique_ptr<DeviceBuffer> d_h0_, d_h1_, d_x_, d_x2_, d_dyn_, d_q_, d_k_, d_v_;
    std::unique_ptr<DeviceBuffer> d_a_, d_o_, d_tmp_, d_g_, d_u_, d_m_, d_hn_;
    std::unique_ptr<DeviceBuffer> d_logits_, d_hp_;
    std::vector<std::vector<std::unique_ptr<DeviceBuffer>>> ring_k_, ring_v_;
    std::vector<int> slot_ctx_len_;
    int max_seqs_ = 1;
    int64_t scratch_floats_ = 0;
};

}  // namespace agserve::runtime
