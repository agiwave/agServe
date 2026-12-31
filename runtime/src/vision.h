#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "ace_context.h"
#include "agserve/core/status.h"
#include "gguf.h"

namespace agserve::runtime {

struct VisionConfig {
    int depth = 27;
    int hidden = 1152;
    int heads = 16;
    int head_dim = 72;
    int ffn = 4304;
    int patch = 16;
    int merge = 2;
    int temporal = 2;
    int pos_grid = 48;
    int out_dim = 2048;
    int merger_in = 4608;
    int merger_hidden = 4608;
    int min_tokens = 8;
    int max_tokens = 1024;
    float eps = 1e-6f;
    float mean[3] = {0.5f, 0.5f, 0.5f};
    float stdv[3] = {0.5f, 0.5f, 0.5f};
    int image_token_id = 248056;
    int vision_start_token_id = 248053;
    int vision_end_token_id = 248054;

    int align() const { return patch * merge; }
    int tokens() const { return max_tokens; }
};

struct VisionImage {
    int gh = 0;  // patch grid rows
    int gw = 0;  // patch grid cols
    std::vector<float> rows;  // [(gh/merge)*(gw/merge), out_dim]

    int tokens() const { return (gh / 2) * (gw / 2); }
};

// Encodes pictures with the Qwen3-VL style vision tower read from an mmproj
// GGUF file (clip / qwen3vl_merger, LayerNorm + tanh GELU + 2D RoPE + global
// attention + 2x2 merger). Weights are uploaded to the device lazily on the
// first picture.
class VisionEncoder {
public:
    static core::Result<std::unique_ptr<VisionEncoder>> Create(const std::string& path,
                                                               const AceDeviceRef& dev);
    ~VisionEncoder();

    const VisionConfig& config() const;
    core::Status EncodeImage(const uint8_t* data, size_t n, VisionImage* out);
    core::Status EncodeFile(const std::string& path, VisionImage* out);

private:
    VisionEncoder() = default;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Builds the per-cell Qwen M-RoPE table [max_positions][3] (t, h, w) for an
// already-expanded prompt token list (each picture is a run of image_token_id
// tokens of length (gh/2)*(gw/2)). Grids are the pictures' patch grids in
// prompt order.
core::Status BuildQwenMropeTable(const std::vector<int32_t>& ids,
                                 const std::vector<std::pair<int32_t, int32_t>>& grids,
                                 int32_t image_token_id, int32_t max_positions,
                                 std::vector<int32_t>* table);

}  // namespace agserve::runtime
