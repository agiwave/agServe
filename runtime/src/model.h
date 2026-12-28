#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ace_context.h"
#include "agserve/core/status.h"
#include "agserve/core/types.h"
#include "tokenizer.h"

namespace agserve::runtime {

enum class PlacementMode {
    kSingle,
    kLayerPipeline,
    kTensorShard,
};

PlacementMode ParsePlacementMode(const std::string& s, bool* ok);

struct ModelConfig {
    std::string arch;
    int32_t n_layers = 0;
    int32_t hidden_size = 0;
    int32_t intermediate_size = 0;
    int32_t n_heads = 0;
    int32_t n_kv_heads = 0;
    int32_t head_dim = 0;
    int32_t vocab_size = 0;
    int32_t context_length = 0;
    float rms_eps = 1e-5f;
    float rope_freq_base = 10000.0f;
    int32_t rope_mode = 0;  // 0 = interleaved, 1 = half-split (Qwen2)
    bool tied_embeddings = true;
};

struct ShardBuffer {
    std::unique_ptr<DeviceBuffer> data;
    int device = 0;        // index into selected devices
    int64_t row_begin = 0; // logical output-row offset
    int64_t rows = 0;
};

struct TensorWeight {
    std::string name;
    uint32_t ggml_type = 0;
    core::QuantFormat format = core::QuantFormat::kF32;
    int64_t rows = 0;
    int64_t cols = 0;
    int ndim = 0;
    bool replicated = false;
    std::vector<ShardBuffer> shards;
};

struct BiasWeight {
    bool present = false;
    int64_t rows = 0;
    std::vector<ShardBuffer> shards;
};

struct LayerWeights {
    TensorWeight attn_norm;
    TensorWeight wq;
    TensorWeight wk;
    TensorWeight wv;
    TensorWeight wo;
    BiasWeight bq;
    BiasWeight bk;
    BiasWeight bv;
    BiasWeight bo;
    TensorWeight ffn_norm;
    TensorWeight gate;
    TensorWeight up;
    TensorWeight down;
    BiasWeight b_gate;
    BiasWeight b_up;
    BiasWeight b_down;
    int device = 0;  // for single / layer-pipeline; tensor mode uses all devices
};

class Model {
public:
    ModelConfig config;
    Tokenizer tokenizer;
    TensorWeight token_embd;
    TensorWeight output;
    TensorWeight output_norm;
    std::vector<LayerWeights> layers;

    // Per selected-device helper buffers.
    std::vector<std::unique_ptr<DeviceBuffer>> zero_bias;
    std::vector<std::unique_ptr<DeviceBuffer>> rope_cos;
    std::vector<std::unique_ptr<DeviceBuffer>> rope_sin;

    int32_t max_positions = 0;
    int32_t rope_half_dim = 0;

    static core::Result<std::unique_ptr<Model>> Load(
        const std::string& path, const std::vector<const AceDeviceRef*>& devices,
        PlacementMode placement, int32_t requested_context, bool verbose);

    // Access shard on a given device (first matching shard). Returns nullptr if
    // the tensor has no shard on that device.
    const ShardBuffer* ShardOn(const TensorWeight& t, int device) const;
    const ShardBuffer* BiasOn(const BiasWeight& b, int device) const;
};

}  // namespace agserve::runtime
