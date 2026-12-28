#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "agserve/core/status.h"

namespace agserve::runtime {

struct EngineOptions {
    std::string model_path;
    // Comma-separated device spec: "auto", "cpu", "cuda:0", "cpu,cuda:0".
    std::string devices = "auto";
    // "single" | "layer" (pipeline layers across devices) | "tensor" (row shards).
    std::string placement = "single";
    int32_t context_length = 0;   // 0 => model default
    int32_t max_batch_tokens = 128;
    int32_t max_sequences = 8;
    int32_t kv_block_size = 16;
    int32_t kv_blocks = 0;        // 0 => auto (256)
    int32_t rope_mode = -1;       // -1 = auto by architecture, 0 = interleaved, 1 = half-split
    bool verbose = false;
};

struct TokenEvent {
    uint64_t request_id = 0;
    int32_t token_id = 0;
    std::string text;
    bool finished = false;
};

using TokenCallback = std::function<void(const TokenEvent&)>;

struct GenerateRequest {
    std::string prompt;
};

struct GenerationConfig {
    int32_t max_new_tokens = 128;
    float temperature = 0.0f;
    float top_p = 0.9f;
    int32_t top_k = 40;
    int32_t seed = 0;
};

struct GenerationStats {
    int32_t prompt_tokens = 0;
    int32_t generated_tokens = 0;
    double prefill_seconds = 0.0;
    double decode_seconds = 0.0;
    int32_t finish_reason = 0;  // 0 = length, 1 = eos
};

// LLM inference engine: multi-request continuous batching with paged KV cache,
// multi-model architecture support, and multi-device placement (layer/shard).
class Engine {
public:
    static core::Result<std::unique_ptr<Engine>> Create(const EngineOptions& options);
    ~Engine();

    // Async request API. Submit multiple requests then drive with Step() or
    // RunUntilIdle(); requests are batched together whenever possible.
    uint64_t Submit(const GenerateRequest& request, const GenerationConfig& config,
                    TokenCallback callback = nullptr);
    core::Status Step();
    core::Status RunUntilIdle();
    bool HasPending() const;

    // Synchronous convenience wrapper.
    core::Result<std::string> Generate(const std::string& prompt,
                                       const GenerationConfig& config,
                                       GenerationStats* stats = nullptr);

    std::string Describe() const;
    int32_t ContextLength() const;
    int32_t VocabSize() const;

private:
    struct Impl;
    explicit Engine(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace agserve::runtime
