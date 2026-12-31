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
    // "single" | "layer" (pipeline layers / Qwen4 multi-device) | "tensor" (row shards).
    std::string placement = "single";
    // Qwen4 multi-device roles (device tokens such as "cpu", "hip:0", "cuda:0"
    // that must be part of `devices`). Empty = auto: cold experts on
    // devices[1] when the main device cannot hold the whole model, PLE on the
    // last device (devices[1] for two devices, devices[2] for three).
    std::string ple_device;
    std::string cold_device;
    // Qwen4 hot/cold expert placement: hot experts on devices[0] (CUDA), cold on devices[1] (HIP).
    std::string expert_profile;  // optional STRP v1 ranked (layer, expert) file
    int32_t hot_experts = 0;     // hot experts per layer on main device (0 = auto-fit VRAM)
    // Qwen4 per-device VRAM budget in MiB (device index -> budget). A device
    // with no entry is treated as unlimited. Weights that do not fit stay
    // host-resident and are staged into the kernel in chunks. Empty/0 disables.
    std::vector<size_t> vram_budget_mib;
    // Qwen4: restrict weight loading to the half-open layer range
    // [layer_begin, layer_begin + layer_count). layer_count < 0 means "all".
    int32_t layer_begin = 0;
    int32_t layer_count = -1;
    int32_t context_length = 0;   // 0 => model default
    int32_t max_batch_tokens = 128;
    int32_t max_sequences = 8;
    int32_t kv_block_size = 16;
    int32_t kv_blocks = 0;        // 0 => auto (256)
    int32_t rope_mode = -1;       // -1 = auto by architecture, 0 = interleaved, 1 = half-split
    // Qwen4 MTP speculative decoding: max draft tokens per decode step.
    // 0 disables; greedy requests (temperature <= 0 or top_k == 1) use it.
    int32_t spec_tokens = 0;
    // Drafting mode: "" (auto -> mtp, or dflash2 when the host auto-discovers a
    // pack), "mtp" (Qwen4 MTP block) or "dflash2" (DFlash2 block drafter loaded
    // from dflash2_pack). When dflash2 is selected and spec_tokens is 0 the
    // window defaults to 6.
    std::string draft;
    std::string dflash2_pack;
    float dflash_conf = 0.35f;
    // Qwen4 multimodal: path to the clip vision projector (mmproj GGUF).
    std::string vision_mmproj;
    bool verbose = false;
};

struct GenerateRequest {
    std::string prompt;
    // Optional pre-tokenized prompt. When non-empty it is used verbatim and
    // `prompt` is ignored (benchmarking / protocol-level callers).
    std::vector<int32_t> prompt_tokens;
    // Optional raw encoded picture bytes (PNG/JPEG/...), in prompt order. The
    // prompt must carry one <|image_pad|> placeholder (between vision_start /
    // vision_end tokens) per picture.
    std::vector<std::vector<uint8_t>> images;
};

struct GenerationConfig {
    int32_t max_new_tokens = 128;
    float temperature = 0.0f;
    float top_p = 0.9f;
    int32_t top_k = 40;
    int32_t seed = 0;
};

// Per-request statistics. `finish_reason`: 0 = length limit, 1 = EOS,
// 2 = cancelled, -1 = error (e.g. tokenization failure).
struct GenerationStats {
    int32_t prompt_tokens = 0;
    int32_t generated_tokens = 0;
    double prefill_seconds = 0.0;
    double decode_seconds = 0.0;
    int32_t finish_reason = 0;
};

struct TokenEvent {
    uint64_t request_id = 0;
    int32_t token_id = 0;
    std::string text;
    bool finished = false;
    // Valid when finished == true; describes the whole request.
    GenerationStats stats;
};

using TokenCallback = std::function<void(const TokenEvent&)>;

// Structured description of a loaded engine/model for hosts and monitors.
struct EngineDeviceInfo {
    std::string kind;
    int32_t index = 0;
    std::string name;
    uint64_t total_memory = 0;
};

struct EngineModelInfo {
    std::string arch;
    int32_t n_layers = 0;
    int32_t hidden_size = 0;
    int32_t intermediate_size = 0;
    int32_t n_heads = 0;
    int32_t n_kv_heads = 0;
    int32_t head_dim = 0;
    int32_t vocab_size = 0;
    int32_t context_length = 0;
    std::string placement;  // single | layer_pipeline | tensor_shard
    std::vector<EngineDeviceInfo> devices;
    int32_t kv_blocks = 0;
    int32_t kv_block_size = 0;
    int32_t kv_blocks_used = 0;
    int32_t max_batch_tokens = 0;
    int32_t max_sequences = 0;
    int32_t rope_mode = 0;
    // Runtime inference configuration (Qwen4 MTP/dflash2 speculative decoding
    // and multimodal vision projector), resolved after startup/load options.
    int32_t spec_tokens = 0;
    std::string draft = "mtp";
    std::string dflash2_pack;
    float draft_conf = 0.35f;
    std::string vision_mmproj;
    // Qwen4 multi-device roles resolved at load: device names and whether the
    // experts are split hot (main) / cold (cold_device) or the whole model
    // lives on the main device with PLE on ple_device.
    std::string ple_device;
    std::string cold_device;
    bool hot_cold_experts = false;
    std::vector<std::string> modules;
};

// LLM inference engine: multi-request continuous batching with paged KV cache,
// multi-model architecture support, and multi-device placement (layer/shard).
class Engine {
public:
    static core::Result<std::unique_ptr<Engine>> Create(const EngineOptions& options);
    ~Engine();

    // Async request API. Submit multiple requests then drive with Step() or
    // RunUntilIdle(); requests are batched together whenever possible.
    // Requests are driven from one thread at a time; Cancel() may be called
    // from another thread while the engine is running.
    uint64_t Submit(const GenerateRequest& request, const GenerationConfig& config,
                    TokenCallback callback = nullptr);
    core::Status Step();
    core::Status RunUntilIdle();
    bool HasPending() const;
    // Requests cancellation of an in-flight request; it finishes at the next
    // scheduler step with finish_reason == 2. No-op for unknown ids.
    void Cancel(uint64_t request_id);

    // Moves (and releases) the stored result of a finished request. Returns
    // false if no result is stored for the id.
    bool CollectResult(uint64_t request_id, std::string* text, GenerationStats* stats);

    // Synchronous convenience wrapper.
    core::Result<std::string> Generate(const std::string& prompt,
                                       const GenerationConfig& config,
                                       GenerationStats* stats = nullptr);

    std::string Describe() const;
    EngineModelInfo Info() const;
    // Tokenizes `text` with the model tokenizer. Returns -1 on failure.
    int32_t CountTokens(const std::string& text) const;
    int32_t ContextLength() const;
    int32_t VocabSize() const;

private:
    struct Impl;
    explicit Engine(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace agserve::runtime
