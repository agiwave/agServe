#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "agserve/core/status.h"
#include "agserve/runtime/engine.h"

namespace agserve::server {

struct GenerationParams {
    int32_t max_tokens = 128;
    float temperature = 0.0f;
    float top_p = 0.9f;
    int32_t top_k = 40;
    int32_t seed = 0;
};

struct TokenChunk {
    std::string text;
    int32_t token_id = 0;
    bool finished = false;
    agserve::runtime::GenerationStats stats;
};

// One in-flight generation owned by a model worker. The HTTP handler and the
// model worker exchange tokens through this queue.
struct GenerationTask {
    std::string prompt;
    GenerationParams params;
    std::vector<std::vector<uint8_t>> images;

    std::mutex mu;
    std::condition_variable cv;
    std::deque<TokenChunk> events;
    bool done = false;
    bool failed = false;
    bool cancelled = false;
    std::string error;
    int32_t emitted_chunks = 0;

    std::atomic<bool> cancel_requested{false};
    std::atomic<uint64_t> engine_request_id{0};

    // Blocks until the next event is available. Returns false when the task
    // finished without further events (check failed/cancelled).
    bool WaitNext(TokenChunk* out);
    void MarkFailed(const std::string& message);
    void MarkCancelled();
};

class LoadedModel {
public:
    ~LoadedModel();
    LoadedModel(const LoadedModel&) = delete;
    LoadedModel& operator=(const LoadedModel&) = delete;

    const std::string& id() const { return id_; }
    const std::string& path() const { return path_; }
    agserve::runtime::EngineModelInfo Info() const;
    int32_t CountTokens(const std::string& text) const;

    std::shared_ptr<GenerationTask> Submit(
        const std::string& prompt, const GenerationParams& params,
        const std::vector<std::vector<uint8_t>>& images = {});
    void Cancel(const std::shared_ptr<GenerationTask>& task);

private:
    friend class ModelManager;
    LoadedModel(std::string id, std::string path, agserve::runtime::EngineOptions opts,
                std::unique_ptr<agserve::runtime::Engine> engine);

    void WorkerMain();
    void OnEngineEvent(const std::shared_ptr<GenerationTask>& task,
                       const agserve::runtime::TokenEvent& ev);
    void FailAllOutstanding(const std::string& message);

    std::string id_;
    std::string path_;
    agserve::runtime::EngineOptions opts_;
    std::unique_ptr<agserve::runtime::Engine> engine_;
    std::thread worker_;
    std::atomic<bool> stop_{false};

    std::mutex queue_mu_;
    std::condition_variable queue_cv_;
    std::deque<std::shared_ptr<GenerationTask>> incoming_;
    // Owned by the worker thread: tasks submitted to the engine and not yet finished.
    std::unordered_map<uint64_t, std::shared_ptr<GenerationTask>> active_tasks_;
};

struct ModelLoadOverrides {
    std::string devices;
    std::string placement;
    std::string ple_device;
    std::string cold_device;
    int32_t context_length = -1;
    int32_t kv_block_size = -1;
    int32_t kv_blocks = -1;
    int32_t max_sequences = -1;
    int32_t max_batch_tokens = -1;
    // Per-model Qwen4 inference options (empty/<0 = inherit server defaults).
    std::string vision_mmproj;
    std::string draft;
    std::string dflash2_pack;
    int32_t spec_tokens = -1;
    float draft_conf = -1.0f;
};

struct DiscoveredModel {
    std::string id;
    std::string path;
    int64_t size = 0;
    bool loaded = false;
};

class ModelManager {
public:
    ModelManager(const agserve::runtime::EngineOptions& base_options,
                 std::vector<std::string> model_dirs);

    agserve::core::Status LoadModel(const std::string& id, const std::string& path,
                                    const ModelLoadOverrides& overrides = {});
    agserve::core::Status UnloadModel(const std::string& id);
    agserve::core::Status SetDefault(const std::string& id);

    std::shared_ptr<LoadedModel> Find(const std::string& id) const;
    agserve::core::Status Resolve(const std::string& requested, std::shared_ptr<LoadedModel>* out);
    std::vector<std::shared_ptr<LoadedModel>> List() const;
    std::string DefaultId() const;
    std::vector<DiscoveredModel> Discovered() const;
    std::vector<std::string> ModelDirs() const;

private:
    mutable std::mutex mu_;
    std::mutex load_mu_;
    agserve::runtime::EngineOptions base_;
    std::vector<std::string> model_dirs_;
    std::map<std::string, std::shared_ptr<LoadedModel>> models_;
    std::string default_id_;
};

}  // namespace agserve::server
