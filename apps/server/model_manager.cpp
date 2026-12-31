#include "model_manager.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>

#include "util.h"

namespace agserve::server {

using agserve::core::Status;
using agserve::core::StatusCode;
using agserve::runtime::Engine;
using agserve::runtime::EngineModelInfo;
using agserve::runtime::EngineOptions;
using agserve::runtime::GenerationConfig;
using agserve::runtime::GenerateRequest;
using agserve::runtime::TokenEvent;

// ---------------------------------------------------------------------------
// GenerationTask
// ---------------------------------------------------------------------------

bool GenerationTask::WaitNext(TokenChunk* out) {
    std::unique_lock<std::mutex> lock(mu);
    cv.wait(lock, [this]() { return !events.empty() || done || failed; });
    if (!events.empty()) {
        *out = std::move(events.front());
        events.pop_front();
        return true;
    }
    return false;
}

void GenerationTask::MarkFailed(const std::string& message) {
    {
        std::lock_guard<std::mutex> lock(mu);
        if (done) return;
        failed = true;
        error = message;
        done = true;
    }
    cv.notify_all();
}

void GenerationTask::MarkCancelled() {
    {
        std::lock_guard<std::mutex> lock(mu);
        if (done) return;
        cancelled = true;
        done = true;
    }
    cv.notify_all();
}

// ---------------------------------------------------------------------------
// LoadedModel
// ---------------------------------------------------------------------------

LoadedModel::LoadedModel(std::string id, std::string path, EngineOptions opts,
                         std::unique_ptr<Engine> engine)
    : id_(std::move(id)), path_(std::move(path)), opts_(std::move(opts)),
      engine_(std::move(engine)) {
    worker_ = std::thread([this]() { WorkerMain(); });
}

LoadedModel::~LoadedModel() {
    stop_.store(true);
    queue_cv_.notify_all();
    if (worker_.joinable()) worker_.join();
    engine_.reset();
}

EngineModelInfo LoadedModel::Info() const { return engine_->Info(); }

int32_t LoadedModel::CountTokens(const std::string& text) const {
    return engine_->CountTokens(text);
}

std::shared_ptr<GenerationTask> LoadedModel::Submit(
    const std::string& prompt, const GenerationParams& params,
    const std::vector<std::vector<uint8_t>>& images) {
    auto task = std::make_shared<GenerationTask>();
    task->prompt = prompt;
    task->params = params;
    task->images = images;
    if (stop_.load()) {
        task->MarkFailed("model is shutting down");
        return task;
    }
    {
        std::lock_guard<std::mutex> lock(queue_mu_);
        incoming_.push_back(task);
    }
    queue_cv_.notify_one();
    return task;
}

void LoadedModel::Cancel(const std::shared_ptr<GenerationTask>& task) {
    if (!task) return;
    task->cancel_requested.store(true);
    uint64_t eid = task->engine_request_id.load();
    if (eid != 0) engine_->Cancel(eid);
}

void LoadedModel::OnEngineEvent(const std::shared_ptr<GenerationTask>& task, const TokenEvent& ev) {
    if (ev.finished) {
        bool notify = false;
        {
            std::lock_guard<std::mutex> lock(task->mu);
            if (!task->done) {
                TokenChunk chunk;
                chunk.text = ev.text;
                chunk.token_id = ev.token_id;
                chunk.finished = true;
                chunk.stats = ev.stats;
                task->events.push_back(std::move(chunk));
                task->done = true;
                notify = true;
            }
        }
        active_tasks_.erase(ev.request_id);
        if (notify) task->cv.notify_all();
        return;
    }
    if (ev.text.empty()) return;
    {
        std::lock_guard<std::mutex> lock(task->mu);
        if (task->done || task->failed) return;
        TokenChunk chunk;
        chunk.text = ev.text;
        chunk.token_id = ev.token_id;
        chunk.finished = false;
        task->events.push_back(std::move(chunk));
        ++task->emitted_chunks;
    }
    task->cv.notify_one();
}

void LoadedModel::FailAllOutstanding(const std::string& message) {
    for (auto& kv : active_tasks_) kv.second->MarkFailed(message);
    active_tasks_.clear();
}

void LoadedModel::WorkerMain() {
    std::deque<std::shared_ptr<GenerationTask>> batch;
    auto submit_batch = [&]() -> bool {
        bool any = false;
        for (auto& task : batch) {
            if (task->cancel_requested.load()) {
                task->MarkCancelled();
                continue;
            }
            GenerationConfig cfg;
            cfg.max_new_tokens = std::max(1, task->params.max_tokens);
            cfg.temperature = task->params.temperature;
            cfg.top_p = task->params.top_p;
            cfg.top_k = task->params.top_k;
            cfg.seed = task->params.seed;
            GenerateRequest req;
            req.prompt = task->prompt;
            req.images = task->images;
            uint64_t eid = engine_->Submit(
                req, cfg,
                [this, task](const TokenEvent& ev) { OnEngineEvent(task, ev); });
            task->engine_request_id.store(eid);
            active_tasks_[eid] = task;
            if (task->cancel_requested.load()) engine_->Cancel(eid);
            any = true;
        }
        batch.clear();
        return any;
    };

    while (!stop_.load()) {
        {
            std::unique_lock<std::mutex> lock(queue_mu_);
            queue_cv_.wait(lock, [this]() { return stop_.load() || !incoming_.empty(); });
            if (stop_.load()) break;
            batch.swap(incoming_);
        }
        submit_batch();
        while (!stop_.load() && engine_->HasPending()) {
            // Pick up requests that arrived between steps so they join the next
            // scheduler step (continuous batching).
            {
                std::lock_guard<std::mutex> lock(queue_mu_);
                if (!incoming_.empty()) incoming_.swap(batch);
            }
            if (!batch.empty()) submit_batch();
            Status st = engine_->Step();
            if (!st.ok()) {
                std::string msg = st.ToString();
                std::vector<std::shared_ptr<GenerationTask>> outstanding;
                outstanding.reserve(active_tasks_.size());
                for (auto& kv : active_tasks_) outstanding.push_back(kv.second);
                for (auto& t : outstanding) t->MarkFailed(msg);
                for (auto& kv : active_tasks_) engine_->Cancel(kv.first);
                int guard = 0;
                while (engine_->HasPending() && guard++ < 256) {
                    (void)engine_->Step();
                }
                active_tasks_.clear();
                if (engine_->HasPending()) {
                    // Drain attempts failed: reject further work on this model.
                    std::lock_guard<std::mutex> lock(queue_mu_);
                    for (auto& t : incoming_) t->MarkFailed("engine stalled after error: " + msg);
                    incoming_.clear();
                    stop_.store(true);
                    break;
                }
            }
        }
        if (!active_tasks_.empty()) {
            FailAllOutstanding(stop_.load() ? "server is shutting down" : "generation aborted");
        }
    }
    {
        std::lock_guard<std::mutex> lock(queue_mu_);
        for (auto& t : incoming_) t->MarkFailed("server is shutting down");
        incoming_.clear();
    }
    FailAllOutstanding("server is shutting down");
}

// ---------------------------------------------------------------------------
// ModelManager
// ---------------------------------------------------------------------------

ModelManager::ModelManager(const EngineOptions& base_options, std::vector<std::string> model_dirs)
    : base_(base_options), model_dirs_(std::move(model_dirs)) {
    // Drop empty or duplicate directories.
    std::vector<std::string> cleaned;
    for (auto& d : model_dirs_) {
        if (d.empty()) continue;
        if (std::find(cleaned.begin(), cleaned.end(), d) != cleaned.end()) continue;
        cleaned.push_back(d);
    }
    model_dirs_ = std::move(cleaned);
}

Status ModelManager::LoadModel(const std::string& id_in, const std::string& path_in,
                               const ModelLoadOverrides& overrides) {
    std::lock_guard<std::mutex> load_lock(load_mu_);
    std::string path = TrimAscii(path_in);
    if (path.empty()) return Status::Error(StatusCode::kInvalidArgument, "model path is required");
    if (!FileExists(path)) {
        bool found = false;
        for (const auto& dir : model_dirs_) {
            if (!DirExists(dir)) continue;
            std::string cand = JoinPath(dir, path);
            if (FileExists(cand)) {
                path = cand;
                found = true;
                break;
            }
            cand = JoinPath(dir, path + ".gguf");
            if (FileExists(cand)) {
                path = cand;
                found = true;
                break;
            }
        }
        if (!found) {
            return Status::Error(StatusCode::kNotFound, "model file not found: " + path_in);
        }
    }
    std::string id = TrimAscii(id_in);
    if (id.empty()) id = StemNoExt(path);
    if (id.empty()) id = "model";
    for (char c : id) {
        if (c == '/' || c == '\\' || c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            return Status::Error(StatusCode::kInvalidArgument, "invalid model id: " + id);
        }
    }
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (models_.count(id) != 0) {
            return Status::Error(StatusCode::kInvalidArgument, "model id already loaded: " + id);
        }
    }
    EngineOptions opts = base_;
    opts.model_path = path;
    if (!overrides.devices.empty()) opts.devices = overrides.devices;
    if (!overrides.placement.empty()) opts.placement = overrides.placement;
    if (!overrides.ple_device.empty()) opts.ple_device = overrides.ple_device;
    if (!overrides.cold_device.empty()) opts.cold_device = overrides.cold_device;
    if (overrides.context_length > 0) opts.context_length = overrides.context_length;
    if (overrides.kv_block_size > 0) opts.kv_block_size = overrides.kv_block_size;
    if (overrides.kv_blocks > 0) opts.kv_blocks = overrides.kv_blocks;
    if (overrides.max_sequences > 0) opts.max_sequences = overrides.max_sequences;
    if (overrides.max_batch_tokens > 0) opts.max_batch_tokens = overrides.max_batch_tokens;
    if (!overrides.vision_mmproj.empty()) opts.vision_mmproj = overrides.vision_mmproj;
    if (!overrides.draft.empty()) opts.draft = overrides.draft;
    if (!overrides.dflash2_pack.empty()) opts.dflash2_pack = overrides.dflash2_pack;
    if (overrides.spec_tokens >= 0) opts.spec_tokens = overrides.spec_tokens;
    if (overrides.draft_conf >= 0.0f) opts.dflash_conf = overrides.draft_conf;
    // Default-on Qwen4 auxiliary components: when the caller did not configure
    // them, pick up mmproj*.gguf and dflash2/*.pack sitting next to the model
    // file. Set AGSERVE_NO_AUTO_AUX=1 to disable discovery.
    if (std::getenv("AGSERVE_NO_AUTO_AUX") == nullptr) {
        namespace fs = std::filesystem;
        std::error_code ec;
        const fs::path model_path(path);
        const fs::path dir = model_path.parent_path();
        if (opts.vision_mmproj.empty() && !dir.empty()) {
            std::string preferred = JoinPath(dir.string(), "mmproj-BF16.gguf");
            if (FileExists(preferred)) {
                opts.vision_mmproj = preferred;
            } else {
                std::vector<std::string> cands;
                for (const auto& ent : fs::directory_iterator(dir, ec)) {
                    if (ec) break;
                    if (!ent.is_regular_file(ec)) continue;
                    std::string name = ent.path().filename().string();
                    if (name.rfind("mmproj", 0) == 0 && EndsWith(name, ".gguf")) {
                        cands.push_back(ent.path().string());
                    }
                }
                std::sort(cands.begin(), cands.end());
                if (!cands.empty()) opts.vision_mmproj = cands.front();
            }
        }
        const bool draft_unset = overrides.draft.empty() && overrides.dflash2_pack.empty() &&
                                 overrides.spec_tokens < 0;
        if (draft_unset && opts.dflash2_pack.empty() && !dir.empty()) {
            const fs::path ddir = dir / "dflash2";
            std::vector<std::string> packs;
            if (fs::is_directory(ddir, ec)) {
                for (const auto& ent : fs::directory_iterator(ddir, ec)) {
                    if (ec) break;
                    if (!ent.is_regular_file(ec)) continue;
                    if (EndsWith(ent.path().string(), ".pack")) {
                        packs.push_back(ent.path().string());
                    }
                }
            }
            std::sort(packs.begin(), packs.end());
            if (!packs.empty()) {
                opts.dflash2_pack = packs.front();
                opts.draft = "dflash2";
                if (opts.spec_tokens <= 0) opts.spec_tokens = 6;
            }
        }
    }
    if (opts.draft.empty()) opts.draft = "mtp";
    if (opts.draft != "mtp" && opts.draft != "dflash2") {
        return Status::Error(StatusCode::kInvalidArgument,
                             "invalid draft mode: " + opts.draft +
                                 " (expected mtp or dflash2)");
    }
    if (opts.spec_tokens < 0 || opts.spec_tokens > 31) {
        return Status::Error(StatusCode::kInvalidArgument,
                             "spec_tokens must be between 0 and 31");
    }
    if (opts.dflash_conf < 0.0f || opts.dflash_conf > 1.0f) {
        return Status::Error(StatusCode::kInvalidArgument,
                             "draft_conf must be between 0.0 and 1.0");
    }
    if (opts.draft == "dflash2") {
        if (opts.dflash2_pack.empty()) {
            return Status::Error(StatusCode::kInvalidArgument,
                                 "dflash2 drafting requires dflash2_pack");
        }
        if (opts.spec_tokens == 0) opts.spec_tokens = 6;
    }

    auto engine_res = Engine::Create(opts);
    if (!engine_res.ok()) return engine_res.status();
    std::shared_ptr<LoadedModel> model;
    model.reset(new LoadedModel(id, path, opts, std::move(engine_res.value())));
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (models_.count(id) != 0) {
            return Status::Error(StatusCode::kInvalidArgument, "model id already loaded: " + id);
        }
        models_[id] = model;
        if (default_id_.empty()) default_id_ = id;
    }
    return Status::Ok();
}

Status ModelManager::UnloadModel(const std::string& id) {
    std::shared_ptr<LoadedModel> victim;
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = models_.find(id);
        if (it == models_.end()) {
            return Status::Error(StatusCode::kNotFound, "model not loaded: " + id);
        }
        if (id == default_id_) {
            return Status::Error(StatusCode::kFailedPrecondition,
                                 "cannot unload the default model: " + id);
        }
        victim = it->second;
        models_.erase(it);
    }
    victim.reset();
    return Status::Ok();
}

Status ModelManager::SetDefault(const std::string& id) {
    std::lock_guard<std::mutex> lock(mu_);
    if (models_.count(id) == 0) {
        return Status::Error(StatusCode::kNotFound, "model not loaded: " + id);
    }
    default_id_ = id;
    return Status::Ok();
}

std::shared_ptr<LoadedModel> ModelManager::Find(const std::string& id) const {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = models_.find(id);
    if (it == models_.end()) return nullptr;
    return it->second;
}

Status ModelManager::Resolve(const std::string& requested_in,
                             std::shared_ptr<LoadedModel>* out) {
    std::string requested = TrimAscii(requested_in);
    std::string lowered = ToLowerAscii(requested);
    if (requested.empty() || lowered == "default" || lowered == "auto") {
        std::lock_guard<std::mutex> lock(mu_);
        if (default_id_.empty()) {
            return Status::Error(StatusCode::kNotFound, "no model is loaded");
        }
        auto it = models_.find(default_id_);
        if (it == models_.end()) {
            return Status::Error(StatusCode::kNotFound, "default model is not loaded");
        }
        *out = it->second;
        return Status::Ok();
    }
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = models_.find(requested);
        if (it != models_.end()) {
            *out = it->second;
            return Status::Ok();
        }
    }
    std::string path;
    std::string id;
    if (FileExists(requested)) {
        path = requested;
        id = StemNoExt(requested);
    } else {
        for (const auto& dir : model_dirs_) {
            if (!DirExists(dir)) continue;
            std::string cand = JoinPath(dir, requested);
            if (!EndsWith(cand, ".gguf")) cand += ".gguf";
            if (FileExists(cand)) {
                path = cand;
                id = StemNoExt(cand);
                break;
            }
        }
    }
    if (path.empty()) {
        return Status::Error(StatusCode::kNotFound, "model '" + requested + "' not found");
    }
    Status st = LoadModel(id, path, {});
    if (!st.ok()) return st;
    std::lock_guard<std::mutex> lock(mu_);
    auto it = models_.find(id);
    if (it == models_.end()) {
        return Status::Error(StatusCode::kInternal, "model unavailable after load");
    }
    *out = it->second;
    return Status::Ok();
}

std::vector<std::shared_ptr<LoadedModel>> ModelManager::List() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<std::shared_ptr<LoadedModel>> out;
    out.reserve(models_.size());
    for (const auto& kv : models_) out.push_back(kv.second);
    return out;
}

std::string ModelManager::DefaultId() const {
    std::lock_guard<std::mutex> lock(mu_);
    return default_id_;
}

std::vector<DiscoveredModel> ModelManager::Discovered() const {
    std::vector<DiscoveredModel> out;
    std::map<std::string, bool> loaded;
    {
        std::lock_guard<std::mutex> lock(mu_);
        for (const auto& kv : models_) loaded[kv.first] = true;
    }
    std::map<std::string, bool> seen;
    for (const auto& dir : model_dirs_) {
        if (!DirExists(dir)) continue;
        std::vector<std::string> names;
        // Portable directory scan via opendir would need <dirent.h>; use std::filesystem.
        try {
            for (const auto& entry : std::filesystem::directory_iterator(dir)) {
                if (!entry.is_regular_file()) continue;
                if (entry.path().extension() != ".gguf") continue;
                names.push_back(entry.path().string());
            }
        } catch (...) {
            continue;
        }
        std::sort(names.begin(), names.end());
        for (const auto& file : names) {
            std::string id = StemNoExt(file);
            if (seen.count(id)) continue;
            seen[id] = true;
            DiscoveredModel d;
            d.id = id;
            d.path = file;
            d.size = FileSize(file);
            d.loaded = loaded.count(id) != 0;
            out.push_back(std::move(d));
        }
    }
    return out;
}

std::vector<std::string> ModelManager::ModelDirs() const { return model_dirs_; }

}  // namespace agserve::server
