#include "metrics.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

#include "util.h"

namespace agserve::server {

namespace {

std::string FormatNumber(double v) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.6g", v);
    return buf;
}

std::string EscapeLabel(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '\\' || c == '"') {
            out.push_back('\\');
            out.push_back(c);
        } else if (c == '\n') {
            out += "\\n";
        } else {
            out.push_back(c);
        }
    }
    return out;
}

bool IsKnownAdminPath(const std::string& p) {
    static const char* kKnown[] = {
        "/api/admin/overview", "/api/admin/models", "/api/admin/models/load",
        "/api/admin/models/unload", "/api/admin/models/default", "/api/admin/metrics",
        "/api/admin/requests", "/api/admin/devices", "/api/admin/modules",
        "/api/admin/config", "/api/admin/kv",
    };
    for (const char* k : kKnown) {
        if (p == k) return true;
    }
    return false;
}

}  // namespace

Metrics::Metrics() : start_ms_(NowMillis()) {}

Metrics::~Metrics() { StopSampler(); }

void Metrics::StartSampler() {
    if (sampler_running_.exchange(true)) return;
    {
        std::lock_guard<std::mutex> lock(mu_);
        PushHistoryPointLocked();
    }
    sampler_thread_ = std::thread([this]() { SamplerLoop(); });
}

void Metrics::StopSampler() {
    if (!sampler_running_.exchange(false)) return;
    if (sampler_thread_.joinable()) sampler_thread_.join();
}

void Metrics::SamplerLoop() {
    while (sampler_running_.load()) {
        for (int i = 0; i < 10 && sampler_running_.load(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        if (!sampler_running_.load()) break;
        std::lock_guard<std::mutex> lock(mu_);
        PushHistoryPointLocked();
    }
}

void Metrics::PushHistoryPointLocked() {
    HistoryPoint p;
    p.t_ms = NowMillis();
    p.requests_completed = totals_.requests_completed;
    p.requests_failed = totals_.requests_failed + totals_.requests_cancelled;
    p.prompt_tokens = totals_.prompt_tokens;
    p.completion_tokens = totals_.completion_tokens;
    p.active = totals_.active;
    p.ttft_ms_avg = totals_.ttft_samples > 0 ? totals_.ttft_ms_sum / totals_.ttft_samples : 0.0;
    p.tokens_per_second = 0.0;
    if (!history_.empty()) {
        const HistoryPoint& prev = history_.back();
        double dt = static_cast<double>(p.t_ms - prev.t_ms) / 1000.0;
        if (dt > 0.05) {
            uint64_t dcomp = p.completion_tokens >= prev.completion_tokens
                                 ? p.completion_tokens - prev.completion_tokens
                                 : 0;
            p.tokens_per_second = static_cast<double>(dcomp) / dt;
        }
    }
    history_.push_back(p);
    const size_t kMaxHistory = 180;
    while (history_.size() > kMaxHistory) history_.pop_front();
}

std::string Metrics::NormalizePath(const std::string& method, const std::string& path) {
    static const char* kExact[] = {
        "/v1/chat/completions", "/v1/completions", "/v1/messages",
        "/v1/messages/count_tokens", "/v1/models", "/v1/embeddings",
        "/api/chat", "/api/generate", "/api/tags", "/api/show", "/api/version", "/api/ps",
        "/metrics", "/health", "/healthz", "/readyz",
    };
    for (const char* k : kExact) {
        if (path == k) return method + " " + path;
    }
    if (StartsWith(path, "/v1/models/")) return method + " /v1/models/:id";
    if (IsKnownAdminPath(path)) return method + " " + path;
    if (StartsWith(path, "/api/admin/")) return method + " /api/admin/*";
    if (StartsWith(path, "/api/")) return method + " /api/*";
    if (StartsWith(path, "/v1/")) return method + " /v1/*";
    if (method == "OPTIONS") return "OPTIONS *";
    return method + " /static";
}

void Metrics::RecordHttp(const std::string& method, const std::string& path, int status) {
    std::lock_guard<std::mutex> lock(mu_);
    ++totals_.http_requests;
    if (status >= 400) ++totals_.http_errors;
    ++totals_.endpoints[NormalizePath(method, path)];
}

uint64_t Metrics::BeginRequest(const std::string& api, const std::string& model, bool stream,
                               const std::string& prompt_preview) {
    std::lock_guard<std::mutex> lock(mu_);
    uint64_t id = next_id_++;
    ActiveRequestInfo info;
    info.id = id;
    info.api = api;
    info.model = model;
    info.stream = stream;
    info.prompt_preview = prompt_preview;
    info.started_ms = NowMillis();
    active_[id] = std::move(info);
    ++totals_.requests_started;
    totals_.active = active_.size();
    return id;
}

void Metrics::UpdateRequestTokens(uint64_t id, int32_t tokens) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = active_.find(id);
    if (it != active_.end()) it->second.tokens_so_far = tokens;
}

void Metrics::FinishRequest(uint64_t id, const RequestRecord& input) {
    RequestRecord rec = input;
    rec.id = id;
    if (rec.finished_ms == 0) rec.finished_ms = NowMillis();
    if (rec.total_ms <= 0.0) rec.total_ms = static_cast<double>(rec.finished_ms - rec.started_ms);

    std::lock_guard<std::mutex> lock(mu_);
    auto ait = active_.find(id);
    if (ait != active_.end()) {
        if (rec.started_ms == 0) rec.started_ms = ait->second.started_ms;
        if (rec.prompt_preview.empty()) rec.prompt_preview = ait->second.prompt_preview;
        active_.erase(ait);
    }
    totals_.active = active_.size();

    ModelCounters& mc = totals_.per_model[rec.model];
    mc.requests++;
    mc.last_latency_ms = rec.total_ms;
    mc.last_request_ms = rec.finished_ms;
    mc.avg_latency_ms += (rec.total_ms - mc.avg_latency_ms) / static_cast<double>(mc.requests);

    if (rec.status == "ok") {
        ++totals_.requests_completed;
        totals_.prompt_tokens += static_cast<uint64_t>(std::max<int32_t>(0, rec.prompt_tokens));
        totals_.completion_tokens +=
            static_cast<uint64_t>(std::max<int32_t>(0, rec.completion_tokens));
        mc.prompt_tokens += static_cast<uint64_t>(std::max<int32_t>(0, rec.prompt_tokens));
        mc.completion_tokens +=
            static_cast<uint64_t>(std::max<int32_t>(0, rec.completion_tokens));
        if (rec.ttft_ms > 0.0) {
            totals_.ttft_ms_sum += rec.ttft_ms;
            ++totals_.ttft_samples;
        }
        totals_.latency_ms_sum += rec.total_ms;
        ++totals_.latency_samples;
        if (rec.completion_tokens > 0 && rec.total_ms > 0.0) {
            totals_.busy_seconds += rec.total_ms / 1000.0;
        }
        mc.last_tokens_per_second = rec.tokens_per_second;
    } else if (rec.status == "cancelled") {
        ++totals_.requests_cancelled;
    } else {
        ++totals_.requests_failed;
        ++mc.failures;
    }

    recent_.push_front(std::move(rec));
    while (recent_.size() > 200) recent_.pop_back();
}

Metrics::Totals Metrics::SnapshotTotals() const {
    std::lock_guard<std::mutex> lock(mu_);
    return totals_;
}

Json Metrics::RequestStatsJson() const {
    std::lock_guard<std::mutex> lock(mu_);
    Json j = Json::Object();
    j.Set("total_started", totals_.requests_started);
    j.Set("completed", totals_.requests_completed);
    j.Set("failed", totals_.requests_failed);
    j.Set("cancelled", totals_.requests_cancelled);
    j.Set("active", totals_.active);
    j.Set("prompt_tokens", totals_.prompt_tokens);
    j.Set("completion_tokens", totals_.completion_tokens);
    j.Set("avg_ttft_ms", totals_.ttft_samples > 0 ? totals_.ttft_ms_sum / totals_.ttft_samples : 0.0);
    j.Set("avg_latency_ms",
          totals_.latency_samples > 0 ? totals_.latency_ms_sum / totals_.latency_samples : 0.0);
    j.Set("tokens_per_second",
          totals_.busy_seconds > 0.0
              ? static_cast<double>(totals_.completion_tokens) / totals_.busy_seconds
              : 0.0);
    return j;
}

Json Metrics::RecentRequestsJson(size_t limit) const {
    std::lock_guard<std::mutex> lock(mu_);
    Json arr = Json::Array();
    size_t n = std::min(limit, recent_.size());
    for (size_t i = 0; i < n; ++i) {
        const RequestRecord& r = recent_[i];
        Json j = Json::Object();
        j.Set("id", r.id);
        j.Set("api", r.api);
        j.Set("model", r.model);
        j.Set("stream", r.stream);
        j.Set("status", r.status);
        j.Set("finish_reason", r.finish_reason);
        j.Set("error", r.error);
        j.Set("prompt_tokens", r.prompt_tokens);
        j.Set("completion_tokens", r.completion_tokens);
        j.Set("ttft_ms", r.ttft_ms);
        j.Set("total_ms", r.total_ms);
        j.Set("tokens_per_second", r.tokens_per_second);
        j.Set("started_at", FormatUtcRfc3339(r.started_ms));
        j.Set("started_ms", r.started_ms);
        j.Set("finished_ms", r.finished_ms);
        j.Set("prompt_preview", r.prompt_preview);
        arr.Push(std::move(j));
    }
    return arr;
}

Json Metrics::ActiveRequestsJson() const {
    std::lock_guard<std::mutex> lock(mu_);
    int64_t now = NowMillis();
    Json arr = Json::Array();
    for (const auto& kv : active_) {
        const ActiveRequestInfo& a = kv.second;
        Json j = Json::Object();
        j.Set("id", a.id);
        j.Set("api", a.api);
        j.Set("model", a.model);
        j.Set("stream", a.stream);
        j.Set("prompt_preview", a.prompt_preview);
        j.Set("started_ms", a.started_ms);
        j.Set("elapsed_ms", static_cast<double>(now - a.started_ms));
        j.Set("tokens_so_far", a.tokens_so_far);
        arr.Push(std::move(j));
    }
    return arr;
}

Json Metrics::HistoryJson() const {
    std::lock_guard<std::mutex> lock(mu_);
    Json arr = Json::Array();
    for (const HistoryPoint& p : history_) {
        Json j = Json::Object();
        j.Set("t", p.t_ms);
        j.Set("requests_completed", p.requests_completed);
        j.Set("requests_failed", p.requests_failed);
        j.Set("prompt_tokens", p.prompt_tokens);
        j.Set("completion_tokens", p.completion_tokens);
        j.Set("active", p.active);
        j.Set("ttft_ms", p.ttft_ms_avg);
        j.Set("tokens_per_second", p.tokens_per_second);
        arr.Push(std::move(j));
    }
    return arr;
}

std::vector<std::string> Metrics::ActiveModels(const std::string& model_id) const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<std::string> out;
    for (const auto& kv : active_) {
        if (kv.second.model == model_id) out.push_back(kv.second.api);
    }
    return out;
}

int32_t Metrics::ActiveCountForModel(const std::string& model_id) const {
    std::lock_guard<std::mutex> lock(mu_);
    int32_t n = 0;
    for (const auto& kv : active_) {
        if (kv.second.model == model_id) ++n;
    }
    return n;
}

std::string Metrics::Prometheus(const std::vector<ModelRuntimeMetric>& models) const {
    Totals t;
    {
        std::lock_guard<std::mutex> lock(mu_);
        t = totals_;
    }
    double uptime = static_cast<double>(NowMillis() - start_ms_) / 1000.0;
    std::string out;
    out.reserve(4096);
    out += "# HELP agserve_uptime_seconds Service uptime in seconds.\n";
    out += "# TYPE agserve_uptime_seconds gauge\n";
    out += "agserve_uptime_seconds " + FormatNumber(uptime) + "\n";
    out += "# HELP agserve_http_requests_total HTTP requests by route.\n";
    out += "# TYPE agserve_http_requests_total counter\n";
    for (const auto& kv : t.endpoints) {
        size_t sp = kv.first.find(' ');
        std::string method = sp == std::string::npos ? "" : kv.first.substr(0, sp);
        std::string path = sp == std::string::npos ? kv.first : kv.first.substr(sp + 1);
        out += "agserve_http_requests_total{method=\"" + EscapeLabel(method) + "\",path=\"" +
               EscapeLabel(path) + "\"} " + std::to_string(kv.second) + "\n";
    }
    out += "# HELP agserve_requests_started_total Inference requests accepted.\n";
    out += "# TYPE agserve_requests_started_total counter\n";
    out += "agserve_requests_started_total " + std::to_string(t.requests_started) + "\n";
    out += "# HELP agserve_requests_completed_total Inference requests finished successfully.\n";
    out += "# TYPE agserve_requests_completed_total counter\n";
    out += "agserve_requests_completed_total " + std::to_string(t.requests_completed) + "\n";
    out += "# HELP agserve_requests_failed_total Inference requests failed.\n";
    out += "# TYPE agserve_requests_failed_total counter\n";
    out += "agserve_requests_failed_total " + std::to_string(t.requests_failed) + "\n";
    out += "# HELP agserve_requests_cancelled_total Inference requests cancelled by the client.\n";
    out += "# TYPE agserve_requests_cancelled_total counter\n";
    out += "agserve_requests_cancelled_total " + std::to_string(t.requests_cancelled) + "\n";
    out += "# HELP agserve_requests_active Inference requests currently in flight.\n";
    out += "# TYPE agserve_requests_active gauge\n";
    out += "agserve_requests_active " + std::to_string(t.active) + "\n";
    out += "# HELP agserve_prompt_tokens_total Prompt tokens processed.\n";
    out += "# TYPE agserve_prompt_tokens_total counter\n";
    out += "agserve_prompt_tokens_total " + std::to_string(t.prompt_tokens) + "\n";
    out += "# HELP agserve_completion_tokens_total Generated tokens.\n";
    out += "# TYPE agserve_completion_tokens_total counter\n";
    out += "agserve_completion_tokens_total " + std::to_string(t.completion_tokens) + "\n";
    out += "# HELP agserve_request_ttft_milliseconds Time to first token.\n";
    out += "# TYPE agserve_request_ttft_milliseconds summary\n";
    out += "agserve_request_ttft_milliseconds_sum " + FormatNumber(t.ttft_ms_sum) + "\n";
    out += "agserve_request_ttft_milliseconds_count " + std::to_string(t.ttft_samples) + "\n";
    out += "# HELP agserve_request_latency_milliseconds End-to-end request latency.\n";
    out += "# TYPE agserve_request_latency_milliseconds summary\n";
    out += "agserve_request_latency_milliseconds_sum " + FormatNumber(t.latency_ms_sum) + "\n";
    out += "agserve_request_latency_milliseconds_count " + std::to_string(t.latency_samples) + "\n";
    out += "# HELP agserve_tokens_per_second Average generated tokens per busy second.\n";
    out += "# TYPE agserve_tokens_per_second gauge\n";
    double tps = t.busy_seconds > 0.0 ? static_cast<double>(t.completion_tokens) / t.busy_seconds : 0.0;
    out += "agserve_tokens_per_second " + FormatNumber(tps) + "\n";

    out += "# HELP agserve_model_requests_total Inference requests per model.\n";
    out += "# TYPE agserve_model_requests_total counter\n";
    for (const auto& kv : t.per_model) {
        out += "agserve_model_requests_total{model=\"" + EscapeLabel(kv.first) + "\"} " +
               std::to_string(kv.second.requests) + "\n";
    }
    out += "# HELP agserve_model_requests_failed_total Failed inference requests per model.\n";
    out += "# TYPE agserve_model_requests_failed_total counter\n";
    for (const auto& kv : t.per_model) {
        out += "agserve_model_requests_failed_total{model=\"" + EscapeLabel(kv.first) + "\"} " +
               std::to_string(kv.second.failures) + "\n";
    }
    out += "# HELP agserve_model_prompt_tokens_total Prompt tokens per model.\n";
    out += "# TYPE agserve_model_prompt_tokens_total counter\n";
    for (const auto& kv : t.per_model) {
        out += "agserve_model_prompt_tokens_total{model=\"" + EscapeLabel(kv.first) + "\"} " +
               std::to_string(kv.second.prompt_tokens) + "\n";
    }
    out += "# HELP agserve_model_completion_tokens_total Generated tokens per model.\n";
    out += "# TYPE agserve_model_completion_tokens_total counter\n";
    for (const auto& kv : t.per_model) {
        out += "agserve_model_completion_tokens_total{model=\"" + EscapeLabel(kv.first) + "\"} " +
               std::to_string(kv.second.completion_tokens) + "\n";
    }
    out += "# HELP agserve_model_kv_blocks_used Paged KV cache blocks in use.\n";
    out += "# TYPE agserve_model_kv_blocks_used gauge\n";
    for (const auto& m : models) {
        out += "agserve_model_kv_blocks_used{model=\"" + EscapeLabel(m.id) + "\"} " +
               std::to_string(m.kv_used_blocks) + "\n";
    }
    out += "# HELP agserve_model_kv_blocks_total Paged KV cache blocks allocated.\n";
    out += "# TYPE agserve_model_kv_blocks_total gauge\n";
    for (const auto& m : models) {
        out += "agserve_model_kv_blocks_total{model=\"" + EscapeLabel(m.id) + "\"} " +
               std::to_string(m.kv_total_blocks) + "\n";
    }
    return out;
}

}  // namespace agserve::server
