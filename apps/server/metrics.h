#pragma once

#include <atomic>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "json.h"

namespace agserve::server {

struct RequestRecord {
    uint64_t id = 0;
    std::string api;
    std::string model;
    bool stream = false;
    std::string status;  // ok | error | cancelled
    std::string finish_reason;
    std::string error;
    int32_t prompt_tokens = 0;
    int32_t completion_tokens = 0;
    double ttft_ms = 0.0;
    double total_ms = 0.0;
    double tokens_per_second = 0.0;
    int64_t started_ms = 0;
    int64_t finished_ms = 0;
    std::string prompt_preview;
};

struct ActiveRequestInfo {
    uint64_t id = 0;
    std::string api;
    std::string model;
    bool stream = false;
    std::string prompt_preview;
    int64_t started_ms = 0;
    int32_t tokens_so_far = 0;
};

struct ModelCounters {
    uint64_t requests = 0;
    uint64_t failures = 0;
    uint64_t prompt_tokens = 0;
    uint64_t completion_tokens = 0;
    double last_tokens_per_second = 0.0;
    double last_latency_ms = 0.0;
    double avg_latency_ms = 0.0;
    int64_t last_request_ms = 0;
};

struct ModelRuntimeMetric {
    std::string id;
    int32_t kv_used_blocks = 0;
    int32_t kv_total_blocks = 0;
    int32_t active_requests = 0;
};

struct HistoryPoint {
    int64_t t_ms = 0;
    uint64_t requests_completed = 0;
    uint64_t requests_failed = 0;
    uint64_t prompt_tokens = 0;
    uint64_t completion_tokens = 0;
    uint64_t active = 0;
    double ttft_ms_avg = 0.0;
    double tokens_per_second = 0.0;
};

class Metrics {
public:
    struct Totals {
        uint64_t http_requests = 0;
        uint64_t http_errors = 0;
        uint64_t requests_started = 0;
        uint64_t requests_completed = 0;
        uint64_t requests_failed = 0;
        uint64_t requests_cancelled = 0;
        uint64_t prompt_tokens = 0;
        uint64_t completion_tokens = 0;
        double ttft_ms_sum = 0.0;
        uint64_t ttft_samples = 0;
        double latency_ms_sum = 0.0;
        uint64_t latency_samples = 0;
        double busy_seconds = 0.0;
        uint64_t active = 0;
        std::map<std::string, uint64_t> endpoints;
        std::map<std::string, ModelCounters> per_model;
    };

    Metrics();
    ~Metrics();

    void StartSampler();
    void StopSampler();

    int64_t start_ms() const { return start_ms_; }

    void RecordHttp(const std::string& method, const std::string& path, int status);

    uint64_t BeginRequest(const std::string& api, const std::string& model, bool stream,
                          const std::string& prompt_preview);
    void UpdateRequestTokens(uint64_t id, int32_t tokens);
    void FinishRequest(uint64_t id, const RequestRecord& record);

    Totals SnapshotTotals() const;
    Json RequestStatsJson() const;
    Json RecentRequestsJson(size_t limit) const;
    Json ActiveRequestsJson() const;
    Json HistoryJson() const;
    std::vector<std::string> ActiveModels(const std::string& model_id) const;
    int32_t ActiveCountForModel(const std::string& model_id) const;

    std::string Prometheus(const std::vector<ModelRuntimeMetric>& models) const;

    static std::string NormalizePath(const std::string& method, const std::string& path);

private:
    void SamplerLoop();
    void PushHistoryPointLocked();

    mutable std::mutex mu_;
    Totals totals_;
    std::map<uint64_t, ActiveRequestInfo> active_;
    std::deque<RequestRecord> recent_;
    std::deque<HistoryPoint> history_;
    uint64_t next_id_ = 1;
    int64_t start_ms_ = 0;
    std::atomic<bool> sampler_running_{false};
    std::thread sampler_thread_;
};

}  // namespace agserve::server
