#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "agserve/core/op.h"
#include "agserve/core/registry.h"
#include "api_common.h"
#include "util.h"

namespace agserve::server {

namespace {

Json ModulesJson() {
    Json arr = Json::Array();
    for (const auto& info : agserve::core::ModuleRegistry::Instance().DescribeAll()) {
        Json m = Json::Object();
        m.Set("name", info.name);
        m.Set("kind", info.kind);
        Json ops = Json::Array();
        for (auto op : info.ops) ops.Push(agserve::core::OpCodeName(op));
        m.Set("ops", std::move(ops));
        arr.Push(std::move(m));
    }
    return arr;
}

Json DevicesJson(const ApiContext& ctx) {
    struct DevInfo {
        Json json;
        std::vector<std::string> models;
    };
    std::map<std::string, DevInfo> unique;
    for (const auto& m : ctx.models->List()) {
        const auto info = m->Info();
        for (const auto& d : info.devices) {
            std::string key = d.kind + ":" + std::to_string(d.index);
            auto it = unique.find(key);
            if (it == unique.end()) {
                Json dj = Json::Object();
                dj.Set("id", key);
                dj.Set("kind", d.kind);
                dj.Set("index", d.index);
                dj.Set("name", d.name);
                dj.Set("total_memory", d.total_memory);
                dj.Set("total_memory_gb", static_cast<double>(d.total_memory) / (1024.0 * 1024.0 * 1024.0));
                DevInfo di;
                di.json = std::move(dj);
                it = unique.emplace(key, std::move(di)).first;
            }
            it->second.models.push_back(m->id());
        }
    }
    Json arr = Json::Array();
    for (auto& kv : unique) {
        Json models = Json::Array();
        for (const auto& id : kv.second.models) models.Push(id);
        kv.second.json.Set("models", std::move(models));
        arr.Push(std::move(kv.second.json));
    }
    return arr;
}

Json ModelJson(const ApiContext& ctx, const std::shared_ptr<LoadedModel>& model,
               const Metrics::Totals& totals) {
    Json j = Json::Object();
    j.Set("id", model->id());
    j.Set("path", model->path());
    j.Set("default", model->id() == ctx.models->DefaultId());
    j.Set("loaded", true);
    j.Set("status", "ready");
    const auto info = model->Info();
    j.Set("info", EngineInfoToJson(info));
    Json stats = Json::Object();
    auto it = totals.per_model.find(model->id());
    if (it != totals.per_model.end()) {
        const ModelCounters& c = it->second;
        stats.Set("requests", c.requests);
        stats.Set("failures", c.failures);
        stats.Set("prompt_tokens", c.prompt_tokens);
        stats.Set("completion_tokens", c.completion_tokens);
        stats.Set("avg_latency_ms", c.avg_latency_ms);
        stats.Set("last_latency_ms", c.last_latency_ms);
        stats.Set("last_tokens_per_second", c.last_tokens_per_second);
        if (c.last_request_ms > 0) stats.Set("last_request_at", FormatUtcRfc3339(c.last_request_ms));
        else stats.Set("last_request_at", nullptr);
    } else {
        stats.Set("requests", 0);
        stats.Set("failures", 0);
        stats.Set("prompt_tokens", 0);
        stats.Set("completion_tokens", 0);
        stats.Set("avg_latency_ms", 0.0);
        stats.Set("last_latency_ms", 0.0);
        stats.Set("last_tokens_per_second", 0.0);
        stats.Set("last_request_at", nullptr);
    }
    stats.Set("active_requests", ctx.metrics ? ctx.metrics->ActiveCountForModel(model->id()) : 0);
    j.Set("stats", std::move(stats));
    return j;
}

void HandleOverview(ApiContext& ctx, HttpExchange& ex) {
    const Metrics::Totals totals = ctx.metrics->SnapshotTotals();
    Json root = Json::Object();
    Json service = Json::Object();
    service.Set("name", "agServe");
    service.Set("version", ctx.config.version);
    service.Set("host", ctx.config.host);
    service.Set("port", ctx.config.port);
    service.Set("started_at", FormatUtcRfc3339(ctx.start_ms));
    service.Set("uptime_seconds", static_cast<double>(NowMillis() - ctx.start_ms) / 1000.0);
    service.Set("auth_enabled", !ctx.config.api_key.empty());
    service.Set("chat_template", ctx.config.chat_template);
    Json console = Json::Object();
    console.Set("available", !ctx.console_root.empty());
    console.Set("root", ctx.console_root);
    service.Set("console", std::move(console));
    root.Set("service", std::move(service));

    Json http = Json::Object();
    http.Set("requests_total", totals.http_requests);
    http.Set("errors_total", totals.http_errors);
    root.Set("http", std::move(http));

    root.Set("requests", ctx.metrics->RequestStatsJson());

    Json models = Json::Array();
    int32_t kv_blocks = 0;
    int32_t kv_used = 0;
    int32_t kv_block_size = 0;
    const std::string default_id = ctx.models->DefaultId();
    for (const auto& m : ctx.models->List()) {
        models.Push(ModelJson(ctx, m, totals));
        const auto info = m->Info();
        kv_blocks += info.kv_blocks;
        kv_used += info.kv_blocks_used;
        if (info.kv_block_size > 0) kv_block_size = info.kv_block_size;
    }
    root.Set("models", std::move(models));
    if (default_id.empty()) root.Set("default_model", nullptr);
    else root.Set("default_model", default_id);

    Json kv = Json::Object();
    kv.Set("blocks", kv_blocks);
    kv.Set("used", kv_used);
    kv.Set("block_size", kv_block_size);
    kv.Set("utilization", kv_blocks > 0 ? static_cast<double>(kv_used) / kv_blocks : 0.0);
    root.Set("kv_cache", std::move(kv));

    root.Set("devices", DevicesJson(ctx));
    root.Set("modules", ModulesJson());
    root.Set("history", ctx.metrics->HistoryJson());
    ex.SendJson(root.Dump());
}

void HandleModels(ApiContext& ctx, HttpExchange& ex) {
    const Metrics::Totals totals = ctx.metrics->SnapshotTotals();
    Json root = Json::Object();
    Json models = Json::Array();
    for (const auto& m : ctx.models->List()) models.Push(ModelJson(ctx, m, totals));
    root.Set("models", std::move(models));
    std::string default_id = ctx.models->DefaultId();
    if (default_id.empty()) root.Set("default_model", nullptr);
    else root.Set("default_model", default_id);
    Json discovered = Json::Array();
    for (const auto& d : ctx.models->Discovered()) {
        Json j = Json::Object();
        j.Set("id", d.id);
        j.Set("path", d.path);
        j.Set("size", d.size);
        j.Set("loaded", d.loaded);
        discovered.Push(std::move(j));
    }
    root.Set("discovered", std::move(discovered));
    Json dirs = Json::Array();
    for (const auto& dir : ctx.models->ModelDirs()) dirs.Push(dir);
    root.Set("model_dirs", std::move(dirs));
    ex.SendJson(root.Dump());
}

void HandleLoad(ApiContext& ctx, HttpExchange& ex) {
    Json body;
    std::string parse_err;
    if (!Json::Parse(ex.request().body, &body, &parse_err) || !body.is_object()) {
        SendAdminError(ex, 400, "invalid JSON body: " + parse_err, "invalid_json");
        return;
    }
    if (!body.Get("path").is_string() || body.Get("path").AsString().empty()) {
        SendAdminError(ex, 400, "path is required", "invalid_request");
        return;
    }
    ModelLoadOverrides ov;
    ov.devices = body.Get("devices").StringOr(body.Get("device").StringOr(""));
    ov.placement = body.Get("placement").StringOr("");
    ov.ple_device = body.Get("ple_device").StringOr("");
    ov.cold_device = body.Get("cold_device").StringOr("");
    if (body.Get("context").is_number()) ov.context_length = body.Get("context").AsInt32(-1);
    else if (body.Get("context_length").is_number()) {
        ov.context_length = body.Get("context_length").AsInt32(-1);
    }
    if (body.Get("kv_block_size").is_number()) ov.kv_block_size = body.Get("kv_block_size").AsInt32(-1);
    if (body.Get("kv_blocks").is_number()) ov.kv_blocks = body.Get("kv_blocks").AsInt32(-1);
    if (body.Get("max_sequences").is_number()) ov.max_sequences = body.Get("max_sequences").AsInt32(-1);
    if (body.Get("max_batch_tokens").is_number()) {
        ov.max_batch_tokens = body.Get("max_batch_tokens").AsInt32(-1);
    }
    // Per-model Qwen4 inference options: MTP/dflash2 drafting and mmproj.
    ov.vision_mmproj = body.Get("vision_mmproj").StringOr(body.Get("mmproj").StringOr(""));
    ov.draft = body.Get("draft").StringOr("");
    ov.dflash2_pack = body.Get("dflash2_pack").StringOr("");
    if (body.Get("spec").is_number()) ov.spec_tokens = body.Get("spec").AsInt32(-1);
    else if (body.Get("spec_tokens").is_number()) {
        ov.spec_tokens = body.Get("spec_tokens").AsInt32(-1);
    }
    if (body.Get("draft_conf").is_number()) {
        ov.draft_conf = static_cast<float>(body.Get("draft_conf").AsDouble(0.35));
    }
    agserve::core::Status st =
        ctx.models->LoadModel(body.Get("id").StringOr(""), body.Get("path").AsString(), ov);
    if (!st.ok()) {
        int status = 500;
        if (st.code() == agserve::core::StatusCode::kNotFound) status = 404;
        else if (st.code() == agserve::core::StatusCode::kInvalidArgument) status = 400;
        SendAdminError(ex, status, st.message());
        return;
    }
    std::shared_ptr<LoadedModel> model;
    for (const auto& m : ctx.models->List()) {
        if (m->path() == body.Get("path").AsString() ||
            (!body.Get("id").StringOr("").empty() && m->id() == body.Get("id").AsString())) {
            model = m;
            break;
        }
    }
    if (!model) {
        const std::string derived = StemNoExt(body.Get("path").AsString());
        model = ctx.models->Find(body.Get("id").StringOr(derived));
    }
    Json root = Json::Object();
    root.Set("ok", true);
    if (model) root.Set("model", ModelJson(ctx, model, ctx.metrics->SnapshotTotals()));
    ex.SendJson(root.Dump());
}

void HandleUnload(ApiContext& ctx, HttpExchange& ex) {
    Json body;
    std::string parse_err;
    if (!Json::Parse(ex.request().body, &body, &parse_err) || !body.is_object()) {
        SendAdminError(ex, 400, "invalid JSON body: " + parse_err, "invalid_json");
        return;
    }
    std::string id = body.Get("id").StringOr(body.Get("model").StringOr(""));
    if (id.empty()) {
        SendAdminError(ex, 400, "id is required", "invalid_request");
        return;
    }
    auto model = ctx.models->Find(id);
    if (!model) {
        SendAdminError(ex, 404, "model not loaded: " + id, "not_found");
        return;
    }
    bool force = body.Get("force").AsBool(false);
    int32_t active = ctx.metrics ? ctx.metrics->ActiveCountForModel(id) : 0;
    if (active > 0 && !force) {
        SendAdminError(ex, 409,
                       "model has " + std::to_string(active) +
                           " active request(s); pass force=true to cancel them",
                       "model_busy");
        return;
    }
    agserve::core::Status st = ctx.models->UnloadModel(id);
    if (!st.ok()) {
        int status = st.code() == agserve::core::StatusCode::kNotFound ? 404 : 409;
        SendAdminError(ex, status, st.message());
        return;
    }
    Json root = Json::Object();
    root.Set("ok", true);
    root.Set("unloaded", id);
    ex.SendJson(root.Dump());
}

void HandleSetDefault(ApiContext& ctx, HttpExchange& ex) {
    Json body;
    std::string parse_err;
    if (!Json::Parse(ex.request().body, &body, &parse_err) || !body.is_object()) {
        SendAdminError(ex, 400, "invalid JSON body: " + parse_err, "invalid_json");
        return;
    }
    std::string id = body.Get("id").StringOr(body.Get("model").StringOr(""));
    if (id.empty()) {
        SendAdminError(ex, 400, "id is required", "invalid_request");
        return;
    }
    agserve::core::Status st = ctx.models->SetDefault(id);
    if (!st.ok()) {
        SendAdminError(ex, st.code() == agserve::core::StatusCode::kNotFound ? 404 : 400,
                       st.message());
        return;
    }
    Json root = Json::Object();
    root.Set("ok", true);
    root.Set("default_model", id);
    ex.SendJson(root.Dump());
}

void HandleMetrics(ApiContext& ctx, HttpExchange& ex) {
    const Metrics::Totals totals = ctx.metrics->SnapshotTotals();
    Json root = Json::Object();
    root.Set("requests", ctx.metrics->RequestStatsJson());
    Json http = Json::Object();
    http.Set("requests_total", totals.http_requests);
    http.Set("errors_total", totals.http_errors);
    Json endpoints = Json::Array();
    for (const auto& kv : totals.endpoints) {
        Json e = Json::Object();
        size_t sp = kv.first.find(' ');
        e.Set("method", sp == std::string::npos ? "" : kv.first.substr(0, sp));
        e.Set("path", sp == std::string::npos ? kv.first : kv.first.substr(sp + 1));
        e.Set("count", kv.second);
        endpoints.Push(std::move(e));
    }
    http.Set("endpoints", std::move(endpoints));
    root.Set("http", std::move(http));
    Json per_model = Json::Array();
    for (const auto& kv : totals.per_model) {
        Json m = Json::Object();
        m.Set("id", kv.first);
        m.Set("requests", kv.second.requests);
        m.Set("failures", kv.second.failures);
        m.Set("prompt_tokens", kv.second.prompt_tokens);
        m.Set("completion_tokens", kv.second.completion_tokens);
        m.Set("avg_latency_ms", kv.second.avg_latency_ms);
        m.Set("last_latency_ms", kv.second.last_latency_ms);
        m.Set("last_tokens_per_second", kv.second.last_tokens_per_second);
        m.Set("active_requests", ctx.metrics->ActiveCountForModel(kv.first));
        per_model.Push(std::move(m));
    }
    root.Set("per_model", std::move(per_model));
    root.Set("history", ctx.metrics->HistoryJson());
    ex.SendJson(root.Dump());
}

void HandleRequests(ApiContext& ctx, HttpExchange& ex) {
    int limit = 50;
    std::string limit_str = ex.request().QueryParam("limit");
    if (!limit_str.empty()) {
        try {
            limit = std::stoi(limit_str);
        } catch (...) {
            limit = 50;
        }
    }
    limit = std::clamp(limit, 1, 200);
    Json root = Json::Object();
    root.Set("recent", ctx.metrics->RecentRequestsJson(static_cast<size_t>(limit)));
    root.Set("active", ctx.metrics->ActiveRequestsJson());
    ex.SendJson(root.Dump());
}

void HandleDevices(ApiContext& ctx, HttpExchange& ex) {
    Json root = Json::Object();
    root.Set("devices", DevicesJson(ctx));
    ex.SendJson(root.Dump());
}

void HandleModules(ApiContext& ctx, HttpExchange& ex) {
    (void)ctx;
    Json root = Json::Object();
    root.Set("modules", ModulesJson());
    ex.SendJson(root.Dump());
}

void HandleConfig(ApiContext& ctx, HttpExchange& ex) {
    Json root = Json::Object();
    root.Set("service", "agServe");
    root.Set("version", ctx.config.version);
    root.Set("host", ctx.config.host);
    root.Set("port", ctx.config.port);
    root.Set("api_key_required", !ctx.config.api_key.empty());
    root.Set("chat_template", ctx.config.chat_template);
    Json dirs = Json::Array();
    for (const auto& dir : ctx.models->ModelDirs()) dirs.Push(dir);
    root.Set("model_dirs", std::move(dirs));
    root.Set("console_root", ctx.console_root);
    root.Set("console_available", !ctx.console_root.empty());
    root.Set("started_at", FormatUtcRfc3339(ctx.start_ms));
    root.Set("uptime_seconds", static_cast<double>(NowMillis() - ctx.start_ms) / 1000.0);
    root.Set("max_body_bytes", static_cast<int64_t>(ctx.config.max_body_bytes));
    ex.SendJson(root.Dump());
}

void HandleKv(ApiContext& ctx, HttpExchange& ex) {
    Json root = Json::Object();
    Json models = Json::Array();
    int32_t total_blocks = 0;
    int32_t used_blocks = 0;
    for (const auto& m : ctx.models->List()) {
        const auto info = m->Info();
        Json j = Json::Object();
        j.Set("id", m->id());
        j.Set("blocks", info.kv_blocks);
        j.Set("used", info.kv_blocks_used);
        j.Set("block_size", info.kv_block_size);
        j.Set("utilization",
              info.kv_blocks > 0 ? static_cast<double>(info.kv_blocks_used) / info.kv_blocks : 0.0);
        total_blocks += info.kv_blocks;
        used_blocks += info.kv_blocks_used;
        models.Push(std::move(j));
    }
    root.Set("models", std::move(models));
    root.Set("blocks", total_blocks);
    root.Set("used", used_blocks);
    root.Set("utilization",
             total_blocks > 0 ? static_cast<double>(used_blocks) / total_blocks : 0.0);
    ex.SendJson(root.Dump());
}

}  // namespace

void HandleAdmin(ApiContext& ctx, HttpExchange& ex) {
    const HttpRequest& req = ex.request();
    const std::string& path = req.path;
    if (path == "/api/admin/overview") {
        if (req.method != "GET") {
            SendAdminError(ex, 405, "method not allowed");
            return;
        }
        HandleOverview(ctx, ex);
        return;
    }
    if (path == "/api/admin/models") {
        if (req.method != "GET") {
            SendAdminError(ex, 405, "method not allowed");
            return;
        }
        HandleModels(ctx, ex);
        return;
    }
    if (path == "/api/admin/models/load") {
        if (req.method != "POST") {
            SendAdminError(ex, 405, "method not allowed");
            return;
        }
        HandleLoad(ctx, ex);
        return;
    }
    if (path == "/api/admin/models/unload") {
        if (req.method != "POST") {
            SendAdminError(ex, 405, "method not allowed");
            return;
        }
        HandleUnload(ctx, ex);
        return;
    }
    if (path == "/api/admin/models/default") {
        if (req.method != "POST") {
            SendAdminError(ex, 405, "method not allowed");
            return;
        }
        HandleSetDefault(ctx, ex);
        return;
    }
    if (path == "/api/admin/metrics") {
        if (req.method != "GET") {
            SendAdminError(ex, 405, "method not allowed");
            return;
        }
        HandleMetrics(ctx, ex);
        return;
    }
    if (path == "/api/admin/requests") {
        if (req.method != "GET") {
            SendAdminError(ex, 405, "method not allowed");
            return;
        }
        HandleRequests(ctx, ex);
        return;
    }
    if (path == "/api/admin/devices") {
        if (req.method != "GET") {
            SendAdminError(ex, 405, "method not allowed");
            return;
        }
        HandleDevices(ctx, ex);
        return;
    }
    if (path == "/api/admin/modules") {
        if (req.method != "GET") {
            SendAdminError(ex, 405, "method not allowed");
            return;
        }
        HandleModules(ctx, ex);
        return;
    }
    if (path == "/api/admin/config") {
        if (req.method != "GET") {
            SendAdminError(ex, 405, "method not allowed");
            return;
        }
        HandleConfig(ctx, ex);
        return;
    }
    if (path == "/api/admin/kv") {
        if (req.method != "GET") {
            SendAdminError(ex, 405, "method not allowed");
            return;
        }
        HandleKv(ctx, ex);
        return;
    }
    SendAdminError(ex, 404, "unknown admin endpoint: " + path, "not_found");
}

void HandlePrometheus(ApiContext& ctx, HttpExchange& ex) {
    if (ex.request().method != "GET") {
        SendAdminError(ex, 405, "method not allowed");
        return;
    }
    std::vector<ModelRuntimeMetric> models;
    for (const auto& m : ctx.models->List()) {
        const auto info = m->Info();
        ModelRuntimeMetric mm;
        mm.id = m->id();
        mm.kv_used_blocks = info.kv_blocks_used;
        mm.kv_total_blocks = info.kv_blocks;
        mm.active_requests = ctx.metrics ? ctx.metrics->ActiveCountForModel(m->id()) : 0;
        models.push_back(std::move(mm));
    }
    ex.SendText(ctx.metrics->Prometheus(models), "text/plain; version=0.0.4; charset=utf-8", 200);
}

}  // namespace agserve::server
