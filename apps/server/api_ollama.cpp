#include <algorithm>
#include <string>
#include <vector>

#include "api_common.h"
#include "util.h"

namespace agserve::server {

namespace {

struct OllamaOptions {
    GenerationParams params;
    std::vector<std::string> stop;
    bool stream = true;
};

std::string StripLatest(std::string name) {
    const std::string suffix = ":latest";
    if (EndsWith(name, suffix)) name.resize(name.size() - suffix.size());
    return name;
}

std::string GuessQuantization(const std::string& path) {
    std::string base = ToLowerAscii(BaseName(path));
    size_t pos = base.rfind("-q");
    if (pos == std::string::npos) pos = base.rfind("_q");
    if (pos == std::string::npos) return "unknown";
    std::string q = base.substr(pos + 1);
    size_t dot = q.find('.');
    if (dot != std::string::npos) q.resize(dot);
    for (char& c : q) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return q;
}

void CollectStop(const Json& value, std::vector<std::string>* out) {
    if (value.is_string() && !value.AsString().empty()) {
        out->push_back(value.AsString());
    } else if (value.is_array()) {
        for (const auto& s : value.Elements()) {
            if (s.is_string() && !s.AsString().empty()) out->push_back(s.AsString());
        }
    }
}

void ParseOllamaOptions(const Json& body, OllamaOptions* out) {
    out->stream = body.Get("stream").AsBool(true);
    GenerationParams& p = out->params;
    p.max_tokens = 128;
    p.temperature = 0.0f;
    p.top_p = 0.9f;
    p.top_k = 40;
    p.seed = 0;
    const Json& opt = body.Get("options");
    if (opt.is_object()) {
        if (opt.Get("temperature").is_number()) {
            p.temperature = static_cast<float>(opt.Get("temperature").AsDouble(0.0));
            if (p.temperature < 0.0f) p.temperature = 0.0f;
            if (p.temperature > 5.0f) p.temperature = 5.0f;
        }
        if (opt.Get("top_p").is_number()) {
            p.top_p = static_cast<float>(opt.Get("top_p").AsDouble(0.9));
            if (p.top_p <= 0.0f || p.top_p > 1.0f) p.top_p = 0.9f;
        }
        if (opt.Get("top_k").is_number()) {
            p.top_k = std::max<int32_t>(1, opt.Get("top_k").AsInt32(40));
        }
        if (opt.Get("seed").is_number()) p.seed = opt.Get("seed").AsInt32(0);
        if (opt.Get("num_predict").is_number()) {
            int32_t n = opt.Get("num_predict").AsInt32(128);
            if (n < 0) n = 4096;
            p.max_tokens = std::clamp(n, 1, 8192);
        }
        CollectStop(opt.Get("stop"), &out->stop);
    }
    CollectStop(body.Get("stop"), &out->stop);
}

Json OllamaDetails(const std::string& arch, const std::string& path) {
    Json d = Json::Object();
    d.Set("parent_model", "");
    d.Set("format", "gguf");
    d.Set("family", arch.empty() ? "unknown" : arch);
    Json families = Json::Array();
    families.Push(arch.empty() ? "unknown" : arch);
    d.Set("families", std::move(families));
    d.Set("parameter_size", "unknown");
    d.Set("quantization_level", GuessQuantization(path));
    return d;
}

Json ModelRefJson(const ApiContext& ctx, const std::shared_ptr<LoadedModel>& model) {
    (void)ctx;
    const auto info = model->Info();
    Json j = Json::Object();
    j.Set("name", model->id());
    j.Set("model", model->id());
    j.Set("modified_at", FormatUtcRfc3339(FileMtimeSeconds(model->path())));
    j.Set("size", FileSize(model->path()));
    j.Set("digest", Fnv1aHex64(model->path()));
    j.Set("details", OllamaDetails(info.arch, model->path()));
    return j;
}

bool ResolveOllamaModel(ApiContext& ctx, HttpExchange& ex, const std::string& requested,
                        std::shared_ptr<LoadedModel>* out) {
    std::string name = StripLatest(TrimAscii(requested));
    agserve::core::Status st = ctx.models->Resolve(name, out);
    if (!st.ok()) {
        SendOllamaError(ex, st.code() == agserve::core::StatusCode::kNotFound ? 404 : 500,
                        st.message());
        return false;
    }
    return true;
}

Json OllamaStatsFields(const GenerationOutcome& out) {
    return Json();
}

void FillDoneFields(Json* j, const GenerationOutcome& out) {
    int64_t total_ns = static_cast<int64_t>(out.total_ms * 1e6);
    int64_t prompt_ns = static_cast<int64_t>(out.stats.prefill_seconds * 1e9);
    int64_t eval_ns = static_cast<int64_t>(out.stats.decode_seconds * 1e9);
    j->Set("done", true);
    j->Set("done_reason", out.finish_reason == "length" ? "length" : "stop");
    j->Set("total_duration", total_ns);
    j->Set("load_duration", 0);
    j->Set("prompt_eval_count", std::max<int32_t>(0, out.stats.prompt_tokens));
    j->Set("prompt_eval_duration", prompt_ns);
    j->Set("eval_count", std::max<int32_t>(0, out.stats.generated_tokens));
    j->Set("eval_duration", eval_ns);
}

void HandleTags(ApiContext& ctx, HttpExchange& ex) {
    Json root = Json::Object();
    Json arr = Json::Array();
    std::vector<std::string> loaded_ids;
    for (const auto& m : ctx.models->List()) {
        arr.Push(ModelRefJson(ctx, m));
        loaded_ids.push_back(m->id());
    }
    for (const auto& d : ctx.models->Discovered()) {
        if (std::find(loaded_ids.begin(), loaded_ids.end(), d.id) != loaded_ids.end()) continue;
        Json j = Json::Object();
        j.Set("name", d.id);
        j.Set("model", d.id);
        j.Set("modified_at", FormatUtcRfc3339(FileMtimeSeconds(d.path)));
        j.Set("size", d.size);
        j.Set("digest", Fnv1aHex64(d.path));
        j.Set("details", OllamaDetails("", d.path));
        arr.Push(std::move(j));
    }
    root.Set("models", std::move(arr));
    ex.SendJson(root.Dump());
}

void HandleShow(ApiContext& ctx, HttpExchange& ex) {
    Json body;
    std::string parse_err;
    if (!Json::Parse(ex.request().body, &body, &parse_err) || !body.is_object()) {
        SendOllamaError(ex, 400, "invalid JSON body: " + parse_err);
        return;
    }
    std::string name = body.Get("model").StringOr(body.Get("name").StringOr(""));
    std::shared_ptr<LoadedModel> model;
    if (!ResolveOllamaModel(ctx, ex, name, &model)) return;
    const auto info = model->Info();
    Json root = Json::Object();
    root.Set("modelfile", "# generated by agServe\nFROM " + model->path());
    root.Set("parameters", "");
    root.Set("template", "");
    root.Set("details", OllamaDetails(info.arch, model->path()));
    Json mi = Json::Object();
    mi.Set("general.architecture", info.arch);
    const std::string prefix = info.arch + ".";
    mi.Set(prefix + "block_count", info.n_layers);
    mi.Set(prefix + "embedding_length", info.hidden_size);
    mi.Set(prefix + "feed_forward_length", info.intermediate_size);
    mi.Set(prefix + "attention.head_count", info.n_heads);
    mi.Set(prefix + "attention.head_count_kv", info.n_kv_heads);
    mi.Set(prefix + "context_length", info.context_length);
    mi.Set("agserve.placement", info.placement);
    mi.Set("agserve.vocab_size", info.vocab_size);
    root.Set("model_info", std::move(mi));
    Json caps = Json::Array();
    caps.Push("completion");
    caps.Push("chat");
    root.Set("capabilities", std::move(caps));
    ex.SendJson(root.Dump());
}

void HandleChat(ApiContext& ctx, HttpExchange& ex) {
    Json body;
    std::string parse_err;
    if (!Json::Parse(ex.request().body, &body, &parse_err) || !body.is_object()) {
        SendOllamaError(ex, 400, "invalid JSON body: " + parse_err);
        return;
    }
    std::vector<ChatMessage> messages;
    std::string err;
    if (!ParseOpenAiMessages(body.Get("messages"), &messages, &err)) {
        SendOllamaError(ex, 400, err);
        return;
    }
    std::shared_ptr<LoadedModel> model;
    if (!ResolveOllamaModel(ctx, ex, body.Get("model").StringOr(""), &model)) return;
    const auto info = model->Info();
    std::string prompt;
    if (!FormatChatPrompt(info.arch, messages, ctx.config.chat_template, &prompt, &err)) {
        SendOllamaError(ex, 400, err);
        return;
    }
    OllamaOptions opts;
    ParseOllamaOptions(body, &opts);
    const std::string model_id = model->id();

    RunOptions ro;
    ro.api = "ollama.chat";
    ro.api_model_id = model_id;
    ro.prompt_preview = MakePromptPreview(prompt);
    ro.stop = opts.stop;
    ro.stream = opts.stream;

    if (!opts.stream) {
        GenerationOutcome out = RunGeneration(model, prompt, opts.params, ro, ctx.metrics, &ex);
        if (out.failed) {
            SendOllamaError(ex, 500, "generation failed: " + out.error);
            return;
        }
        Json root = Json::Object();
        root.Set("model", model_id);
        root.Set("created_at", FormatUtcRfc3339(NowMillis()));
        Json msg = Json::Object();
        msg.Set("role", "assistant");
        msg.Set("content", out.text);
        root.Set("message", std::move(msg));
        FillDoneFields(&root, out);
        ex.SendJson(root.Dump());
        return;
    }
    if (!ex.StartStream("application/x-ndjson", 200, {{"Cache-Control", "no-cache"}})) return;
    ro.on_text = [&](const std::string& text) -> bool {
        Json line = Json::Object();
        line.Set("model", model_id);
        line.Set("created_at", FormatUtcRfc3339(NowMillis()));
        Json msg = Json::Object();
        msg.Set("role", "assistant");
        msg.Set("content", text);
        line.Set("message", std::move(msg));
        line.Set("done", false);
        return ex.WriteStream(line.Dump() + "\n");
    };
    GenerationOutcome out = RunGeneration(model, prompt, opts.params, ro, ctx.metrics, &ex);
    if (out.failed) {
        if (!out.client_gone) {
            Json e = Json::Object();
            e.Set("error", "generation failed: " + out.error);
            ex.WriteStream(e.Dump() + "\n");
        }
        ex.EndStream();
        return;
    }
    if (!out.client_gone) {
        Json line = Json::Object();
        line.Set("model", model_id);
        line.Set("created_at", FormatUtcRfc3339(NowMillis()));
        Json msg = Json::Object();
        msg.Set("role", "assistant");
        msg.Set("content", "");
        line.Set("message", std::move(msg));
        FillDoneFields(&line, out);
        ex.WriteStream(line.Dump() + "\n");
    }
    ex.EndStream();
}

void HandleGenerate(ApiContext& ctx, HttpExchange& ex) {
    Json body;
    std::string parse_err;
    if (!Json::Parse(ex.request().body, &body, &parse_err) || !body.is_object()) {
        SendOllamaError(ex, 400, "invalid JSON body: " + parse_err);
        return;
    }
    if (!body.Get("prompt").is_string()) {
        SendOllamaError(ex, 400, "prompt is required");
        return;
    }
    std::string prompt = body.Get("prompt").AsString();
    std::string system = body.Get("system").StringOr("");
    if (!system.empty()) prompt = system + "\n\n" + prompt;
    std::shared_ptr<LoadedModel> model;
    if (!ResolveOllamaModel(ctx, ex, body.Get("model").StringOr(""), &model)) return;
    OllamaOptions opts;
    ParseOllamaOptions(body, &opts);
    const std::string model_id = model->id();

    RunOptions ro;
    ro.api = "ollama.generate";
    ro.api_model_id = model_id;
    ro.prompt_preview = MakePromptPreview(prompt);
    ro.stop = opts.stop;
    ro.stream = opts.stream;

    if (!opts.stream) {
        GenerationOutcome out = RunGeneration(model, prompt, opts.params, ro, ctx.metrics, &ex);
        if (out.failed) {
            SendOllamaError(ex, 500, "generation failed: " + out.error);
            return;
        }
        Json root = Json::Object();
        root.Set("model", model_id);
        root.Set("created_at", FormatUtcRfc3339(NowMillis()));
        root.Set("response", out.text);
        FillDoneFields(&root, out);
        ex.SendJson(root.Dump());
        return;
    }
    if (!ex.StartStream("application/x-ndjson", 200, {{"Cache-Control", "no-cache"}})) return;
    ro.on_text = [&](const std::string& text) -> bool {
        Json line = Json::Object();
        line.Set("model", model_id);
        line.Set("created_at", FormatUtcRfc3339(NowMillis()));
        line.Set("response", text);
        line.Set("done", false);
        return ex.WriteStream(line.Dump() + "\n");
    };
    GenerationOutcome out = RunGeneration(model, prompt, opts.params, ro, ctx.metrics, &ex);
    if (out.failed) {
        if (!out.client_gone) {
            Json e = Json::Object();
            e.Set("error", "generation failed: " + out.error);
            ex.WriteStream(e.Dump() + "\n");
        }
        ex.EndStream();
        return;
    }
    if (!out.client_gone) {
        Json line = Json::Object();
        line.Set("model", model_id);
        line.Set("created_at", FormatUtcRfc3339(NowMillis()));
        line.Set("response", "");
        FillDoneFields(&line, out);
        ex.WriteStream(line.Dump() + "\n");
    }
    ex.EndStream();
}

void HandlePs(ApiContext& ctx, HttpExchange& ex) {
    Json root = Json::Object();
    Json arr = Json::Array();
    for (const auto& m : ctx.models->List()) {
        Json j = ModelRefJson(ctx, m);
        j.Set("expires_at", "9999-12-31T23:59:59Z");
        j.Set("size_vram", 0);
        arr.Push(std::move(j));
    }
    root.Set("models", std::move(arr));
    ex.SendJson(root.Dump());
}

}  // namespace

void HandleOllama(ApiContext& ctx, HttpExchange& ex) {
    const HttpRequest& req = ex.request();
    if (req.path == "/api/tags" && (req.method == "GET" || req.method == "HEAD")) {
        HandleTags(ctx, ex);
        return;
    }
    if (req.path == "/api/version" && req.method == "GET") {
        Json j = Json::Object();
        j.Set("version", ctx.config.version);
        ex.SendJson(j.Dump());
        return;
    }
    if (req.path == "/api/ps" && req.method == "GET") {
        HandlePs(ctx, ex);
        return;
    }
    if (req.method != "POST") {
        SendOllamaError(ex, 405, "method not allowed");
        return;
    }
    if (req.path == "/api/show") {
        HandleShow(ctx, ex);
        return;
    }
    if (req.path == "/api/chat") {
        HandleChat(ctx, ex);
        return;
    }
    if (req.path == "/api/generate") {
        HandleGenerate(ctx, ex);
        return;
    }
    SendOllamaError(ex, 404, "unknown endpoint: " + req.path);
}

}  // namespace agserve::server
