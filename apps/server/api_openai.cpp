#include <algorithm>
#include <cmath>
#include <ctime>
#include <string>
#include <vector>

#include "api_common.h"
#include "util.h"

namespace agserve::server {

namespace {

struct OpenAiGenOptions {
    GenerationParams params;
    std::vector<std::string> stop;
    bool stream = false;
    bool include_usage = false;
};

void ParseOpenAiGen(const Json& body, OpenAiGenOptions* out) {
    GenerationParams& p = out->params;
    int32_t max_tokens = 128;
    if (body.Get("max_tokens").is_number()) {
        max_tokens = body.Get("max_tokens").AsInt32(128);
    } else if (body.Get("max_completion_tokens").is_number()) {
        max_tokens = body.Get("max_completion_tokens").AsInt32(128);
    }
    p.max_tokens = std::clamp(max_tokens, 1, 8192);
    p.temperature = static_cast<float>(body.Get("temperature").AsDouble(0.0));
    if (p.temperature < 0.0f) p.temperature = 0.0f;
    if (p.temperature > 5.0f) p.temperature = 5.0f;
    p.top_p = static_cast<float>(body.Get("top_p").AsDouble(0.9));
    if (p.top_p < 0.0f || p.top_p > 1.0f) p.top_p = 0.9f;
    p.top_k = std::max<int32_t>(1, body.Get("top_k").AsInt32(40));
    p.seed = body.Get("seed").AsInt32(0);
    out->stream = body.Get("stream").AsBool(false);
    if (body.Get("stream_options").is_object()) {
        out->include_usage = body.Get("stream_options").Get("include_usage").AsBool(false);
    }
    const Json& stop = body.Get("stop");
    if (stop.is_string() && !stop.AsString().empty()) {
        out->stop.push_back(stop.AsString());
    } else if (stop.is_array()) {
        for (const auto& s : stop.Elements()) {
            if (s.is_string() && !s.AsString().empty()) out->stop.push_back(s.AsString());
        }
    }
}

bool ResolveOpenAiModel(ApiContext& ctx, HttpExchange& ex, const std::string& requested,
                        std::shared_ptr<LoadedModel>* out) {
    agserve::core::Status st = ctx.models->Resolve(requested, out);
    if (!st.ok()) {
        int status = st.code() == agserve::core::StatusCode::kNotFound ? 404 : 500;
        SendOpenAiError(ex, status, st.message(),
                        status == 404 ? "invalid_request_error" : "server_error",
                        status == 404 ? "model_not_found" : "");
        return false;
    }
    return true;
}

Json OpenAiModelJson(const ApiContext& ctx, const std::shared_ptr<LoadedModel>& model) {
    Json j = Json::Object();
    j.Set("id", model->id());
    j.Set("object", "model");
    j.Set("created", static_cast<int64_t>(ctx.start_ms / 1000));
    j.Set("owned_by", "agserve");
    const auto info = model->Info();
    j.Set("context_length", info.context_length);
    j.Set("architecture", info.arch);
    j.Set("placement", info.placement);
    return j;
}

Json UsageJson(const GenerationOutcome& out) {
    int32_t prompt = std::max<int32_t>(0, out.stats.prompt_tokens);
    int32_t completion = std::max<int32_t>(0, out.stats.generated_tokens);
    Json usage = Json::Object();
    usage.Set("prompt_tokens", prompt);
    usage.Set("completion_tokens", completion);
    usage.Set("total_tokens", prompt + completion);
    return usage;
}

std::string OpenAiFinishReason(const GenerationOutcome& out) {
    if (out.finish_reason == "length") return "length";
    if (out.finish_reason == "stop_sequence") return "stop";
    return "stop";
}

bool WriteSseJson(HttpExchange& ex, const Json& j) {
    return ex.WriteStream("data: " + j.Dump() + "\n\n");
}

Json ChatChunk(const std::string& id, int64_t created, const std::string& model,
               const Json& delta, const std::string& finish_reason) {
    Json chunk = Json::Object();
    chunk.Set("id", id);
    chunk.Set("object", "chat.completion.chunk");
    chunk.Set("created", created);
    chunk.Set("model", model);
    Json choices = Json::Array();
    Json choice = Json::Object();
    choice.Set("index", 0);
    choice.Set("delta", delta);
    if (finish_reason.empty()) choice.Set("finish_reason", nullptr);
    else choice.Set("finish_reason", finish_reason);
    choices.Push(std::move(choice));
    chunk.Set("choices", std::move(choices));
    return chunk;
}

void HandleModels(ApiContext& ctx, HttpExchange& ex, const std::string& path) {
    if (ex.request().method != "GET") {
        SendOpenAiError(ex, 405, "method not allowed", "invalid_request_error", "method_not_allowed");
        return;
    }
    const std::string prefix = "/v1/models";
    if (path == prefix || path == prefix + "/") {
        Json root = Json::Object();
        root.Set("object", "list");
        Json data = Json::Array();
        for (const auto& m : ctx.models->List()) data.Push(OpenAiModelJson(ctx, m));
        root.Set("data", std::move(data));
        ex.SendJson(root.Dump());
        return;
    }
    if (StartsWith(path, prefix + "/")) {
        std::string id = UrlDecode(path.substr(prefix.size() + 1));
        auto model = ctx.models->Find(id);
        if (!model) {
            SendOpenAiError(ex, 404, "The model '" + id + "' does not exist", "invalid_request_error",
                            "model_not_found");
            return;
        }
        ex.SendJson(OpenAiModelJson(ctx, model).Dump());
        return;
    }
    SendOpenAiError(ex, 404, "unknown endpoint: " + path, "invalid_request_error",
                    "unknown_endpoint");
}

void HandleChatCompletions(ApiContext& ctx, HttpExchange& ex) {
    Json body;
    std::string parse_err;
    if (!Json::Parse(ex.request().body, &body, &parse_err) || !body.is_object()) {
        SendOpenAiError(ex, 400, "invalid JSON body: " + parse_err);
        return;
    }
    std::vector<ChatMessage> messages;
    std::string err;
    if (!ParseOpenAiMessages(body.Get("messages"), &messages, &err)) {
        SendOpenAiError(ex, 400, err);
        return;
    }
    if (body.Contains("n") && body.Get("n").is_number() && body.Get("n").AsInt32(1) != 1) {
        SendOpenAiError(ex, 400, "only n=1 is supported");
        return;
    }
    std::shared_ptr<LoadedModel> model;
    if (!ResolveOpenAiModel(ctx, ex, body.Get("model").StringOr(""), &model)) return;

    const auto info = model->Info();
    std::string prompt;
    if (!FormatChatPrompt(info.arch, messages, ctx.config.chat_template, &prompt, &err)) {
        SendOpenAiError(ex, 400, err);
        return;
    }
    OpenAiGenOptions opts;
    ParseOpenAiGen(body, &opts);
    std::vector<std::vector<uint8_t>> images;
    for (const auto& m : messages) {
        for (const auto& img : m.images) images.push_back(img);
    }
    const std::vector<std::vector<uint8_t>>* images_ptr =
        images.empty() ? nullptr : &images;

    const std::string id = NewId("chatcmpl-");
    const int64_t created = static_cast<int64_t>(std::time(nullptr));
    const std::string model_id = model->id();

    RunOptions ro;
    ro.api = "openai.chat";
    ro.api_model_id = model_id;
    ro.prompt_preview = MakePromptPreview(prompt);
    ro.stop = opts.stop;
    ro.stream = opts.stream;

    if (!opts.stream) {
        GenerationOutcome out = RunGeneration(model, prompt, opts.params, ro, ctx.metrics, &ex,
                                              images_ptr);
        if (out.failed) {
            SendOpenAiError(ex, 500, "generation failed: " + out.error, "server_error");
            return;
        }
        Json root = Json::Object();
        root.Set("id", id);
        root.Set("object", "chat.completion");
        root.Set("created", created);
        root.Set("model", model_id);
        Json choices = Json::Array();
        Json choice = Json::Object();
        choice.Set("index", 0);
        Json message = Json::Object();
        message.Set("role", "assistant");
        message.Set("content", out.text);
        choice.Set("message", std::move(message));
        choice.Set("finish_reason", OpenAiFinishReason(out));
        choices.Push(std::move(choice));
        root.Set("choices", std::move(choices));
        root.Set("usage", UsageJson(out));
        ex.SendJson(root.Dump());
        return;
    }

    if (!ex.StartStream("text/event-stream; charset=utf-8", 200,
                        {{"Cache-Control", "no-cache"}, {"X-Accel-Buffering", "no"}})) {
        return;
    }
    {
        Json delta = Json::Object();
        delta.Set("role", "assistant");
        delta.Set("content", "");
        WriteSseJson(ex, ChatChunk(id, created, model_id, delta, ""));
    }
    ro.on_text = [&](const std::string& text) -> bool {
        Json delta = Json::Object();
        delta.Set("content", text);
        return WriteSseJson(ex, ChatChunk(id, created, model_id, delta, ""));
    };
    GenerationOutcome out = RunGeneration(model, prompt, opts.params, ro, ctx.metrics, &ex,
                                          images_ptr);
    if (out.failed) {
        if (!out.client_gone) {
            Json errj = Json::Object();
            Json ej = Json::Object();
            ej.Set("message", "generation failed: " + out.error);
            ej.Set("type", "server_error");
            errj.Set("error", std::move(ej));
            WriteSseJson(ex, errj);
            ex.WriteStream("data: [DONE]\n\n");
        }
        ex.EndStream();
        return;
    }
    if (!out.client_gone) {
        Json empty_delta = Json::Object();
        WriteSseJson(ex, ChatChunk(id, created, model_id, empty_delta, OpenAiFinishReason(out)));
        if (opts.include_usage) {
            Json usage_chunk = Json::Object();
            usage_chunk.Set("id", id);
            usage_chunk.Set("object", "chat.completion.chunk");
            usage_chunk.Set("created", created);
            usage_chunk.Set("model", model_id);
            usage_chunk.Set("choices", Json::Array());
            usage_chunk.Set("usage", UsageJson(out));
            WriteSseJson(ex, usage_chunk);
        }
        ex.WriteStream("data: [DONE]\n\n");
    }
    ex.EndStream();
}

Json CompletionChunk(const std::string& id, int64_t created, const std::string& model,
                     const std::string& text, const std::string& finish_reason) {
    Json chunk = Json::Object();
    chunk.Set("id", id);
    chunk.Set("object", "text_completion");
    chunk.Set("created", created);
    chunk.Set("model", model);
    Json choices = Json::Array();
    Json choice = Json::Object();
    choice.Set("text", text);
    choice.Set("index", 0);
    choice.Set("logprobs", nullptr);
    if (finish_reason.empty()) choice.Set("finish_reason", nullptr);
    else choice.Set("finish_reason", finish_reason);
    choices.Push(std::move(choice));
    chunk.Set("choices", std::move(choices));
    return chunk;
}

void HandleCompletions(ApiContext& ctx, HttpExchange& ex) {
    Json body;
    std::string parse_err;
    if (!Json::Parse(ex.request().body, &body, &parse_err) || !body.is_object()) {
        SendOpenAiError(ex, 400, "invalid JSON body: " + parse_err);
        return;
    }
    const Json& prompt_field = body.Get("prompt");
    std::string prompt;
    if (prompt_field.is_string()) {
        prompt = prompt_field.AsString();
    } else if (prompt_field.is_array() && prompt_field.Size() == 1 &&
               prompt_field.At(0).is_string()) {
        prompt = prompt_field.At(0).AsString();
    } else if (prompt_field.is_null()) {
        SendOpenAiError(ex, 400, "prompt is required");
        return;
    } else {
        SendOpenAiError(ex, 400, "prompt must be a string (or a single-element string array)");
        return;
    }
    std::shared_ptr<LoadedModel> model;
    if (!ResolveOpenAiModel(ctx, ex, body.Get("model").StringOr(""), &model)) return;
    OpenAiGenOptions opts;
    ParseOpenAiGen(body, &opts);
    const std::string model_id = model->id();
    const std::string id = NewId("cmpl-");
    const int64_t created = static_cast<int64_t>(std::time(nullptr));

    RunOptions ro;
    ro.api = "openai.completions";
    ro.api_model_id = model_id;
    ro.prompt_preview = MakePromptPreview(prompt);
    ro.stop = opts.stop;
    ro.stream = opts.stream;

    if (!opts.stream) {
        GenerationOutcome out = RunGeneration(model, prompt, opts.params, ro, ctx.metrics, &ex);
        if (out.failed) {
            SendOpenAiError(ex, 500, "generation failed: " + out.error, "server_error");
            return;
        }
        Json root = Json::Object();
        root.Set("id", id);
        root.Set("object", "text_completion");
        root.Set("created", created);
        root.Set("model", model_id);
        Json choices = Json::Array();
        Json choice = Json::Object();
        choice.Set("text", out.text);
        choice.Set("index", 0);
        choice.Set("logprobs", nullptr);
        choice.Set("finish_reason", OpenAiFinishReason(out));
        choices.Push(std::move(choice));
        root.Set("choices", std::move(choices));
        root.Set("usage", UsageJson(out));
        ex.SendJson(root.Dump());
        return;
    }
    if (!ex.StartStream("text/event-stream; charset=utf-8", 200,
                        {{"Cache-Control", "no-cache"}, {"X-Accel-Buffering", "no"}})) {
        return;
    }
    ro.on_text = [&](const std::string& text) -> bool {
        return WriteSseJson(ex, CompletionChunk(id, created, model_id, text, ""));
    };
    GenerationOutcome out = RunGeneration(model, prompt, opts.params, ro, ctx.metrics, &ex);
    if (out.failed) {
        if (!out.client_gone) {
            Json errj = Json::Object();
            Json ej = Json::Object();
            ej.Set("message", "generation failed: " + out.error);
            ej.Set("type", "server_error");
            errj.Set("error", std::move(ej));
            WriteSseJson(ex, errj);
            ex.WriteStream("data: [DONE]\n\n");
        }
        ex.EndStream();
        return;
    }
    if (!out.client_gone) {
        WriteSseJson(ex, CompletionChunk(id, created, model_id, "", OpenAiFinishReason(out)));
        if (opts.include_usage) {
            Json usage_chunk = Json::Object();
            usage_chunk.Set("id", id);
            usage_chunk.Set("object", "text_completion");
            usage_chunk.Set("created", created);
            usage_chunk.Set("model", model_id);
            usage_chunk.Set("choices", Json::Array());
            usage_chunk.Set("usage", UsageJson(out));
            WriteSseJson(ex, usage_chunk);
        }
        ex.WriteStream("data: [DONE]\n\n");
    }
    ex.EndStream();
}

}  // namespace

void HandleOpenAi(ApiContext& ctx, HttpExchange& ex) {
    const HttpRequest& req = ex.request();
    if (req.path == "/v1/models" || StartsWith(req.path, "/v1/models/")) {
        HandleModels(ctx, ex, req.path);
        return;
    }
    if (req.path == "/v1/chat/completions") {
        if (req.method != "POST") {
            SendOpenAiError(ex, 405, "method not allowed", "invalid_request_error", "method_not_allowed");
            return;
        }
        HandleChatCompletions(ctx, ex);
        return;
    }
    if (req.path == "/v1/completions") {
        if (req.method != "POST") {
            SendOpenAiError(ex, 405, "method not allowed", "invalid_request_error", "method_not_allowed");
            return;
        }
        HandleCompletions(ctx, ex);
        return;
    }
    if (req.path == "/v1/embeddings") {
        SendOpenAiError(ex, 400, "embeddings are not supported by this server",
                        "invalid_request_error", "unsupported");
        return;
    }
    SendOpenAiError(ex, 404, "unknown endpoint: " + req.path, "invalid_request_error",
                    "unknown_endpoint");
}

}  // namespace agserve::server
