#include <algorithm>
#include <string>
#include <vector>

#include "api_common.h"
#include "util.h"

namespace agserve::server {

namespace {

bool WriteAnthropicEvent(HttpExchange& ex, const std::string& event, const Json& data) {
    return ex.WriteStream("event: " + event + "\ndata: " + data.Dump() + "\n\n");
}

bool ResolveAnthropicModel(ApiContext& ctx, HttpExchange& ex, const std::string& requested,
                           std::shared_ptr<LoadedModel>* out) {
    agserve::core::Status st = ctx.models->Resolve(requested, out);
    if (!st.ok()) {
        int status = st.code() == agserve::core::StatusCode::kNotFound ? 404 : 500;
        SendAnthropicError(ex, status, st.message(),
                           status == 404 ? "not_found_error" : "api_error");
        return false;
    }
    return true;
}

std::string AnthropicStopReason(const GenerationOutcome& out) {
    if (out.finish_reason == "length") return "max_tokens";
    if (out.finish_reason == "stop_sequence") return "stop_sequence";
    return "end_turn";
}

void CountTokens(ApiContext& ctx, HttpExchange& ex) {
    Json body;
    std::string parse_err;
    if (!Json::Parse(ex.request().body, &body, &parse_err) || !body.is_object()) {
        SendAnthropicError(ex, 400, "invalid JSON body: " + parse_err);
        return;
    }
    std::vector<ChatMessage> messages;
    std::string err;
    if (!ParseAnthropicMessages(body.Get("system"), body.Get("messages"), &messages, &err)) {
        SendAnthropicError(ex, 400, err);
        return;
    }
    std::shared_ptr<LoadedModel> model;
    if (!ResolveAnthropicModel(ctx, ex, body.Get("model").StringOr(""), &model)) return;
    const auto info = model->Info();
    std::string prompt;
    if (!FormatChatPrompt(info.arch, messages, ctx.config.chat_template, &prompt, &err)) {
        SendAnthropicError(ex, 400, err);
        return;
    }
    int32_t count = model->CountTokens(prompt);
    if (count < 0) {
        SendAnthropicError(ex, 500, "tokenization failed", "api_error");
        return;
    }
    Json root = Json::Object();
    root.Set("input_tokens", count);
    ex.SendJson(root.Dump());
}

void CreateMessage(ApiContext& ctx, HttpExchange& ex) {
    Json body;
    std::string parse_err;
    if (!Json::Parse(ex.request().body, &body, &parse_err) || !body.is_object()) {
        SendAnthropicError(ex, 400, "invalid JSON body: " + parse_err);
        return;
    }
    if (!body.Get("max_tokens").is_number()) {
        SendAnthropicError(ex, 400, "max_tokens: Field required");
        return;
    }
    int32_t max_tokens = body.Get("max_tokens").AsInt32(512);
    if (max_tokens <= 0) {
        SendAnthropicError(ex, 400, "max_tokens must be positive");
        return;
    }
    max_tokens = std::min(max_tokens, 8192);

    std::vector<ChatMessage> messages;
    std::string err;
    if (!ParseAnthropicMessages(body.Get("system"), body.Get("messages"), &messages, &err)) {
        SendAnthropicError(ex, 400, err);
        return;
    }
    std::shared_ptr<LoadedModel> model;
    if (!ResolveAnthropicModel(ctx, ex, body.Get("model").StringOr(""), &model)) return;
    const auto info = model->Info();
    std::string prompt;
    if (!FormatChatPrompt(info.arch, messages, ctx.config.chat_template, &prompt, &err)) {
        SendAnthropicError(ex, 400, err);
        return;
    }

    GenerationParams params;
    params.max_tokens = max_tokens;
    params.temperature = static_cast<float>(body.Get("temperature").AsDouble(0.0));
    if (params.temperature < 0.0f) params.temperature = 0.0f;
    if (params.temperature > 1.0f) params.temperature = 1.0f;
    params.top_p = static_cast<float>(body.Get("top_p").AsDouble(0.9));
    if (params.top_p <= 0.0f || params.top_p > 1.0f) params.top_p = 0.9f;
    params.top_k = body.Get("top_k").is_number()
                       ? std::max<int32_t>(1, body.Get("top_k").AsInt32(40))
                       : 40;
    params.seed = body.Get("seed").AsInt32(0);
    bool stream = body.Get("stream").AsBool(false);

    std::vector<std::string> stops;
    const Json& stop_sequences = body.Get("stop_sequences");
    if (stop_sequences.is_string() && !stop_sequences.AsString().empty()) {
        stops.push_back(stop_sequences.AsString());
    } else if (stop_sequences.is_array()) {
        for (const auto& s : stop_sequences.Elements()) {
            if (s.is_string() && !s.AsString().empty()) stops.push_back(s.AsString());
        }
    }

    const std::string model_id = model->id();
    const std::string id = NewId("msg_");

    RunOptions ro;
    ro.api = "anthropic.messages";
    ro.api_model_id = model_id;
    ro.prompt_preview = MakePromptPreview(prompt);
    ro.stop = stops;
    ro.stream = stream;

    if (!stream) {
        GenerationOutcome out = RunGeneration(model, prompt, params, ro, ctx.metrics, &ex);
        if (out.failed) {
            SendAnthropicError(ex, 500, "generation failed: " + out.error, "api_error");
            return;
        }
        Json root = Json::Object();
        root.Set("id", id);
        root.Set("type", "message");
        root.Set("role", "assistant");
        root.Set("model", model_id);
        Json content = Json::Array();
        Json block = Json::Object();
        block.Set("type", "text");
        block.Set("text", out.text);
        content.Push(std::move(block));
        root.Set("content", std::move(content));
        root.Set("stop_reason", AnthropicStopReason(out));
        if (out.finish_reason == "stop_sequence") root.Set("stop_sequence", out.matched_stop);
        else root.Set("stop_sequence", nullptr);
        Json usage = Json::Object();
        usage.Set("input_tokens", std::max<int32_t>(0, out.stats.prompt_tokens));
        usage.Set("output_tokens", std::max<int32_t>(0, out.stats.generated_tokens));
        root.Set("usage", std::move(usage));
        ex.SendJson(root.Dump());
        return;
    }

    if (!ex.StartStream("text/event-stream; charset=utf-8", 200,
                        {{"Cache-Control", "no-cache"}, {"X-Accel-Buffering", "no"}})) {
        return;
    }
    {
        Json msg = Json::Object();
        msg.Set("id", id);
        msg.Set("type", "message");
        msg.Set("role", "assistant");
        msg.Set("model", model_id);
        msg.Set("content", Json::Array());
        msg.Set("stop_reason", nullptr);
        msg.Set("stop_sequence", nullptr);
        Json usage = Json::Object();
        usage.Set("input_tokens", 0);
        usage.Set("output_tokens", 0);
        msg.Set("usage", std::move(usage));
        Json ev = Json::Object();
        ev.Set("type", "message_start");
        ev.Set("message", std::move(msg));
        WriteAnthropicEvent(ex, "message_start", ev);
    }
    {
        Json cb = Json::Object();
        cb.Set("type", "text");
        cb.Set("text", "");
        Json ev = Json::Object();
        ev.Set("type", "content_block_start");
        ev.Set("index", 0);
        ev.Set("content_block", std::move(cb));
        WriteAnthropicEvent(ex, "content_block_start", ev);
    }
    ro.on_text = [&](const std::string& text) -> bool {
        Json delta = Json::Object();
        delta.Set("type", "text_delta");
        delta.Set("text", text);
        Json ev = Json::Object();
        ev.Set("type", "content_block_delta");
        ev.Set("index", 0);
        ev.Set("delta", std::move(delta));
        return WriteAnthropicEvent(ex, "content_block_delta", ev);
    };
    GenerationOutcome out = RunGeneration(model, prompt, params, ro, ctx.metrics, &ex);
    if (out.failed) {
        if (!out.client_gone) {
            Json err = Json::Object();
            Json detail = Json::Object();
            detail.Set("type", "api_error");
            detail.Set("message", "generation failed: " + out.error);
            err.Set("type", "error");
            err.Set("error", std::move(detail));
            WriteAnthropicEvent(ex, "error", err);
        }
        ex.EndStream();
        return;
    }
    if (!out.client_gone) {
        Json stop_ev = Json::Object();
        stop_ev.Set("type", "content_block_stop");
        stop_ev.Set("index", 0);
        WriteAnthropicEvent(ex, "content_block_stop", stop_ev);
        Json delta = Json::Object();
        delta.Set("stop_reason", AnthropicStopReason(out));
        if (out.finish_reason == "stop_sequence") delta.Set("stop_sequence", out.matched_stop);
        else delta.Set("stop_sequence", nullptr);
        Json usage = Json::Object();
        usage.Set("output_tokens", std::max<int32_t>(0, out.stats.generated_tokens));
        usage.Set("input_tokens", std::max<int32_t>(0, out.stats.prompt_tokens));
        Json md = Json::Object();
        md.Set("type", "message_delta");
        md.Set("delta", std::move(delta));
        md.Set("usage", std::move(usage));
        WriteAnthropicEvent(ex, "message_delta", md);
        Json stop = Json::Object();
        stop.Set("type", "message_stop");
        WriteAnthropicEvent(ex, "message_stop", stop);
    }
    ex.EndStream();
}

}  // namespace

void HandleAnthropic(ApiContext& ctx, HttpExchange& ex) {
    const HttpRequest& req = ex.request();
    if (req.method != "POST") {
        SendAnthropicError(ex, 405, "method not allowed", "invalid_request_error");
        return;
    }
    if (req.path == "/v1/messages") {
        CreateMessage(ctx, ex);
        return;
    }
    if (req.path == "/v1/messages/count_tokens") {
        CountTokens(ctx, ex);
        return;
    }
    SendAnthropicError(ex, 404, "unknown endpoint: " + req.path, "not_found_error");
}

}  // namespace agserve::server
