#include "api_common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "util.h"

namespace agserve::server {

namespace {

class StopFilter {
public:
    explicit StopFilter(const std::vector<std::string>& stops) {
        for (const auto& s : stops) {
            if (!s.empty()) stops_.push_back(s);
        }
    }

    std::string Feed(const std::string& chunk, bool* stopped) {
        *stopped = false;
        if (stops_.empty()) return chunk;
        if (matched_) return {};
        buf_ += chunk;
        size_t best_pos = std::string::npos;
        std::string best_stop;
        for (const auto& s : stops_) {
            size_t pos = buf_.find(s);
            if (pos == std::string::npos) continue;
            if (best_pos == std::string::npos || pos < best_pos ||
                (pos == best_pos && s.size() > best_stop.size())) {
                best_pos = pos;
                best_stop = s;
            }
        }
        if (best_pos != std::string::npos) {
            std::string emit = buf_.substr(0, best_pos);
            matched_ = true;
            matched_stop_ = best_stop;
            buf_.clear();
            *stopped = true;
            return emit;
        }
        // Hold back the longest suffix that could start a stop sequence.
        size_t hold = 0;
        for (const auto& s : stops_) {
            size_t max_k = std::min(s.size() - 1, buf_.size());
            for (size_t k = max_k; k > hold; --k) {
                if (buf_.compare(buf_.size() - k, k, s, 0, k) == 0) {
                    hold = k;
                    break;
                }
            }
        }
        std::string emit = buf_.substr(0, buf_.size() - hold);
        buf_.erase(0, buf_.size() - hold);
        return emit;
    }

    std::string Flush() {
        if (matched_) return {};
        std::string out = buf_;
        buf_.clear();
        return out;
    }

    bool stopped() const { return matched_; }
    const std::string& matched_stop() const { return matched_stop_; }

private:
    std::vector<std::string> stops_;
    std::string buf_;
    bool matched_ = false;
    std::string matched_stop_;
};

bool ConstantTimeEquals(const std::string& a, const std::string& b) {
    if (a.size() != b.size()) return false;
    unsigned char diff = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        diff |= static_cast<unsigned char>(a[i] ^ b[i]);
    }
    return diff == 0;
}

int Base64Value(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+' || c == '-') return 62;
    if (c == '/' || c == '_') return 63;
    return -1;
}

bool DecodeBase64(const std::string& in, std::vector<uint8_t>* out) {
    out->clear();
    int val = 0;
    int bits = 0;
    for (unsigned char c : in) {
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
        if (c == '=') break;
        int v = Base64Value(c);
        if (v < 0) return false;
        val = (val << 6) | v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out->push_back(static_cast<uint8_t>((val >> bits) & 0xFF));
        }
    }
    return !out->empty();
}

bool DecodeImageUrl(const std::string& raw_url, std::vector<uint8_t>* out, std::string* error) {
    const std::string url = TrimAscii(raw_url);
    const std::string lower = ToLowerAscii(url);
    if (StartsWith(lower, "data:")) {
        const size_t comma = url.find(',');
        if (comma == std::string::npos) {
            if (error) *error = "malformed image data URL";
            return false;
        }
        const std::string meta = ToLowerAscii(url.substr(0, comma));
        if (meta.find(";base64") == std::string::npos) {
            if (error) *error = "only base64 image data URLs are supported";
            return false;
        }
        if (!DecodeBase64(url.substr(comma + 1), out)) {
            if (error) *error = "invalid base64 image data";
            return false;
        }
        return true;
    }
    if (StartsWith(lower, "http://") || StartsWith(lower, "https://")) {
        if (error) *error = "remote image URLs are not supported; pass a base64 data URL";
        return false;
    }
    if (error) *error = "unsupported image URL (expected a data:image/...;base64,... URL)";
    return false;
}

// Parses OpenAI-style message content (string or array of text/image parts),
// appending inline vision placeholders for each picture and collecting the
// decoded picture bytes in order.
bool ExtractContentWithImages(const Json& content, std::string* out,
                              std::vector<std::vector<uint8_t>>* images,
                              std::string* error) {
    out->clear();
    if (content.is_string()) {
        *out = content.AsString();
        return true;
    }
    if (content.is_null()) return true;
    if (!content.is_array()) {
        if (error) *error = "message content must be a string or an array of content parts";
        return false;
    }
    std::string text;
    for (const auto& part : content.Elements()) {
        if (part.is_string()) {
            text += part.AsString();
            continue;
        }
        if (!part.is_object()) continue;
        const std::string type = ToLowerAscii(part.Get("type").AsString());
        if (type == "text" || type == "input_text" || type.empty()) {
            if (part.Get("text").is_string()) {
                text += part.Get("text").AsString();
                continue;
            }
            if (part.Get("content").is_string()) {
                text += part.Get("content").AsString();
                continue;
            }
        }
        if (type == "image_url" || type == "input_image" || type == "image") {
            std::string url;
            const Json& iu = part.Get("image_url");
            if (iu.is_string()) {
                url = iu.AsString();
            } else if (iu.is_object() && iu.Get("url").is_string()) {
                url = iu.Get("url").AsString();
            }
            if (url.empty() && part.Get("url").is_string()) {
                url = part.Get("url").AsString();
            }
            if (url.empty()) {
                const Json& src = part.Get("source");
                if (src.is_object()) {
                    if (src.Get("data").is_string()) {
                        const std::string media = src.Get("media_type").StringOr("image/png");
                        url = "data:" + media + ";base64," + src.Get("data").AsString();
                    } else if (src.Get("url").is_string()) {
                        url = src.Get("url").AsString();
                    }
                }
            }
            if (url.empty()) {
                if (error) *error = "image content part is missing a URL";
                return false;
            }
            std::vector<uint8_t> bytes;
            std::string ierr;
            if (!DecodeImageUrl(url, &bytes, &ierr)) {
                if (error) *error = ierr;
                return false;
            }
            images->push_back(std::move(bytes));
            text += "<|vision_start|><|image_pad|><|vision_end|>";
            continue;
        }
    }
    *out = text;
    return true;
}

}  // namespace

bool IsAuthorized(const ApiContext& ctx, const HttpRequest& req) {
    if (ctx.config.api_key.empty()) return true;
    std::string token;
    std::string auth = req.Header("authorization");
    if (StartsWith(ToLowerAscii(auth), "bearer ")) {
        token = TrimAscii(auth.substr(7));
    }
    if (token.empty()) token = TrimAscii(req.Header("x-api-key"));
    if (token.empty()) token = req.QueryParam("api_key");
    if (token.empty()) return false;
    return ConstantTimeEquals(token, ctx.config.api_key);
}

void SendOpenAiError(HttpExchange& ex, int status, const std::string& message,
                     const std::string& type, const std::string& code) {
    Json root = Json::Object();
    Json err = Json::Object();
    err.Set("message", message);
    err.Set("type", type);
    err.Set("param", nullptr);
    if (code.empty()) err.Set("code", nullptr);
    else err.Set("code", code);
    root.Set("error", std::move(err));
    ex.SendJson(root.Dump(), status);
}

void SendAnthropicError(HttpExchange& ex, int status, const std::string& message,
                        const std::string& type) {
    Json root = Json::Object();
    root.Set("type", "error");
    Json err = Json::Object();
    err.Set("type", type);
    err.Set("message", message);
    root.Set("error", std::move(err));
    ex.SendJson(root.Dump(), status);
}

void SendAdminError(HttpExchange& ex, int status, const std::string& message,
                    const std::string& code) {
    Json root = Json::Object();
    Json err = Json::Object();
    err.Set("message", message);
    err.Set("type", "admin_error");
    err.Set("code", code);
    root.Set("error", std::move(err));
    ex.SendJson(root.Dump(), status);
}

void SendOllamaError(HttpExchange& ex, int status, const std::string& message) {
    Json root = Json::Object();
    root.Set("error", message);
    ex.SendJson(root.Dump(), status);
}

std::string MakePromptPreview(const std::string& prompt, size_t max_bytes) {
    std::string clean;
    clean.reserve(std::min(prompt.size(), max_bytes + 16));
    for (unsigned char c : prompt) {
        if (c == '\n' || c == '\r' || c == '\t') clean.push_back(' ');
        else if (c < 0x20) clean.push_back(' ');
        else clean.push_back(static_cast<char>(c));
    }
    return TruncateUtf8(clean, max_bytes);
}

Json EngineInfoToJson(const agserve::runtime::EngineModelInfo& info) {
    Json j = Json::Object();
    j.Set("arch", info.arch);
    j.Set("n_layers", info.n_layers);
    j.Set("hidden_size", info.hidden_size);
    j.Set("intermediate_size", info.intermediate_size);
    j.Set("n_heads", info.n_heads);
    j.Set("n_kv_heads", info.n_kv_heads);
    j.Set("head_dim", info.head_dim);
    j.Set("vocab_size", info.vocab_size);
    j.Set("context_length", info.context_length);
    j.Set("placement", info.placement);
    Json devs = Json::Array();
    for (const auto& d : info.devices) {
        Json dj = Json::Object();
        dj.Set("kind", d.kind);
        dj.Set("index", d.index);
        dj.Set("name", d.name);
        dj.Set("total_memory", d.total_memory);
        devs.Push(std::move(dj));
    }
    j.Set("devices", std::move(devs));
    j.Set("kv_blocks", info.kv_blocks);
    j.Set("kv_block_size", info.kv_block_size);
    j.Set("kv_blocks_used", info.kv_blocks_used);
    j.Set("kv_utilization",
          info.kv_blocks > 0 ? static_cast<double>(info.kv_blocks_used) / info.kv_blocks : 0.0);
    j.Set("max_batch_tokens", info.max_batch_tokens);
    j.Set("max_sequences", info.max_sequences);
    j.Set("rope_mode", info.rope_mode);
    j.Set("spec_tokens", info.spec_tokens);
    j.Set("draft", info.draft);
    j.Set("dflash2_pack", info.dflash2_pack);
    j.Set("draft_conf", info.draft_conf);
    j.Set("vision_mmproj", info.vision_mmproj);
    j.Set("ple_device", info.ple_device);
    j.Set("cold_device", info.cold_device);
    j.Set("hot_cold_experts", info.hot_cold_experts);
    Json mods = Json::Array();
    for (const auto& m : info.modules) mods.Push(m);
    j.Set("modules", std::move(mods));
    return j;
}

GenerationOutcome RunGeneration(const std::shared_ptr<LoadedModel>& model,
                                const std::string& prompt, const GenerationParams& params,
                                const RunOptions& options, Metrics* metrics,
                                HttpExchange* exchange,
                                const std::vector<std::vector<uint8_t>>* images) {
    GenerationOutcome out;
    const int64_t started_ms = NowMillis();
    uint64_t metric_id = 0;
    if (metrics) {
        metric_id = metrics->BeginRequest(options.api, options.api_model_id, options.stream,
                                          options.prompt_preview);
    }
    static const std::vector<std::vector<uint8_t>> kNoImages;
    auto task = model->Submit(prompt, params, images ? *images : kNoImages);
    StopFilter stop_filter(options.stop);

    auto emit_text = [&](const std::string& text) -> bool {
        if (text.empty()) return true;
        out.text += text;
        if (!options.on_text) return true;
        return options.on_text(text);
    };
    auto client_alive = [&]() -> bool {
        if (exchange && !exchange->StreamAlive()) return false;
        return true;
    };

    bool got_terminal = false;
    bool stop_hit = false;
    bool client_gone = false;
    bool first_chunk_seen = false;
    int32_t approx_tokens = 0;
    TokenChunk chunk;
    while (true) {
        if (!client_alive()) {
            model->Cancel(task);
            client_gone = true;
            break;
        }
        if (!task->WaitNext(&chunk)) break;
        if (!first_chunk_seen && (!chunk.text.empty() || chunk.finished)) {
            first_chunk_seen = true;
            out.ttft_ms = static_cast<double>(NowMillis() - started_ms);
        }
        if (chunk.finished) {
            got_terminal = true;
            out.stats = chunk.stats;
            if (!stop_hit && !client_gone && !chunk.text.empty()) {
                bool stopped = false;
                std::string emit = stop_filter.Feed(chunk.text, &stopped);
                if (!emit.empty() && !emit_text(emit)) {
                    client_gone = true;
                    model->Cancel(task);
                }
                if (stopped) {
                    stop_hit = true;
                    out.matched_stop = stop_filter.matched_stop();
                }
            }
            break;
        }
        ++approx_tokens;
        if (metrics && metric_id) metrics->UpdateRequestTokens(metric_id, approx_tokens);
        if (client_gone || stop_hit) continue;
        bool stopped = false;
        std::string emit = stop_filter.Feed(chunk.text, &stopped);
        if (!emit.empty() && !emit_text(emit)) {
            client_gone = true;
            model->Cancel(task);
            break;
        }
        if (stopped) {
            stop_hit = true;
            out.matched_stop = stop_filter.matched_stop();
            model->Cancel(task);
        }
    }

    if (!client_gone && !stop_hit && got_terminal && !out.cancelled && !out.failed) {
        std::string tail = stop_filter.Flush();
        if (!tail.empty() && !emit_text(tail)) {
            client_gone = true;
        }
    }

    if (stop_hit) {
        // Drain until the engine finishes the cancelled sequence so stats are
        // available for the final response.
        while (!got_terminal && task->WaitNext(&chunk)) {
            if (chunk.finished) {
                got_terminal = true;
                out.stats = chunk.stats;
                break;
            }
        }
    }

    // Classify the outcome.
    if (client_gone) {
        out.cancelled = true;
        out.client_gone = true;
        out.finish_reason = "cancelled";
    } else if (stop_hit) {
        out.finish_reason = "stop_sequence";
    } else if (got_terminal) {
        if (out.stats.finish_reason == 1) out.finish_reason = "stop";
        else if (out.stats.finish_reason == 0) out.finish_reason = "length";
        else if (out.stats.finish_reason == 2) {
            out.cancelled = true;
            out.finish_reason = "cancelled";
        } else {
            out.failed = true;
            out.error = "request preprocessing failed";
            out.finish_reason = "error";
        }
    } else if (task->failed) {
        out.failed = true;
        out.error = task->error.empty() ? "generation failed" : task->error;
        out.finish_reason = "error";
    } else if (task->cancelled) {
        out.cancelled = true;
        out.finish_reason = "cancelled";
    } else {
        out.failed = true;
        out.error = "generation aborted before completion";
        out.finish_reason = "error";
    }
    if (out.failed && out.error.empty()) out.error = "generation failed";

    const int64_t finished_ms = NowMillis();
    out.total_ms = static_cast<double>(std::max<int64_t>(0, finished_ms - started_ms));
    if (out.stats.generated_tokens > 0 && out.total_ms > 0.0) {
        out.tokens_per_second =
            static_cast<double>(out.stats.generated_tokens) / (out.total_ms / 1000.0);
    }
    if (metrics && metric_id) {
        RequestRecord rec;
        rec.api = options.api;
        rec.model = options.api_model_id;
        rec.stream = options.stream;
        rec.status = out.failed ? "error" : (out.cancelled ? "cancelled" : "ok");
        rec.finish_reason = out.finish_reason;
        rec.error = out.error;
        rec.prompt_tokens = out.stats.prompt_tokens;
        rec.completion_tokens = out.stats.generated_tokens;
        rec.ttft_ms = out.ttft_ms;
        rec.total_ms = out.total_ms;
        rec.tokens_per_second = out.tokens_per_second;
        rec.started_ms = started_ms;
        rec.finished_ms = finished_ms;
        rec.prompt_preview = options.prompt_preview;
        metrics->FinishRequest(metric_id, rec);
    }
    return out;
}

bool ExtractTextContent(const Json& content, std::string* out, std::string* error) {
    if (content.is_string()) {
        *out = content.AsString();
        return true;
    }
    if (content.is_null()) {
        out->clear();
        return true;
    }
    if (!content.is_array()) {
        if (error) *error = "message content must be a string or an array of content parts";
        return false;
    }
    std::string text;
    for (const auto& part : content.Elements()) {
        if (part.is_string()) {
            text += part.AsString();
            continue;
        }
        if (!part.is_object()) continue;
        std::string type = ToLowerAscii(part.Get("type").AsString());
        if (type == "text" || type == "input_text" || type.empty()) {
            if (part.Get("text").is_string()) {
                text += part.Get("text").AsString();
                continue;
            }
            if (part.Get("content").is_string()) {
                text += part.Get("content").AsString();
                continue;
            }
        }
        if (type == "image" || type == "image_url") {
            if (error) *error = "image content is not supported by this server";
            return false;
        }
    }
    *out = text;
    return true;
}

bool ParseOpenAiMessages(const Json& messages, std::vector<ChatMessage>* out, std::string* error) {
    if (!messages.is_array() || messages.Size() == 0) {
        if (error) *error = "messages must be a non-empty array";
        return false;
    }
    out->clear();
    for (const auto& item : messages.Elements()) {
        if (!item.is_object()) {
            if (error) *error = "each message must be an object";
            return false;
        }
        std::string raw_role = ToLowerAscii(TrimAscii(item.Get("role").StringOr("user")));
        std::string inner_error;
        std::string text;
        std::vector<std::vector<uint8_t>> images;
        if (!ExtractContentWithImages(item.Get("content"), &text, &images, &inner_error)) {
            if (error) *error = inner_error;
            return false;
        }
        std::string role = NormalizeRole(raw_role);
        if (role != "system" && role != "user" && role != "assistant") {
            if (error) *error = "unsupported message role: " + raw_role;
            return false;
        }
        ChatMessage msg;
        msg.role = role;
        msg.content = std::move(text);
        msg.images = std::move(images);
        out->push_back(std::move(msg));
    }
    return true;
}

bool ParseAnthropicMessages(const Json& system, const Json& messages,
                            std::vector<ChatMessage>* out, std::string* error) {
    out->clear();
    if (!system.is_null()) {
        std::string sys_text;
        if (system.is_string()) {
            sys_text = system.AsString();
        } else if (!ExtractTextContent(system, &sys_text, error)) {
            return false;
        }
        if (!sys_text.empty()) out->push_back({"system", sys_text, {}});
    }
    if (!messages.is_array() || messages.Size() == 0) {
        if (error) *error = "messages must be a non-empty array";
        return false;
    }
    for (const auto& item : messages.Elements()) {
        if (!item.is_object()) {
            if (error) *error = "each message must be an object";
            return false;
        }
        std::string role = ToLowerAscii(TrimAscii(item.Get("role").StringOr("")));
        if (role != "user" && role != "assistant") {
            if (error) *error = "messages role must be 'user' or 'assistant'";
            return false;
        }
        std::string text;
        if (!ExtractTextContent(item.Get("content"), &text, error)) return false;
        out->push_back({role, text, {}});
    }
    return true;
}

void DispatchRequest(ApiContext& ctx, HttpExchange& ex) {
    const HttpRequest& req = ex.request();
    if (req.method == "OPTIONS") {
        ex.SendEmpty(204);
        return;
    }
    const std::string& path = req.path;
    const bool is_anthropic = StartsWith(path, "/v1/messages");
    const bool is_admin = StartsWith(path, "/api/admin/");
    const bool is_ollama = StartsWith(path, "/api/") && !is_admin;
    const bool requires_auth = StartsWith(path, "/v1/") || StartsWith(path, "/api/") ||
                               path == "/metrics";
    if (requires_auth && !IsAuthorized(ctx, req)) {
        if (is_anthropic) {
            SendAnthropicError(ex, 401, "invalid x-api-key", "authentication_error");
        } else if (is_admin) {
            SendAdminError(ex, 401, "invalid API key", "invalid_api_key");
        } else if (is_ollama) {
            SendOllamaError(ex, 401, "unauthorized");
        } else {
            SendOpenAiError(ex, 401, "Incorrect API key provided", "authentication_error",
                            "invalid_api_key");
        }
        return;
    }
    if (path == "/health" || path == "/healthz" || path == "/readyz") {
        Json j = Json::Object();
        j.Set("status", "ok");
        j.Set("service", "agserve");
        j.Set("version", ctx.config.version);
        j.Set("uptime_seconds", static_cast<double>(NowMillis() - ctx.start_ms) / 1000.0);
        auto models = ctx.models ? ctx.models->List() : std::vector<std::shared_ptr<LoadedModel>>{};
        Json ids = Json::Array();
        for (const auto& m : models) ids.Push(m->id());
        j.Set("models_loaded", models.size());
        j.Set("models", std::move(ids));
        ex.SendJson(j.Dump(), 200);
        return;
    }
    if (StartsWith(path, "/v1/")) {
        if (is_anthropic) {
            HandleAnthropic(ctx, ex);
        } else {
            HandleOpenAi(ctx, ex);
        }
        return;
    }
    if (is_admin) {
        HandleAdmin(ctx, ex);
        return;
    }
    if (is_ollama) {
        HandleOllama(ctx, ex);
        return;
    }
    if (path == "/metrics") {
        HandlePrometheus(ctx, ex);
        return;
    }
    if (req.method == "GET" || req.method == "HEAD") {
        if (ServeStaticSite(ctx, ex)) return;
    }
    ex.SendError(404, "not found: " + path, "not_found");
}

}  // namespace agserve::server
