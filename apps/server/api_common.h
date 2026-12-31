#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "agserve/runtime/engine.h"
#include "chat_template.h"
#include "http.h"
#include "json.h"
#include "metrics.h"
#include "model_manager.h"

namespace agserve::server {

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string api_key;
    std::string chat_template = "auto";
    std::string version = "0.2.0";
    std::string web_root;
    size_t max_body_bytes = 8 * 1024 * 1024;
};

struct ApiContext {
    ServerConfig config;
    ModelManager* models = nullptr;
    Metrics* metrics = nullptr;
    // Resolved directory containing the built Vue console, empty if unavailable.
    std::string console_root;
    int64_t start_ms = 0;
};

struct GenerationOutcome {
    std::string text;
    agserve::runtime::GenerationStats stats;
    std::string finish_reason;  // stop | length | stop_sequence | cancelled | error
    std::string matched_stop;
    bool failed = false;
    bool cancelled = false;
    std::string error;
    double ttft_ms = 0.0;
    double total_ms = 0.0;
    double tokens_per_second = 0.0;
    bool client_gone = false;
};

struct RunOptions {
    std::string api;            // metric label, e.g. "openai.chat"
    std::string api_model_id;   // resolved model id
    std::string prompt_preview;
    std::vector<std::string> stop;
    bool stream = false;
    // Called for each text chunk destined for the client. Returns false when
    // the client connection is gone.
    std::function<bool(const std::string&)> on_text;
};

// Routing, auth, errors, shared helpers.
void DispatchRequest(ApiContext& ctx, HttpExchange& ex);
bool IsAuthorized(const ApiContext& ctx, const HttpRequest& req);

void SendOpenAiError(HttpExchange& ex, int status, const std::string& message,
                     const std::string& type = "invalid_request_error",
                     const std::string& code = "");
void SendAnthropicError(HttpExchange& ex, int status, const std::string& message,
                        const std::string& type = "invalid_request_error");
void SendAdminError(HttpExchange& ex, int status, const std::string& message,
                    const std::string& code = "");
void SendOllamaError(HttpExchange& ex, int status, const std::string& message);

// Runs one generation request through the model worker; updates metrics and
// handles stop sequences, cancellation and timing.
GenerationOutcome RunGeneration(const std::shared_ptr<LoadedModel>& model,
                                const std::string& prompt, const GenerationParams& params,
                                const RunOptions& options, Metrics* metrics,
                                HttpExchange* exchange,
                                const std::vector<std::vector<uint8_t>>* images = nullptr);

Json EngineInfoToJson(const agserve::runtime::EngineModelInfo& info);
std::string MakePromptPreview(const std::string& prompt, size_t max_bytes = 160);

bool ExtractTextContent(const Json& content, std::string* out, std::string* error);
bool ParseOpenAiMessages(const Json& messages, std::vector<ChatMessage>* out,
                         std::string* error);
bool ParseAnthropicMessages(const Json& system, const Json& messages,
                            std::vector<ChatMessage>* out, std::string* error);

// Route handlers.
void HandleOpenAi(ApiContext& ctx, HttpExchange& ex);
void HandleAnthropic(ApiContext& ctx, HttpExchange& ex);
void HandleOllama(ApiContext& ctx, HttpExchange& ex);
void HandleAdmin(ApiContext& ctx, HttpExchange& ex);
void HandlePrometheus(ApiContext& ctx, HttpExchange& ex);
bool ServeStaticSite(ApiContext& ctx, HttpExchange& ex);

}  // namespace agserve::server
