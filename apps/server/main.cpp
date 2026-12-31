// agserve-server: host service for the agServe LLM engine.
//
// Exposes industry-compatible APIs (OpenAI / Anthropic / Ollama), a management
// and monitoring API (`/api/admin/*`, `/metrics`), and serves the built Vue
// console (static site) from the same port.
#include <algorithm>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "api_common.h"
#include "http.h"
#include "metrics.h"
#include "model_manager.h"
#include "util.h"

namespace {

using agserve::core::Status;
using agserve::runtime::EngineOptions;
using agserve::server::ApiContext;
using agserve::server::HttpExchange;
using agserve::server::HttpServer;
using agserve::server::Metrics;
using agserve::server::ModelLoadOverrides;
using agserve::server::ModelManager;
using agserve::server::ServerConfig;

HttpServer* g_server = nullptr;

void HandleSignal(int) {
    if (g_server) g_server->RequestStop();
}

void PrintUsage(const char* prog) {
    std::printf(
        "agserve-server - agServe HTTP service (OpenAI / Anthropic / Ollama compatible)\n"
        "\n"
        "Usage: %s [options]\n"
        "\n"
        "Model loading:\n"
        "  --model FILE             Load a GGUF model at startup (repeatable)\n"
        "  --model-id ID            Explicit id for the preceding --model (optional)\n"
        "  --models-dir DIR         Directory scanned for discoverable GGUF models\n"
        "                           (repeatable; default: ./models)\n"
        "  --device SPEC            Device spec for engines: auto|cpu|cuda:0|cpu,vulkan:0\n"
        "  --placement MODE         single | layer | tensor (default: single)\n"
        "  --ple-device TOKEN       Qwen4 PLE device (cpu|hip:0|cuda:0, must be in --device;\n"
        "                           default: last device, e.g. CPU or cold GPU)\n"
        "  --cold-device TOKEN      Qwen4 cold-expert device (default: devices[1])\n"
        "  --context N              Context length override\n"
        "  --kv-blocks N            Number of paged KV blocks (0 = auto)\n"
        "  --kv-block-size N        Tokens per KV block (default: 16)\n"
        "  --max-sequences N        Max concurrent sequences (default: 8)\n"
        "  --max-batch-tokens N     Max tokens per scheduler step (default: 128)\n"
        "  --spec N                 Qwen4 speculative draft tokens per step (default: 0; dflash2: 6)\n"
        "  --draft MODE             Drafting mode: mtp | dflash2 (default: mtp)\n"
        "  --dflash2-pack FILE      DFlash2 DF2P v1 pack file (required with --draft dflash2)\n"
        "  --draft-conf F           DFlash2 selector confidence threshold (default: 0.35)\n"
        "  --vision-mmproj FILE     Qwen4 vision projector GGUF (enables image input)\n"
        "  --rope-mode N            -1 auto, 0 interleaved, 1 half-split\n"
        "\n"
        "Qwen4 placement & VRAM budget:\n"
        "  --vram-budget SPEC       Per-device budget in MiB: bare number applies to\n"
        "                           all devices, or comma list of idx:mib overrides.\n"
        "                           Weights beyond the budget stay host-resident.\n"
        "  --hot-experts N          Hot experts per layer on the main device (default 0 = auto-fit VRAM)\n"
        "  --expert-profile FILE    STRP v1 ranked (layer, expert) list\n"
        "  --layer-begin N          First layer index to load (tight-budget subsets)\n"
        "  --layer-count N          Number of layers to load (-1 = all)\n"
        "\n"
        "HTTP service:\n"
        "  --host ADDR              Bind address (default: 127.0.0.1)\n"
        "  --port PORT              Listen port (default: 8080)\n"
        "  --api-key KEY            Require this API key (Bearer / x-api-key)\n"
        "  --chat-template NAME     auto | chatml | llama | raw (default: auto)\n"
        "  --web-root DIR           Directory with the built console (dist)\n"
        "  --max-body-bytes N       Max request body size (default: 8388608)\n"
        "  --no-metrics-sampler     Disable background metrics history sampling\n"
        "\n"
        "Other:\n"
        "  --verbose                Verbose engine diagnostics\n"
        "  --version                Print version and exit\n"
        "  --help                   Show this help\n",
        prog);
}

std::string ResolveConsoleRoot(const std::string& explicit_root) {
    if (!explicit_root.empty()) return explicit_root;
    if (const char* env = std::getenv("AGSERVE_CONSOLE_ROOT")) {
        if (*env && agserve::server::DirExists(env)) return env;
    }
    const std::string exe = agserve::server::ExecutablePath();
    const std::string exe_dir = agserve::server::DirName(exe);
    const std::vector<std::string> candidates = {
        agserve::server::JoinPath(exe_dir, "console"),
        agserve::server::JoinPath(agserve::server::JoinPath(exe_dir, ".."), "console"),
        agserve::server::JoinPath(agserve::server::DirName(exe_dir), "console"),
        "apps/console/dist",
        "console",
    };
    for (const auto& dir : candidates) {
        if (agserve::server::FileExists(agserve::server::JoinPath(dir, "index.html"))) {
            return dir;
        }
    }
    return "";
}

bool ParseInt(const char* text, int64_t* out) {
    if (!text || !*text) return false;
    char* end = nullptr;
    long long v = std::strtoll(text, &end, 10);
    if (end == text || *end != '\0') return false;
    *out = v;
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    ServerConfig config;
    EngineOptions engine_opts;
    std::vector<std::pair<std::string, std::string>> startup_models;  // id (may be empty), path
    std::vector<std::string> model_dirs;
    std::string web_root_arg;
    bool run_sampler = true;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "error: %s requires a value\n", name);
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            PrintUsage(argv[0]);
            return 0;
        } else if (arg == "--version") {
            std::printf("agserve-server %s\n", config.version.c_str());
            return 0;
        } else if (arg == "--model") {
            startup_models.emplace_back("", need("--model"));
        } else if (arg == "--model-id") {
            if (!startup_models.empty()) startup_models.back().first = need("--model-id");
            else need("--model-id");
        } else if (arg == "--models-dir") {
            model_dirs.emplace_back(need("--models-dir"));
        } else if (arg == "--device" || arg == "--devices") {
            engine_opts.devices = need("--device");
        } else if (arg == "--placement") {
            engine_opts.placement = need("--placement");
        } else if (arg == "--ple-device") {
            engine_opts.ple_device = need("--ple-device");
        } else if (arg == "--cold-device") {
            engine_opts.cold_device = need("--cold-device");
        } else if (arg == "--host") {
            config.host = need("--host");
        } else if (arg == "--port") {
            int64_t v = 0;
            if (!ParseInt(need("--port"), &v) || v <= 0 || v > 65535) {
                std::fprintf(stderr, "error: invalid --port\n");
                return 2;
            }
            config.port = static_cast<int>(v);
        } else if (arg == "--api-key") {
            config.api_key = need("--api-key");
        } else if (arg == "--chat-template") {
            config.chat_template = need("--chat-template");
        } else if (arg == "--web-root") {
            web_root_arg = need("--web-root");
        } else if (arg == "--max-body-bytes") {
            int64_t v = 0;
            if (!ParseInt(need("--max-body-bytes"), &v) || v <= 0) {
                std::fprintf(stderr, "error: invalid --max-body-bytes\n");
                return 2;
            }
            config.max_body_bytes = static_cast<size_t>(v);
        } else if (arg == "--context") {
            int64_t v = 0;
            if (!ParseInt(need("--context"), &v)) return 2;
            engine_opts.context_length = static_cast<int32_t>(v);
        } else if (arg == "--kv-blocks") {
            int64_t v = 0;
            if (!ParseInt(need("--kv-blocks"), &v)) return 2;
            engine_opts.kv_blocks = static_cast<int32_t>(v);
        } else if (arg == "--kv-block-size") {
            int64_t v = 0;
            if (!ParseInt(need("--kv-block-size"), &v)) return 2;
            engine_opts.kv_block_size = static_cast<int32_t>(v);
        } else if (arg == "--max-sequences") {
            int64_t v = 0;
            if (!ParseInt(need("--max-sequences"), &v)) return 2;
            engine_opts.max_sequences = static_cast<int32_t>(v);
        } else if (arg == "--max-batch-tokens") {
            int64_t v = 0;
            if (!ParseInt(need("--max-batch-tokens"), &v)) return 2;
            engine_opts.max_batch_tokens = static_cast<int32_t>(v);
        } else if (arg == "--spec") {
            int64_t v = 0;
            if (!ParseInt(need("--spec"), &v) || v < 0) return 2;
            engine_opts.spec_tokens = static_cast<int32_t>(v);
        } else if (arg == "--draft") {
            engine_opts.draft = need("--draft");
        } else if (arg == "--dflash2-pack") {
            engine_opts.dflash2_pack = need("--dflash2-pack");
        } else if (arg == "--draft-conf") {
            engine_opts.dflash_conf = static_cast<float>(std::atof(need("--draft-conf")));
        } else if (arg == "--vision-mmproj") {
            engine_opts.vision_mmproj = need("--vision-mmproj");
        } else if (arg == "--rope-mode") {
            int64_t v = 0;
            if (!ParseInt(need("--rope-mode"), &v)) return 2;
            engine_opts.rope_mode = static_cast<int32_t>(v);
        } else if (arg == "--vram-budget") {
            // Bare number (all devices) or comma-separated idx:mib overrides.
            std::string spec = need("--vram-budget");
            size_t start = 0;
            while (start <= spec.size()) {
                size_t comma = spec.find(',', start);
                std::string tok = spec.substr(start, comma == std::string::npos
                                                     ? std::string::npos
                                                     : comma - start);
                size_t colon = tok.find(':');
                if (colon != std::string::npos) {
                    int idx = std::atoi(tok.substr(0, colon).c_str());
                    size_t mib = static_cast<size_t>(
                        std::strtoull(tok.c_str() + colon + 1, nullptr, 10));
                    if (static_cast<size_t>(idx) + 1 > engine_opts.vram_budget_mib.size()) {
                        engine_opts.vram_budget_mib.resize(static_cast<size_t>(idx) + 1, 0);
                    }
                    engine_opts.vram_budget_mib[static_cast<size_t>(idx)] = mib;
                } else if (!tok.empty()) {
                    size_t mib = static_cast<size_t>(std::strtoull(tok.c_str(), nullptr, 10));
                    engine_opts.vram_budget_mib.assign(8, 0);
                    std::fill(engine_opts.vram_budget_mib.begin(),
                              engine_opts.vram_budget_mib.end(), mib);
                }
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
        } else if (arg == "--hot-experts") {
            int64_t v = 0;
            if (!ParseInt(need("--hot-experts"), &v)) return 2;
            engine_opts.hot_experts = static_cast<int32_t>(v);
        } else if (arg == "--expert-profile") {
            engine_opts.expert_profile = need("--expert-profile");
        } else if (arg == "--layer-begin") {
            int64_t v = 0;
            if (!ParseInt(need("--layer-begin"), &v)) return 2;
            engine_opts.layer_begin = static_cast<int32_t>(v);
        } else if (arg == "--layer-count") {
            int64_t v = 0;
            if (!ParseInt(need("--layer-count"), &v)) return 2;
            engine_opts.layer_count = static_cast<int32_t>(v);
        } else if (arg == "--no-metrics-sampler") {
            run_sampler = false;
        } else if (arg == "--verbose") {
            engine_opts.verbose = true;
        } else {
            std::fprintf(stderr, "error: unknown option '%s' (use --help)\n", arg.c_str());
            return 2;
        }
    }

    if (model_dirs.empty()) model_dirs.push_back("models");

    if (!engine_opts.verbose) {
        // Keep runtime library chatter out of the service logs unless asked.
        (void)0;
    }

    ModelManager manager(engine_opts, model_dirs);
    for (const auto& entry : startup_models) {
        Status st = manager.LoadModel(entry.first, entry.second, ModelLoadOverrides{});
        if (!st.ok()) {
            std::fprintf(stderr, "error: failed to load model '%s': %s\n",
                         entry.second.c_str(), st.ToString().c_str());
            return 1;
        }
    }

    Metrics metrics;
    metrics.StartSampler();
    if (!run_sampler) metrics.StopSampler();

    const std::string console_root = ResolveConsoleRoot(web_root_arg);

    ApiContext ctx;
    ctx.config = config;
    ctx.models = &manager;
    ctx.metrics = &metrics;
    ctx.console_root = console_root;
    ctx.start_ms = agserve::server::NowMillis();

    HttpServer server(config.host, config.port, config.max_body_bytes,
                      [&ctx, &metrics](HttpExchange& ex) {
                          try {
                              agserve::server::DispatchRequest(ctx, ex);
                          } catch (const std::exception& e) {
                              if (!ex.responded()) {
                                  ex.SendError(500, std::string("internal error: ") + e.what());
                              }
                          }
                          const auto& req = ex.request();
                          metrics.RecordHttp(req.method, req.path,
                                             ex.status_code() > 0 ? ex.status_code() : 500);
                      });

    std::string start_error;
    if (!server.Start(&start_error)) {
        std::fprintf(stderr, "error: cannot listen on %s:%d: %s\n", config.host.c_str(),
                     config.port, start_error.c_str());
        return 1;
    }

    g_server = &server;
    std::signal(SIGINT, HandleSignal);
    std::signal(SIGTERM, HandleSignal);
    std::signal(SIGPIPE, SIG_IGN);

    std::printf("agserve-server %s listening on http://%s:%d\n", config.version.c_str(),
                config.host.c_str(), config.port);
    std::printf("  console : %s\n",
                console_root.empty() ? "(placeholder page; build apps/console)"
                                     : console_root.c_str());
    std::printf("  models  : %zu loaded, default=%s\n", manager.List().size(),
                manager.DefaultId().empty() ? "(none)" : manager.DefaultId().c_str());
    if (!config.api_key.empty()) std::printf("  auth    : API key required\n");
    std::printf("  APIs    : /v1/chat/completions /v1/messages /api/chat /api/admin/overview /metrics\n");
    std::fflush(stdout);

    server.Serve();

    metrics.StopSampler();
    g_server = nullptr;
    std::printf("agserve-server stopped\n");
    return 0;
}
