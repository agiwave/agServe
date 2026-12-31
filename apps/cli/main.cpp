// agServe CLI: run inference with a GGUF model on AgCompute.
#include <cinttypes>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "agserve/core/op.h"
#include "agserve/core/registry.h"
#include "agserve/runtime/engine.h"

namespace {

using agserve::runtime::Engine;
using agserve::runtime::EngineOptions;
using agserve::runtime::GenerationConfig;
using agserve::runtime::GenerationStats;
using agserve::runtime::TokenEvent;

void PrintUsage(const char* prog) {
    std::fprintf(stderr,
        "agserve - LLM inference engine powered by AgCompute\n"
        "Usage: %s --model <path.gguf> [options]\n"
        "Options:\n"
        "  --model <path>           GGUF model path (required)\n"
        "  --prompt <text>          Prompt text (raw completion)\n"
        "  --chat                   Wrap prompt in Qwen chat template\n"
        "  --system <text>          System prompt for --chat (default: You are a helpful assistant.)\n"
        "  --max-tokens <n>         Max new tokens (default 64)\n"
        "  --temperature <f>        Sampling temperature (default 0 -> greedy)\n"
        "  --top-p <f>              Nucleus sampling p (default 0.9)\n"
        "  --top-k <n>              Top-k sampling (default 40)\n"
        "  --seed <n>               Sampling seed\n"
        "  --device <spec>          auto | cpu | cuda:0 | cpu,cuda:0 (default auto)\n"
        "  --placement <mode>       single | layer | tensor (default single)\n"
        "  --context <n>            Context length override\n"
        "  --max-batch-tokens <n>   Scheduler token budget (default 128)\n"
        "  --spec <n>               Qwen4 speculative draft tokens (default 0; dflash2: 6)\n"
        "  --draft <mode>           Drafting mode: mtp | dflash2 (default mtp)\n"
        "  --dflash2-pack <path>    DFlash2 DF2P v1 pack file\n"
        "  --draft-conf <f>         DFlash2 selector confidence threshold (default 0.35)\n"
        "  --kv-block-size <n>      Paged KV block size (default 16)\n"
        "  --kv-blocks <n>          Paged KV block count (default 256)\n"
        "  --rope-mode <0|1>        RoPE layout override (default 0)\n"
        "  --no-stream              Disable streaming output\n"
        "  --info                   Print engine description and exit\n"
        "  --modules                List registered compute modules and exit\n"
        "  --help                   Show this help\n",
        prog);
}

std::string ReadFile(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string FormatChat(const std::string& system, const std::string& user) {
    std::string out;
    out += "<|im_start|>system\n" + system + "<|im_end|>\n";
    out += "<|im_start|>user\n" + user + "<|im_end|>\n";
    out += "<|im_start|>assistant\n";
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc <= 1) {
        PrintUsage(argv[0]);
        return 1;
    }
    (void)ReadFile;
    EngineOptions opts;
    GenerationConfig gen;
    gen.max_new_tokens = 64;
    gen.temperature = 0.0f;
    std::string prompt;
    std::string system = "You are a helpful assistant.";
    bool chat = false;
    bool info_only = false;
    bool modules_only = false;
    bool stream = true;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", what);
                std::exit(1);
            }
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            PrintUsage(argv[0]);
            return 0;
        } else if (arg == "--model") {
            opts.model_path = next("--model");
        } else if (arg == "--prompt") {
            prompt = next("--prompt");
        } else if (arg == "--chat") {
            chat = true;
        } else if (arg == "--system") {
            system = next("--system");
        } else if (arg == "--max-tokens") {
            gen.max_new_tokens = std::stoi(next("--max-tokens"));
        } else if (arg == "--temperature") {
            gen.temperature = std::stof(next("--temperature"));
        } else if (arg == "--top-p") {
            gen.top_p = std::stof(next("--top-p"));
        } else if (arg == "--top-k") {
            gen.top_k = std::stoi(next("--top-k"));
        } else if (arg == "--seed") {
            gen.seed = std::stoi(next("--seed"));
        } else if (arg == "--device") {
            opts.devices = next("--device");
        } else if (arg == "--placement") {
            opts.placement = next("--placement");
        } else if (arg == "--context") {
            opts.context_length = std::stoi(next("--context"));
        } else if (arg == "--max-batch-tokens") {
            opts.max_batch_tokens = std::stoi(next("--max-batch-tokens"));
        } else if (arg == "--spec") {
            opts.spec_tokens = std::stoi(next("--spec"));
        } else if (arg == "--draft") {
            opts.draft = next("--draft");
        } else if (arg == "--dflash2-pack") {
            opts.dflash2_pack = next("--dflash2-pack");
        } else if (arg == "--draft-conf") {
            opts.dflash_conf = std::stof(next("--draft-conf"));
        } else if (arg == "--kv-block-size") {
            opts.kv_block_size = std::stoi(next("--kv-block-size"));
        } else if (arg == "--kv-blocks") {
            opts.kv_blocks = std::stoi(next("--kv-blocks"));
        } else if (arg == "--rope-mode") {
            opts.rope_mode = std::stoi(next("--rope-mode"));
        } else if (arg == "--no-stream") {
            stream = false;
        } else if (arg == "--info") {
            info_only = true;
        } else if (arg == "--modules") {
            modules_only = true;
        } else if (arg == "--verbose") {
            opts.verbose = true;
        } else {
            std::fprintf(stderr, "unknown option: %s\n", arg.c_str());
            PrintUsage(argv[0]);
            return 1;
        }
    }

    if (modules_only) {
        for (const auto& info :
             agserve::core::ModuleRegistry::Instance().DescribeAll()) {
            std::printf("%s (kind=%s) ops:", info.name.c_str(), info.kind.c_str());
            for (auto op : info.ops) std::printf(" %s", agserve::core::OpCodeName(op));
            std::printf("\n");
        }
        return 0;
    }
    if (opts.model_path.empty()) {
        std::fprintf(stderr, "--model is required\n");
        PrintUsage(argv[0]);
        return 1;
    }
    if (chat) {
        prompt = FormatChat(system, prompt);
    }
    if (prompt.empty() && !info_only) {
        std::fprintf(stderr, "--prompt is required (or use --info)\n");
        return 1;
    }

    auto engine_result = Engine::Create(opts);
    if (!engine_result.ok()) {
        std::fprintf(stderr, "engine init failed: %s\n", engine_result.status().ToString().c_str());
        return 1;
    }
    std::unique_ptr<Engine> engine = std::move(engine_result.value());
    if (info_only) {
        std::printf("%s", engine->Describe().c_str());
        return 0;
    }

    auto start = std::chrono::steady_clock::now();
    auto result = engine->Generate(prompt, gen, nullptr);
    auto end = std::chrono::steady_clock::now();
    if (!result.ok()) {
        std::fprintf(stderr, "generation failed: %s\n", result.status().ToString().c_str());
        return 1;
    }
    if (stream) std::printf("%s\n", result.value().c_str());
    double sec = std::chrono::duration<double>(end - start).count();
    std::fprintf(stderr, "generated %zu chars in %.2fs\n", result.value().size(), sec);
    return 0;
}
