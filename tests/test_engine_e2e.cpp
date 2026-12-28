// End-to-end engine test: model load, deterministic generation, streaming
// callbacks, and multi-request continuous batching on AgCompute.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#include "agserve/runtime/engine.h"

namespace {

using agserve::runtime::Engine;
using agserve::runtime::EngineOptions;
using agserve::runtime::GenerateRequest;
using agserve::runtime::GenerationConfig;
using agserve::runtime::GenerationStats;
using agserve::runtime::TokenEvent;

std::string ChatPrompt(const std::string& user) {
    std::string out;
    out += "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n";
    out += "<|im_start|>user\n" + user + "<|im_end|>\n";
    out += "<|im_start|>assistant\n";
    return out;
}

bool FileExists(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return f.good();
}

bool IsValidUtf8(const std::string& s) {
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        int n = 0;
        if (c < 0x80) n = 1;
        else if ((c & 0xE0) == 0xC0) n = 2;
        else if ((c & 0xF0) == 0xE0) n = 3;
        else if ((c & 0xF8) == 0xF0) n = 4;
        else return false;
        if (i + static_cast<size_t>(n) > s.size()) return false;
        for (int k = 1; k < n; ++k) {
            if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) return false;
        }
        i += static_cast<size_t>(n);
    }
    return true;
}

int g_failures = 0;
void Check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    } else {
        std::printf("  ok: %s\n", msg);
    }
}

}  // namespace

int main() {
    const char* env_model = std::getenv("AGSERVE_TEST_MODEL");
    std::string model_path = env_model ? env_model : "";
    if (model_path.empty() || !FileExists(model_path)) {
        std::printf("SKIP: AGSERVE_TEST_MODEL not set or model missing (%s)\n", model_path.c_str());
        return 0;
    }

    EngineOptions opts;
    opts.model_path = model_path;
    opts.devices = "cpu";
    opts.placement = "single";
    opts.context_length = 512;
    opts.kv_block_size = 16;
    opts.kv_blocks = 64;
    opts.max_batch_tokens = 128;
    opts.max_sequences = 4;

    auto engine_res = Engine::Create(opts);
    if (!engine_res.ok()) {
        std::fprintf(stderr, "FAIL: engine init: %s\n", engine_res.status().ToString().c_str());
        return 1;
    }
    std::unique_ptr<Engine> engine = std::move(engine_res.value());
    std::printf("engine: %s", engine->Describe().c_str());

    GenerationConfig greedy;
    greedy.max_new_tokens = 24;
    greedy.temperature = 0.0f;

    // 1. Deterministic single-request generation.
    GenerationStats stats;
    std::string prompt_a = ChatPrompt("你好，请用一句话介绍你自己。");
    auto out_a = engine->Generate(prompt_a, greedy, &stats);
    if (!out_a.ok()) {
        std::fprintf(stderr, "FAIL: generate: %s\n", out_a.status().ToString().c_str());
        return 1;
    }
    Check(!out_a.value().empty(), "single generation produced text");
    Check(IsValidUtf8(out_a.value()), "generated text is valid UTF-8");
    Check(stats.generated_tokens > 0, "stats reports generated tokens");
    Check(stats.prompt_tokens > 0, "stats reports prompt tokens");
    auto out_a2 = engine->Generate(prompt_a, greedy);
    Check(out_a2.ok() && out_a2.value() == out_a.value(), "greedy generation is deterministic");

    // 2. Concurrent requests with streaming callbacks.
    const std::vector<std::string> prompts = {
        ChatPrompt("What is 2+2? Answer with one number."),
        ChatPrompt("Name one planet in the solar system."),
        ChatPrompt("你好，请用一句话介绍你自己。"),
    };
    struct Pending {
        std::string text;
        std::vector<int32_t> tokens;
        bool finished = false;
        bool finished_event = false;
    };
    std::vector<Pending> pend(prompts.size());
    std::set<uint64_t> ids;
    GenerationConfig cfg = greedy;
    cfg.max_new_tokens = 16;
    for (size_t i = 0; i < prompts.size(); ++i) {
        uint64_t id = engine->Submit(GenerateRequest{prompts[i]}, cfg,
                                     [i, &pend](const TokenEvent& ev) {
                                         if (ev.request_id == 0) return;
                                         pend[i].text += ev.text;
                                         if (ev.finished) pend[i].finished_event = true;
                                     });
        ids.insert(id);
        pend[i].finished_event = false;
    }
    Check(ids.size() == prompts.size(), "each request gets a unique id");
    Check(engine->HasPending(), "engine reports pending work");
    auto step_st = engine->RunUntilIdle();
    Check(step_st.ok(), "RunUntilIdle succeeds");
    Check(!engine->HasPending(), "no pending work after RunUntilIdle");

    for (size_t i = 0; i < prompts.size(); ++i) {
        auto expected = engine->Generate(prompts[i], cfg);
        if (!expected.ok()) {
            std::fprintf(stderr, "FAIL: reference generate %zu: %s\n", i,
                         expected.status().ToString().c_str());
            ++g_failures;
            continue;
        }
        if (pend[i].text != expected.value()) {
            std::fprintf(stderr, "concurrent[%zu]: got '%s' expected '%s'\n", i,
                         pend[i].text.c_str(), expected.value().c_str());
        }
        Check(pend[i].text == expected.value(),
              "batched streaming result matches synchronous greedy result");
        Check(IsValidUtf8(pend[i].text), "streamed text is valid UTF-8");
    }

    if (g_failures == 0) {
        std::printf("PASS\n");
        return 0;
    }
    std::fprintf(stderr, "FAILED: %d checks\n", g_failures);
    return 1;
}
