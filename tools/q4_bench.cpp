// Qwen4 engine throughput benchmark: prefill and decode tok/s across
// concurrency levels, driven through the public Engine API (continuous
// batching + paged KV cache + chunked prefill are all exercised).
//
// Usage: q4_bench [model_path] [devices]
// Environment:
//   Q4_BENCH_DEVICES       device spec, default "hip:0"
//   Q4_BENCH_BUDGET_MIB    per-device VRAM budget; bare number or "idx:mib" list
//   Q4_BENCH_PLACE         "hot_cold" enables two-device expert placement
//   Q4_BENCH_HOT           hot experts per layer (default 32)
//   Q4_BENCH_PROFILE       STRP v1 expert profile path
//   Q4_BENCH_CONCURRENCY   comma list, default "1,2,4,8"
//   Q4_BENCH_PREFILL       comma list of prompt lengths, default "32,512"
//   Q4_BENCH_DECODE_STEPS  decode tokens per request (default 64)
//   Q4_BENCH_KV_BLOCKS     KV block pool size (default 512)
//   Q4_BENCH_MAX_BATCH     scheduler token budget per step (default 128)
//   Q4_BENCH_MAX_SEQS      max concurrent sequences (default 8)
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "agserve/runtime/engine.h"

using namespace agserve::runtime;

namespace {

double NowSec() {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

std::vector<std::string> SplitList(const std::string& s) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start <= s.size()) {
        size_t comma = s.find(',', start);
        std::string tok = s.substr(start, comma == std::string::npos ? std::string::npos
                                                                     : comma - start);
        if (!tok.empty()) out.push_back(tok);
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

std::vector<int32_t> SyntheticPrompt(int len, int seed_shift) {
    std::vector<int32_t> ids(static_cast<size_t>(len));
    for (int i = 0; i < len; ++i) {
        // Deterministic pseudo-random ids in a safe range (never EOS 248044).
        ids[static_cast<size_t>(i)] = 1000 + ((i * 7919 + seed_shift * 104729) % 100000);
    }
    return ids;
}

struct BatchResult {
    double window_sec = 0.0;      // submit -> all finished
    double prefill_window = 0.0;  // max enqueue->first-token across requests
    double decode_window = 0.0;   // max first-token->end across requests
    int total_prompt = 0;
    int total_generated = 0;
    int finished = 0;
    double sum_decode_tps = 0.0;  // per-sequence decode tok/s average
};

// Runs `n_seqs` requests of `prompt_len` tokens each generating `gen_tokens`
// tokens, all submitted at once and driven to completion.
BatchResult RunBatch(Engine& engine, int n_seqs, int prompt_len, int gen_tokens,
                     int seed_shift) {
    BatchResult res;
    std::map<uint64_t, GenerationStats> stats;
    std::vector<uint64_t> ids;
    double t0 = NowSec();
    for (int s = 0; s < n_seqs; ++s) {
        GenerateRequest req;
        req.prompt_tokens = SyntheticPrompt(prompt_len, seed_shift + s);
        GenerationConfig cfg;
        cfg.max_new_tokens = gen_tokens;
        cfg.temperature = 0.0f;  // greedy
        cfg.seed = 1234;
        uint64_t id = engine.Submit(req, cfg, [&](const TokenEvent& ev) {
            if (ev.finished) stats[ev.request_id] = ev.stats;
        });
        ids.push_back(id);
    }
    engine.RunUntilIdle();
    double t1 = NowSec();
    res.window_sec = t1 - t0;
    for (uint64_t id : ids) {
        GenerationStats st;
        if (!engine.CollectResult(id, nullptr, &st)) continue;
        ++res.finished;
        res.total_prompt += st.prompt_tokens;
        res.total_generated += st.generated_tokens;
        res.prefill_window = std::max(res.prefill_window, st.prefill_seconds);
        res.decode_window = std::max(res.decode_window, st.decode_seconds);
        if (st.decode_seconds > 0.0 && st.generated_tokens > 0) {
            res.sum_decode_tps += static_cast<double>(st.generated_tokens) / st.decode_seconds;
        }
    }
    if (res.finished > 0) res.sum_decode_tps /= res.finished;
    return res;
}

}  // namespace

int main(int argc, char** argv) {
    std::string path = argc > 1 && argv[1][0] != '\0'
        ? argv[1]
        : "/home/bing/文档/Strata/Models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
    const char* env_devs = std::getenv("Q4_BENCH_DEVICES");
    std::string devices = argc > 2 ? argv[2] : (env_devs ? env_devs : "hip:0");

    EngineOptions opts;
    opts.model_path = path;
    opts.devices = devices;
    const bool hot_cold = std::getenv("Q4_BENCH_PLACE") &&
                          std::string(std::getenv("Q4_BENCH_PLACE")) == "hot_cold";
    opts.placement = hot_cold ? "layer" : "single";
    if (const char* h = std::getenv("Q4_BENCH_HOT")) opts.hot_experts = std::atoi(h);
    if (const char* p = std::getenv("Q4_BENCH_PROFILE")) {
        opts.expert_profile = p;
    } else if (hot_cold) {
        opts.expert_profile =
            "/home/bing/文档/Strata/Models/qwen4-35b-a3b/expert-profile-40x256.bin";
    }
    if (const char* b = std::getenv("Q4_BENCH_BUDGET_MIB")) {
        // Bare number applies to every device; "idx:mib" overrides one device.
        std::vector<std::pair<int, size_t>> indexed;
        std::vector<size_t> bare;
        for (const std::string& tok : SplitList(b)) {
            size_t colon = tok.find(':');
            if (colon != std::string::npos) {
                indexed.push_back({std::atoi(tok.substr(0, colon).c_str()),
                                   static_cast<size_t>(std::strtoull(
                                       tok.c_str() + colon + 1, nullptr, 10))});
            } else {
                bare.push_back(static_cast<size_t>(std::strtoull(tok.c_str(), nullptr, 10)));
            }
        }
        int ndev = 0;
        {
            for (char c : devices) if (c == ',') ++ndev;
            ndev += 1;
        }
        if (!bare.empty()) {
            opts.vram_budget_mib.assign(static_cast<size_t>(ndev), 0);
            if (bare.size() == 1) {
                std::fill(opts.vram_budget_mib.begin(), opts.vram_budget_mib.end(), bare[0]);
            } else {
                for (size_t i = 0; i < opts.vram_budget_mib.size() && i < bare.size(); ++i) {
                    opts.vram_budget_mib[i] = bare[i];
                }
            }
        }
        for (const auto& kv : indexed) {
            if (static_cast<size_t>(kv.first) + 1 > opts.vram_budget_mib.size()) {
                opts.vram_budget_mib.resize(static_cast<size_t>(kv.first) + 1, 0);
            }
            opts.vram_budget_mib[static_cast<size_t>(kv.first)] = kv.second;
        }
    }
    opts.kv_blocks = std::getenv("Q4_BENCH_KV_BLOCKS")
        ? std::atoi(std::getenv("Q4_BENCH_KV_BLOCKS")) : 512;
    opts.max_batch_tokens = std::getenv("Q4_BENCH_MAX_BATCH")
        ? std::atoi(std::getenv("Q4_BENCH_MAX_BATCH")) : 128;
    opts.max_sequences = std::getenv("Q4_BENCH_MAX_SEQS")
        ? std::atoi(std::getenv("Q4_BENCH_MAX_SEQS")) : 8;
    opts.verbose = false;

    std::printf("== q4_bench ==\nmodel   = %s\ndevices = %s (placement %s)\n",
                path.c_str(), devices.c_str(), opts.placement.c_str());
    std::printf("budget MiB:");
    for (size_t v : opts.vram_budget_mib) std::printf(" %zu", v);
    std::printf(" | kv_blocks=%d max_batch=%d max_seqs=%d\n", opts.kv_blocks,
                opts.max_batch_tokens, opts.max_sequences);
    std::fflush(stdout);

    auto created = Engine::Create(opts);
    if (!created.ok()) {
        std::fprintf(stderr, "engine create failed: %s\n",
                     created.status().ToString().c_str());
        return 1;
    }
    Engine& engine = *created.value();

    std::vector<int> concurrencies;
    for (const std::string& s : SplitList(std::getenv("Q4_BENCH_CONCURRENCY")
                                              ? std::getenv("Q4_BENCH_CONCURRENCY")
                                              : "1,2,4,8")) {
        concurrencies.push_back(std::atoi(s.c_str()));
    }
    std::vector<int> prefill_lens;
    for (const std::string& s : SplitList(std::getenv("Q4_BENCH_PREFILL")
                                              ? std::getenv("Q4_BENCH_PREFILL")
                                              : "32,512")) {
        prefill_lens.push_back(std::atoi(s.c_str()));
    }
    int decode_steps = std::getenv("Q4_BENCH_DECODE_STEPS")
        ? std::atoi(std::getenv("Q4_BENCH_DECODE_STEPS")) : 64;

    // Warmup: one tiny request so first-touch page-in of host-mapped weights
    // and lazy kernel setup do not pollute the measured scenarios.
    std::printf("-- warmup --\n");
    {
        BatchResult w = RunBatch(engine, 1, 8, 4, 0);
        std::printf("warmup: %d/%d finished, wall %.2fs\n", w.finished, 1, w.window_sec);
    }

    std::printf("\n== prefill throughput (max_new_tokens=1) ==\n");
    std::printf("%-6s %-4s %-12s %-12s %-10s\n", "len", "conc", "prefill_s", "tok/s", "wall_s");
    int shift = 1;
    for (int L : prefill_lens) {
        for (int C : concurrencies) {
            BatchResult r = RunBatch(engine, C, L, 1, shift++);
            double win = std::max(r.prefill_window, 1e-9);
            double tps = r.total_prompt / win;
            std::printf("%-6d %-4d %-12.3f %-12.1f %-10.3f%s\n", L, C, r.prefill_window,
                        tps, r.window_sec,
                        r.finished < C ? "  (partial)" : "");
            std::fflush(stdout);
        }
    }

    std::printf("\n== decode throughput (prompt 16 tokens) ==\n");
    std::printf("%-4s %-6s %-12s %-12s %-12s %-10s\n", "conc", "gen", "decode_s",
                "agg tok/s", "per-seq", "wall_s");
    for (int C : concurrencies) {
        BatchResult r = RunBatch(engine, C, 16, decode_steps, shift++);
        double win = std::max(r.decode_window, 1e-9);
        double agg = r.total_generated / win;
        std::printf("%-4d %-6d %-12.3f %-12.1f %-12.1f %-10.3f%s\n", C,
                    r.total_generated, r.decode_window, agg, r.sum_decode_tps,
                    r.window_sec, r.finished < C ? "  (partial)" : "");
        std::fflush(stdout);
    }

    std::printf("\nnotes: agg tok/s = total tokens / slowest request window;\n"
                "per-seq = mean of individual first-token-to-end rates.\n");
    return 0;
}