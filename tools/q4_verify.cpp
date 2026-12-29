// Numerical verification harness for Qwen4 first-token logits.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <vector>

#include "ace_context.h"
#include "qwen4.h"

using namespace agserve::runtime;

int main(int argc, char** argv) {
    std::string path = argc > 1 ? argv[1]
        : "/home/bing/文档/Strata/Models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
    std::string spec = argc > 2 ? argv[2] : "cpu";
    std::string kind_name = spec;
    int device_index = 0;
    size_t colon = spec.find(':');
    if (colon != std::string::npos) {
        kind_name = spec.substr(0, colon);
        device_index = std::atoi(spec.substr(colon + 1).c_str());
    }
    agserve::core::DeviceKind kind = agserve::core::DeviceKind::kUnknown;
    if (kind_name == "cpu") kind = agserve::core::DeviceKind::kCpu;
    else if (kind_name == "cuda") kind = agserve::core::DeviceKind::kCuda;
    else if (kind_name == "hip") kind = agserve::core::DeviceKind::kHip;
    else if (kind_name == "vulkan") kind = agserve::core::DeviceKind::kVulkan;
    else if (kind_name == "opencl") kind = agserve::core::DeviceKind::kOpenCL;
    AceRuntime& rt = AceRuntime::Instance();
    const AceDeviceRef* dev = rt.Find(kind, device_index);
    if (!dev) { std::fprintf(stderr, "device %s not found\n", spec.c_str()); return 1; }
    std::printf("device = %s (%s:%d)\n", dev->name.c_str(), kind_name.c_str(), device_index);

    std::unique_ptr<Qwen4Model> model;
    auto st = LoadQwen4Runtime(path, *dev, &model, true);
    if (!st.ok()) { std::fprintf(stderr, "load failed: %s\n", st.ToString().c_str()); return 1; }

    int block_size = 16;
    int n_qsa = 0;
    for (auto& l : model->layers) if (l.is_qsa) ++n_qsa;
    int kv_blocks = 64;
    Qwen4KvCache kv;
    st = kv.Init(*dev, n_qsa, model->cfg.qsa_kv_heads, model->cfg.qsa_head_dim,
                 block_size, kv_blocks);
    if (!st.ok()) { std::fprintf(stderr, "kv init failed: %s\n", st.ToString().c_str()); return 1; }
    int max_blocks = kv.max_blocks_per_seq(model->cfg.max_positions);
    auto exec_res = Qwen4Executor::Create(*model, *dev, 16, 2, max_blocks, block_size, kv);
    if (!exec_res.ok()) { std::fprintf(stderr, "exec failed: %s\n", exec_res.status().ToString().c_str()); return 1; }
    auto exec = std::move(exec_res.value());
    std::vector<Qwen4SlotState> slots(2);

    std::vector<int32_t> tokens = {1, 2, 3, 4};
    std::vector<int32_t> positions = {0, 1, 2, 3};
    std::vector<int32_t> seq_ids(4, 0);
    std::vector<int32_t> state_slots(4, 0);
    std::vector<int32_t> sample_rows = {3};
    std::vector<int32_t> bt(static_cast<size_t>(max_blocks), 0);
    int blk = kv.AllocBlock();
    bt[0] = blk;
    std::vector<float> logits;
    st = exec->ForwardBatch(tokens, positions, seq_ids, sample_rows, state_slots,
                            bt, 1, slots, &logits);
    if (!st.ok()) { std::fprintf(stderr, "forward failed: %s\n", st.ToString().c_str()); return 1; }
    int vocab = model->cfg.vocab;
    if (static_cast<int>(logits.size()) != vocab) {
        std::fprintf(stderr, "unexpected logits size %zu vs %d\n", logits.size(), vocab);
        return 1;
    }
    int best = 0;
    for (int i = 1; i < vocab; ++i) if (logits[static_cast<size_t>(i)] > logits[static_cast<size_t>(best)]) best = i;
    std::printf("argmax = %d, logit = %.6f\n", best, logits[static_cast<size_t>(best)]);
    std::vector<std::pair<float, int>> top;
    for (int i = 0; i < vocab; ++i) top.push_back({logits[static_cast<size_t>(i)], i});
    std::sort(top.begin(), top.end(), [](auto& a, auto& b) { return a.first > b.first; });
    for (int i = 0; i < 10; ++i) std::printf("  top[%d] = %d  %.6f\n", i, top[static_cast<size_t>(i)].second, top[static_cast<size_t>(i)].first);
    std::printf("logit[5] = %.6f\n", logits[5]);
    std::printf("logit[984] = %.6f\n", logits[984]);
    if (argc > 3) {
        FILE* f = std::fopen(argv[3], "wb");
        std::fwrite(logits.data(), sizeof(float), logits.size(), f);
        std::fclose(f);
        std::printf("wrote %s\n", argv[3]);
    }
    int expected = 5;
    const char* env_expected = std::getenv("AGSERVE_EXPECT_TOKEN");
    if (env_expected) expected = std::atoi(env_expected);
    if (argc > 4) expected = std::atoi(argv[4]);
    std::printf("expected argmax = %d\n", expected);
    if (best != expected) return 2;

    if (std::getenv("Q4_VERIFY_MULTI")) {
        auto run = [&](const std::vector<int32_t>& tk, const std::vector<int32_t>& pos,
                       const std::vector<int32_t>& sq, const std::vector<int32_t>& sr,
                       const std::vector<int32_t>& sl, const std::vector<int32_t>& btab,
                       int nseq, std::vector<Qwen4SlotState>& st,
                       std::vector<float>* out) -> bool {
            Status r = exec->ForwardBatch(tk, pos, sq, sr, sl, btab, nseq, st, out);
            if (!r.ok()) {
                std::fprintf(stderr, "multi forward failed: %s\n", r.ToString().c_str());
                return false;
            }
            return true;
        };
        auto reset = [&](std::vector<Qwen4SlotState>& st) {
            for (int s = 0; s < 2; ++s) exec->ResetSlot(s);
            for (auto& x : st) x = Qwen4SlotState{};
        };
        auto argmax_of = [&](const std::vector<float>& v, size_t row) {
            int mxi = 0;
            for (int i = 1; i < vocab; ++i) {
                if (v[row * static_cast<size_t>(vocab) + static_cast<size_t>(i)] >
                    v[row * static_cast<size_t>(vocab) + static_cast<size_t>(mxi)]) mxi = i;
            }
            return mxi;
        };
        auto maxdiff = [&](const std::vector<float>& a, size_t ra,
                           const std::vector<float>& b, size_t rb) {
            float d = 0.0f;
            size_t base_a = ra * static_cast<size_t>(vocab);
            size_t base_b = rb * static_cast<size_t>(vocab);
            for (int i = 0; i < vocab; ++i) {
                float x = a[base_a + static_cast<size_t>(i)] - b[base_b + static_cast<size_t>(i)];
                if (x < 0.0f) x = -x;
                if (x > d) d = x;
            }
            return d;
        };
        int blkA = kv.AllocBlock();
        int blkB = kv.AllocBlock();
        std::vector<int32_t> btA(static_cast<size_t>(max_blocks), 0);
        std::vector<int32_t> btB(static_cast<size_t>(max_blocks), 0);
        btA[0] = blkA;
        btB[0] = blkB;
        std::vector<int32_t> btAB = btA;
        btAB.insert(btAB.end(), btB.begin(), btB.end());
        std::vector<Qwen4SlotState> mslots(2);
        std::vector<float> a_single, b_single, ab, a_reuse;
        std::vector<int32_t> tokA = {1, 2}, posA = {0, 1}, sqA = {0, 0}, srA = {1}, slA = {0, 0};
        std::vector<int32_t> tokB = {3, 4}, posB = {0, 1}, sqB = {0, 0}, srB = {1}, slB = {0, 0};
        reset(mslots);
        if (!run(tokA, posA, sqA, srA, slA, btA, 1, mslots, &a_single)) return 1;
        reset(mslots);
        if (!run(tokB, posB, sqB, srB, slB, btB, 1, mslots, &b_single)) return 1;
        reset(mslots);
        std::vector<int32_t> tokAB = {1, 3, 2, 4};
        std::vector<int32_t> posAB = {0, 0, 1, 1};
        std::vector<int32_t> sqAB = {0, 1, 0, 1};
        std::vector<int32_t> srAB = {2, 3};
        std::vector<int32_t> slAB = {0, 1, 0, 1};
        if (!run(tokAB, posAB, sqAB, srAB, slAB, btAB, 2, mslots, &ab)) return 1;
        float dA = maxdiff(ab, 0, a_single, 0);
        float dB = maxdiff(ab, 1, b_single, 0);
        int amA = argmax_of(ab, 0), amB = argmax_of(ab, 1);
        int asA = argmax_of(a_single, 0), asB = argmax_of(b_single, 0);
        std::printf("multi A: maxdiff=%.6f argmax=%d/%d\n", dA, amA, asA);
        std::printf("multi B: maxdiff=%.6f argmax=%d/%d\n", dB, amB, asB);
        bool ok = amA == asA && amB == asB && dA < 1e-2f && dB < 1e-2f;
        // Reuse slot 1 after reset: must reproduce sequence A alone.
        exec->ResetSlot(1);
        mslots[1] = Qwen4SlotState{};
        std::vector<int32_t> slA1 = {1, 1};
        if (!run(tokA, posA, sqA, srA, slA1, btA, 1, mslots, &a_reuse)) return 1;
        float dR = maxdiff(a_reuse, 0, a_single, 0);
        int amR = argmax_of(a_reuse, 0);
        std::printf("slot reuse A: maxdiff=%.6f argmax=%d/%d\n", dR, amR, asA);
        ok = ok && amR == asA && dR < 1e-2f;
        return ok ? 0 : 2;
    }
    return 0;
}
