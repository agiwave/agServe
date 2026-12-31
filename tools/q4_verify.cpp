// Numerical verification harness for Qwen4 first-token logits.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <vector>

#include "agserve/core/op.h"

#include "ace_context.h"
#include "qwen4.h"

using namespace agserve::runtime;

int main(int argc, char** argv) {
    std::string path = argc > 1 && argv[1][0] != '\0'
        ? argv[1]
        : "/home/bing/文档/Strata/Models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
    std::string spec = argc > 2 ? argv[2] : "cpu";
    AceRuntime& rt = AceRuntime::Instance();
    auto parse_dev = [&](const std::string& s) -> const AceDeviceRef* {
        std::string kind_name = s;
        int device_index = 0;
        size_t colon = s.find(':');
        if (colon != std::string::npos) {
            kind_name = s.substr(0, colon);
            device_index = std::atoi(s.substr(colon + 1).c_str());
        }
        agserve::core::DeviceKind kind = agserve::core::DeviceKind::kUnknown;
        if (kind_name == "cpu") kind = agserve::core::DeviceKind::kCpu;
        else if (kind_name == "cuda") kind = agserve::core::DeviceKind::kCuda;
        else if (kind_name == "hip") kind = agserve::core::DeviceKind::kHip;
        else if (kind_name == "vulkan") kind = agserve::core::DeviceKind::kVulkan;
        else if (kind_name == "opencl") kind = agserve::core::DeviceKind::kOpenCL;
        return rt.Find(kind, device_index);
    };
    const char* env_place = std::getenv("Q4_VERIFY_PLACE");
    const bool hot_cold = (env_place && std::string(env_place) == "hot_cold");
    Qwen4Placement place;
    place.mode = hot_cold ? Qwen4Placement::Mode::kHotCold : Qwen4Placement::Mode::kSingle;
    const char* env_devs = std::getenv("Q4_VERIFY_DEVICES");
    std::string dev_spec = env_devs ? env_devs : spec;
    size_t start = 0;
    while (start <= dev_spec.size()) {
        size_t comma = dev_spec.find(',', start);
        std::string tok = dev_spec.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        if (!tok.empty()) {
            const AceDeviceRef* d = parse_dev(tok);
            if (!d) { std::fprintf(stderr, "device %s not found\n", tok.c_str()); return 1; }
            place.devices.push_back(d);
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    if (place.devices.empty()) { std::fprintf(stderr, "no devices selected\n"); return 1; }
    const AceDeviceRef* dev = place.devices[0];
    std::printf("device = %s (%s), placement = %s", dev->name.c_str(), dev_spec.c_str(),
                hot_cold ? "hot_cold" : "single");
    if (hot_cold && place.devices.size() > 1) {
        std::printf(" cold = %s", place.devices[1]->name.c_str());
    }
    std::printf("\n");
    // VRAM budget per device (MiB). Empty means unlimited. Accepts either a bare
    // number (applied to every selected device, or per-device when several are
    // comma-separated) or explicit "idx:mib" entries that override the bare value.
    const char* env_budget = std::getenv("Q4_VERIFY_BUDGET_MIB");
    if (env_budget && *env_budget) {
        std::string spec_b(env_budget);
        std::vector<std::pair<int, size_t>> indexed;
        std::vector<size_t> bare;
        size_t start = 0;
        while (start <= spec_b.size()) {
            size_t comma = spec_b.find(',', start);
            std::string tok = spec_b.substr(start, comma == std::string::npos
                                                 ? std::string::npos : comma - start);
            size_t colon = tok.find(':');
            if (colon != std::string::npos) {
                int idx = std::atoi(tok.substr(0, colon).c_str());
                size_t mib = static_cast<size_t>(std::strtoull(tok.c_str() + colon + 1, nullptr, 10));
                indexed.push_back({idx, mib});
            } else if (!tok.empty()) {
                bare.push_back(static_cast<size_t>(std::strtoull(tok.c_str(), nullptr, 10)));
            }
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
        size_t ndev = place.devices.size() < 1 ? 1 : place.devices.size();
        if (!bare.empty()) {
            place.vram_budget_mib.assign(ndev, 0);
            if (bare.size() == 1) {
                for (size_t i = 0; i < ndev; ++i) place.vram_budget_mib[i] = bare[0];
            } else {
                for (size_t i = 0; i < ndev && i < bare.size(); ++i) {
                    place.vram_budget_mib[i] = bare[i];
                }
            }
        }
        for (const auto& kv : indexed) {
            int idx = kv.first;
            if (static_cast<size_t>(idx) + 1 > place.vram_budget_mib.size()) {
                place.vram_budget_mib.resize(static_cast<size_t>(idx) + 1, 0);
            }
            place.vram_budget_mib[static_cast<size_t>(idx)] = kv.second;
        }
        std::printf("vram budget (MiB):");
        for (size_t v : place.vram_budget_mib) std::printf(" %zu", v);
        std::printf("\n");
    }
    if (const char* lb = std::getenv("Q4_VERIFY_LAYER_BEGIN")) place.layer_begin = std::atoi(lb);
    if (const char* lc = std::getenv("Q4_VERIFY_LAYER_COUNT")) place.layer_count = std::atoi(lc);
    if (const char* el = std::getenv("Q4_VERIFY_EXPERT_LIMIT")) {
        place.expert_limit = std::atoi(el);
    }

    if (hot_cold) {
        const char* h = std::getenv("Q4_VERIFY_HOT");
        if (h) place.hot_experts = std::atoi(h);
        const char* p = std::getenv("Q4_VERIFY_PROFILE");
        if (p) place.expert_profile = p;
        else place.expert_profile = "/home/bing/文档/Strata/Models/qwen4-35b-a3b/expert-profile-40x256.bin";
        std::printf("hot_experts = %s/layer, profile = %s\n",
                    place.hot_experts > 0 ? std::to_string(place.hot_experts).c_str() : "auto",
                    place.expert_profile.c_str());
    }
    auto role_index = [&](const char* env) -> int {
        const char* t = std::getenv(env);
        if (!t || !*t) return -1;
        std::string s(t);
        size_t colon = s.find(':');
        std::string kn = colon == std::string::npos ? s : s.substr(0, colon);
        int idx = colon == std::string::npos ? 0 : std::atoi(s.c_str() + colon + 1);
        if (kn == "rocm") kn = "hip";
        for (size_t i = 0; i < place.devices.size(); ++i) {
            if (agserve::core::DeviceKindName(place.devices[i]->kind) == kn &&
                place.devices[i]->index == idx) {
                return static_cast<int>(i);
            }
        }
        return -1;
    };
    place.ple_device = role_index("Q4_VERIFY_PLE_DEVICE");
    place.cold_device = role_index("Q4_VERIFY_COLD_DEVICE");

    std::unique_ptr<Qwen4Model> model;
    auto st = LoadQwen4Runtime(path, place, &model, true);
    if (!st.ok()) { std::fprintf(stderr, "load failed: %s\n", st.ToString().c_str()); return 1; }
    std::printf("roles: main=0, cold=%d, ple=%d, hot_cold=%s, ple_table=%s\n",
                model->cold_device, model->ple_device,
                model->hot_cold_experts ? "split" : "whole-main",
                model->ple_table_dev ? "device" : "host");

    int block_size = 16;
    int n_qsa = 0;
    for (auto& l : model->layers) if (l.is_qsa) ++n_qsa;
    int kv_blocks = 64;
    Qwen4KvCache kv;
    std::vector<const AceDeviceRef*> kv_devs(static_cast<size_t>(n_qsa), dev);
    st = kv.Init(kv_devs, model->cfg.qsa_kv_heads, model->cfg.qsa_head_dim,
                 block_size, kv_blocks);
    if (!st.ok()) { std::fprintf(stderr, "kv init failed: %s\n", st.ToString().c_str()); return 1; }
    int max_blocks = kv.max_blocks_per_seq(model->cfg.max_positions);
    auto exec_res = Qwen4Executor::Create(*model, place, 16, 2, max_blocks, block_size, kv);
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
    if (model->layer_begin != 0 || model->layer_end != model->cfg.n_layers) {
        std::printf("partial layer run [%d, %d) of %d: forward OK (logits not produced)\n",
                    model->layer_begin, model->layer_end, model->cfg.n_layers);
        return 0;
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
    if (const char* ref_path = std::getenv("Q4_VERIFY_REF_LOGITS")) {
        FILE* rf = std::fopen(ref_path, "rb");
        if (rf) {
            std::vector<float> ref(static_cast<size_t>(vocab));
            if (std::fread(ref.data(), sizeof(float), ref.size(), rf) == ref.size()) {
                float md = 0.0f;
                for (int i = 0; i < vocab; ++i) {
                    float d = logits[static_cast<size_t>(i)] - ref[static_cast<size_t>(i)];
                    if (d < 0.0f) d = -d;
                    if (d > md) md = d;
                }
                std::printf("ref maxdiff = %.6f (%s)\n", md, ref_path);
            }
            std::fclose(rf);
        }
    }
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

    if (std::getenv("Q4_VERIFY_MTP")) {
        if (!exec->has_mtp()) {
            std::printf("[mtp] model has no MTP draft block; skipped\n");
        } else {
            auto argmax_of = [&](const std::vector<float>& lg) {
                int bi = 0;
                for (int i = 1; i < vocab; ++i) {
                    if (lg[static_cast<size_t>(i)] > lg[static_cast<size_t>(bi)]) bi = i;
                }
                return bi;
            };
            std::vector<float> cur_logits = logits;
            std::vector<float> mtp_logits;
            std::vector<float> next_logits;
            std::vector<int32_t> one_slot = {0};
            std::vector<int32_t> one_row = {0};
            int cur_pos = 3;
            int cur_row = 3;
            // Prefill the MTP layer KV for the prompt positions 0..2: R_p and
            // the token at p+1 (the next prompt token).
            for (int p = 0; p < 3; ++p) {
                st = exec->MtpDraft(tokens[static_cast<size_t>(p + 1)], p, 0, bt, p, &mtp_logits);
                if (!st.ok()) {
                    std::fprintf(stderr, "[mtp] prefill step %d failed: %s\n", p, st.ToString().c_str());
                    return 1;
                }
            }
            int accepted = 0;
            const int steps = 8;
            for (int i = 0; i < steps; ++i) {
                int t_next = argmax_of(cur_logits);
                st = exec->MtpDraft(t_next, cur_pos, 0, bt, cur_row, &mtp_logits);
                if (!st.ok()) {
                    std::fprintf(stderr, "[mtp] draft step %d failed: %s\n", i, st.ToString().c_str());
                    return 1;
                }
                int draft = argmax_of(mtp_logits);
                ++cur_pos;
                cur_row = 0;
                st = exec->ForwardBatch({t_next}, {cur_pos}, {0}, one_row, one_slot,
                                        bt, 1, slots, &next_logits);
                if (!st.ok()) {
                    std::fprintf(stderr, "[mtp] decode step %d failed: %s\n", i, st.ToString().c_str());
                    return 1;
                }
                int target = argmax_of(next_logits);
                bool ok = (draft == target);
                if (ok) ++accepted;
                std::printf("[mtp] step %d pos=%d token=%d draft=%d target=%d %s\n",
                            i, cur_pos - 1, t_next, draft, target, ok ? "OK" : "MISS");
                cur_logits.swap(next_logits);
            }
            std::printf("[mtp] draft acceptance %d/%d\n", accepted, steps);
        }
    }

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
    if (std::getenv("Q4_VERIFY_DECODE")) {
        // Incremental-decode consistency suite:
        //  A. one decode step must equal a fresh full prefill of the same tokens;
        //  B. chunked prefill must equal single-chunk prefill (KV append + positions);
        //  C. a multi-block sequence decoded past the first KV block must match a
        //     freshly built sequence using different chunk boundaries.
        int vocab_l = vocab;
        auto argmax_row = [&](const std::vector<float>& v, size_t row) {
            int mxi = 0;
            for (int i = 1; i < vocab_l; ++i) {
                if (v[row * static_cast<size_t>(vocab_l) + static_cast<size_t>(i)] >
                    v[row * static_cast<size_t>(vocab_l) + static_cast<size_t>(mxi)]) mxi = i;
            }
            return mxi;
        };
        auto maxdiff_row = [&](const std::vector<float>& a, size_t ra,
                               const std::vector<float>& b, size_t rb) {
            float d = 0.0f;
            size_t base_a = ra * static_cast<size_t>(vocab_l);
            size_t base_b = rb * static_cast<size_t>(vocab_l);
            for (int i = 0; i < vocab_l; ++i) {
                float x = a[base_a + static_cast<size_t>(i)] - b[base_b + static_cast<size_t>(i)];
                if (x < 0.0f) x = -x;
                if (x > d) d = x;
            }
            return d;
        };
        auto bt_for = [&](const std::vector<int>& blocks) {
            std::vector<int32_t> bt(static_cast<size_t>(max_blocks), 0);
            for (size_t i = 0; i < blocks.size() && i < bt.size(); ++i) {
                bt[i] = blocks[i];
            }
            return bt;
        };
        bool ok = true;
        std::vector<float> logits_buf;
        // The golden run above left recurrent state in slot 0; every test below
        // starts from explicitly zeroed slots.
        exec->ResetSlot(0);
        exec->ResetSlot(1);

        // ---- Test A: incremental decode step vs fresh prefill ----
        std::vector<Qwen4SlotState> slotsA(2);
        std::vector<int> blocksA0(2, 0), blocksA1(2, 0);
        blocksA0[0] = kv.AllocBlock();
        blocksA1[0] = kv.AllocBlock();
        std::vector<int32_t> btA = bt_for(blocksA0);
        {
            std::vector<int32_t> tok = {1, 2, 3, 4};
            std::vector<int32_t> pos = {0, 1, 2, 3};
            std::vector<int32_t> sq(4, 0), sl(4, 0), sr = {3};
            std::vector<float> l1;
            Status r = exec->ForwardBatch(tok, pos, sq, sr, sl, btA, 1, slotsA, &l1);
            if (!r.ok()) { std::fprintf(stderr, "A prefill failed: %s\n", r.ToString().c_str()); return 1; }
            int t1 = argmax_row(l1, 0);
            std::vector<int32_t> tokD = {t1}, posD = {4}, sqD = {0}, slD = {0}, srD = {0};
            std::vector<float> l2;
            r = exec->ForwardBatch(tokD, posD, sqD, srD, slD, btA, 1, slotsA, &l2);
            if (!r.ok()) { std::fprintf(stderr, "A decode failed: %s\n", r.ToString().c_str()); return 1; }
            int t2 = argmax_row(l2, 0);
            std::vector<int32_t> btB = bt_for(blocksA1);
            std::vector<Qwen4SlotState> slotsB(2);
            // Zero slot 0's device state so the fresh prefill starts clean.
            exec->ResetSlot(0);
            std::vector<int32_t> tokF = {1, 2, 3, 4, t1};
            std::vector<int32_t> posF = {0, 1, 2, 3, 4};
            std::vector<int32_t> sqF(5, 0), slF(5, 0), srF = {4};
            std::vector<float> l3;
            r = exec->ForwardBatch(tokF, posF, sqF, srF, slF, btB, 1, slotsB, &l3);
            if (!r.ok()) { std::fprintf(stderr, "A fresh failed: %s\n", r.ToString().c_str()); return 1; }
            int t3 = argmax_row(l3, 0);
            float dA = maxdiff_row(l2, 0, l3, 0);
            std::printf("decode A: t1=%d t2=%d fresh=%d maxdiff=%.6f\n", t1, t2, t3, dA);
            ok = ok && t2 == t3 && dA < 5e-2f;
        }

        // ---- Test B: chunked prefill invariance (16 tokens as 16 vs 8+8) ----
        {
            exec->ResetSlot(0);
            exec->ResetSlot(1);
            std::vector<int32_t> tok16, pos16;
            for (int i = 0; i < 16; ++i) {
                tok16.push_back(1000 + i * 37);
                pos16.push_back(i);
            }
            std::vector<int> blk(4, 0);
            blk[0] = kv.AllocBlock();
            blk[1] = kv.AllocBlock();
            std::vector<int> blk2(4, 0);
            blk2[0] = kv.AllocBlock();
            blk2[1] = kv.AllocBlock();
            std::vector<int32_t> bt = bt_for(blk);
            std::vector<int32_t> bt2 = bt_for(blk2);
            // Single 16-token chunk in slot 0.
            std::vector<Qwen4SlotState> s1(2);
            std::vector<int32_t> sq(16, 0), sl(16, 0), sr = {15};
            std::vector<float> l_one;
            Status r = exec->ForwardBatch(tok16, pos16, sq, sr, sl, bt, 1, s1, &l_one);
            if (!r.ok()) { std::fprintf(stderr, "B one failed: %s\n", r.ToString().c_str()); return 1; }
            // Two 8-token chunks in slot 1.
            exec->ResetSlot(1);
            std::vector<Qwen4SlotState> s2(2);
            std::vector<float> l_two;
            {
                std::vector<int32_t> tok(tok16.begin(), tok16.begin() + 8);
                std::vector<int32_t> pos(pos16.begin(), pos16.begin() + 8);
                std::vector<int32_t> sqq(8, 0), sll(8, 1), srr = {7};
                r = exec->ForwardBatch(tok, pos, sqq, srr, sll, bt2, 1, s2, &l_two);
                if (!r.ok()) { std::fprintf(stderr, "B chunk1 failed: %s\n", r.ToString().c_str()); return 1; }
                std::vector<int32_t> tok2(tok16.begin() + 8, tok16.end());
                std::vector<int32_t> pos2(pos16.begin() + 8, pos16.end());
                std::vector<int32_t> sqq2(8, 0), sll2(8, 1), srr2 = {7};
                r = exec->ForwardBatch(tok2, pos2, sqq2, srr2, sll2, bt2, 1, s2, &l_two);
                if (!r.ok()) { std::fprintf(stderr, "B chunk2 failed: %s\n", r.ToString().c_str()); return 1; }
            }
            int a1 = argmax_row(l_one, 0), a2 = argmax_row(l_two, 0);
            float dB = maxdiff_row(l_one, 0, l_two, 0);
            std::printf("decode B: one=%d chunked=%d maxdiff=%.6f\n", a1, a2, dB);
            ok = ok && a1 == a2 && dB < 5e-2f;
        }

        // ---- Test C: multi-block decode with different chunking ----
        {
            exec->ResetSlot(0);
            exec->ResetSlot(1);
            std::vector<int32_t> tok20, pos20;
            for (int i = 0; i < 20; ++i) {
                tok20.push_back(2000 + i * 53);
                pos20.push_back(i);
            }
            std::vector<int> blkC(2, 0), blkD(2, 0);
            blkC[0] = kv.AllocBlock();
            blkC[1] = kv.AllocBlock();
            blkD[0] = kv.AllocBlock();
            blkD[1] = kv.AllocBlock();
            std::vector<int32_t> btC = bt_for(blkC);
            std::vector<int32_t> btD = bt_for(blkD);
            // Sequence C: chunks 16+4 in slot 0, then one decode step at pos 20.
            std::vector<Qwen4SlotState> sC(2);
            std::vector<float> lC;
            {
                std::vector<int32_t> sq(16, 0), sl(16, 0), sr = {15};
                Status r = exec->ForwardBatch(
                    std::vector<int32_t>(tok20.begin(), tok20.begin() + 16),
                    std::vector<int32_t>(pos20.begin(), pos20.begin() + 16),
                    sq, sr, sl, btC, 1, sC, &lC);
                if (!r.ok()) { std::fprintf(stderr, "C prefill1 failed: %s\n", r.ToString().c_str()); return 1; }
                std::vector<int32_t> sq2(4, 0), sl2(4, 0), sr2 = {3};
                r = exec->ForwardBatch(
                    std::vector<int32_t>(tok20.begin() + 16, tok20.end()),
                    std::vector<int32_t>(pos20.begin() + 16, pos20.end()),
                    sq2, sr2, sl2, btC, 1, sC, &lC);
                if (!r.ok()) { std::fprintf(stderr, "C prefill2 failed: %s\n", r.ToString().c_str()); return 1; }
                std::vector<int32_t> tokD = {3000 + 7}, posD = {20}, sqD = {0}, slD = {0}, srD = {0};
                r = exec->ForwardBatch(tokD, posD, sqD, srD, slD, btC, 1, sC, &lC);
                if (!r.ok()) { std::fprintf(stderr, "C decode failed: %s\n", r.ToString().c_str()); return 1; }
            }
            // Sequence D (fresh slot 1): chunks 8+4+4+4, then the same decode step.
            exec->ResetSlot(1);
            std::vector<Qwen4SlotState> sD(2);
            std::vector<float> lD;
            {
                const int bounds[] = {0, 8, 12, 16, 20};
                for (int c = 0; c < 4; ++c) {
                    int a = bounds[c], b = bounds[c + 1];
                    std::vector<int32_t> tok(tok20.begin() + a, tok20.begin() + b);
                    std::vector<int32_t> pos(pos20.begin() + a, pos20.begin() + b);
                    std::vector<int32_t> sq(b - a, 0), sl(b - a, 1);
                    std::vector<int32_t> sr = {b - 1};
                    Status r = exec->ForwardBatch(tok, pos, sq, sr, sl, btD, 1, sD, &lD);
                    if (!r.ok()) { std::fprintf(stderr, "D chunk %d failed: %s\n", c, r.ToString().c_str()); return 1; }
                }
                std::vector<int32_t> tokD = {3000 + 7}, posD = {20}, sqD = {0}, slD = {1}, srD = {0};
                Status r = exec->ForwardBatch(tokD, posD, sqD, srD, slD, btD, 1, sD, &lD);
                if (!r.ok()) { std::fprintf(stderr, "D decode failed: %s\n", r.ToString().c_str()); return 1; }
            }
            int aC = argmax_row(lC, 0), aD = argmax_row(lD, 0);
            float dC = maxdiff_row(lC, 0, lD, 0);
            std::printf("decode C: chunked16+4=%d chunked8x=%d maxdiff=%.6f\n", aC, aD, dC);
            ok = ok && aC == aD && dC < 5e-2f;
        }

        std::printf("decode suite: %s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 2;
    }
    return 0;
}
