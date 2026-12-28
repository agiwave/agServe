#include "sampler.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace agserve::runtime {

Sampler::Sampler(uint64_t seed) : rng_(seed) {}

int32_t Sampler::Sample(const float* logits, int n, const SamplerConfig& config) {
    if (n <= 0) return 0;
    if (config.temperature <= 0.0f || config.top_k == 1) {
        int32_t best = 0;
        float best_v = logits[0];
        for (int i = 1; i < n; ++i) {
            if (logits[i] > best_v) {
                best_v = logits[i];
                best = i;
            }
        }
        return best;
    }
    float inv_t = 1.0f / config.temperature;
    std::vector<int32_t> idx(static_cast<size_t>(n));
    std::iota(idx.begin(), idx.end(), 0);
    int k = config.top_k > 0 ? std::min(config.top_k, n) : n;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    idx.resize(static_cast<size_t>(k));

    std::vector<float> probs(static_cast<size_t>(k));
    float max_l = logits[idx[0]];
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        probs[static_cast<size_t>(i)] = std::exp((logits[idx[static_cast<size_t>(i)]] - max_l) * inv_t);
        sum += probs[static_cast<size_t>(i)];
    }
    if (sum <= 0.0f || !std::isfinite(sum)) return idx[0];
    for (auto& p : probs) p /= sum;

    // Top-p nucleus filtering.
    float acc = 0.0f;
    int keep = k;
    if (config.top_p > 0.0f && config.top_p < 1.0f) {
        float cumulative = 0.0f;
        for (int i = 0; i < k; ++i) {
            cumulative += probs[static_cast<size_t>(i)];
            if (cumulative >= config.top_p) {
                keep = i + 1;
                break;
            }
        }
        acc = cumulative;
    } else {
        acc = 1.0f;
    }
    (void)acc;
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng_) * (acc > 0.0f ? acc : 1.0f);
    float cdf = 0.0f;
    for (int i = 0; i < keep; ++i) {
        cdf += probs[static_cast<size_t>(i)];
        if (r <= cdf) return idx[static_cast<size_t>(i)];
    }
    return idx[static_cast<size_t>(keep - 1)];
}

}  // namespace agserve::runtime
