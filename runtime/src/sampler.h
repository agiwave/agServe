#pragma once

#include <cstdint>
#include <random>
#include <vector>

namespace agserve::runtime {

struct SamplerConfig {
    float temperature = 0.0f;
    float top_p = 1.0f;
    int32_t top_k = 0;
    int32_t seed = 0;
};

class Sampler {
public:
    explicit Sampler(uint64_t seed = 0);
    int32_t Sample(const float* logits, int n, const SamplerConfig& config);

private:
    std::mt19937_64 rng_;
};

}  // namespace agserve::runtime
