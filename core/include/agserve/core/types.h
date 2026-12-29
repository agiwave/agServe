#pragma once

#include <cstddef>
#include <cstdint>

namespace agserve::core {

// Opaque handles: core never exposes concrete backend types. The runtime and
// modules interpret them (modules do so through their own AgCompute bridge).
using DeviceHandle = void*;
using BufferHandle = void*;

enum class DeviceKind : int32_t {
    kCpu = 0,
    kCuda = 1,
    kOpenCL = 2,
    kVulkan = 3,
    kHip = 4,
    kUnknown = 5,
};

inline const char* DeviceKindName(DeviceKind kind) {
    switch (kind) {
        case DeviceKind::kCpu: return "cpu";
        case DeviceKind::kCuda: return "cuda";
        case DeviceKind::kOpenCL: return "opencl";
        case DeviceKind::kVulkan: return "vulkan";
        case DeviceKind::kHip: return "hip";
        default: return "unknown";
    }
}

struct DeviceInfo {
    DeviceKind kind = DeviceKind::kUnknown;
    int32_t index = 0;
    char name[256] = {0};
    size_t total_memory = 0;
    bool supports_float16 = false;
};

// Logical tensor data types. Activations in the engine are F32; weights use
// either F32/F16 or a block quantized layout described by QuantFormat.
enum class DType : int32_t {
    kF32 = 0,
    kF16 = 1,
    kBF16 = 2,
};

enum class QuantFormat : int32_t {
    kF32 = 0,
    kF16 = 1,
    kQ8_0 = 2,
    kQ4_0 = 3,
    kQ4_K = 4,
    kQ5_K = 5,
    kQ6_K = 6,
    kQ5_0 = 7,
    kIQ4_NL = 8,
    kIQ4_XS = 9,
    kBF16 = 10,
};

inline bool IsQuantized(QuantFormat f) {
    return f == QuantFormat::kQ8_0 || f == QuantFormat::kQ4_0 ||
           f == QuantFormat::kQ5_0 || f == QuantFormat::kQ4_K ||
           f == QuantFormat::kQ5_K || f == QuantFormat::kQ6_K ||
           f == QuantFormat::kIQ4_NL || f == QuantFormat::kIQ4_XS;
}

}  // namespace agserve::core
