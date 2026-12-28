#pragma once

// Module-side bridge between core opaque handles and AgCompute C API types.
// This is the only place where modules couple to the compute backend; core
// headers stay backend-agnostic.

#include <ace.h>

#include <cstddef>
#include <cstdint>
#include <string>

#include "agserve/core/op.h"
#include "agserve/core/status.h"
#include "agserve/core/types.h"

namespace agserve::modules {

inline ace_device_t AceDevice(core::DeviceHandle h) {
    return reinterpret_cast<ace_device_t>(h);
}

inline ace_buffer_t AceBuffer(core::BufferHandle h) {
    return reinterpret_cast<ace_buffer_t>(h);
}

inline ace_device_props_t DeviceProps(ace_device_t dev) {
    ace_device_props_t props{};
    if (dev) ace_device_props(dev, &props);
    return props;
}

inline bool IsCpuDevice(ace_device_t dev) {
    return DeviceProps(dev).type == ACE_DEVICE_CPU;
}

inline ace_launch_config_t MakeLaunch1D(size_t threads, size_t block) {
    ace_launch_config_t cfg{};
    if (threads == 0) threads = 1;
    if (block == 0) block = 1;
    cfg.grid[0] = (threads + block - 1) / block;
    cfg.grid[1] = 1;
    cfg.grid[2] = 1;
    cfg.block[0] = block;
    cfg.block[1] = 1;
    cfg.block[2] = 1;
    cfg.shared_mem = 0;
    cfg.dtype2 = ACE_DTYPE_AUTO;
    return cfg;
}

inline ace_error_t LaunchKernel(ace_device_t dev, ace_kernel_t kernel,
                                ace_dtype_t dtype, size_t threads, size_t block,
                                void** args, int* sizes, int nargs,
                                ace_dtype_t dtype2 = ACE_DTYPE_AUTO) {
    ace_launch_config_t cfg = MakeLaunch1D(threads, block);
    cfg.dtype2 = dtype2;
    return ace_kernel_launch(dev, kernel, dtype, &cfg, args, sizes, nargs);
}

inline core::Status CheckAce(ace_error_t err, const char* what) {
    if (err == ACE_OK) return core::Status::Ok();
    return core::Status::Error(core::StatusCode::kBackendError,
                               std::string(what) + " failed: " + ace_error_string(err));
}

}  // namespace agserve::modules
