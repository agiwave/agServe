#pragma once

// Module-side bridge between core opaque handles and AgCompute C API types.
// This is the only place where modules couple to the compute backend; core
// headers stay backend-agnostic.

#include <ace.h>
#include <ace_runtime.h>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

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

inline std::vector<size_t> ToArgSizes(const int* sizes, int nargs) {
    std::vector<size_t> out(static_cast<size_t>(nargs > 0 ? nargs : 0));
    for (int i = 0; i < nargs; ++i) out[static_cast<size_t>(i)] = static_cast<size_t>(sizes[i]);
    return out;
}

// ---------------------------------------------------------------------------
// Asynchronous launch infrastructure.
//
// With async mode enabled (EnableAsyncLaunch), kernel launches are enqueued on
// a per-device fast stream and return without waiting for completion; kernels
// on the same device keep stream order automatically. The host must sync
// explicitly before consuming results (DeviceBuffer does this on
// download/copy paths). CPU devices expose a synchronous no-op stream handle,
// so their behaviour is unchanged. Parameter values are snapshotted by the
// backend at launch time, so caller-side argument storage may be reused
// immediately after the launch call returns.
// ---------------------------------------------------------------------------
namespace detail {

struct LaunchState {
    std::mutex mtx;
    std::unordered_map<ace_device_t, ace_stream_t> streams;
    bool async_enabled = false;
};

inline LaunchState& LaunchCache() {
    static LaunchState state;
    return state;
}

}  // namespace detail

inline void EnableAsyncLaunch(bool on) { detail::LaunchCache().async_enabled = on; }

inline bool AsyncLaunchEnabled() { return detail::LaunchCache().async_enabled; }

// Per-device fast stream, lazily created and cached. Null on failure.
inline ace_stream_t FastStream(ace_device_t dev) {
    if (!dev) return nullptr;
    auto& c = detail::LaunchCache();
    std::lock_guard<std::mutex> lk(c.mtx);
    auto it = c.streams.find(dev);
    if (it != c.streams.end()) return it->second;
    ace_stream_t s = nullptr;
    if (ace_stream_create(dev, &s) != ACE_OK || !s) return nullptr;
    c.streams.emplace(dev, s);
    return s;
}

// Block until all work enqueued on this device's fast stream has completed.
inline void SyncFastStream(ace_device_t dev) {
    ace_stream_t s = FastStream(dev);
    if (s) ace_stream_sync(s);
}

inline ace_error_t LaunchKernel(ace_device_t dev, ace_kernel_t kernel,
                                ace_dtype_t dtype, size_t threads, size_t block,
                                void** args, const int* sizes, int nargs,
                                ace_dtype_t dtype2 = ACE_DTYPE_AUTO) {
    ace_launch_config_t cfg = MakeLaunch1D(threads, block);
    cfg.dtype2 = dtype2;
    std::vector<size_t> sz = ToArgSizes(sizes, nargs);
    if (detail::LaunchCache().async_enabled) {
        ace_stream_t s = FastStream(dev);
        if (s) {
            return ace_kernel_launch_async(dev, kernel, dtype, &cfg, args, sz.data(), nargs, s);
        }
    }
    return ace_kernel_launch(dev, kernel, dtype, &cfg, args, sz.data(), nargs);
}

// Generic multi-dimensional launch configuration.
inline ace_launch_config_t MakeLaunch3D(size_t gx, size_t gy, size_t gz,
                                        size_t bx, size_t by, size_t bz,
                                        size_t shared_mem = 0) {
    ace_launch_config_t cfg{};
    cfg.grid[0] = gx ? gx : 1;
    cfg.grid[1] = gy ? gy : 1;
    cfg.grid[2] = gz ? gz : 1;
    cfg.block[0] = bx ? bx : 1;
    cfg.block[1] = by ? by : 1;
    cfg.block[2] = bz ? bz : 1;
    cfg.shared_mem = shared_mem;
    cfg.dtype2 = ACE_DTYPE_AUTO;
    return cfg;
}

// Launch on an optional asynchronous stream. With a null stream the cached
// per-device fast stream is used when async mode is enabled (enqueue without
// blocking); otherwise this is the synchronous default-stream launch. An
// explicit non-null stream always wins and is used as-is.
inline ace_error_t LaunchKernelEx(ace_device_t dev, void* stream, ace_kernel_t kernel,
                                  ace_dtype_t dtype, ace_launch_config_t cfg,
                                  void** args, const int* sizes, int nargs) {
    std::vector<size_t> sz = ToArgSizes(sizes, nargs);
    if (!stream) {
        if (detail::LaunchCache().async_enabled) {
            ace_stream_t s = FastStream(dev);
            if (s) {
                return ace_kernel_launch_async(dev, kernel, dtype, &cfg, args, sz.data(), nargs, s);
            }
        }
        return ace_kernel_launch(dev, kernel, dtype, &cfg, args, sz.data(), nargs);
    }
    return ace_kernel_launch_async(dev, kernel, dtype, &cfg, args, sz.data(), nargs,
                                   reinterpret_cast<ace_stream_t>(stream));
}

inline ace_error_t LaunchKernelAsync(ace_device_t dev, void* stream, ace_kernel_t kernel,
                                     ace_dtype_t dtype, size_t threads, size_t block,
                                     void** args, const int* sizes, int nargs,
                                     ace_dtype_t dtype2 = ACE_DTYPE_AUTO) {
    ace_launch_config_t cfg = MakeLaunch1D(threads, block);
    cfg.dtype2 = dtype2;
    return LaunchKernelEx(dev, stream, kernel, dtype, cfg, args, sizes, nargs);
}

inline core::Status CheckAce(ace_error_t err, const char* what) {
    if (err == ACE_OK) return core::Status::Ok();
    return core::Status::Error(core::StatusCode::kBackendError,
                               std::string(what) + " failed: " + ace_error_string(err));
}

}  // namespace agserve::modules
