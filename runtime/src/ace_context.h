#pragma once

#include <ace.h>
#include <ace_runtime.h>

#include <memory>
#include <string>
#include <vector>

#include "agserve/core/status.h"
#include "agserve/core/types.h"

namespace agserve::runtime {

using core::Status;
using core::StatusCode;

struct AceDeviceRef {
    ace_device_t handle = nullptr;
    core::DeviceKind kind = core::DeviceKind::kUnknown;
    int index = 0;
    std::string name;
    ace_device_props_t props{};
};

// Owns the AgCompute runtime discovery results. agCompute is the sole backend.
class AceRuntime {
public:
    static AceRuntime& Instance();

    const std::vector<AceDeviceRef>& devices() const { return devices_; }
    const AceDeviceRef* Find(core::DeviceKind kind, int index) const;
    const AceDeviceRef* FindByHandle(ace_device_t handle) const;
    core::DeviceHandle Handle(const AceDeviceRef& dev) const {
        return reinterpret_cast<core::DeviceHandle>(dev.handle);
    }

private:
    AceRuntime();
    ~AceRuntime();
    std::vector<AceDeviceRef> devices_;
};

class DeviceBuffer {
public:
    DeviceBuffer() = default;
    ~DeviceBuffer();
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept;
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;

    static std::unique_ptr<DeviceBuffer> Allocate(const AceDeviceRef& dev, size_t bytes,
                                                  Status* status);
    static std::unique_ptr<DeviceBuffer> AllocateBytes(const AceDeviceRef& dev, size_t bytes,
                                                       Status& status);

    ace_buffer_t ace() const { return buf_; }
    core::BufferHandle handle() const { return reinterpret_cast<core::BufferHandle>(buf_); }
    size_t bytes() const { return bytes_; }
    const AceDeviceRef* device() const { return dev_; }

    Status Upload(const void* data, size_t n);
    Status Download(void* data, size_t n) const;
    Status Zero();
    Status ZeroRange(size_t offset, size_t n);

    // Copy `n` bytes from another device buffer into this buffer (supports
    // cross-device transport through agCompute's ace_buffer_copy).
    Status CopyFrom(DeviceBuffer& src, size_t n);

    // Non-owning view of this buffer's data region [byte_offset, byte_offset+bytes).
    // Used to run a kernel over a chunk of a larger buffer: the kernel still
    // receives a valid ace_buffer_t whose data pointer starts at the chunk.
    // The view shares this buffer's device and underlying memory; freeing the
    // view only releases the view wrapper. Returns nullptr on failure.
    std::unique_ptr<DeviceBuffer> View(size_t byte_offset, size_t bytes) const;

private:
    const AceDeviceRef* dev_ = nullptr;
    ace_buffer_t buf_ = nullptr;
    size_t bytes_ = 0;
};

}  // namespace agserve::runtime
