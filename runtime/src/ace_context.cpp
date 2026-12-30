#include "ace_context.h"

#include <algorithm>
#include <cstring>

#include "agserve/core/backend/ace_bridge.h"

namespace agserve::runtime {

namespace {

core::DeviceKind MapDeviceType(ace_device_type_t type) {
    switch (type) {
        case ACE_DEVICE_CPU: return core::DeviceKind::kCpu;
        case ACE_DEVICE_CUDA: return core::DeviceKind::kCuda;
        case ACE_DEVICE_OPENCL: return core::DeviceKind::kOpenCL;
        case ACE_DEVICE_VULKAN: return core::DeviceKind::kVulkan;
        case ACE_DEVICE_HIP: return core::DeviceKind::kHip;
        default: return core::DeviceKind::kUnknown;
    }
}

}  // namespace

AceRuntime& AceRuntime::Instance() {
    static AceRuntime runtime;
    return runtime;
}

AceRuntime::AceRuntime() {
    int count = 0;
    if (ace_device_count(ACE_DEVICE_ALL, &count) != ACE_OK || count <= 0) return;
    for (int i = 0; i < count; ++i) {
        ace_device_t dev = nullptr;
        if (ace_device_get(ACE_DEVICE_ALL, i, &dev) != ACE_OK || !dev) continue;
        AceDeviceRef ref;
        ref.handle = dev;
        ref.props.type = ACE_DEVICE_CPU;
        ace_device_props(dev, &ref.props);
        ref.kind = MapDeviceType(ref.props.type);
        // Index within this device kind.
        ref.index = 0;
        for (const auto& existing : devices_) {
            if (existing.kind == ref.kind) ref.index++;
        }
        ref.name = ref.props.name[0] ? ref.props.name : core::DeviceKindName(ref.kind);
        // Deduplicate identical device handles/types (backend scan can repeat).
        bool duplicate = false;
        for (const auto& existing : devices_) {
            if (existing.handle == dev) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate) devices_.push_back(std::move(ref));
    }
}

AceRuntime::~AceRuntime() {
    // Device handles are process-lifetime; agCompute releases resources on exit.
}

const AceDeviceRef* AceRuntime::Find(core::DeviceKind kind, int index) const {
    for (const auto& dev : devices_) {
        if (dev.kind == kind && dev.index == index) return &dev;
    }
    return nullptr;
}

const AceDeviceRef* AceRuntime::FindByHandle(ace_device_t handle) const {
    for (const auto& dev : devices_) {
        if (dev.handle == handle) return &dev;
    }
    return nullptr;
}

DeviceBuffer::~DeviceBuffer() {
    if (buf_) ace_buffer_free(buf_);
}

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept
    : dev_(other.dev_), buf_(other.buf_), bytes_(other.bytes_) {
    other.dev_ = nullptr;
    other.buf_ = nullptr;
    other.bytes_ = 0;
}

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
    if (this == &other) return *this;
    if (buf_) ace_buffer_free(buf_);
    dev_ = other.dev_;
    buf_ = other.buf_;
    bytes_ = other.bytes_;
    other.dev_ = nullptr;
    other.buf_ = nullptr;
    other.bytes_ = 0;
    return *this;
}

std::unique_ptr<DeviceBuffer> DeviceBuffer::Allocate(const AceDeviceRef& dev, size_t bytes,
                                                     Status* status) {
    Status local;
    auto buf = AllocateBytes(dev, bytes, local);
    if (status) *status = local;
    return buf;
}

std::unique_ptr<DeviceBuffer> DeviceBuffer::AllocateBytes(const AceDeviceRef& dev, size_t bytes,
                                                          Status& status) {
    auto out = std::make_unique<DeviceBuffer>();
    size_t alloc_bytes = std::max<size_t>(bytes, 4);
    ace_error_t err = ace_buffer_alloc(dev.handle, alloc_bytes, &out->buf_);
    if (err != ACE_OK || !out->buf_) {
        status = Status::Error(StatusCode::kBackendError,
                               std::string("ace_buffer_alloc failed: ") + ace_error_string(err));
        return nullptr;
    }
    out->dev_ = &dev;
    out->bytes_ = alloc_bytes;
    status = Status::Ok();
    return out;
}

Status DeviceBuffer::Upload(const void* data, size_t n) {
    if (!buf_) return Status::Error(StatusCode::kFailedPrecondition, "upload: null buffer");
    if (n > bytes_) return Status::Error(StatusCode::kInvalidArgument, "upload: size overflow");
    if (n == 0) return Status::Ok();
    // Async mode: enqueue on the device fast stream so the write stays
    // stream-ordered with respect to previously enqueued kernels (a staging
    // slot may still be read by an in-flight kernel otherwise).
    if (modules::AsyncLaunchEnabled() && dev_) {
        ace_stream_t s = modules::FastStream(dev_->handle);
        if (s) {
            ace_error_t aerr = ace_buffer_write_async(buf_, data, n, s);
            if (aerr == ACE_OK) return Status::Ok();
        }
    }
    ace_error_t err = ace_buffer_write(buf_, data, n);
    if (err != ACE_OK) {
        return Status::Error(StatusCode::kBackendError,
                             std::string("ace_buffer_write failed: ") + ace_error_string(err));
    }
    return Status::Ok();
}

Status DeviceBuffer::Download(void* data, size_t n) const {
    if (!buf_) return Status::Error(StatusCode::kFailedPrecondition, "download: null buffer");
    if (n > bytes_) return Status::Error(StatusCode::kInvalidArgument, "download: size overflow");
    if (n == 0) return Status::Ok();
    // Async mode: the read is enqueued on the fast stream (so it observes all
    // previously enqueued kernel writes) and the stream is synced before the
    // host pointer is considered valid.
    if (modules::AsyncLaunchEnabled() && dev_) {
        ace_stream_t s = modules::FastStream(dev_->handle);
        if (s) {
            ace_error_t aerr = ace_buffer_read_async(buf_, data, n, s);
            if (aerr == ACE_OK) {
                aerr = ace_stream_sync(s);
                if (aerr == ACE_OK) return Status::Ok();
                return Status::Error(StatusCode::kBackendError,
                                     std::string("ace_stream_sync failed: ") +
                                         ace_error_string(aerr));
            }
        }
    }
    ace_error_t err = ace_buffer_read(buf_, data, n);
    if (err != ACE_OK) {
        return Status::Error(StatusCode::kBackendError,
                             std::string("ace_buffer_read failed: ") + ace_error_string(err));
    }
    return Status::Ok();
}

Status DeviceBuffer::Zero() {
    if (!buf_) return Status::Error(StatusCode::kFailedPrecondition, "zero: null buffer");
    if (modules::AsyncLaunchEnabled() && dev_) {
        ace_stream_t s = modules::FastStream(dev_->handle);
        if (s) {
            ace_error_t aerr = ace_buffer_memset_async(buf_, 0, 0, bytes_, s);
            if (aerr == ACE_OK) return Status::Ok();
        }
    }
    ace_error_t err = ace_buffer_memset(buf_, 0, 0, bytes_);
    if (err != ACE_OK) {
        return Status::Error(StatusCode::kBackendError,
                             std::string("ace_buffer_memset failed: ") + ace_error_string(err));
    }
    return Status::Ok();
}

Status DeviceBuffer::ZeroRange(size_t offset, size_t n) {
    if (!buf_) return Status::Error(StatusCode::kFailedPrecondition, "zero: null buffer");
    if (offset > bytes_ || n > bytes_ - offset) {
        return Status::Error(StatusCode::kInvalidArgument, "zero: size overflow");
    }
    if (n == 0) return Status::Ok();
    if (modules::AsyncLaunchEnabled() && dev_) {
        ace_stream_t s = modules::FastStream(dev_->handle);
        if (s) {
            ace_error_t aerr = ace_buffer_memset_async(buf_, offset, 0, n, s);
            if (aerr == ACE_OK) return Status::Ok();
        }
    }
    ace_error_t err = ace_buffer_memset(buf_, offset, 0, n);
    if (err != ACE_OK) {
        return Status::Error(StatusCode::kBackendError,
                             std::string("ace_buffer_memset failed: ") + ace_error_string(err));
    }
    return Status::Ok();
}

Status DeviceBuffer::CopyFrom(DeviceBuffer& src, size_t n) {
    if (!buf_ || !src.buf_) {
        return Status::Error(StatusCode::kFailedPrecondition, "copy: null buffer");
    }
    if (n > bytes_ || n > src.bytes_) {
        return Status::Error(StatusCode::kInvalidArgument, "copy: size overflow");
    }
    if (n == 0) return Status::Ok();
    // Async mode:
    //  - same device: stream-ordered async copy, no host sync needed;
    //  - cross device: materialize the source stream first, then take the
    //    blocking copy path (the copy engine is not stream-ordered across
    //    devices without P2P).
    if (modules::AsyncLaunchEnabled() && dev_ && src.device()) {
        if (dev_->handle == src.device()->handle) {
            ace_stream_t s = modules::FastStream(dev_->handle);
            if (s) {
                ace_error_t aerr = ace_buffer_copy_async(buf_, 0, src.buf_, 0, n, s);
                if (aerr == ACE_OK) return Status::Ok();
            }
        } else {
            modules::SyncFastStream(src.device()->handle);
        }
    }
    ace_error_t err = ace_buffer_copy(buf_, src.buf_, n);
    if (err != ACE_OK) {
        return Status::Error(StatusCode::kBackendError,
                             std::string("ace_buffer_copy failed: ") + ace_error_string(err));
    }
    return Status::Ok();
}

std::unique_ptr<DeviceBuffer> DeviceBuffer::View(size_t byte_offset, size_t bytes) const {
    if (!buf_) return nullptr;
    ace_buffer_t view = nullptr;
    ace_error_t err = ace_buffer_offset(buf_, byte_offset, bytes, &view);
    if (err != ACE_OK || !view) return nullptr;
    auto out = std::make_unique<DeviceBuffer>();
    out->dev_ = dev_;
    out->buf_ = view;
    out->bytes_ = bytes;
    return out;
}

}  // namespace agserve::runtime
