// Per-launch overhead microbenchmark: synchronous vs async (fast-stream)
// kernel launches on a GPU device. Answers whether the per-launch host round
// trip (hipStreamSynchronize after every launch) is a significant cost for
// small kernels, and whether the async bridge path actually removes it.
//
// Usage: q4_launchbench [device-kind] [index]   (default: hip 0)
#include <ace.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>

#include "ace_context.h"
#include "agserve/core/backend/ace_bridge.h"

using namespace agserve;
using namespace agserve::runtime;

ACE_KERNEL(lb_dummy,
    void lb_dummy(int n, ACE_T* buf) {
        int i = GID;
        if (i < n) buf[i] = k_from_float(k_to_float(buf[i]) + 1.0f);
    }
)

namespace {

double NowMs() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

}  // namespace

int main(int argc, char** argv) {
    core::DeviceKind kind = core::DeviceKind::kHip;
    if (argc > 1 && std::string(argv[1]) == "cuda") kind = core::DeviceKind::kCuda;
    int idx = argc > 2 ? std::atoi(argv[2]) : 0;

    AceRuntime& rt = AceRuntime::Instance();
    const AceDeviceRef* dev = rt.Find(kind, idx);
    if (!dev) {
        std::fprintf(stderr, "device not found\n");
        return 1;
    }
    std::printf("device: %s (kind %d)\n", dev->name.c_str(), static_cast<int>(kind));

    core::Status st;
    auto buf = DeviceBuffer::Allocate(*dev, 4096 * sizeof(float), &st);
    if (!buf) {
        std::fprintf(stderr, "alloc failed: %s\n", st.ToString().c_str());
        return 1;
    }

    ace_kernel_t k = _ace_get_lb_dummy();
    if (!k) {
        std::fprintf(stderr, "kernel register failed\n");
        return 1;
    }

    const int N_LAUNCH = 2000;
    int n = 256;
    ace_buffer_t b = buf->ace();
    ace_device_t d = dev->handle;

    for (int async = 0; async <= 1; ++async) {
        modules::EnableAsyncLaunch(async != 0);
        // Warm the JIT/launch path once.
        {
            void* kargs[] = {&n, b};
            int sizes[] = {sizeof(int), 0};
            modules::LaunchKernel(d, k, ACE_DTYPE_FLOAT32, 256, 256, kargs, sizes, 2);
        }
        double t0 = NowMs();
        for (int i = 0; i < N_LAUNCH; ++i) {
            void* kargs[] = {&n, b};
            int sizes[] = {sizeof(int), 0};
            ace_error_t err = modules::LaunchKernel(d, k, ACE_DTYPE_FLOAT32, 256, 256,
                                                    kargs, sizes, 2);
            if (err != ACE_OK) {
                std::fprintf(stderr, "launch failed: %s\n", ace_error_string(err));
                return 1;
            }
        }
        double t1 = NowMs();
        if (async) modules::SyncFastStream(d);
        double t2 = NowMs();
        std::printf("%-6s: launch avg %.1f us/launch (total %.1f ms), drain %.1f ms\n",
                    async ? "async" : "sync", (t1 - t0) / N_LAUNCH * 1000.0, t1 - t0, t2 - t1);
    }
    modules::EnableAsyncLaunch(false);
    return 0;
}