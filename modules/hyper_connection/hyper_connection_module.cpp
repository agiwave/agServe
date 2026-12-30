// Hyper-connection module: gated residual streams used by Qwen4-style models.
// All operands are F32; gamma weights are used directly (GGUF/native domain).
#include <ace.h>

#include "agserve/core/backend/ace_bridge.h"
#include "agserve/core/module.h"
#include "agserve/core/op.h"
#include "agserve/core/registry.h"

ACE_KERNEL(ags_hc_repeat,
    void ags_hc_repeat(int M, int D, int hc, ACE_T* src, ACE_T* dst) {
        int gid = GID;
        if (gid >= M * D) return;
        int m = gid / D;
        int d = gid - m * D;
        float v = k_to_float(src[m * D + d]);
        for (int c = 0; c < hc; ++c) {
            dst[(m * hc + c) * D + d] = k_from_float(v);
        }
    }
)

ACE_KERNEL(ags_hc_norm,
    void ags_hc_norm(int M, int D, int hc, float eps, ACE_T* h, ACE_T* w, ACE_T* hn) {
        // One block per (token, stream) row. The previous one-thread-per-row
        // mapping left only m*hc=4 active threads at decode and serialised
        // two 8192-element passes on a single lane (~0.7 ms per call).
        ACE_SHARED(float, work, 256);
        int bid = GID / BSIZE;
        if (bid >= M * hc) return;
        int c = bid % hc;
        int base = bid * D;
        int wb = c * D;
        float ss = 0.0f;
        for (int d = LID; d < D; d += BSIZE) {
            float v = k_to_float(h[base + d]);
            ss += v * v;
        }
        k_reduce_sum(ss, work);
        float scale = krsqrt(work[0] / (float)D + eps);
        for (int d = LID; d < D; d += BSIZE) {
            hn[base + d] = k_from_float(k_to_float(h[base + d]) * scale *
                                       k_to_float(w[wb + d]));
        }
    }
)

ACE_KERNEL(ags_hc_down_act,
    void ags_hc_down_act(int total, int hc, ACE_T* t) {
        int gid = GID;
        if (gid >= total) return;
        float v = k_to_float(t[gid]) / (float)hc;
        t[gid] = k_from_float(v / (1.0f + kexp(-v)));
    }
)

ACE_KERNEL(ags_hc_mix,
    void ags_hc_mix(int M, int D, int hc, ACE_T* u, ACE_T* hn, ACE_T* x) {
        int gid = GID;
        if (gid >= M * D) return;
        int m = gid / D;
        int d = gid - m * D;
        float s = 0.0f;
        for (int c = 0; c < hc; ++c) {
            int at = (m * hc + c) * D + d;
            s += (1.0f / (1.0f + kexp(-k_to_float(u[at])))) * k_to_float(hn[at]);
        }
        x[gid] = k_from_float(s / (float)hc);
    }
)

ACE_KERNEL(ags_hc_inject_fast,
    void ags_hc_inject_fast(int M, int D, int hc, ACE_T* h, ACE_T* y, ACE_T* raw) {
        ACE_SHARED(float, wsh, 16);
        int lid = LID;
        int bid = GID / BSIZE;
        int m = (int)((bid * BSIZE) / D);
        if (m >= M) return;
        if (lid < hc) {
            float v = k_to_float(raw[m * hc + lid]) / (float)hc;
            wsh[lid] = 2.0f / (1.0f + kexp(-v));
        }
        BARRIER();
        int gid = GID;
        if (gid >= M * D) return;
        int d = gid - m * D;
        float yv = k_to_float(y[gid]);
        for (int c = 0; c < hc; ++c) {
            int at = (m * hc + c) * D + d;
            h[at] = k_from_float(k_to_float(h[at]) + yv * wsh[c]);
        }
    }
)

ACE_KERNEL(ags_hc_inject,
    void ags_hc_inject(int M, int D, int hc, ACE_T* h, ACE_T* y, ACE_T* raw) {
        int gid = GID;
        if (gid >= M * D) return;
        int m = gid / D;
        int d = gid - m * D;
        float yv = k_to_float(y[gid]);
        for (int c = 0; c < hc; ++c) {
            int at = (m * hc + c) * D + d;
            float wgt = 2.0f / (1.0f + kexp(-k_to_float(raw[m * hc + c]) / (float)hc));
            h[at] = k_from_float(k_to_float(h[at]) + yv * wgt);
        }
    }
)

namespace {

using agserve::core::ComputeModule;
using agserve::core::HyperConnectionArgs;
using agserve::core::ModuleInfo;
using agserve::core::OpCall;
using agserve::core::OpCode;
using agserve::core::Status;
using agserve::core::StatusCode;
using agserve::modules::AceBuffer;
using agserve::modules::AceDevice;
using agserve::modules::CheckAce;
using agserve::modules::LaunchKernelAsync;

class HyperConnectionModule final : public ComputeModule {
public:
    ModuleInfo info() const override {
        return ModuleInfo{"hyper_connection", "hyper_connection", {OpCode::kHyperConnection}};
    }

    Status Execute(const OpCall& call) override {
        if (call.op != OpCode::kHyperConnection) {
            return Status::Error(StatusCode::kInvalidArgument, "hyper_connection: unexpected op");
        }
        const auto* a = static_cast<const HyperConnectionArgs*>(call.args);
        if (!a || a->m <= 0 || a->d <= 0 || a->hc <= 0) {
            return Status::Error(StatusCode::kInvalidArgument, "hyper_connection: invalid args");
        }
        int m = static_cast<int>(a->m);
        int d = static_cast<int>(a->d);
        int hc = static_cast<int>(a->hc);
        int rank = static_cast<int>(a->rank);
        float eps = a->eps;
        ace_device_t dev = AceDevice(call.device);
        void* stream = call.stream;
        ace_error_t err = ACE_ERROR;

        if (a->kind == 0) {  // repeat
            if (!a->a || !a->out) {
                return Status::Error(StatusCode::kInvalidArgument, "hyper_connection: repeat null");
            }
            int total = m * d;
            void* args[] = {&m, &d, &hc, AceBuffer(a->a), AceBuffer(a->out)};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_hc_repeat(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(total), 256, args, sizes, 5);
        } else if (a->kind == 1) {  // norm
            if (!a->a || !a->b || !a->out) {
                return Status::Error(StatusCode::kInvalidArgument, "hyper_connection: norm null");
            }
            int total = m * hc;
            void* args[] = {&m, &d, &hc, &eps, AceBuffer(a->a), AceBuffer(a->b), AceBuffer(a->out)};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(float), 0, 0, 0};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_hc_norm(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(total) * 256, 256, args, sizes, 7);
        } else if (a->kind == 2) {  // down_act
            if (!a->out) {
                return Status::Error(StatusCode::kInvalidArgument, "hyper_connection: down_act null");
            }
            int total = m * rank;
            void* args[] = {&total, &hc, AceBuffer(a->out)};
            int sizes[] = {sizeof(int), sizeof(int), 0};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_hc_down_act(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(total), 256, args, sizes, 3);
        } else if (a->kind == 3) {  // mix
            if (!a->a || !a->b || !a->out) {
                return Status::Error(StatusCode::kInvalidArgument, "hyper_connection: mix null");
            }
            int total = m * d;
            void* args[] = {&m, &d, &hc, AceBuffer(a->a), AceBuffer(a->b), AceBuffer(a->out)};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_hc_mix(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(total), 256, args, sizes, 6);
        } else if (a->kind == 4) {  // inject
            if (!a->a || !a->b || !a->c) {
                return Status::Error(StatusCode::kInvalidArgument, "hyper_connection: inject null");
            }
            int total = m * d;
            void* args[] = {&m, &d, &hc, AceBuffer(a->a), AceBuffer(a->b), AceBuffer(a->c)};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0};
            if ((d % 256) == 0 && hc <= 16) {
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_hc_inject_fast(), ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(total), 256, args, sizes, 6);
            } else {
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_hc_inject(), ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(total), 256, args, sizes, 6);
            }
        } else {
            return Status::Error(StatusCode::kInvalidArgument, "hyper_connection: unknown kind");
        }
        return CheckAce(err, "hyper_connection");
    }
};

}  // namespace

AGSERVE_REGISTER_MODULE(HyperConnectionModule)
