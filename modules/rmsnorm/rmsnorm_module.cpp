// RMSNorm module: row-wise root-mean-square normalization.
#include <ace.h>

#include <cstdint>
#include <memory>

#include "agserve/core/backend/ace_bridge.h"
#include "agserve/core/module.h"
#include "agserve/core/op.h"
#include "agserve/core/registry.h"

ACE_KERNEL(ags_rmsnorm,
    void ags_rmsnorm(int rows, int dim, float eps, ACE_T* x, ACE_T* w, ACE_T* y) {
        int row = GID;
        if (row >= rows) return;
        int base = row * dim;
        float ss = 0.0f;
        for (int j = 0; j < dim; j++) {
            float v = k_to_float(x[base + j]);
            ss += v * v;
        }
        float inv = krsqrt(ss / (float)dim + eps);
        for (int j = 0; j < dim; j++) {
            float v = k_to_float(x[base + j]);
            float ww = k_to_float(w[j]);
            y[base + j] = k_from_float(v * inv * ww);
        }
    }
)

namespace {

using agserve::core::ComputeModule;
using agserve::core::ModuleInfo;
using agserve::core::OpCall;
using agserve::core::OpCode;
using agserve::core::RMSNormArgs;
using agserve::core::Status;
using agserve::core::StatusCode;
using agserve::modules::AceBuffer;
using agserve::modules::AceDevice;
using agserve::modules::CheckAce;
using agserve::modules::LaunchKernelAsync;

class RMSNormModule final : public ComputeModule {
public:
    ModuleInfo info() const override {
        return ModuleInfo{"rmsnorm", "rmsnorm", {OpCode::kRMSNorm}};
    }

    Status Execute(const OpCall& call) override {
        if (call.op != OpCode::kRMSNorm) {
            return Status::Error(StatusCode::kInvalidArgument, "rmsnorm module: unexpected op");
        }
        const auto* args = static_cast<const RMSNormArgs*>(call.args);
        if (!args || !args->x || !args->weight || !args->y || args->rows <= 0 || args->dim <= 0) {
            return Status::Error(StatusCode::kInvalidArgument, "rmsnorm module: invalid args");
        }
        int rows = static_cast<int>(args->rows);
        int dim = static_cast<int>(args->dim);
        float eps = args->eps;
        void* kargs[] = {&rows, &dim, &eps, AceBuffer(args->x), AceBuffer(args->weight),
                         AceBuffer(args->y)};
        int sizes[] = {sizeof(int), sizeof(int), sizeof(float), 0, 0, 0};
        ace_error_t err = LaunchKernelAsync(AceDevice(call.device), call.stream, _ace_get_ags_rmsnorm(),
                                       ACE_DTYPE_FLOAT32, static_cast<size_t>(rows), 256,
                                       kargs, sizes, 6);
        return CheckAce(err, "rmsnorm launch");
    }
};

}  // namespace

AGSERVE_REGISTER_MODULE(RMSNormModule)
