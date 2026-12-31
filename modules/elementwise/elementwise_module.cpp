// Elementwise module: residual add.
#include <ace.h>

#include <cstdint>
#include <memory>

#include "agserve/core/backend/ace_bridge.h"
#include "agserve/core/module.h"
#include "agserve/core/op.h"
#include "agserve/core/registry.h"

ACE_KERNEL(ags_add,
    void ags_add(int n, ACE_T* a, ACE_T* b, ACE_T* out) {
        int i = GID;
        if (i >= n) return;
        out[i] = k_from_float(k_to_float(a[i]) + k_to_float(b[i]));
    }
)

// Row gather: dst[r, :] = src[idx[r], :] for F32 rows of length `dim`.
ACE_KERNEL(ags_gather_rows,
    void ags_gather_rows(int n_rows, int dim, ACE_T* src, int* idx, ACE_T* dst) {
        int g = GID;
        if (g >= n_rows * dim) return;
        int r = g / dim;
        int c = g - r * dim;
        int s = idx[r];
        dst[g] = src[s * dim + c];
    }
)

namespace {

using agserve::core::AddArgs;
using agserve::core::ComputeModule;
using agserve::core::GatherRowsArgs;
using agserve::core::ModuleInfo;
using agserve::core::OpCall;
using agserve::core::OpCode;
using agserve::core::Status;
using agserve::core::StatusCode;
using agserve::modules::AceBuffer;
using agserve::modules::AceDevice;
using agserve::modules::CheckAce;
using agserve::modules::LaunchKernelAsync;

class ElementwiseModule final : public ComputeModule {
public:
    ModuleInfo info() const override {
        return ModuleInfo{"elementwise", "elementwise", {OpCode::kAdd, OpCode::kGatherRows}};
    }

    Status Execute(const OpCall& call) override {
        if (call.op == OpCode::kAdd) {
            const auto* args = static_cast<const AddArgs*>(call.args);
            if (!args || !args->a || !args->b || !args->out || args->n <= 0) {
                return Status::Error(StatusCode::kInvalidArgument,
                                     "elementwise module: invalid add args");
            }
            int n = static_cast<int>(args->n);
            void* kargs[] = {&n, AceBuffer(args->a), AceBuffer(args->b), AceBuffer(args->out)};
            int sizes[] = {sizeof(int), 0, 0, 0};
            ace_error_t err = LaunchKernelAsync(AceDevice(call.device), call.stream,
                                                _ace_get_ags_add(), ACE_DTYPE_FLOAT32,
                                                static_cast<size_t>(n), 256, kargs, sizes, 4);
            return CheckAce(err, "add launch");
        }
        if (call.op == OpCode::kGatherRows) {
            const auto* args = static_cast<const GatherRowsArgs*>(call.args);
            if (!args || !args->src || !args->idx || !args->dst || args->n_rows <= 0 ||
                args->dim <= 0) {
                return Status::Error(StatusCode::kInvalidArgument,
                                     "elementwise module: invalid gather_rows args");
            }
            int n_rows = static_cast<int>(args->n_rows);
            int dim = static_cast<int>(args->dim);
            int64_t total = args->n_rows * args->dim;
            void* kargs[] = {&n_rows, &dim, AceBuffer(args->src), AceBuffer(args->idx),
                             AceBuffer(args->dst)};
            int sizes[] = {sizeof(int), sizeof(int), 0, 0, 0};
            ace_error_t err = LaunchKernelAsync(AceDevice(call.device), call.stream,
                                                _ace_get_ags_gather_rows(), ACE_DTYPE_FLOAT32,
                                                static_cast<size_t>(total), 256, kargs, sizes, 5);
            return CheckAce(err, "gather_rows launch");
        }
        return Status::Error(StatusCode::kInvalidArgument, "elementwise module: unexpected op");
    }
};

}  // namespace

AGSERVE_REGISTER_MODULE(ElementwiseModule)
