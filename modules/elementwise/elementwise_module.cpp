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

namespace {

using agserve::core::AddArgs;
using agserve::core::ComputeModule;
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
        return ModuleInfo{"elementwise", "elementwise", {OpCode::kAdd}};
    }

    Status Execute(const OpCall& call) override {
        if (call.op != OpCode::kAdd) {
            return Status::Error(StatusCode::kInvalidArgument, "elementwise module: unexpected op");
        }
        const auto* args = static_cast<const AddArgs*>(call.args);
        if (!args || !args->a || !args->b || !args->out || args->n <= 0) {
            return Status::Error(StatusCode::kInvalidArgument, "elementwise module: invalid args");
        }
        int n = static_cast<int>(args->n);
        void* kargs[] = {&n, AceBuffer(args->a), AceBuffer(args->b), AceBuffer(args->out)};
        int sizes[] = {sizeof(int), 0, 0, 0};
        ace_error_t err = LaunchKernelAsync(AceDevice(call.device), call.stream, _ace_get_ags_add(),
                                       ACE_DTYPE_FLOAT32, static_cast<size_t>(n), 256,
                                       kargs, sizes, 4);
        return CheckAce(err, "add launch");
    }
};

}  // namespace

AGSERVE_REGISTER_MODULE(ElementwiseModule)
