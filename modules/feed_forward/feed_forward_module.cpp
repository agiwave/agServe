// Feed-forward module: dense FFN gated activation (SwiGLU) compute unit.
#include <ace.h>

#include <cstdint>
#include <memory>

#include "agserve/core/backend/ace_bridge.h"
#include "agserve/core/module.h"
#include "agserve/core/op.h"
#include "agserve/core/registry.h"

ACE_KERNEL(ags_swiglu,
    void ags_swiglu(int n, ACE_T* gate, ACE_T* up, ACE_T* out) {
        int i = GID;
        if (i >= n) return;
        float g = k_to_float(gate[i]);
        float u = k_to_float(up[i]);
        float silu = g / (1.0f + kexp(-g));
        out[i] = k_from_float(silu * u);
    }
)

namespace {

using agserve::core::ComputeModule;
using agserve::core::ModuleInfo;
using agserve::core::OpCall;
using agserve::core::OpCode;
using agserve::core::Status;
using agserve::core::StatusCode;
using agserve::core::SwiGLUArgs;
using agserve::modules::AceBuffer;
using agserve::modules::AceDevice;
using agserve::modules::CheckAce;
using agserve::modules::LaunchKernelAsync;

class FeedForwardModule final : public ComputeModule {
public:
    ModuleInfo info() const override {
        return ModuleInfo{"feed_forward", "feed_forward", {OpCode::kSwiGLU}};
    }

    Status Execute(const OpCall& call) override {
        if (call.op != OpCode::kSwiGLU) {
            return Status::Error(StatusCode::kInvalidArgument, "feed_forward module: unexpected op");
        }
        const auto* args = static_cast<const SwiGLUArgs*>(call.args);
        if (!args || !args->gate || !args->up || !args->out || args->n <= 0) {
            return Status::Error(StatusCode::kInvalidArgument, "feed_forward module: invalid args");
        }
        int n = static_cast<int>(args->n);
        void* kargs[] = {&n, AceBuffer(args->gate), AceBuffer(args->up), AceBuffer(args->out)};
        int sizes[] = {sizeof(int), 0, 0, 0};
        ace_error_t err = LaunchKernelAsync(AceDevice(call.device), call.stream, _ace_get_ags_swiglu(),
                                       ACE_DTYPE_FLOAT32, static_cast<size_t>(n), 256,
                                       kargs, sizes, 4);
        return CheckAce(err, "swiglu launch");
    }
};

}  // namespace

AGSERVE_REGISTER_MODULE(FeedForwardModule)
