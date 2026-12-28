#pragma once

#include <memory>
#include <string>
#include <vector>

#include "agserve/core/op.h"
#include "agserve/core/status.h"
#include "agserve/core/types.h"

namespace agserve::core {

struct ModuleInfo {
    std::string name;       // unique module name, e.g. "attention"
    std::string kind;       // industry-aligned module kind, e.g. "attention"
    std::vector<OpCode> ops;  // operations implemented by this module
};

// Unified compute-module interface. Every compute unit (attention, ffn,
// linear, rmsnorm, rope, embedding, kv_cache, elementwise) derives from this
// interface. Modules are self-registered and expose no public headers.
class ComputeModule {
public:
    virtual ~ComputeModule() = default;

    virtual ModuleInfo info() const = 0;

    // Optional one-time initialisation. Kernels are registered lazily by
    // AgCompute on first launch, so the default is a no-op.
    virtual Status Init() { return Status::Ok(); }

    // Execute one operation on the device referenced by `call.device`.
    virtual Status Execute(const OpCall& call) = 0;
};

}  // namespace agserve::core
