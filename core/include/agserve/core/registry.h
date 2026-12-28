#pragma once

#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "agserve/core/module.h"

namespace agserve::core {

using ModuleFactory = std::unique_ptr<ComputeModule> (*)();

// Core-level registry for self-registering compute modules.
//
// Modules register themselves at static-initialization time through
// AGSERVE_REGISTER_MODULE; consumers only look modules up by operation code
// or by module name, never by including module headers.
class ModuleRegistry {
public:
    static ModuleRegistry& Instance();

    void RegisterModule(const std::string& name, ModuleFactory factory);

    std::vector<std::string> RegisteredNames();
    std::unique_ptr<ComputeModule> Create(const std::string& name);

    // Returns the shared module instance providing `op`, or nullptr.
    ComputeModule* ModuleForOp(OpCode op);

    // All registered module descriptors (for diagnostics / `agserve info`).
    std::vector<ModuleInfo> DescribeAll();

private:
    ModuleRegistry() = default;

    struct Entry {
        ModuleFactory factory = nullptr;
        std::unique_ptr<ComputeModule> instance;
        std::vector<OpCode> ops;
        bool materialized = false;
    };

    void MaterializeLocked(Entry& entry);

    mutable std::mutex mutex_;
    std::map<std::string, Entry> entries_;
    std::map<OpCode, ComputeModule*> op_index_;
};

// Helper used by the registration macro.
class ModuleRegistrar {
public:
    ModuleRegistrar(const char* name, ModuleFactory factory) {
        ModuleRegistry::Instance().RegisterModule(name, factory);
    }
};

}  // namespace agserve::core

// Self-registration macro. Place once in the module's implementation file.
// The module type is file-local and never exposed to other translation units.
#define AGSERVE_REGISTER_MODULE(ModuleType)                                      \
    namespace {                                                                  \
    const ::agserve::core::ModuleRegistrar g_agserve_registrar_##ModuleType(     \
        #ModuleType, []() -> std::unique_ptr<::agserve::core::ComputeModule> {   \
            return std::make_unique<ModuleType>();                               \
        });                                                                      \
    }
