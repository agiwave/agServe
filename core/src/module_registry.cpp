#include "agserve/core/registry.h"

#include <algorithm>

namespace agserve::core {

ModuleRegistry& ModuleRegistry::Instance() {
    static ModuleRegistry registry;
    return registry;
}

void ModuleRegistry::RegisterModule(const std::string& name, ModuleFactory factory) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = entries_.find(name);
    if (it == entries_.end()) {
        Entry entry;
        entry.factory = factory;
        entries_.emplace(name, std::move(entry));
    } else if (!it->second.factory) {
        it->second.factory = factory;
    }
}

void ModuleRegistry::MaterializeLocked(Entry& entry) {
    if (entry.materialized) return;
    entry.materialized = true;
    if (!entry.factory) return;
    entry.instance = entry.factory();
    if (!entry.instance) return;
    Status st = entry.instance->Init();
    if (!st.ok()) {
        entry.instance.reset();
        return;
    }
    ModuleInfo info = entry.instance->info();
    entry.ops = info.ops;
    for (OpCode op : info.ops) {
        if (op_index_.find(op) == op_index_.end()) {
            op_index_[op] = entry.instance.get();
        }
    }
}

std::vector<std::string> ModuleRegistry::RegisteredNames() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<std::string> names;
    names.reserve(entries_.size());
    for (auto& [key, entry] : entries_) {
        MaterializeLocked(entry);
        names.push_back(entry.instance ? entry.instance->info().name : key);
    }
    std::sort(names.begin(), names.end());
    names.erase(std::unique(names.begin(), names.end()), names.end());
    return names;
}

std::unique_ptr<ComputeModule> ModuleRegistry::Create(const std::string& name) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = entries_.find(name);
    if (it == entries_.end() || !it->second.factory) {
        // Also accept the logical module name declared in ModuleInfo.
        it = entries_.end();
        for (auto& [key, entry] : entries_) {
            MaterializeLocked(entry);
            if (entry.instance && entry.instance->info().name == name) {
                it = entries_.find(key);
                break;
            }
        }
    }
    if (it == entries_.end() || !it->second.factory) return nullptr;
    auto module = it->second.factory();
    if (module) {
        Status st = module->Init();
        if (!st.ok()) return nullptr;
    }
    return module;
}

ComputeModule* ModuleRegistry::ModuleForOp(OpCode op) {
    std::lock_guard<std::mutex> lock(mutex_);
    // Materialize all modules once so every op index is complete.
    for (auto& [name, entry] : entries_) {
        MaterializeLocked(entry);
    }
    auto it = op_index_.find(op);
    return it == op_index_.end() ? nullptr : it->second;
}

std::vector<ModuleInfo> ModuleRegistry::DescribeAll() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<ModuleInfo> result;
    for (auto& [name, entry] : entries_) {
        MaterializeLocked(entry);
        if (entry.instance) result.push_back(entry.instance->info());
    }
    return result;
}

}  // namespace agserve::core
