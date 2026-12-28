// Verifies self-registered compute modules and the pure core contract.
#include <cstdio>
#include <set>
#include <string>

#include "agserve/core/module.h"
#include "agserve/core/op.h"
#include "agserve/core/registry.h"

int main() {
    using namespace agserve::core;
    auto& reg = ModuleRegistry::Instance();
    auto names = reg.RegisteredNames();
    std::printf("registered modules:");
    for (const auto& n : names) std::printf(" %s", n.c_str());
    std::printf("\n");
    std::set<std::string> expected = {"attention", "elementwise", "embedding",
                                      "feed_forward", "gemm", "rmsnorm", "rope"};
    for (const auto& e : expected) {
        bool found = false;
        for (const auto& n : names) {
            if (n == e) found = true;
        }
        if (!found) {
            std::fprintf(stderr, "missing module: %s\n", e.c_str());
            return 1;
        }
    }
    const OpCode ops[] = {OpCode::kEmbedding, OpCode::kGemm, OpCode::kRMSNorm, OpCode::kRoPE,
                          OpCode::kPagedAttention, OpCode::kPagedKVAppend, OpCode::kSwiGLU,
                          OpCode::kAdd};
    for (OpCode op : ops) {
        ComputeModule* mod = reg.ModuleForOp(op);
        if (!mod) {
            std::fprintf(stderr, "no module for op %s\n", OpCodeName(op));
            return 1;
        }
    }
    // Attention module owns both attention and paged KV append kernels.
    if (reg.ModuleForOp(OpCode::kPagedAttention) != reg.ModuleForOp(OpCode::kPagedKVAppend)) {
        std::fprintf(stderr, "attention and kv append should be owned by the attention module\n");
        return 1;
    }
    auto all = reg.DescribeAll();
    for (const auto& info : all) {
        if (info.name.empty() || info.kind.empty() || info.ops.empty()) {
            std::fprintf(stderr, "invalid module descriptor\n");
            return 1;
        }
    }
    std::printf("PASS\n");
    return 0;
}
