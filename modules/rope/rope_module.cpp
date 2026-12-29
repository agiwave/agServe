// RoPE module: rotary position embedding applied to Q and K in place.
#include <ace.h>

#include <cstdint>
#include <memory>

#include "agserve/core/backend/ace_bridge.h"
#include "agserve/core/module.h"
#include "agserve/core/op.h"
#include "agserve/core/registry.h"

ACE_KERNEL(ags_rope_apply,
    void ags_rope_apply(int n_tokens, int n_heads, int n_kv_heads, int head_dim,
                        int mode, ACE_T* q, ACE_T* k, int* positions, ACE_T* cos_table,
                        ACE_T* sin_table) {
        int hdim = head_dim / 2;
        int per_tok = (n_heads + n_kv_heads) * hdim;
        int total = n_tokens * per_tok;
        int gid = GID;
        if (gid >= total) return;
        int m = gid / per_tok;
        int r = gid - m * per_tok;
        int q_count = n_heads * hdim;
        int pos = positions[m];
        int i = r % hdim;
        float c = k_to_float(cos_table[pos * hdim + i]);
        float s = k_to_float(sin_table[pos * hdim + i]);
        int off_a;
        int off_b;
        if (mode == 0) {
            off_a = 2 * i;
            off_b = off_a + 1;
        } else {
            off_a = i;
            off_b = hdim + i;
        }
        if (r < q_count) {
            int head = r / hdim;
            int row = (m * n_heads + head) * head_dim;
            float va = k_to_float(q[row + off_a]);
            float vb = k_to_float(q[row + off_b]);
            q[row + off_a] = k_from_float(va * c - vb * s);
            q[row + off_b] = k_from_float(va * s + vb * c);
        } else {
            int rr = r - q_count;
            int head = rr / hdim;
            int row = (m * n_kv_heads + head) * head_dim;
            float va = k_to_float(k[row + off_a]);
            float vb = k_to_float(k[row + off_b]);
            k[row + off_a] = k_from_float(va * c - vb * s);
            k[row + off_b] = k_from_float(va * s + vb * c);
        }
    }
)

namespace {

using agserve::core::ComputeModule;
using agserve::core::ModuleInfo;
using agserve::core::OpCall;
using agserve::core::OpCode;
using agserve::core::RoPEArgs;
using agserve::core::Status;
using agserve::core::StatusCode;
using agserve::modules::AceBuffer;
using agserve::modules::AceDevice;
using agserve::modules::CheckAce;
using agserve::modules::LaunchKernelAsync;

class RoPEModule final : public ComputeModule {
public:
    ModuleInfo info() const override {
        return ModuleInfo{"rope", "rope", {OpCode::kRoPE}};
    }

    Status Execute(const OpCall& call) override {
        if (call.op != OpCode::kRoPE) {
            return Status::Error(StatusCode::kInvalidArgument, "rope module: unexpected op");
        }
        const auto* args = static_cast<const RoPEArgs*>(call.args);
        if (!args || !args->q || !args->k || !args->cos_table || !args->sin_table ||
            !args->positions || args->n_tokens <= 0 || args->n_heads <= 0 ||
            args->n_kv_heads <= 0 || args->head_dim <= 0) {
            return Status::Error(StatusCode::kInvalidArgument, "rope module: invalid args");
        }
        int n_tokens = static_cast<int>(args->n_tokens);
        int n_heads = args->n_heads;
        int n_kv_heads = args->n_kv_heads;
        int head_dim = args->head_dim;
        int mode = args->mode;
        void* kargs[] = {&n_tokens, &n_heads, &n_kv_heads, &head_dim, &mode,
                         AceBuffer(args->q), AceBuffer(args->k), AceBuffer(args->positions),
                         AceBuffer(args->cos_table), AceBuffer(args->sin_table)};
        int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                       0, 0, 0, 0, 0};
        size_t total = static_cast<size_t>(n_tokens) *
                       static_cast<size_t>(n_heads + n_kv_heads) *
                       static_cast<size_t>(head_dim / 2);
        ace_error_t err = LaunchKernelAsync(AceDevice(call.device), call.stream, _ace_get_ags_rope_apply(),
                                       ACE_DTYPE_FLOAT32, total, 256, kargs, sizes, 10);
        return CheckAce(err, "rope launch");
    }
};

}  // namespace

AGSERVE_REGISTER_MODULE(RoPEModule)
