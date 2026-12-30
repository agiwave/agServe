// Mixture-of-Experts module: softmax top-k router with probability
// renormalization, quantized routed experts (gate/up/SwiGLU/down) and merge
// with the sigmoid-gated shared expert.
#include <ace.h>

#include <cstdio>
#include <cstdlib>

#include "agserve/core/backend/ace_bridge.h"
#include "agserve/core/module.h"
#include "agserve/core/op.h"
#include "agserve/core/registry.h"

// AgCompute kernels live in moe_kernels.h (shared with tools/q4_modbench).
#include "moe_kernels.h"

namespace {

using agserve::core::ComputeModule;
using agserve::core::MixtureOfExpertsArgs;
using agserve::core::ModuleInfo;
using agserve::core::OpCall;
using agserve::core::OpCode;
using agserve::core::Status;
using agserve::core::StatusCode;
using agserve::modules::AceBuffer;
using agserve::modules::AceDevice;
using agserve::modules::CheckAce;
using agserve::modules::IsCpuDevice;
using agserve::modules::LaunchKernelAsync;
using agserve::core::kMoeSplitMaxDown;
using agserve::core::kMoeSplitMaxGu;

// Choose a split-K factor for `items` work items on large batches. Decode
// (small items, below `threshold`) is memory-bound and returns 1 (single
// pass — no block-header / activation re-reads). Long prefill (large items)
// is latency-bound: each work item still carries a long serial K-chain, so we
// split K into a fixed factor to shorten the chains and raise occupancy. The
// factor is capped at `max_split` and rounded down to a power of two (keeps
// the K chunks aligned to the quantization block boundaries).
int MoeSplitFor(int64_t items, int64_t threshold, int max_split) {
    if (items <= 0 || items < threshold) return 1;
    int s = max_split;
    int p = 1;
    while (p * 2 <= s) p *= 2;
    return p;
}

class MixtureOfExpertsModule final : public ComputeModule {
public:
    ModuleInfo info() const override {
        return ModuleInfo{"mixture_of_experts", "mixture_of_experts", {OpCode::kMixtureOfExperts}};
    }

    Status Execute(const OpCall& call) override {
        if (call.op != OpCode::kMixtureOfExperts) {
            return Status::Error(StatusCode::kInvalidArgument, "mixture_of_experts: unexpected op");
        }
        const auto* a = static_cast<const MixtureOfExpertsArgs*>(call.args);
        if (!a || a->m <= 0) {
            return Status::Error(StatusCode::kInvalidArgument, "mixture_of_experts: invalid args");
        }
        int m = static_cast<int>(a->m);
        int d = static_cast<int>(a->d);
        int inter = static_cast<int>(a->inter);
        int e = static_cast<int>(a->n_experts);
        int topk = static_cast<int>(a->top_k);
        int fmt_gu = a->fmt_gu;
        int fmt_down = a->fmt_down;
        ace_device_t dev = AceDevice(call.device);
        void* stream = call.stream;
        ace_error_t err = ACE_ERROR;

        int e_begin = static_cast<int>(a->expert_begin);
        int e_end = static_cast<int>(a->expert_end);
        int e_shift = static_cast<int>(a->expert_shift);
        int slot_count = static_cast<int>(a->expert_count);
        if (a->kind == 0) {
            // perm (expert id -> physical slot remap) is optional. The Vulkan
            // backend rejects null buffer handles and turns buffer params into
            // always-live SSBOs, so alias perm to idx (same element type) when
            // absent; has_perm = 0 keeps the kernel from ever reading it.
            int has_perm = a->perm ? 1 : 0;
            void* args[] = {&m, &e, &topk, AceBuffer(a->router_logits),
                            AceBuffer(a->shared_logits), AceBuffer(a->idx),
                            AceBuffer(a->weights), AceBuffer(a->sg),
                            a->perm ? AceBuffer(a->perm) : AceBuffer(a->idx),
                            &has_perm};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0,
                           sizeof(int)};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_router(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(m), 64, args, sizes, 10);
        } else if (a->kind == 1) {
            // Split-K on GPU devices only for large batches (long prefill);
            // decode (small m) is memory-bound and stays single-pass.
            int split = 1;
            if (a->moe_scratch && a->moe_split_threshold > 0 && !IsCpuDevice(dev)) {
                split = MoeSplitFor(static_cast<int64_t>(m) * topk * inter,
                                    a->moe_split_threshold, kMoeSplitMaxGu);
            }
            // expert_slots / moe_scratch may be null (no slot list; split==1
            // disables the scratch path). Vulkan rejects null buffer handles,
            // so alias them to live buffers of the same element type; the
            // kernel guards both with slot_count / split and never reads or
            // writes the aliases.
            void* args[] = {&m, &d, &inter, &topk, &fmt_gu, AceBuffer(a->x), AceBuffer(a->idx),
                            AceBuffer(a->w_gate_exps), AceBuffer(a->w_up_exps), AceBuffer(a->gu),
                            &e_begin, &e_end, &e_shift,
                            a->expert_slots ? AceBuffer(a->expert_slots) : AceBuffer(a->idx),
                            &slot_count, &split,
                            a->moe_scratch ? AceBuffer(a->moe_scratch) : AceBuffer(a->gu)};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                           0, 0, 0, 0, 0, sizeof(int), sizeof(int), sizeof(int), 0, sizeof(int),
                           sizeof(int), 0};
            // Decode (m=1) gate/up GEMV uses the coalesced K-parallel merged
            // kernel: R rows of one (t,k) share one activation LDS load and
            // 256/R lanes read consecutive 32-element weight sub-blocks.
            // R is chosen purely from (fmt, inter) by ags_moe_gu_merged_r, so
            // no device-specific logic is needed here.
            int R = ags_moe_gu_merged_r(fmt_gu, inter);
            if (m == 1 && split == 1 && (d % 32) == 0 &&
                (fmt_gu == 2 || fmt_gu == 3 || fmt_gu == 4 || fmt_gu == 6)) {
                int lanes = 256 / R;
                void* margs[] = {&m, &d, &inter, &topk, &fmt_gu, AceBuffer(a->x),
                                 AceBuffer(a->idx), AceBuffer(a->w_gate_exps),
                                 AceBuffer(a->w_up_exps), AceBuffer(a->gu),
                                 &e_begin, &e_end, &e_shift,
                                 a->expert_slots ? AceBuffer(a->expert_slots) : AceBuffer(a->idx),
                                 &slot_count, &R, &lanes};
                int msizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                                0, 0, 0, 0, 0, sizeof(int), sizeof(int), sizeof(int), 0,
                                sizeof(int), sizeof(int), sizeof(int)};
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_expert_gu_merged(),
                                        ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(m) * topk * (inter / R) * 256, 256,
                                        margs, msizes, 17);
            } else {
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_expert_gu(), ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(m) * topk * inter * split, 128,
                                        args, sizes, 17);
            }
            if (err == ACE_OK && split > 1) {
                int total_out = m * topk * 2 * inter;
                void* rargs[] = {&total_out, &split, AceBuffer(a->moe_scratch), AceBuffer(a->gu)};
                int rsizes[] = {sizeof(int), sizeof(int), 0, 0};
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_reduce(), ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(total_out), 256, rargs, rsizes, 4);
            }
        } else if (a->kind == 2) {
            int total = m * topk * inter;
            void* args[] = {&total, &inter, AceBuffer(a->gu), AceBuffer(a->act)};
            int sizes[] = {sizeof(int), sizeof(int), 0, 0};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_expert_act(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(total), 256, args, sizes, 4);
        } else if (a->kind == 3) {
            // ags_moe_expert_down has 16 parameters: M, D, inter, top_k, fmt,
            // act, idx, w_down, ye, e_begin, e_end, e_shift, slot_list,
            // slot_count, split, scratch. Split-K mirrors the gu path.
            // Split-K on GPU devices only for large batches (long prefill);
            // decode (small m) is memory-bound and stays single-pass.
            int split = 1;
            if (a->moe_scratch && a->moe_split_threshold > 0 && !IsCpuDevice(dev)) {
                split = MoeSplitFor(static_cast<int64_t>(m) * topk * d,
                                    a->moe_split_threshold, kMoeSplitMaxDown);
            }
            // Same null-handle aliasing as the gu path above.
            void* args[] = {&m, &d, &inter, &topk, &fmt_down, AceBuffer(a->act),
                            AceBuffer(a->idx), AceBuffer(a->w_down_exps), AceBuffer(a->ye),
                            &e_begin, &e_end, &e_shift,
                            a->expert_slots ? AceBuffer(a->expert_slots) : AceBuffer(a->idx),
                            &slot_count, &split,
                            a->moe_scratch ? AceBuffer(a->moe_scratch) : AceBuffer(a->ye)};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                           0, 0, 0, 0, sizeof(int), sizeof(int), sizeof(int), 0, sizeof(int),
                           sizeof(int), 0};
            int Rd = ags_moe_down_merged_r(fmt_down, d);
            if (m == 1 && split == 1 && (d % Rd) == 0 &&
                (fmt_down == 3 || fmt_down == 4)) {
                int lanes = 256 / Rd;
                void* margs[] = {&m, &d, &inter, &topk, &fmt_down, AceBuffer(a->act),
                                 AceBuffer(a->idx), AceBuffer(a->w_down_exps), AceBuffer(a->ye),
                                 &e_begin, &e_end, &e_shift,
                                 a->expert_slots ? AceBuffer(a->expert_slots) : AceBuffer(a->idx),
                                 &slot_count, &Rd, &lanes};
                int msizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                                0, 0, 0, 0, sizeof(int), sizeof(int), sizeof(int), 0,
                                sizeof(int), sizeof(int), sizeof(int)};
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_expert_down_merged(),
                                        ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(m) * topk * (d / Rd) * 256, 256,
                                        margs, msizes, 16);
            } else {
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_expert_down(), ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(m) * topk * d * split, 128,
                                        args, sizes, 16);
            }
            if (err == ACE_OK && split > 1) {
                int total_out = m * topk * d;
                void* rargs[] = {&total_out, &split, AceBuffer(a->moe_scratch), AceBuffer(a->ye)};
                int rsizes[] = {sizeof(int), sizeof(int), 0, 0};
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_reduce(), ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(total_out), 256, rargs, rsizes, 4);
            }
        } else if (a->kind == 4) {
            // ye_other (peer-device partial sums) is optional; the kernel
            // takes an explicit has_other flag instead of a null test (see
            // ags_moe_merge in moe_kernels.h). Alias to ye when absent.
            int has_other = a->ye_other ? 1 : 0;
            void* args[] = {&m, &d, &topk, AceBuffer(a->ye),
                            a->ye_other ? AceBuffer(a->ye_other) : AceBuffer(a->ye),
                            &has_other, AceBuffer(a->weights), AceBuffer(a->shared_y),
                            AceBuffer(a->sg), AceBuffer(a->y)};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, sizeof(int), 0, 0, 0, 0};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_moe_merge(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(m) * d, 256, args, sizes, 10);
        } else {
            return Status::Error(StatusCode::kInvalidArgument, "mixture_of_experts: unknown kind");
        }
        return CheckAce(err, "mixture_of_experts");
    }
};

}  // namespace

AGSERVE_REGISTER_MODULE(MixtureOfExpertsModule)
