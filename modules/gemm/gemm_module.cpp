// Linear compute module: quantized / F32 / F16 matrix-vector and batched
// matrix-matrix multiplication (y = x * W^ACE_T + bias) using AgCompute kernels.
#include <ace.h>

#include <algorithm>
#include <cstdint>
#include <memory>

#include "agserve/core/backend/ace_bridge.h"
#include "agserve/core/module.h"
#include "agserve/core/op.h"
#include "agserve/core/registry.h"

// AgCompute kernels live in gemm_kernels.h (shared with tools/q4_modbench).
#include "gemm_kernels.h"

namespace {

using agserve::core::ComputeModule;
using agserve::core::ModuleInfo;
using agserve::core::OpCall;
using agserve::core::OpCode;
using agserve::core::QuantFormat;
using agserve::core::Status;
using agserve::core::StatusCode;
using agserve::modules::AceBuffer;
using agserve::modules::AceDevice;
using agserve::modules::CheckAce;
using agserve::modules::LaunchKernelAsync;

class GemmModule final : public ComputeModule {
public:
    ModuleInfo info() const override {
        return ModuleInfo{"gemm", "gemm", {OpCode::kGemm}};
    }

    Status Execute(const OpCall& call) override {
        if (call.op != OpCode::kGemm) {
            return Status::Error(StatusCode::kInvalidArgument, "gemm module: unexpected op");
        }
        const auto* args = static_cast<const agserve::core::GemmArgs*>(call.args);
        if (!args || !args->x || !args->weight || !args->bias || !args->y || !args->scratch) {
            return Status::Error(StatusCode::kInvalidArgument, "gemm module: null operand");
        }
        if (args->m <= 0 || args->n <= 0 || args->k <= 0) {
            return Status::Error(StatusCode::kInvalidArgument, "gemm module: invalid shape");
        }
        if (args->scratch_elems <= 0) {
            return Status::Error(StatusCode::kInvalidArgument, "gemm module: missing scratch");
        }

        const int64_t mn = args->m * args->n;
        int64_t split = 1;
        if (mn < 8192) {
            // Small-batch (decode) GEMMs are latency-bound: each output row's
            // K-reduction is a long serial chain, and a tiny n (e.g. HC inject
            // with n=4) leaves only a handful of work items that cannot fill a
            // 36-CU GPU. Split K aggressively so the grid saturates the device;
            // the reduce pass folds the partials and adds the bias. The split
            // is bounded only by the scratch capacity and by K/8 (one chunk
            // per split at minimum), not by a fixed small cap.
            int64_t max_by_k = (args->k + 7) / 8;
            int64_t max_by_scratch = args->scratch_elems / std::max<int64_t>(1, mn);
            split = std::min<int64_t>(max_by_k, max_by_scratch);
            if (split > 256) split = 256;
            // Round down to a power of two: the split boundaries then land on
            // whole quantization blocks for K that is a multiple of 256.
            int64_t p = 1;
            while (p * 2 <= split) p *= 2;
            split = p;
            if (split < 2) split = 1;
        }

        int M = static_cast<int>(args->m);
        int N = static_cast<int>(args->n);
        int K = static_cast<int>(args->k);
        int split_i = static_cast<int>(split);
        ace_buffer_t x = AceBuffer(args->x);
        ace_buffer_t w = AceBuffer(args->weight);
        ace_buffer_t bias = AceBuffer(args->bias);
        ace_buffer_t y = AceBuffer(args->y);
        ace_buffer_t scratch = AceBuffer(args->scratch);
        ace_device_t dev = AceDevice(call.device);

        ace_error_t err = ACE_ERROR;
        if (args->format == QuantFormat::kF32) {
            void* kargs[] = {&M, &N, &K, x, w, bias, y, scratch, &split_i};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, sizeof(int)};
            err = LaunchKernelAsync(dev, call.stream, _ace_get_ags_linear_f32(), ACE_DTYPE_FLOAT32,
                               static_cast<size_t>(mn * split), 256, kargs, sizes, 9);
            if (err == ACE_OK && split > 1) {
                void* rargs[] = {&M, &N, &split_i, scratch, bias, y};
                int rsizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0};
                err = LaunchKernelAsync(dev, call.stream, _ace_get_ags_linear_reduce(), ACE_DTYPE_FLOAT32,
                                   static_cast<size_t>(mn), 256, rargs, rsizes, 6);
            }
        } else if (args->format == QuantFormat::kF16) {
            void* kargs[] = {&M, &N, &K, x, w, bias, y, scratch, &split_i};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, sizeof(int)};
            err = LaunchKernelAsync(dev, call.stream, _ace_get_ags_linear_f16(), ACE_DTYPE_FLOAT32,
                               static_cast<size_t>(mn * split), 256, kargs, sizes, 9,
                               ACE_DTYPE_FLOAT16);
            if (err == ACE_OK && split > 1) {
                void* rargs[] = {&M, &N, &split_i, scratch, bias, y};
                int rsizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0};
                err = LaunchKernelAsync(dev, call.stream, _ace_get_ags_linear_reduce(), ACE_DTYPE_FLOAT32,
                                   static_cast<size_t>(mn), 256, rargs, rsizes, 6);
            }
        } else {
            int fmt = -1;
            switch (args->format) {
                case QuantFormat::kQ8_0: fmt = 0; break;
                case QuantFormat::kQ4_0: fmt = 1; break;
                case QuantFormat::kQ4_K: fmt = 2; break;
                case QuantFormat::kQ5_K: fmt = 3; break;
                case QuantFormat::kQ6_K: fmt = 4; break;
                case QuantFormat::kQ5_0: fmt = 5; break;
                case QuantFormat::kIQ4_XS: fmt = 6; break;
                case QuantFormat::kIQ4_NL: fmt = 7; break;
                case QuantFormat::kBF16: fmt = 8; break;
                default: break;
            }
            if (fmt < 0) {
                return Status::Error(StatusCode::kUnsupported, "gemm module: unsupported format");
            }
            // Q8_0 decode GEMV (M=1) uses the coalesced K-parallel merged
            // kernel: warp lanes read consecutive 34-byte Q8_0 blocks from the
            // same row, and R rows share one cooperative activation LDS load.
            // Geometry is chosen purely from (N, K) by ags_q8_0_merged_r, so
            // no device-specific logic is needed at this call site.
            if (fmt == 0 && args->m == 1 && K <= 8192 && (K % 32) == 0) {
                // Fused pair of Q8_0 GEMVs sharing x/k (e.g. HC down+inject).
                if (args->n2 > 0 && args->weight2 && args->y2) {
                    int N1 = N;
                    int N2 = static_cast<int>(args->n2);
                    int R = ags_q8_0_merged_pair2_r(N1, N2, K);
                    int lanes = 256 / R;
                    int g1b = (N1 + R - 1) / R;
                    int g2b = (N2 + R - 1) / R;
                    ace_buffer_t w2 = AceBuffer(args->weight2);
                    ace_buffer_t y2 = AceBuffer(args->y2);
                    void* pargs[] = {&M, &N1, &N2, &K, &R, &lanes, x, w, w2, bias, y, y2};
                    int psizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                                    sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0};
                    err = LaunchKernelAsync(dev, call.stream,
                                            _ace_get_ags_linear_q8_0_merged_pair2(),
                                            ACE_DTYPE_FLOAT32,
                                            static_cast<size_t>(g1b + g2b) * 256, 256,
                                            pargs, psizes, 12);
                    return CheckAce(err, "gemm pair launch");
                }
                int R = ags_q8_0_merged_r(N, K);
                int lanes = 256 / R;
                int sp = ags_q8_0_merged_split(N, K);
                if (sp > 1 && args->scratch_elems < mn * sp) sp = 1;
                void* margs[] = {&M, &N, &K, &R, &lanes, &sp, x, w, bias, y, scratch};
                int msizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                                sizeof(int), sizeof(int), 0, 0, 0, 0, 0};
                err = LaunchKernelAsync(dev, call.stream, _ace_get_ags_linear_q8_0_merged(),
                                        ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>((mn + R - 1) / R * sp * 256), 256,
                                        margs, msizes, 11);
                if (err == ACE_OK && sp > 1) {
                    void* rargs[] = {&M, &N, &sp, scratch, bias, y};
                    int rsizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0};
                    err = LaunchKernelAsync(dev, call.stream, _ace_get_ags_linear_reduce(),
                                            ACE_DTYPE_FLOAT32, static_cast<size_t>(mn), 256,
                                            rargs, rsizes, 6);
                }
                return CheckAce(err, "gemm launch");
            }
            void* kargs[] = {&M, &N, &K, &fmt, x, w, bias, y, scratch, &split_i};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                           0, 0, 0, 0, 0, sizeof(int)};
            err = LaunchKernelAsync(dev, call.stream, _ace_get_ags_linear_quant(), ACE_DTYPE_FLOAT32,
                               static_cast<size_t>(mn * split), 256, kargs, sizes, 10);
            if (err == ACE_OK && split > 1) {
                void* rargs[] = {&M, &N, &split_i, scratch, bias, y};
                int rsizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0};
                err = LaunchKernelAsync(dev, call.stream, _ace_get_ags_linear_reduce(), ACE_DTYPE_FLOAT32,
                                   static_cast<size_t>(mn), 256, rargs, rsizes, 6);
            }
        }
        return CheckAce(err, "gemm launch");
    }
};

}  // namespace

AGSERVE_REGISTER_MODULE(GemmModule)
