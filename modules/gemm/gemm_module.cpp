// Linear compute module: quantized / F32 / F16 matrix-vector and batched
// matrix-matrix multiplication (y = x * W^T + bias) using AgCompute kernels.
#include <ace.h>

#include <algorithm>
#include <cstdint>
#include <memory>

#include "agserve/core/backend/ace_bridge.h"
#include "agserve/core/module.h"
#include "agserve/core/op.h"
#include "agserve/core/registry.h"

// Format ids inside the quantized kernel:
//   0 = Q8_0, 1 = Q4_0, 2 = Q4_K, 3 = Q5_K, 4 = Q6_K, 5 = Q5_0
ACE_KERNEL(ags_linear_quant,
    float ags_dot_q8_0(unsigned char* Wq, int row, int nb, int k0,
                       float x0, float x1, float x2, float x3,
                       float x4, float x5, float x6, float x7) {
        int l0 = k0 & 31;
        int base = (row * nb + (k0 >> 5)) * 34;
        int hb = (int)Wq[base + 0] | ((int)Wq[base + 1] << 8);
        float d = k_f16_to_f32((unsigned short)hb);
        int q0 = (((int)Wq[base + 2 + l0 + 0]) ^ 128) - 128;
        int q1 = (((int)Wq[base + 2 + l0 + 1]) ^ 128) - 128;
        int q2 = (((int)Wq[base + 2 + l0 + 2]) ^ 128) - 128;
        int q3 = (((int)Wq[base + 2 + l0 + 3]) ^ 128) - 128;
        int q4 = (((int)Wq[base + 2 + l0 + 4]) ^ 128) - 128;
        int q5 = (((int)Wq[base + 2 + l0 + 5]) ^ 128) - 128;
        int q6 = (((int)Wq[base + 2 + l0 + 6]) ^ 128) - 128;
        int q7 = (((int)Wq[base + 2 + l0 + 7]) ^ 128) - 128;
        float sq = x0 * (float)q0 + x1 * (float)q1 + x2 * (float)q2 + x3 * (float)q3 +
                   x4 * (float)q4 + x5 * (float)q5 + x6 * (float)q6 + x7 * (float)q7;
        return d * sq;
    }
    float ags_dot_q4_0(unsigned char* Wq, int row, int nb, int k0,
                       float x0, float x1, float x2, float x3,
                       float x4, float x5, float x6, float x7) {
        int l0 = k0 & 31;
        int hi = l0 >> 4;
        int base = (row * nb + (k0 >> 5)) * 18;
        int hb = (int)Wq[base + 0] | ((int)Wq[base + 1] << 8);
        float d = k_f16_to_f32((unsigned short)hb);
        int q0 = (((int)Wq[base + 2 + ((l0 + 0) & 15)]) >> (hi * 4)) & 15;
        int q1 = (((int)Wq[base + 2 + ((l0 + 1) & 15)]) >> (hi * 4)) & 15;
        int q2 = (((int)Wq[base + 2 + ((l0 + 2) & 15)]) >> (hi * 4)) & 15;
        int q3 = (((int)Wq[base + 2 + ((l0 + 3) & 15)]) >> (hi * 4)) & 15;
        int q4 = (((int)Wq[base + 2 + ((l0 + 4) & 15)]) >> (hi * 4)) & 15;
        int q5 = (((int)Wq[base + 2 + ((l0 + 5) & 15)]) >> (hi * 4)) & 15;
        int q6 = (((int)Wq[base + 2 + ((l0 + 6) & 15)]) >> (hi * 4)) & 15;
        int q7 = (((int)Wq[base + 2 + ((l0 + 7) & 15)]) >> (hi * 4)) & 15;
        float sq = x0 * (float)q0 + x1 * (float)q1 + x2 * (float)q2 + x3 * (float)q3 +
                   x4 * (float)q4 + x5 * (float)q5 + x6 * (float)q6 + x7 * (float)q7;
        float sx = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
        return d * (sq - 8.0f * sx);
    }
    float ags_dot_q4k(unsigned char* Wq, int row, int nb, int k0,
                      float x0, float x1, float x2, float x3,
                      float x4, float x5, float x6, float x7) {
        int kk = k0 & 255;
        int j = kk >> 5;
        int l0 = kk & 31;
        int g = j >> 1;
        int nib = j & 1;
        int base = (row * nb + (k0 >> 8)) * 144;
        int hb = (int)Wq[base + 0] | ((int)Wq[base + 1] << 8);
        int mb = (int)Wq[base + 2] | ((int)Wq[base + 3] << 8);
        float d = k_f16_to_f32((unsigned short)hb);
        float dmin = k_f16_to_f32((unsigned short)mb);
        int sc;
        int mn;
        if (j < 4) {
            sc = ((int)Wq[base + 4 + j]) & 63;
            mn = ((int)Wq[base + 8 + j]) & 63;
        } else {
            sc = (((int)Wq[base + 8 + j]) & 15) | ((((int)Wq[base + j]) >> 6) << 4);
            mn = (((int)Wq[base + 8 + j]) >> 4) | ((((int)Wq[base + 4 + j]) >> 6) << 4);
        }
        int qbase = base + 16 + 32 * g + l0;
        int q0 = (((int)Wq[qbase + 0]) >> (nib * 4)) & 15;
        int q1 = (((int)Wq[qbase + 1]) >> (nib * 4)) & 15;
        int q2 = (((int)Wq[qbase + 2]) >> (nib * 4)) & 15;
        int q3 = (((int)Wq[qbase + 3]) >> (nib * 4)) & 15;
        int q4 = (((int)Wq[qbase + 4]) >> (nib * 4)) & 15;
        int q5 = (((int)Wq[qbase + 5]) >> (nib * 4)) & 15;
        int q6 = (((int)Wq[qbase + 6]) >> (nib * 4)) & 15;
        int q7 = (((int)Wq[qbase + 7]) >> (nib * 4)) & 15;
        float sq = x0 * (float)q0 + x1 * (float)q1 + x2 * (float)q2 + x3 * (float)q3 +
                   x4 * (float)q4 + x5 * (float)q5 + x6 * (float)q6 + x7 * (float)q7;
        float sx = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
        return d * (float)sc * sq - dmin * (float)mn * sx;
    }
    float ags_dot_q5k(unsigned char* Wq, int row, int nb, int k0,
                      float x0, float x1, float x2, float x3,
                      float x4, float x5, float x6, float x7) {
        int kk = k0 & 255;
        int j = kk >> 5;
        int l0 = kk & 31;
        int g = j >> 1;
        int nib = j & 1;
        int base = (row * nb + (k0 >> 8)) * 176;
        int hb = (int)Wq[base + 0] | ((int)Wq[base + 1] << 8);
        int mb = (int)Wq[base + 2] | ((int)Wq[base + 3] << 8);
        float d = k_f16_to_f32((unsigned short)hb);
        float dmin = k_f16_to_f32((unsigned short)mb);
        int sc;
        int mn;
        if (j < 4) {
            sc = ((int)Wq[base + 4 + j]) & 63;
            mn = ((int)Wq[base + 8 + j]) & 63;
        } else {
            sc = (((int)Wq[base + 8 + j]) & 15) | ((((int)Wq[base + j]) >> 6) << 4);
            mn = (((int)Wq[base + 8 + j]) >> 4) | ((((int)Wq[base + 4 + j]) >> 6) << 4);
        }
        int qlbase = base + 48 + 32 * g + l0;
        int qhbase = base + 16 + l0;
        int q0 = ((((int)Wq[qlbase + 0]) >> (nib * 4)) & 15) + ((((int)Wq[qhbase + 0] >> j) & 1) * 16);
        int q1 = ((((int)Wq[qlbase + 1]) >> (nib * 4)) & 15) + ((((int)Wq[qhbase + 1] >> j) & 1) * 16);
        int q2 = ((((int)Wq[qlbase + 2]) >> (nib * 4)) & 15) + ((((int)Wq[qhbase + 2] >> j) & 1) * 16);
        int q3 = ((((int)Wq[qlbase + 3]) >> (nib * 4)) & 15) + ((((int)Wq[qhbase + 3] >> j) & 1) * 16);
        int q4 = ((((int)Wq[qlbase + 4]) >> (nib * 4)) & 15) + ((((int)Wq[qhbase + 4] >> j) & 1) * 16);
        int q5 = ((((int)Wq[qlbase + 5]) >> (nib * 4)) & 15) + ((((int)Wq[qhbase + 5] >> j) & 1) * 16);
        int q6 = ((((int)Wq[qlbase + 6]) >> (nib * 4)) & 15) + ((((int)Wq[qhbase + 6] >> j) & 1) * 16);
        int q7 = ((((int)Wq[qlbase + 7]) >> (nib * 4)) & 15) + ((((int)Wq[qhbase + 7] >> j) & 1) * 16);
        float sq = x0 * (float)q0 + x1 * (float)q1 + x2 * (float)q2 + x3 * (float)q3 +
                   x4 * (float)q4 + x5 * (float)q5 + x6 * (float)q6 + x7 * (float)q7;
        float sx = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
        return d * (float)sc * sq - dmin * (float)mn * sx;
    }
    float ags_dot_q6k(unsigned char* Wq, int row, int nb, int k0,
                      float x0, float x1, float x2, float x3,
                      float x4, float x5, float x6, float x7) {
        int kk = k0 & 255;
        int j = kk >> 5;
        int l0 = kk & 31;
        int nseg = j >> 2;
        int seg = j & 3;
        int si = nseg * 8 + seg * 2 + ((l0 >> 4) & 1);
        int base = (row * nb + (k0 >> 8)) * 210;
        int hb = (int)Wq[base + 208] | ((int)Wq[base + 209] << 8);
        float d = k_f16_to_f32((unsigned short)hb);
        int sb = (int)Wq[base + 192 + si];
        int sc = (sb ^ 128) - 128;
        int qlbase = base + nseg * 64 + (seg & 1) * 32 + l0;
        int qhbase = base + 128 + nseg * 32 + l0;
        int shift = seg * 2;
        int hi_nib = seg >> 1;
        int q0 = ((((int)Wq[qlbase + 0]) >> (hi_nib * 4)) & 15) | ((((int)Wq[qhbase + 0] >> shift) & 3) << 4);
        int q1 = ((((int)Wq[qlbase + 1]) >> (hi_nib * 4)) & 15) | ((((int)Wq[qhbase + 1] >> shift) & 3) << 4);
        int q2 = ((((int)Wq[qlbase + 2]) >> (hi_nib * 4)) & 15) | ((((int)Wq[qhbase + 2] >> shift) & 3) << 4);
        int q3 = ((((int)Wq[qlbase + 3]) >> (hi_nib * 4)) & 15) | ((((int)Wq[qhbase + 3] >> shift) & 3) << 4);
        int q4 = ((((int)Wq[qlbase + 4]) >> (hi_nib * 4)) & 15) | ((((int)Wq[qhbase + 4] >> shift) & 3) << 4);
        int q5 = ((((int)Wq[qlbase + 5]) >> (hi_nib * 4)) & 15) | ((((int)Wq[qhbase + 5] >> shift) & 3) << 4);
        int q6 = ((((int)Wq[qlbase + 6]) >> (hi_nib * 4)) & 15) | ((((int)Wq[qhbase + 6] >> shift) & 3) << 4);
        int q7 = ((((int)Wq[qlbase + 7]) >> (hi_nib * 4)) & 15) | ((((int)Wq[qhbase + 7] >> shift) & 3) << 4);
        float sq = x0 * (float)q0 + x1 * (float)q1 + x2 * (float)q2 + x3 * (float)q3 +
                   x4 * (float)q4 + x5 * (float)q5 + x6 * (float)q6 + x7 * (float)q7;
        float sx = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
        return d * (float)sc * (sq - 32.0f * sx);
    }
    float ags_dot_q5_0(unsigned char* Wq, int row, int nb, int k0,
                       float x0, float x1, float x2, float x3,
                       float x4, float x5, float x6, float x7) {
        int l0 = k0 & 31;
        int base = (row * nb + (k0 >> 5)) * 22;
        int hb = (int)Wq[base + 0] | ((int)Wq[base + 1] << 8);
        float d = k_f16_to_f32((unsigned short)hb);
        int qh = (int)Wq[base + 2 + (l0 >> 3)];
        int s = (l0 & 16) >> 2;
        int idx = l0 & 15;
        int q0 = (((int)Wq[base + 6 + idx + 0] >> s) & 15) | (((qh >> 0) & 1) << 4);
        int q1 = (((int)Wq[base + 6 + idx + 1] >> s) & 15) | (((qh >> 1) & 1) << 4);
        int q2 = (((int)Wq[base + 6 + idx + 2] >> s) & 15) | (((qh >> 2) & 1) << 4);
        int q3 = (((int)Wq[base + 6 + idx + 3] >> s) & 15) | (((qh >> 3) & 1) << 4);
        int q4 = (((int)Wq[base + 6 + idx + 4] >> s) & 15) | (((qh >> 4) & 1) << 4);
        int q5 = (((int)Wq[base + 6 + idx + 5] >> s) & 15) | (((qh >> 5) & 1) << 4);
        int q6 = (((int)Wq[base + 6 + idx + 6] >> s) & 15) | (((qh >> 6) & 1) << 4);
        int q7 = (((int)Wq[base + 6 + idx + 7] >> s) & 15) | (((qh >> 7) & 1) << 4);
        float sq = x0 * (float)(q0 - 16) + x1 * (float)(q1 - 16) +
                   x2 * (float)(q2 - 16) + x3 * (float)(q3 - 16) +
                   x4 * (float)(q4 - 16) + x5 * (float)(q5 - 16) +
                   x6 * (float)(q6 - 16) + x7 * (float)(q7 - 16);
        return d * sq;
    }
    void ags_linear_quant(int M, int N, int K, int fmt, T* X, unsigned char* Wq,
                          T* bias, T* Y, T* scratch, int split) {
        int total = M * N * split;
        int gid = GID;
        if (gid >= total) return;
        int s = gid % split;
        int t = gid / split;
        int row = t % N;
        int m = t / N;
        int nchunks = (K + 7) >> 3;
        int c0 = s * nchunks / split;
        int c1 = (s + 1) * nchunks / split;
        int nb = (K + 31) >> 5;
        if (fmt >= 2 && fmt <= 4) nb = (K + 255) >> 8;
        float acc = 0.0f;
        for (int c = c0; c < c1; c++) {
            int k0 = c << 3;
            float xv[8];
            for (int u = 0; u < 8; u++) {
                float v = 0.0f;
                if (k0 + u < K) v = k_to_float(X[m * K + k0 + u]);
                xv[u] = v;
            }
            float d = 0.0f;
            switch (fmt) {
                case 0: d = ags_dot_q8_0(Wq, row, nb, k0, xv[0], xv[1], xv[2], xv[3], xv[4], xv[5], xv[6], xv[7]); break;
                case 1: d = ags_dot_q4_0(Wq, row, nb, k0, xv[0], xv[1], xv[2], xv[3], xv[4], xv[5], xv[6], xv[7]); break;
                case 2: d = ags_dot_q4k(Wq, row, nb, k0, xv[0], xv[1], xv[2], xv[3], xv[4], xv[5], xv[6], xv[7]); break;
                case 3: d = ags_dot_q5k(Wq, row, nb, k0, xv[0], xv[1], xv[2], xv[3], xv[4], xv[5], xv[6], xv[7]); break;
                case 4: d = ags_dot_q6k(Wq, row, nb, k0, xv[0], xv[1], xv[2], xv[3], xv[4], xv[5], xv[6], xv[7]); break;
                default: d = ags_dot_q5_0(Wq, row, nb, k0, xv[0], xv[1], xv[2], xv[3], xv[4], xv[5], xv[6], xv[7]); break;
            }
            acc += d;
        }
        if (split == 1) {
            Y[m * N + row] = k_from_float(acc + k_to_float(bias[row]));
        } else {
            scratch[(m * N + row) * split + s] = k_from_float(acc);
        }
    }
)

ACE_KERNEL(ags_linear_reduce,
    void ags_linear_reduce(int M, int N, int split, T* scratch, T* bias, T* Y) {
        int total = M * N;
        int gid = GID;
        if (gid >= total) return;
        int row = gid % N;
        int m = gid / N;
        float acc = 0.0f;
        for (int s = 0; s < split; s++) {
            acc += k_to_float(scratch[(m * N + row) * split + s]);
        }
        Y[m * N + row] = k_from_float(acc + k_to_float(bias[row]));
    }
)

ACE_KERNEL(ags_linear_f32,
    void ags_linear_f32(int M, int N, int K, T* X, T* W, T* bias, T* Y,
                        T* scratch, int split) {
        int total = M * N * split;
        int gid = GID;
        if (gid >= total) return;
        int s = gid % split;
        int t = gid / split;
        int row = t % N;
        int m = t / N;
        int nchunks = (K + 7) >> 3;
        int c0 = s * nchunks / split;
        int c1 = (s + 1) * nchunks / split;
        float acc = 0.0f;
        for (int c = c0; c < c1; c++) {
            int k0 = c << 3;
            for (int u = 0; u < 8; u++) {
                int k = k0 + u;
                if (k < K) {
                    acc += k_to_float(X[m * K + k]) * k_to_float(W[row * K + k]);
                }
            }
        }
        if (split == 1) {
            Y[m * N + row] = k_from_float(acc + k_to_float(bias[row]));
        } else {
            scratch[(m * N + row) * split + s] = k_from_float(acc);
        }
    }
)

ACE_KERNEL_MIXED(ags_linear_f16,
    void ags_linear_f16(int M, int N, int K, T* X, T2* W, T* bias, T* Y,
                        T* scratch, int split) {
        int total = M * N * split;
        int gid = GID;
        if (gid >= total) return;
        int s = gid % split;
        int t = gid / split;
        int row = t % N;
        int m = t / N;
        int nchunks = (K + 7) >> 3;
        int c0 = s * nchunks / split;
        int c1 = (s + 1) * nchunks / split;
        float acc = 0.0f;
        for (int c = c0; c < c1; c++) {
            int k0 = c << 3;
            for (int u = 0; u < 8; u++) {
                int k = k0 + u;
                if (k < K) {
                    acc += k_to_float(X[m * K + k]) * k_to_float2(W[row * K + k]);
                }
            }
        }
        if (split == 1) {
            Y[m * N + row] = k_from_float(acc + k_to_float(bias[row]));
        } else {
            scratch[(m * N + row) * split + s] = k_from_float(acc);
        }
    }
)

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
using agserve::modules::LaunchKernel;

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
        if (agserve::modules::IsCpuDevice(AceDevice(call.device)) && mn < 4096) {
            split = std::min<int64_t>(16, (4096 + mn - 1) / mn);
            if (split < 2) split = 2;
            if (mn * split > args->scratch_elems) split = 1;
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
            err = LaunchKernel(dev, _ace_get_ags_linear_f32(), ACE_DTYPE_FLOAT32,
                               static_cast<size_t>(mn * split), 256, kargs, sizes, 9);
            if (err == ACE_OK && split > 1) {
                void* rargs[] = {&M, &N, &split_i, scratch, bias, y};
                int rsizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0};
                err = LaunchKernel(dev, _ace_get_ags_linear_reduce(), ACE_DTYPE_FLOAT32,
                                   static_cast<size_t>(mn), 256, rargs, rsizes, 6);
            }
        } else if (args->format == QuantFormat::kF16) {
            void* kargs[] = {&M, &N, &K, x, w, bias, y, scratch, &split_i};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, sizeof(int)};
            err = LaunchKernel(dev, _ace_get_ags_linear_f16(), ACE_DTYPE_FLOAT32,
                               static_cast<size_t>(mn * split), 256, kargs, sizes, 9,
                               ACE_DTYPE_FLOAT16);
            if (err == ACE_OK && split > 1) {
                void* rargs[] = {&M, &N, &split_i, scratch, bias, y};
                int rsizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0};
                err = LaunchKernel(dev, _ace_get_ags_linear_reduce(), ACE_DTYPE_FLOAT32,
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
                default: break;
            }
            if (fmt < 0) {
                return Status::Error(StatusCode::kUnsupported, "gemm module: unsupported format");
            }
            void* kargs[] = {&M, &N, &K, &fmt, x, w, bias, y, scratch, &split_i};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                           0, 0, 0, 0, 0, sizeof(int)};
            err = LaunchKernel(dev, _ace_get_ags_linear_quant(), ACE_DTYPE_FLOAT32,
                               static_cast<size_t>(mn * split), 256, kargs, sizes, 10);
            if (err == ACE_OK && split > 1) {
                void* rargs[] = {&M, &N, &split_i, scratch, bias, y};
                int rsizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0};
                err = LaunchKernel(dev, _ace_get_ags_linear_reduce(), ACE_DTYPE_FLOAT32,
                                   static_cast<size_t>(mn), 256, rargs, rsizes, 6);
            }
        }
        return CheckAce(err, "gemm launch");
    }
};

}  // namespace

AGSERVE_REGISTER_MODULE(GemmModule)
