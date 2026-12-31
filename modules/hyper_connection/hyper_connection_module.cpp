// Hyper-connection module: gated residual streams used by Qwen4-style models.
// All operands are F32; gamma weights are used directly (GGUF/native domain).
#include <ace.h>

#include "agserve/core/backend/ace_bridge.h"
#include "agserve/core/module.h"
#include "agserve/core/op.h"
#include "agserve/core/registry.h"

ACE_KERNEL(ags_hc_repeat,
    void ags_hc_repeat(int M, int D, int hc, ACE_T* src, ACE_T* dst) {
        int gid = GID;
        if (gid >= M * D) return;
        int m = gid / D;
        int d = gid - m * D;
        float v = k_to_float(src[m * D + d]);
        for (int c = 0; c < hc; ++c) {
            dst[(m * hc + c) * D + d] = k_from_float(v);
        }
    }
)

ACE_KERNEL(ags_hc_norm,
    void ags_hc_norm(int M, int D, int hc, float eps, ACE_T* h, ACE_T* w, ACE_T* hn) {
        // One block per (token, stream) row. The previous one-thread-per-row
        // mapping left only m*hc=4 active threads at decode and serialised
        // two 8192-element passes on a single lane (~0.7 ms per call).
        ACE_SHARED(float, work, 256);
        int bid = GID / BSIZE;
        if (bid >= M * hc) return;
        int c = bid % hc;
        int base = bid * D;
        int wb = c * D;
        float ss = 0.0f;
        for (int d = LID; d < D; d += BSIZE) {
            float v = k_to_float(h[base + d]);
            ss += v * v;
        }
        k_reduce_sum(ss, work);
        float scale = krsqrt(work[0] / (float)D + eps);
        for (int d = LID; d < D; d += BSIZE) {
            hn[base + d] = k_from_float(k_to_float(h[base + d]) * scale *
                                       k_to_float(w[wb + d]));
        }
    }
)

ACE_KERNEL(ags_hc_down_act,
    void ags_hc_down_act(int total, int hc, ACE_T* t) {
        int gid = GID;
        if (gid >= total) return;
        float v = k_to_float(t[gid]) / (float)hc;
        t[gid] = k_from_float(v / (1.0f + kexp(-v)));
    }
)

ACE_KERNEL(ags_hc_mix,
    void ags_hc_mix(int M, int D, int hc, ACE_T* u, ACE_T* hn, ACE_T* x) {
        int gid = GID;
        if (gid >= M * D) return;
        int m = gid / D;
        int d = gid - m * D;
        float s = 0.0f;
        for (int c = 0; c < hc; ++c) {
            int at = (m * hc + c) * D + d;
            s += (1.0f / (1.0f + kexp(-k_to_float(u[at])))) * k_to_float(hn[at]);
        }
        x[gid] = k_from_float(s / (float)hc);
    }
)

ACE_KERNEL(ags_hc_inject_fast,
    void ags_hc_inject_fast(int M, int D, int hc, ACE_T* h, ACE_T* y, ACE_T* raw) {
        ACE_SHARED(float, wsh, 16);
        int lid = LID;
        int bid = GID / BSIZE;
        int m = (int)((bid * BSIZE) / D);
        if (m >= M) return;
        if (lid < hc) {
            float v = k_to_float(raw[m * hc + lid]) / (float)hc;
            wsh[lid] = 2.0f / (1.0f + kexp(-v));
        }
        BARRIER();
        int gid = GID;
        if (gid >= M * D) return;
        int d = gid - m * D;
        float yv = k_to_float(y[gid]);
        for (int c = 0; c < hc; ++c) {
            int at = (m * hc + c) * D + d;
            h[at] = k_from_float(k_to_float(h[at]) + yv * wsh[c]);
        }
    }
)

ACE_KERNEL(ags_hc_inject,
    void ags_hc_inject(int M, int D, int hc, ACE_T* h, ACE_T* y, ACE_T* raw) {
        int gid = GID;
        if (gid >= M * D) return;
        int m = gid / D;
        int d = gid - m * D;
        float yv = k_to_float(y[gid]);
        for (int c = 0; c < hc; ++c) {
            int at = (m * hc + c) * D + d;
            float wgt = 2.0f / (1.0f + kexp(-k_to_float(raw[m * hc + c]) / (float)hc));
            h[at] = k_from_float(k_to_float(h[at]) + yv * wgt);
        }
    }
)

ACE_KERNEL(ags_hc_inject_norm,
void ags_hc_inject_norm(int M, int D, int hc, float eps, ACE_T* h, ACE_T* y, ACE_T* raw, ACE_T* w, ACE_T* hn) {
    ACE_SHARED(float, work, 256);
    int lid = LID;
    int bid = GID / BSIZE;
    if (bid >= M * hc) return;
    int m = bid / hc;
    int c = bid - m * hc;
    int base = bid * D;
    int ybase = m * D;
    float rv = k_to_float(raw[m * hc + c]) / (float)hc;
    float wv = 2.0f / (1.0f + kexp(-rv));
    float ss = 0.0f;
    for (int d = lid; d < D; d += 256) {
        float nv = k_to_float(h[base + d]) + k_to_float(y[ybase + d]) * wv;
        h[base + d] = k_from_float(nv);
        ss += nv * nv;
    }
    work[lid] = ss;
    BARRIER();
    for (int s = 128; s > 0; s >>= 1) {
        if (lid < s) work[lid] += work[lid + s];
        BARRIER();
    }
    float scale = krsqrt(work[0] / (float)D + eps);
    for (int d = lid; d < D; d += 256) {
        hn[base + d] = k_from_float(k_to_float(h[base + d]) * scale * k_to_float(w[c * D + d]));
    }
}
)

ACE_KERNEL(ags_hc_up_mix_q8,
void ags_hc_up_mix_q8(int D, int hc, int rank, unsigned char* Wq, ACE_T* t, ACE_T* hn, ACE_T* bias, ACE_T* x) {
    ACE_SHARED(float, tsh, 1056);
    ACE_SHARED(float, part, 1024);
    ACE_SHARED(float, sigsh, 256);
    int lid = LID;
    int bid = GID / BSIZE;
    int nb = rank >> 5;
    for (int bb = lid; bb < nb; bb += 256) {
        int src = bb << 5;
        int dst = bb * 33;
        float f0;
        float f1;
        float f2;
        float f3;
        k_vload4f(t, src / 4 + 0, f0, f1, f2, f3);
        tsh[dst + 0] = f0;
        tsh[dst + 1] = f1;
        tsh[dst + 2] = f2;
        tsh[dst + 3] = f3;
        float f4;
        float f5;
        float f6;
        float f7;
        k_vload4f(t, src / 4 + 1, f4, f5, f6, f7);
        tsh[dst + 4] = f4;
        tsh[dst + 5] = f5;
        tsh[dst + 6] = f6;
        tsh[dst + 7] = f7;
        float f8;
        float f9;
        float f10;
        float f11;
        k_vload4f(t, src / 4 + 2, f8, f9, f10, f11);
        tsh[dst + 8] = f8;
        tsh[dst + 9] = f9;
        tsh[dst + 10] = f10;
        tsh[dst + 11] = f11;
        float f12;
        float f13;
        float f14;
        float f15;
        k_vload4f(t, src / 4 + 3, f12, f13, f14, f15);
        tsh[dst + 12] = f12;
        tsh[dst + 13] = f13;
        tsh[dst + 14] = f14;
        tsh[dst + 15] = f15;
        float f16;
        float f17;
        float f18;
        float f19;
        k_vload4f(t, src / 4 + 4, f16, f17, f18, f19);
        tsh[dst + 16] = f16;
        tsh[dst + 17] = f17;
        tsh[dst + 18] = f18;
        tsh[dst + 19] = f19;
        float f20;
        float f21;
        float f22;
        float f23;
        k_vload4f(t, src / 4 + 5, f20, f21, f22, f23);
        tsh[dst + 20] = f20;
        tsh[dst + 21] = f21;
        tsh[dst + 22] = f22;
        tsh[dst + 23] = f23;
        float f24;
        float f25;
        float f26;
        float f27;
        k_vload4f(t, src / 4 + 6, f24, f25, f26, f27);
        tsh[dst + 24] = f24;
        tsh[dst + 25] = f25;
        tsh[dst + 26] = f26;
        tsh[dst + 27] = f27;
        float f28;
        float f29;
        float f30;
        float f31;
        k_vload4f(t, src / 4 + 7, f28, f29, f30, f31);
        tsh[dst + 28] = f28;
        tsh[dst + 29] = f29;
        tsh[dst + 30] = f30;
        tsh[dst + 31] = f31;
    }
    BARRIER();
    int rg = lid >> 3;
    int ln = lid & 7;
    int nit = (hc * 32) >> 5;
    for (int it = 0; it < nit; ++it) {
        int rl = it * 32 + rg;
        int c = rl >> 5;
        int dloc = rl & 31;
        int row = c * D + bid * 32 + dloc;
        float acc = 0.0f;
        for (int blk = ln; blk < nb; blk += 8) {
            int base = (row * nb + blk) * 34;
            int hb = 0;
            unsigned int v0_0 = 0;
            unsigned int v0_1 = 0;
            unsigned int v0_2 = 0;
            unsigned int v0_3 = 0;
            unsigned int v1_0 = 0;
            unsigned int v1_1 = 0;
            unsigned int v1_2 = 0;
            unsigned int v1_3 = 0;
            unsigned int v2_0 = 0;
            unsigned int v2_1 = 0;
            unsigned int v2_2 = 0;
            unsigned int v2_3 = 0;
            hb = (int)Wq[base] | ((int)Wq[base + 1] << 8);
            int v0 = (base + 2) >> 4;
            k_vload4u_a(Wq, v0 + 0, v0_0, v0_1, v0_2, v0_3);
            k_vload4u_a(Wq, v0 + 1, v1_0, v1_1, v1_2, v1_3);
            k_vload4u_a(Wq, v0 + 2, v2_0, v2_1, v2_2, v2_3);
            float dw = k_f16_to_f32((unsigned short)hb);
            int qb = base + 2;
            int sh = (qb & 3) * 8;
            unsigned int w0 = 0;
            unsigned int w1 = 0;
            unsigned int w2 = 0;
            unsigned int w3 = 0;
            unsigned int w4 = 0;
            unsigned int w5 = 0;
            unsigned int w6 = 0;
            unsigned int w7 = 0;
            if (((qb >> 2) & 3) == 0) {
                if (sh == 0) {
                    w0 = v0_0;
                    w1 = v0_1;
                    w2 = v0_2;
                    w3 = v0_3;
                    w4 = v1_0;
                    w5 = v1_1;
                    w6 = v1_2;
                    w7 = v1_3;
                } else {
                    w0 = (v0_0 >> sh) | (v0_1 << (32 - sh));
                    w1 = (v0_1 >> sh) | (v0_2 << (32 - sh));
                    w2 = (v0_2 >> sh) | (v0_3 << (32 - sh));
                    w3 = (v0_3 >> sh) | (v1_0 << (32 - sh));
                    w4 = (v1_0 >> sh) | (v1_1 << (32 - sh));
                    w5 = (v1_1 >> sh) | (v1_2 << (32 - sh));
                    w6 = (v1_2 >> sh) | (v1_3 << (32 - sh));
                    w7 = (v1_3 >> sh) | (v2_0 << (32 - sh));
                }
            }
            if (((qb >> 2) & 3) == 1) {
                if (sh == 0) {
                    w0 = v0_1;
                    w1 = v0_2;
                    w2 = v0_3;
                    w3 = v1_0;
                    w4 = v1_1;
                    w5 = v1_2;
                    w6 = v1_3;
                    w7 = v2_0;
                } else {
                    w0 = (v0_1 >> sh) | (v0_2 << (32 - sh));
                    w1 = (v0_2 >> sh) | (v0_3 << (32 - sh));
                    w2 = (v0_3 >> sh) | (v1_0 << (32 - sh));
                    w3 = (v1_0 >> sh) | (v1_1 << (32 - sh));
                    w4 = (v1_1 >> sh) | (v1_2 << (32 - sh));
                    w5 = (v1_2 >> sh) | (v1_3 << (32 - sh));
                    w6 = (v1_3 >> sh) | (v2_0 << (32 - sh));
                    w7 = (v2_0 >> sh) | (v2_1 << (32 - sh));
                }
            }
            if (((qb >> 2) & 3) == 2) {
                if (sh == 0) {
                    w0 = v0_2;
                    w1 = v0_3;
                    w2 = v1_0;
                    w3 = v1_1;
                    w4 = v1_2;
                    w5 = v1_3;
                    w6 = v2_0;
                    w7 = v2_1;
                } else {
                    w0 = (v0_2 >> sh) | (v0_3 << (32 - sh));
                    w1 = (v0_3 >> sh) | (v1_0 << (32 - sh));
                    w2 = (v1_0 >> sh) | (v1_1 << (32 - sh));
                    w3 = (v1_1 >> sh) | (v1_2 << (32 - sh));
                    w4 = (v1_2 >> sh) | (v1_3 << (32 - sh));
                    w5 = (v1_3 >> sh) | (v2_0 << (32 - sh));
                    w6 = (v2_0 >> sh) | (v2_1 << (32 - sh));
                    w7 = (v2_1 >> sh) | (v2_2 << (32 - sh));
                }
            }
            if (((qb >> 2) & 3) == 3) {
                if (sh == 0) {
                    w0 = v0_3;
                    w1 = v1_0;
                    w2 = v1_1;
                    w3 = v1_2;
                    w4 = v1_3;
                    w5 = v2_0;
                    w6 = v2_1;
                    w7 = v2_2;
                } else {
                    w0 = (v0_3 >> sh) | (v1_0 << (32 - sh));
                    w1 = (v1_0 >> sh) | (v1_1 << (32 - sh));
                    w2 = (v1_1 >> sh) | (v1_2 << (32 - sh));
                    w3 = (v1_2 >> sh) | (v1_3 << (32 - sh));
                    w4 = (v1_3 >> sh) | (v2_0 << (32 - sh));
                    w5 = (v2_0 >> sh) | (v2_1 << (32 - sh));
                    w6 = (v2_1 >> sh) | (v2_2 << (32 - sh));
                    w7 = (v2_2 >> sh) | (v2_3 << (32 - sh));
                }
            }
            float sq = 0.0f;
            sq += tsh[blk * 33 + 0] * (float)(((int)((w0 >> 0) & 255) ^ 128) - 128);
            sq += tsh[blk * 33 + 1] * (float)(((int)((w0 >> 8) & 255) ^ 128) - 128);
            sq += tsh[blk * 33 + 2] * (float)(((int)((w0 >> 16) & 255) ^ 128) - 128);
            sq += tsh[blk * 33 + 3] * (float)(((int)((w0 >> 24) & 255) ^ 128) - 128);
            sq += tsh[blk * 33 + 4] * (float)(((int)((w1 >> 0) & 255) ^ 128) - 128);
            sq += tsh[blk * 33 + 5] * (float)(((int)((w1 >> 8) & 255) ^ 128) - 128);
            sq += tsh[blk * 33 + 6] * (float)(((int)((w1 >> 16) & 255) ^ 128) - 128);
            sq += tsh[blk * 33 + 7] * (float)(((int)((w1 >> 24) & 255) ^ 128) - 128);
            sq += tsh[blk * 33 + 8] * (float)(((int)((w2 >> 0) & 255) ^ 128) - 128);
            sq += tsh[blk * 33 + 9] * (float)(((int)((w2 >> 8) & 255) ^ 128) - 128);
            sq += tsh[blk * 33 + 10] * (float)(((int)((w2 >> 16) & 255) ^ 128) - 128);
            sq += tsh[blk * 33 + 11] * (float)(((int)((w2 >> 24) & 255) ^ 128) - 128);
            sq += tsh[blk * 33 + 12] * (float)(((int)((w3 >> 0) & 255) ^ 128) - 128);
            sq += tsh[blk * 33 + 13] * (float)(((int)((w3 >> 8) & 255) ^ 128) - 128);
            sq += tsh[blk * 33 + 14] * (float)(((int)((w3 >> 16) & 255) ^ 128) - 128);
            sq += tsh[blk * 33 + 15] * (float)(((int)((w3 >> 24) & 255) ^ 128) - 128);
            sq += tsh[blk * 33 + 16] * (float)(((int)((w4 >> 0) & 255) ^ 128) - 128);
            sq += tsh[blk * 33 + 17] * (float)(((int)((w4 >> 8) & 255) ^ 128) - 128);
            sq += tsh[blk * 33 + 18] * (float)(((int)((w4 >> 16) & 255) ^ 128) - 128);
            sq += tsh[blk * 33 + 19] * (float)(((int)((w4 >> 24) & 255) ^ 128) - 128);
            sq += tsh[blk * 33 + 20] * (float)(((int)((w5 >> 0) & 255) ^ 128) - 128);
            sq += tsh[blk * 33 + 21] * (float)(((int)((w5 >> 8) & 255) ^ 128) - 128);
            sq += tsh[blk * 33 + 22] * (float)(((int)((w5 >> 16) & 255) ^ 128) - 128);
            sq += tsh[blk * 33 + 23] * (float)(((int)((w5 >> 24) & 255) ^ 128) - 128);
            sq += tsh[blk * 33 + 24] * (float)(((int)((w6 >> 0) & 255) ^ 128) - 128);
            sq += tsh[blk * 33 + 25] * (float)(((int)((w6 >> 8) & 255) ^ 128) - 128);
            sq += tsh[blk * 33 + 26] * (float)(((int)((w6 >> 16) & 255) ^ 128) - 128);
            sq += tsh[blk * 33 + 27] * (float)(((int)((w6 >> 24) & 255) ^ 128) - 128);
            sq += tsh[blk * 33 + 28] * (float)(((int)((w7 >> 0) & 255) ^ 128) - 128);
            sq += tsh[blk * 33 + 29] * (float)(((int)((w7 >> 8) & 255) ^ 128) - 128);
            sq += tsh[blk * 33 + 30] * (float)(((int)((w7 >> 16) & 255) ^ 128) - 128);
            sq += tsh[blk * 33 + 31] * (float)(((int)((w7 >> 24) & 255) ^ 128) - 128);
            acc += dw * sq;
        }
        part[it * 256 + lid] = acc;
    }
    BARRIER();
    if (lid < hc * 32) {
        int it = lid >> 5;
        int rg2 = lid & 31;
        float s = 0.0f;
        for (int i = 0; i < 8; ++i) s += part[it * 256 + rg2 * 8 + i];
        int cc = lid >> 5;
        int dd = lid & 31;
        float bval = k_to_float(bias[cc * D + bid * 32 + dd]);
        sigsh[lid] = 1.0f / (1.0f + kexp(-(s + bval)));
    }
    BARRIER();
    if (lid < 32) {
        int d = bid * 32 + lid;
        float sum = 0.0f;
        for (int c = 0; c < hc; ++c) {
            int at = c * D + d;
            sum += sigsh[c * 32 + lid] * k_to_float(hn[at]);
        }
        x[d] = k_from_float(sum / (float)hc);
    }
}
)

namespace {

using agserve::core::ComputeModule;
using agserve::core::HyperConnectionArgs;
using agserve::core::ModuleInfo;
using agserve::core::OpCall;
using agserve::core::OpCode;
using agserve::core::Status;
using agserve::core::StatusCode;
using agserve::modules::AceBuffer;
using agserve::modules::AceDevice;
using agserve::modules::CheckAce;
using agserve::modules::LaunchKernelAsync;

class HyperConnectionModule final : public ComputeModule {
public:
    ModuleInfo info() const override {
        return ModuleInfo{"hyper_connection", "hyper_connection", {OpCode::kHyperConnection}};
    }

    Status Execute(const OpCall& call) override {
        if (call.op != OpCode::kHyperConnection) {
            return Status::Error(StatusCode::kInvalidArgument, "hyper_connection: unexpected op");
        }
        const auto* a = static_cast<const HyperConnectionArgs*>(call.args);
        if (!a || a->m <= 0 || a->d <= 0 || a->hc <= 0) {
            return Status::Error(StatusCode::kInvalidArgument, "hyper_connection: invalid args");
        }
        int m = static_cast<int>(a->m);
        int d = static_cast<int>(a->d);
        int hc = static_cast<int>(a->hc);
        int rank = static_cast<int>(a->rank);
        float eps = a->eps;
        ace_device_t dev = AceDevice(call.device);
        void* stream = call.stream;
        ace_error_t err = ACE_ERROR;

        if (a->kind == 0) {  // repeat
            if (!a->a || !a->out) {
                return Status::Error(StatusCode::kInvalidArgument, "hyper_connection: repeat null");
            }
            int total = m * d;
            void* args[] = {&m, &d, &hc, AceBuffer(a->a), AceBuffer(a->out)};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_hc_repeat(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(total), 256, args, sizes, 5);
        } else if (a->kind == 1) {  // norm
            if (!a->a || !a->b || !a->out) {
                return Status::Error(StatusCode::kInvalidArgument, "hyper_connection: norm null");
            }
            int total = m * hc;
            void* args[] = {&m, &d, &hc, &eps, AceBuffer(a->a), AceBuffer(a->b), AceBuffer(a->out)};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(float), 0, 0, 0};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_hc_norm(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(total) * 256, 256, args, sizes, 7);
        } else if (a->kind == 2) {  // down_act
            if (!a->out) {
                return Status::Error(StatusCode::kInvalidArgument, "hyper_connection: down_act null");
            }
            int total = m * rank;
            void* args[] = {&total, &hc, AceBuffer(a->out)};
            int sizes[] = {sizeof(int), sizeof(int), 0};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_hc_down_act(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(total), 256, args, sizes, 3);
        } else if (a->kind == 3) {  // mix
            if (!a->a || !a->b || !a->out) {
                return Status::Error(StatusCode::kInvalidArgument, "hyper_connection: mix null");
            }
            int total = m * d;
            void* args[] = {&m, &d, &hc, AceBuffer(a->a), AceBuffer(a->b), AceBuffer(a->out)};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_hc_mix(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(total), 256, args, sizes, 6);
        } else if (a->kind == 4) {  // inject
            if (!a->a || !a->b || !a->c) {
                return Status::Error(StatusCode::kInvalidArgument, "hyper_connection: inject null");
            }
            int total = m * d;
            void* args[] = {&m, &d, &hc, AceBuffer(a->a), AceBuffer(a->b), AceBuffer(a->c)};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0};
            if ((d % 256) == 0 && hc <= 16) {
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_hc_inject_fast(), ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(total), 256, args, sizes, 6);
            } else {
                err = LaunchKernelAsync(dev, stream, _ace_get_ags_hc_inject(), ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(total), 256, args, sizes, 6);
            }
        } else if (a->kind == 5) {  // fused inject + norm
            if (!a->a || !a->b || !a->c || !a->w_norm || !a->out) {
                return Status::Error(StatusCode::kInvalidArgument, "hyper_connection: inject_norm null");
            }
            void* args[] = {&m, &d, &hc, &eps, AceBuffer(a->a), AceBuffer(a->b),
                            AceBuffer(a->c), AceBuffer(a->w_norm), AceBuffer(a->out)};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(float), 0, 0, 0, 0, 0};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_hc_inject_norm(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(m) * hc * 256, 256, args, sizes, 9);
        } else if (a->kind == 6) {  // fused Q8_0 up + hc_mix (decode m=1)
            if (!a->a || !a->b || !a->c || !a->w_norm || !a->out ||
                (d % 32) != 0 || hc > 4 || rank <= 0 || rank > 1024 || (rank % 32) != 0) {
                return Status::Error(StatusCode::kInvalidArgument, "hyper_connection: up_mix invalid");
            }
            void* args[] = {&d, &hc, &rank, AceBuffer(a->c), AceBuffer(a->a),
                            AceBuffer(a->b), AceBuffer(a->w_norm), AceBuffer(a->out)};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0};
            err = LaunchKernelAsync(dev, stream, _ace_get_ags_hc_up_mix_q8(), ACE_DTYPE_FLOAT32,
                                    static_cast<size_t>(d / 32) * 256, 256, args, sizes, 8);
        } else {
            return Status::Error(StatusCode::kInvalidArgument, "hyper_connection: unknown kind");
        }
        return CheckAce(err, "hyper_connection");
    }
};

}  // namespace

AGSERVE_REGISTER_MODULE(HyperConnectionModule)
