// Per-module performance bench for the Qwen4 decode/prefill kernel set.
//
// Instead of loading the full model to judge an optimization (slow and
// noisy), this tool synthesizes weights + activations, runs each kernel on
// its real Qwen4 shapes, checks outputs against a host reference, and
// projects the full decode-step cost as the exact sum over the per-step call
// table below. One decode token's GPU time is therefore the mathematical
// accumulation of these measurements plus the small non-GEMM elementwise ops.
//
// Real weight formats (from trunk40 GGUF inspection):
//   - dense attn/hc/shared/head: Q8_0 (fmt 0), router: F32
//   - experts gate/up: IQ4_XS (L0-7), Q4_K (L8-31), Q5_K (L32-39)
//   - experts down:    Q5_K (L0-31), Q6_K (L32-39)
//
// Usage:
//   q4_modbench [device-kind] [index] [mode]
//     kind: hip (default) | cuda | vulkan | cpu
//     mode: all (default) | gemm | moe | verify | prefill
#include <ace.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "ace_context.h"
#include "agserve/core/backend/ace_bridge.h"
// Kernel sources live in the module .cpp files; include them with module
// registration/class code disabled so the benchmark sees the same kernels.
#define AGSERVE_KERNELS_ONLY 1
#include "gemm_module.cpp"
#include "mixture_of_experts_module.cpp"
#undef AGSERVE_KERNELS_ONLY

using namespace agserve;
using namespace agserve::runtime;

namespace {

// ---------------------------------------------------------------------------
// Deterministic RNG + f16 helpers
// ---------------------------------------------------------------------------

struct Rng {
    uint64_t s = 0x9E3779B97F4A7C15ull;
    uint32_t Next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return (uint32_t)(s >> 32);
    }
    float Unit() { return (Next() >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f; }
};

float F16ToFloat(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    int exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int e = -1;
            do {
                e++;
                mant <<= 1;
            } while (!(mant & 0x400));
            mant &= 0x3FF;
            bits = sign | ((uint32_t)(127 - 15 - e) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((uint32_t)(exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

uint16_t F32ToF16(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t r = mant >> 13;
    if ((mant & 0x1FFFu) > 0x1000u) r += 1;
    if (r >= 1024u) {
        r >>= 1;
        exp += 1;
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | r);
}

void PutF16(unsigned char* p, float v) {
    uint16_t h = F32ToF16(v);
    p[0] = h & 0xFF;
    p[1] = h >> 8;
}

// IQ4_NL value table (shared by IQ4_XS and IQ4_NL kernels).
float IQ4NLValue(int i) {
    static const float kT[16] = {-127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f,
                                 1.f,    13.f,   25.f,   38.f,   53.f,   69.f,   89.f,   113.f};
    return kT[i & 15];
}

// ---------------------------------------------------------------------------
// Synthetic weight generation
//
// Byte payloads are random (bandwidth and loop structure do not depend on
// values); only the f16 scale headers d/dmin are patched to valid small
// positive numbers so fp32 accumulation stays sane. The host references below
// mirror the exact kernel bit layouts, so random payloads still verify.
// ---------------------------------------------------------------------------

struct FmtInfo {
    int block_elems;
    int block_bytes;
};

FmtInfo FmtOf(int fmt) {
    switch (fmt) {
        case 0: return {32, 34};     // Q8_0
        case 2: return {256, 144};   // Q4_K
        case 3: return {256, 176};   // Q5_K
        case 4: return {256, 210};   // Q6_K
        case 6: return {256, 136};   // IQ4_XS
        default: return {256, 144};
    }
}

std::vector<unsigned char> GenW(int fmt, int64_t rows, int64_t cols, Rng* rng) {
    FmtInfo fi = FmtOf(fmt);
    int64_t nb = (cols + fi.block_elems - 1) / fi.block_elems;
    std::vector<unsigned char> w((size_t)rows * nb * fi.block_bytes, 0);
    for (size_t i = 0; i < w.size(); ++i) w[i] = (unsigned char)rng->Next();
    // Patch scale headers with valid f16 values.
    float dlo = 0.002f, dhi = 0.02f;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t b = 0; b < nb; ++b) {
            unsigned char* p = w.data() + ((size_t)r * nb + b) * fi.block_bytes;
            float d = dlo + (dhi - dlo) * ((rng->Next() >> 8) * (1.0f / 16777216.0f));
            switch (fmt) {
                case 0: PutF16(p, d); break;                  // d @ [0..1]
                case 2:
                case 3:
                    PutF16(p, d);                             // d @ [0..1]
                    PutF16(p + 2, d * 0.2f);                  // dmin @ [2..3]
                    break;
                case 4: PutF16(p + 208, d); break;            // d @ [208..209]
                case 6: PutF16(p, d); break;                  // d @ [0..1]
                default: break;
            }
        }
    }
    return w;
}

// ---------------------------------------------------------------------------
// Host references (mirror the kernel bit layouts exactly; double accum)
// ---------------------------------------------------------------------------

double RefRowDot(int fmt, const unsigned char* Wq, int64_t nb, int row,
                 const float* x, int K) {
    double acc = 0.0;
    switch (fmt) {
        case 0: {  // Q8_0: per-32 block, d f16 + 32 offset bytes
            for (int b = 0; b < nb; ++b) {
                const unsigned char* p = Wq + ((size_t)row * nb + b) * 34;
                float d = F16ToFloat((uint16_t)(p[0] | (p[1] << 8)));
                int k0 = b * 32;
                double part = 0.0;
                for (int i = 0; i < 32 && k0 + i < K; ++i) {
                    int q = (p[2 + i] ^ 128) - 128;
                    part += (double)x[k0 + i] * q;
                }
                acc += (double)d * part;
            }
            return acc;
        }
        case 2: {  // Q4_K
            for (int64_t b = 0; b < nb; ++b) {
                const unsigned char* p = Wq + ((size_t)row * nb + b) * 144;
                float d = F16ToFloat((uint16_t)(p[0] | (p[1] << 8)));
                float dmin = F16ToFloat((uint16_t)(p[2] | (p[3] << 8)));
                for (int j = 0; j < 8; ++j) {
                    int sc = 0;
                    int mn = 0;
                    if (j < 4) {
                        sc = p[4 + j] & 63;
                        mn = p[8 + j] & 63;
                    } else {
                        // high 2 bits of sc[j>=4] live in bits 6..7 of p[4..7]
                        sc = (p[8 + j] & 15) | ((p[j] >> 6) << 4);
                        mn = (p[8 + j] >> 4) | ((p[4 + j] >> 6) << 4);
                    }
                    int g = j >> 1;
                    int nib = j & 1;
                    const unsigned char* qb = p + 16 + 32 * g;
                    int k0 = b * 256 + j * 32;
                    double sq = 0.0;
                    double sx = 0.0;
                    for (int i = 0; i < 32 && k0 + i < K; ++i) {
                        int q = (qb[i] >> (nib * 4)) & 15;
                        sq += (double)x[k0 + i] * q;
                        sx += x[k0 + i];
                    }
                    acc += (double)d * sc * sq - (double)dmin * mn * sx;
                }
            }
            return acc;
        }
        case 3: {  // Q5_K
            for (int64_t b = 0; b < nb; ++b) {
                const unsigned char* p = Wq + ((size_t)row * nb + b) * 176;
                float d = F16ToFloat((uint16_t)(p[0] | (p[1] << 8)));
                float dmin = F16ToFloat((uint16_t)(p[2] | (p[3] << 8)));
                for (int j = 0; j < 8; ++j) {
                    int sc = 0;
                    int mn = 0;
                    if (j < 4) {
                        sc = p[4 + j] & 63;
                        mn = p[8 + j] & 63;
                    } else {
                        // high 2 bits of sc[j>=4] live in bits 6..7 of p[4..7]
                        sc = (p[8 + j] & 15) | ((p[j] >> 6) << 4);
                        mn = (p[8 + j] >> 4) | ((p[4 + j] >> 6) << 4);
                    }
                    int g = j >> 1;
                    int nib = j & 1;
                    int k0 = b * 256 + j * 32;
                    double sq = 0.0;
                    double sx = 0.0;
                    for (int i = 0; i < 32 && k0 + i < K; ++i) {
                        int q = ((p[48 + 32 * g + i] >> (nib * 4)) & 15) +
                                (((p[16 + i] >> j) & 1) * 16);
                        sq += (double)x[k0 + i] * q;
                        sx += x[k0 + i];
                    }
                    acc += (double)d * sc * sq - (double)dmin * mn * sx;
                }
            }
            return acc;
        }
        case 4: {  // Q6_K
            // The kernel applies one scale per 8-element chunk (si depends on
            // l0 = chunk_start & 31), so accumulate per chunk to mirror it.
            for (int64_t b = 0; b < nb; ++b) {
                const unsigned char* p = Wq + ((size_t)row * nb + b) * 210;
                float d = F16ToFloat((uint16_t)(p[208] | (p[209] << 8)));
                for (int k0 = b * 256; k0 < std::min((b + 1) * 256, (int64_t)K); k0 += 8) {
                    int l0 = k0 & 31;
                    int jj = (k0 & 255) >> 5;
                    int nseg = jj >> 2;
                    int seg = jj & 3;
                    int si = nseg * 8 + seg * 2 + ((l0 >> 4) & 1);
                    int sb = p[192 + si];
                    int sc = (sb ^ 128) - 128;
                    double part = 0.0;
                    double sx = 0.0;
                    for (int u = 0; u < 8 && k0 + u < K; ++u) {
                        int kk = k0 + u;
                        int ll = (kk & 31);
                        int ql = p[nseg * 64 + (seg & 1) * 32 + ll];
                        int qh = p[128 + nseg * 32 + ll];
                        int q = ((ql >> ((seg >> 1) * 4)) & 15) |
                                (((qh >> (seg * 2)) & 3) << 4);
                        part += (double)x[kk] * q;
                        sx += x[kk];
                    }
                    acc += (double)d * sc * (part - 32.0 * sx);
                }
            }
            return acc;
        }
        case 6: {  // IQ4_XS
            for (int64_t b = 0; b < nb; ++b) {
                const unsigned char* p = Wq + ((size_t)row * nb + b) * 136;
                float d = F16ToFloat((uint16_t)(p[0] | (p[1] << 8)));
                int sh = p[2] | (p[3] << 8);
                for (int sub = 0; sub < 8; ++sub) {
                    int k0 = b * 256 + sub * 32;
                    int sbyte = p[4 + (sub >> 1)];
                    int sl = (sbyte >> ((sub & 1) * 4)) & 15;
                    int ls = sl | (((sh >> (2 * sub)) & 3) << 4);
                    double dl = (double)d * (ls - 32);
                    double sq = 0.0;
                    for (int i = 0; i < 32 && k0 + i < K; ++i) {
                        int off = i;
                        int hi = off >> 4;
                        int i0 = off & 15;
                        int byte = p[8 + sub * 16 + i0];
                        int idx = hi ? (byte >> 4) : (byte & 15);
                        sq += (double)x[k0 + i] * IQ4NLValue(idx);
                    }
                    acc += dl * sq;
                }
            }
            return acc;
        }
        default: return 0.0;
    }
}

// ---------------------------------------------------------------------------
// Device plumbing
// ---------------------------------------------------------------------------

ace_device_t g_dev = nullptr;

double NowMs() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

std::unique_ptr<DeviceBuffer> Alloc(size_t bytes, const char* what) {
    Status st;
    const AceDeviceRef* dev = AceRuntime::Instance().FindByHandle(g_dev);
    auto b = DeviceBuffer::Allocate(*dev, bytes, &st);
    if (!b) {
        std::fprintf(stderr, "alloc %s (%zu bytes) failed: %s\n", what, bytes,
                     st.ToString().c_str());
        std::exit(1);
    }
    return b;
}

void Launch(ace_kernel_t k, size_t grid, size_t block, void** kargs, int* sizes, int nargs,
            const char* what) {
    ace_error_t err =
        modules::LaunchKernel(g_dev, k, ACE_DTYPE_FLOAT32, grid, block, kargs, sizes, nargs);
    if (err != ACE_OK) {
        std::fprintf(stderr, "launch %s failed: %s\n", what, ace_error_string(err));
        std::exit(1);
    }
}

// Split policy mirrored from GemmModule::Execute (mn<8192 -> split-K).
int SplitFor(int64_t mn, int64_t k, int64_t scratch_elems) {
    if (std::getenv("Q4_MODNOSPLIT") != nullptr) return 1;
    if (mn >= 8192) return 1;
    int64_t max_by_k = (k + 7) / 8;
    int64_t max_by_scratch = scratch_elems / std::max<int64_t>(1, mn);
    int64_t split = std::min(max_by_k, max_by_scratch);
    if (split > 256) split = 256;
    int64_t p = 1;
    while (p * 2 <= split) p *= 2;
    return (int)p;
}

// ---------------------------------------------------------------------------
// Dense GEMM bench
// ---------------------------------------------------------------------------

struct DenseShape {
    const char* name;
    int n;
    int k;
    int fmt;
    int count;  // calls per decode step
};

// Qwen4 decode shape table (M=1). Verified against qwen4_exec.cpp call sites
// and the trunk40 GGUF type histogram.
const DenseShape kDecodeShapes[] = {
    {"hcsub_down",   256,    8192, 0, 81},  // attn + ffn + output HC
    {"hcsub_inject", 4,      8192, 0, 80},  // no inject on the output HC
    {"hcsub_up",     8192,   256,  0, 81},
    {"gdn_qkv",      8192,   2048, 0, 30},
    {"gdn_gate",     4096,   2048, 0, 30},
    {"gdn_ba",       64,     2048, 0, 30},
    {"gdn_out",      2048,   4096, 0, 30},
    {"qsa_q",        8192,   2048, 0, 10},
    {"qsa_k",        512,    2048, 0, 10},
    {"qsa_v",        512,    2048, 0, 10},
    {"qsa_idxq",     512,    2048, 0, 10},
    {"qsa_idxk",     128,    2048, 0, 10},
    {"qsa_out",      2048,   4096, 0, 10},
    {"sh_gate",      512,    2048, 0, 40},
    {"sh_up",        512,    2048, 0, 40},
    {"sh_down",      2048,   512,  0, 40},
    {"head",         248320, 2048, 0, 1},
};

struct BenchOut {
    double ms = 0.0;
    double gbs = 0.0;
    double relerr = -1.0;
};

BenchOut BenchDense(const DenseShape& s, int M, int iters, bool verify, bool use_dp4a) {
    FmtInfo fi = FmtOf(s.fmt);
    int64_t nb = (s.k + fi.block_elems - 1) / fi.block_elems;
    Rng rng(0xC0FFEEull + (uint64_t)s.n * 131 + s.k);
    std::vector<unsigned char> w = GenW(s.fmt, s.n, s.k, &rng);
    std::unique_ptr<DeviceBuffer> wb = Alloc(w.size(), s.name);
    wb->Upload(w.data(), w.size());
    std::vector<float> x((size_t)M * s.k);
    for (auto& v : x) v = rng.Unit();
    std::unique_ptr<DeviceBuffer> xb = Alloc(x.size() * sizeof(float), "x");
    xb->Upload(x.data(), x.size() * sizeof(float));
    std::vector<float> bias(s.n, 0.0f);
    std::unique_ptr<DeviceBuffer> bb = Alloc(bias.size() * sizeof(float), "bias");
    bb->Upload(bias.data(), bias.size() * sizeof(float));
    std::unique_ptr<DeviceBuffer> yb = Alloc((size_t)M * s.n * sizeof(float), "y");
    std::unique_ptr<DeviceBuffer> sb = Alloc((size_t)64 * 1024 * 1024, "scratch");

    int Mv = M, Nv = s.n, Kv = s.k, fmt = s.fmt;
    int split = SplitFor((int64_t)M * s.n, s.k, 64 * 1024 * 1024 / 4);
    int mn = M * s.n;
    ace_buffer_t xh = xb->ace(), yh = yb->ace(), sh = sb->ace(), wh = wb->ace(), bh = bb->ace();

    std::unique_ptr<DeviceBuffer> qb, xsb, xsumb;
    bool q8_dp4a = !use_dp4a && std::getenv("Q4_MOD_DP4A") != nullptr && s.fmt == 0 &&
                   M > 1 && Nv >= 1 && (Kv % 256) == 0 && Kv <= 8192;
    bool q8_tiled = !use_dp4a && std::getenv("Q4_MOD_TILED") != nullptr && s.fmt == 0 &&
                    M >= 64 && Nv >= 32 && (Kv % 256) == 0 && Kv <= 8192;
    bool q8_tiled2 = !use_dp4a && std::getenv("Q4_MOD_TILED2") != nullptr && s.fmt == 0 &&
                     M >= 64 && Nv >= 1 && (Kv % 256) == 0 && Kv <= 8192;
    if (q8_dp4a || q8_tiled || q8_tiled2) {
        qb = Alloc((size_t)M * Kv, "xq");
        xsb = Alloc((size_t)M * (Kv / 32) * sizeof(float), "xs");
        xsumb = Alloc((size_t)M * (Kv / 32) * sizeof(float), "xsum");
    }
    ace_buffer_t qh = qb ? qb->ace() : nullptr;
    ace_buffer_t xsh = xsb ? xsb->ace() : nullptr;
    ace_buffer_t xsumh = xsumb ? xsumb->ace() : nullptr;

    auto run_once = [&]() {
        if (q8_dp4a || q8_tiled || q8_tiled2) {
            void* qargs[] = {&Mv, &Kv, xh, qh, xsh, xsumh};
            int qsizes[] = {sizeof(int), sizeof(int), 0, 0, 0, 0};
            Launch(_ace_get_ags_quant_act_i8(), (size_t)Mv * (Kv >> 5), 256,
                   qargs, qsizes, 6, s.name);
        }
        if (q8_tiled2) {
            int ntiles = (Nv + 31) / 32;
            int mtiles = (Mv + 63) / 64;
            void* targs[] = {&Mv, &Nv, &Kv, qh, xsh, wh, bh, yh};
            int tsizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0};
            Launch(_ace_get_ags_linear_q8_0_dp4a_tiled4(),
                   (size_t)ntiles * mtiles * 256, 256, targs, tsizes, 8, s.name);
        } else if (q8_tiled) {
            int ntiles = (Nv + 31) / 32;
            int mtiles = (Mv + 63) / 64;
            void* targs[] = {&Mv, &Nv, &Kv, qh, xsh, wh, bh, yh};
            int tsizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0};
            Launch(_ace_get_ags_linear_q8_0_dp4a_tiled(), (size_t)ntiles * mtiles * 256, 256,
                   targs, tsizes, 8, s.name);
        } else if (q8_dp4a) {
            int lanes = ags_q8_dp4a_lanes(Nv, Kv);
            int rows_per_block = (256 / lanes) * 2;
            int nblk = (Nv + rows_per_block - 1) / rows_per_block;
            int mblk = (Mv + 7) / 8;
            void* dargs[] = {&Mv, &Nv, &Kv, &lanes, qh, xsh, wh, bh, yh};
            int dsizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                            0, 0, 0, 0, 0};
            Launch(_ace_get_ags_linear_q8_0_dp4a(), (size_t)nblk * mblk * 256, 256,
                   dargs, dsizes, 9, s.name);
        } else if (use_dp4a) {
            void* kargs[] = {&Mv, &Nv, &Kv, xh, wh, yh, sh, &split};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, sizeof(int)};
            Launch(_ace_get_ags_linear_q4k_dp4a(), (size_t)mn * split, 256, kargs, sizes, 8,
                   s.name);
            if (split > 1) {
                void* rargs[] = {&Mv, &Nv, &split, sh, bh, yh};
                int rsizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0};
                Launch(_ace_get_ags_linear_reduce(), (size_t)mn, 256, rargs, rsizes, 6,
                       s.name);
            }
        } else if (s.fmt == 0 && M > 1 && (Kv % 256) == 0 && Nv >= 256) {
            int nblk = (Nv + 63) / 64;
            int mblk = (Mv + 7) / 8;
            void* targs[] = {&Mv, &Nv, &Kv, xh, wh, bh, yh};
            int tsizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0};
            Launch(_ace_get_ags_linear_q8_0_tiled(), (size_t)nblk * mblk * 256, 256,
                   targs, tsizes, 7, s.name);
        } else if (s.fmt == 0 && M == 1 && Kv <= 8192 && (Kv % 32) == 0 &&
                   !std::getenv("Q4_MODNOMERGED")) {
            int R = ags_q8_0_merged_r(Nv, Kv);
            if (const char* e = std::getenv("Q4_MODR")) R = std::atoi(e);
            int lanes = 256 / R;
            int sp = ags_q8_0_merged_split(Nv, Kv);
            if (const char* e = std::getenv("Q4_MODSPLIT")) sp = std::atoi(e);
            void* kargs[] = {&Mv, &Nv, &Kv, &R, &lanes, &sp, xh, wh, bh, yh, sh};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                           sizeof(int), 0, 0, 0, 0, 0};
            Launch(_ace_get_ags_linear_q8_0_merged(), ((size_t)mn + R - 1) / R * sp * 256, 256,
                   kargs, sizes, 11, s.name);
            if (sp > 1) {
                void* rargs[] = {&Mv, &Nv, &sp, sh, bh, yh};
                int rsizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0};
                Launch(_ace_get_ags_linear_reduce(), (size_t)mn, 256, rargs, rsizes, 6,
                       s.name);
            }
        } else {
            void* kargs[] = {&Mv, &Nv, &Kv, &fmt, xh, wh, bh, yh, sh, &split};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0,
                           sizeof(int)};
            Launch(_ace_get_ags_linear_quant(), (size_t)mn * split, 256, kargs, sizes, 10,
                   s.name);
            if (split > 1) {
                void* rargs[] = {&Mv, &Nv, &split, sh, bh, yh};
                int rsizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0};
                Launch(_ace_get_ags_linear_reduce(), (size_t)mn, 256, rargs, rsizes, 6,
                       s.name);
            }
        }
    };

    // Warmup (JIT compile on first launch).
    run_once();
    modules::SyncFastStream(g_dev);
    modules::SyncFastStream(g_dev);

    double t0 = NowMs();
    for (int i = 0; i < iters; ++i) run_once();
    modules::SyncFastStream(g_dev);
    double t1 = NowMs();
    BenchOut out;
    out.ms = (t1 - t0) / iters;
    out.gbs = (double)w.size() / (out.ms / 1000.0) / 1e9;

    if (verify) {
        int rows = std::min(s.n, 8);
        // y layout: [m*N + row]; download all outputs, check first rows of
        // row 0 (M==1 is the bench's common case).
        std::vector<float> full((size_t)mn);
        yb->Download(full.data(), full.size() * sizeof(float));
        if ((q8_tiled || q8_tiled2) && std::getenv("Q4_MOD_CMP")) {
            std::vector<float> newy = full;
            int lanes = ags_q8_dp4a_lanes(Nv, Kv);
            int rows_per_block = (256 / lanes) * 2;
            int nblk = (Nv + rows_per_block - 1) / rows_per_block;
            int mblk = (Mv + 7) / 8;
            void* dargs[] = {&Mv, &Nv, &Kv, &lanes, qh, xsh, wh, bh, yh};
            int dsizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                            0, 0, 0, 0, 0};
            Launch(_ace_get_ags_linear_q8_0_dp4a(), (size_t)nblk * mblk * 256, 256,
                   dargs, dsizes, 9, s.name);
            modules::SyncFastStream(g_dev);
            std::vector<float> oldy((size_t)mn);
            yb->Download(oldy.data(), oldy.size() * sizeof(float));
            double md = 0.0;
            for (size_t i = 0; i < oldy.size(); ++i) {
                double d = std::fabs((double)newy[i] - (double)oldy[i]);
                if (d > md) md = d;
            }
            std::printf("  [cmp] %s tiled-vs-old maxdiff=%.6g\n", s.name, md);
        }
        for (int r = 0; r < rows; ++r) {
            double ref = RefRowDot(s.fmt, w.data(), nb, r, x.data(), s.k);
            double got = full[r];
            double denom = std::fabs(ref) > 1e-6 ? std::fabs(ref) : 1.0;
            double e = std::fabs(got - ref) / denom;
            if (!std::isfinite(e)) { out.relerr = 1e30; break; }
            if (e > out.relerr) out.relerr = e;
            if (std::getenv("Q4_MODDEBUG") && r < 3) {
                std::printf("  [dbg] %s row %d: ref=%.6f got=%.6f\n", s.name, r, ref, got);
            }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// MoE bench (decode M=1 and prefill)
// ---------------------------------------------------------------------------

struct MoeCfg {
    int E = 256;
    int D = 2048;
    int inter = 512;
    int topk = 8;
};

struct MoeResult {
    double router_ms = 0.0;
    double gu_ms = 0.0;
    double act_ms = 0.0;
    double down_ms = 0.0;
    double merge_ms = 0.0;
    double total_ms = 0.0;      // router+gu+act+down+merge (+reduce)
    double gu_gbs = 0.0;        // routed gate+up bytes / gu time
    double down_gbs = 0.0;
    double relerr = -1.0;
};

MoeResult BenchMoe(int M, int fmt_gu, int fmt_down, int iters, bool verify) {
    MoeCfg c;
    Rng rng(0xBEEF574ull + M);
    int64_t gu_rows = (int64_t)c.E * c.inter;
    int64_t dn_rows = (int64_t)c.E * c.D;
    FmtInfo fig = FmtOf(fmt_gu);
    FmtInfo fid = FmtOf(fmt_down);
    int64_t gu_nb = (c.D + fig.block_elems - 1) / fig.block_elems;
    int64_t dn_nb = (c.inter + fid.block_elems - 1) / fid.block_elems;
    size_t gu_bytes = (size_t)gu_rows * gu_nb * fig.block_bytes;
    size_t dn_bytes = (size_t)dn_rows * dn_nb * fid.block_bytes;

    std::vector<unsigned char> wgu = GenW(fmt_gu, gu_rows, c.D, &rng);
    std::vector<unsigned char> wdn = GenW(fmt_down, dn_rows, c.inter, &rng);
    std::unique_ptr<DeviceBuffer> wgu_b = Alloc(gu_bytes, "w_gate");
    std::unique_ptr<DeviceBuffer> wdn_b = Alloc(dn_bytes, "w_down");
    wgu_b->Upload(wgu.data(), gu_bytes);
    wdn_b->Upload(wdn.data(), dn_bytes);

    std::vector<float> x((size_t)M * c.D);
    for (auto& v : x) v = rng.Unit();
    std::unique_ptr<DeviceBuffer> x_b = Alloc(x.size() * sizeof(float), "x");
    x_b->Upload(x.data(), x.size() * sizeof(float));

    std::vector<int> idx((size_t)M * c.topk);
    for (int m = 0; m < M; ++m) {
        for (int kk = 0; kk < c.topk; ++kk) idx[m * c.topk + kk] = rng.Next() % c.E;
    }
    std::unique_ptr<DeviceBuffer> idx_b = Alloc(idx.size() * sizeof(int), "idx");
    idx_b->Upload(idx.data(), idx.size() * sizeof(int));

    std::unique_ptr<DeviceBuffer> gu_b =
        Alloc((size_t)M * c.topk * 2 * c.inter * sizeof(float), "gu");
    std::unique_ptr<DeviceBuffer> act_b =
        Alloc((size_t)M * c.topk * c.inter * sizeof(float), "act");
    std::unique_ptr<DeviceBuffer> ye_b =
        Alloc((size_t)M * c.topk * c.D * sizeof(float), "ye");
    // Chunked expert buffers: the production RunMoe splits a long batch into
    // kMoeMaxChunkM-token chunks (single-launch grids stay below the
    // ~31M-thread Vulkan device-lost threshold). gu/act/ye are sized for
    // ceil(M/kMoeChunkM)*kMoeChunkM rows (fixed chunk stride; the tail rows
    // of the short last chunk are unwritten). moe_w/sg are per-chunk (they
    // are indexed [token, topk] and [token] respectively).
    const int kMoeChunkM = core::kMoeMaxChunkM;
    const int kNumChunks = (M + kMoeChunkM - 1) / kMoeChunkM;
    const size_t kChunkRows = (size_t)kNumChunks * kMoeChunkM;
    std::unique_ptr<DeviceBuffer> gu_c =
        Alloc(kChunkRows * c.topk * 2 * c.inter * sizeof(float), "gu_chunk");
    std::unique_ptr<DeviceBuffer> act_c =
        Alloc(kChunkRows * c.topk * c.inter * sizeof(float), "act_chunk");
    std::unique_ptr<DeviceBuffer> ye_c =
        Alloc(kChunkRows * c.topk * c.D * sizeof(float), "ye_chunk");
    std::unique_ptr<DeviceBuffer> w_c = Alloc(kChunkRows * c.topk * sizeof(float), "w_chunk");
    std::vector<float> rw_chunk(kChunkRows * c.topk, 1.0f / c.topk);
    w_c->Upload(rw_chunk.data(), rw_chunk.size() * sizeof(float));
    std::unique_ptr<DeviceBuffer> sg_c = Alloc(kChunkRows * sizeof(float), "sg_chunk");
    std::vector<float> sgv(kChunkRows, 0.5f);
    sg_c->Upload(sgv.data(), sgv.size() * sizeof(float));
    std::vector<float> shy((size_t)M * c.D, 0.1f);
    std::unique_ptr<DeviceBuffer> shy_b = Alloc(shy.size() * sizeof(float), "shared_y");
    shy_b->Upload(shy.data(), shy.size() * sizeof(float));
    std::unique_ptr<DeviceBuffer> y_b = Alloc((size_t)M * c.D * sizeof(float), "y");
    // The kernels' optional buffers (slot_list / moe_scratch / ye_other) must
    // be live handles: the Vulkan runtime rejects null buffer arguments and
    // its GLSL translation turns buffer params into always-declared SSBOs.
    // slot_count = 0 and split = 1 keep the kernels from reading/writing
    // them; ye_other is aliased to ye (has_other = 0).
    std::unique_ptr<DeviceBuffer> slot_b = Alloc(1024 * sizeof(int), "slot_list");
    std::unique_ptr<DeviceBuffer> scratch_b = Alloc(262144 * sizeof(float), "moe_scratch");
    const bool use_group = std::getenv("Q4_MOD_GROUP") != nullptr && M >= 16;
    const bool moe_tiled = std::getenv("Q4_MOD_MOE_TILED") != nullptr;
    std::unique_ptr<DeviceBuffer> xq_b, xs_b, xsum_b;
    if (use_group) {
        size_t max_act_rows = std::max<size_t>((size_t)M, (size_t)M * c.topk);
        size_t max_d = (size_t)std::max(c.D, c.inter);
        size_t nrows = (max_act_rows * max_d + 255) / 256;
        xq_b = Alloc(nrows * 256, "moe_xq");
        xs_b = Alloc((nrows * 256 / 32) * sizeof(float), "moe_xs");
        xsum_b = Alloc((nrows * 256 / 32) * sizeof(float), "moe_xsum");
    }

    int m = M, d = c.D, inter = c.inter, topk = c.topk;
    int fg = fmt_gu, fd = fmt_down;
    int e_begin = 0, e_end = c.E, e_shift = 0;
    int slot_count = 0;
    int has_other = 0;
    ace_buffer_t shyh = shy_b->ace(), yh = y_b->ace(), wguh = wgu_b->ace(),
                  wdnh = wdn_b->ace(), slh = slot_b->ace(), sch = scratch_b->ace();

    // Split-K is deliberately NOT benchmarked (split stays 1 for every M):
    // production RunMoe chunks long batches (kMoeMaxChunkM tokens per
    // dispatch), which keeps every launch below kMoeSplitThreshold so the
    // split path never triggers there either; the chunked buffers below are
    // therefore sized for single-pass only. (The scratch capacity
    // kMoeScratchFloats = 262144 floats cannot hold split=8 partials at
    // m=8192 anyway — that combination was a known open issue.)
    int split_gu = 1;
    int split_dn = 1;

    // Expert GEMV chain, chunked exactly like production RunMoe: chunk c
    // writes gu/act/ye at row offset c*kMoeChunkM (fixed stride; the short
    // last chunk's tail rows stay unwritten), and merge runs full-batch
    // reading the same layout. Chunk views are built with ace_buffer_offset
    // (a non-owning view whose data pointer starts at the chunk) so the
    // kernel still receives a valid ace_buffer_t -- adding a byte offset to
    // the ace_buffer_ struct pointer would point past the struct and crash.
    bool prof = std::getenv("Q4_MOEPROF") != nullptr;
    static double g_prof[4] = {0, 0, 0, 0};
    auto timed = [&](int p, auto&& fn) {
        if (prof) modules::SyncFastStream(g_dev);
        double t0 = prof ? NowMs() : 0.0;
        fn();
        if (prof) {
            modules::SyncFastStream(g_dev);
            g_prof[p] += NowMs() - t0;
        }
    };
    auto run_once = [&](bool tiled) {
        for (int m0 = 0; m0 < M; m0 += kMoeChunkM) {
            const int rem = M - m0;
            const int mc = rem < kMoeChunkM ? rem : kMoeChunkM;
            const size_t chunk_off = (size_t)(m0 / kMoeChunkM);
            auto x_view = x_b->View((size_t)m0 * c.D * sizeof(float),
                                    (size_t)mc * c.D * sizeof(float));
            auto idx_view = idx_b->View((size_t)m0 * topk * sizeof(int),
                                        (size_t)mc * topk * sizeof(int));
            auto gu_view = gu_c->View(chunk_off * (size_t)kMoeChunkM * topk * 2 * inter *
                                          sizeof(float),
                                      (size_t)mc * topk * 2 * inter * sizeof(float));
            auto act_view = act_c->View(chunk_off * (size_t)kMoeChunkM * topk * inter *
                                            sizeof(float),
                                        (size_t)mc * topk * inter * sizeof(float));
            auto ye_view = ye_c->View(chunk_off * (size_t)kMoeChunkM * topk * d *
                                          sizeof(float),
                                      (size_t)mc * topk * d * sizeof(float));
            auto w_view = w_c->View((size_t)m0 * topk * sizeof(float),
                                    (size_t)mc * topk * sizeof(float));
            auto sg_view = sg_c->View((size_t)m0 * sizeof(float), (size_t)mc * sizeof(float));
            if (!x_view || !idx_view || !gu_view || !act_view || !ye_view || !w_view ||
                !sg_view) {
                std::fprintf(stderr, "moe chunk view alloc failed\n");
                exit(1);
            }
            void* xh_c = x_view->handle();
            void* idxh_c = idx_view->handle();
            void* guh_c = gu_view->handle();
            void* acth_c = act_view->handle();
            void* yeh_c = ye_view->handle();
            if (use_group) {
                ace_buffer_t xqh = xq_b->ace(), xsh = xs_b->ace(), xsumh = xsum_b->ace();
                timed(0, [&]() {
                    int mc2 = mc;
                    void* qa[] = {&mc2, &d, xh_c, xqh, xsh, xsumh};
                    int qs[] = {sizeof(int), sizeof(int), 0, 0, 0, 0};
                    Launch(_ace_get_ags_moe_quant_i8(), (size_t)mc * (d >> 5), 256,
                           qa, qs, 6, "moe_quant_x");
                    void* ga[] = {&mc2, &topk, &e_begin, &e_end, idxh_c, sch};
                    int gs[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), 0, 0};
                    Launch(_ace_get_ags_moe_group(), 256, 256, ga, gs, 6, "moe_group_gu");
                    int has_pair = 1;
                    void* a[] = {&mc2, &d, &inter, &topk, &fg, &has_pair,
                                 xqh, xsh, xsumh, wguh, wguh, guh_c,
                                 &e_begin, &e_end, &e_shift, sch};
                    int sz[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                                sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0,
                                sizeof(int), sizeof(int), sizeof(int), 0};
                    if (tiled) {
                        Launch(_ace_get_ags_moe_expert_dp4a_tiled(),
                               (size_t)c.E * ((inter + 31) / 32) * 256, 256,
                               a, sz, 16, "moe_gu_tiled");
                    } else {
                        Launch(_ace_get_ags_moe_expert_dp4a(),
                               (size_t)c.E * ((inter + 31) / 32) * 256, 256,
                               a, sz, 16, "moe_gu_dp4a");
                    }
                });
                timed(1, [&]() {
                    int total = mc * topk * inter;
                    void* a[] = {&total, &inter, guh_c, acth_c};
                    int sz[] = {sizeof(int), sizeof(int), 0, 0};
                    Launch(_ace_get_ags_moe_expert_act(), (size_t)total, 256, a, sz, 4,
                           "moe_act");
                });
                timed(2, [&]() {
                    int mc2 = mc;
                    int pairs = mc * topk;
                    void* qa[] = {&pairs, &inter, acth_c, xqh, xsh, xsumh};
                    int qs[] = {sizeof(int), sizeof(int), 0, 0, 0, 0};
                    Launch(_ace_get_ags_moe_quant_i8(), (size_t)pairs * (inter >> 5), 256,
                           qa, qs, 6, "moe_quant_act");
                    void* ga[] = {&mc2, &topk, &e_begin, &e_end, idxh_c, sch};
                    int gs[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), 0, 0};
                    Launch(_ace_get_ags_moe_group(), 256, 256, ga, gs, 6, "moe_group_down");
                    int has_pair = 0;
                    void* a[] = {&mc2, &inter, &d, &topk, &fd, &has_pair,
                                 xqh, xsh, xsumh, wdnh, wdnh, yeh_c,
                                 &e_begin, &e_end, &e_shift, sch};
                    int sz[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                                sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0,
                                sizeof(int), sizeof(int), sizeof(int), 0};
                    if (tiled) {
                        Launch(_ace_get_ags_moe_expert_dp4a_tiled(),
                               (size_t)c.E * ((d + 63) / 64) * 256, 256,
                               a, sz, 16, "moe_down_tiled");
                    } else {
                        Launch(_ace_get_ags_moe_expert_dp4a(),
                               (size_t)c.E * ((d + 31) / 32) * 256, 256,
                               a, sz, 16, "moe_down_dp4a");
                    }
                });
            } else {
            timed(0, [&]() {
                int mc2 = mc;
                void* a[] = {&mc2, &d, &inter, &topk, &fg, xh_c, idxh_c, wguh, wguh, guh_c,
                             &e_begin, &e_end, &e_shift, slh, &slot_count, &split_gu, sch};
                int sz[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                            0, 0, 0, 0, 0, sizeof(int), sizeof(int), sizeof(int), 0,
                            sizeof(int), sizeof(int), 0};
                size_t blk = 128;
                if (const char* e = std::getenv("Q4_MOEBLK")) blk = (size_t)std::atoi(e);
                int R = ags_moe_gu_merged_r(fg, inter);
                if (const char* e = std::getenv("Q4_MOER")) R = std::atoi(e);
                if (!std::getenv("Q4_MODNOMERGED") && M == 1 && (inter % R) == 0 &&
                    (d % 32) == 0 && (fg == 2 || fg == 3 || fg == 4 || fg == 6)) {
                    int lanes = 256 / R;
                    int grouped = 0;
                    void* am[] = {&mc2, &d, &inter, &topk, &fg, xh_c, idxh_c, wguh, wguh,
                                  guh_c, &e_begin, &e_end, &e_shift, slh, &slot_count,
                                  &R, &lanes, &grouped, sch};
                    int szm[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                                 sizeof(int), 0, 0, 0, 0, 0, sizeof(int), sizeof(int),
                                 sizeof(int), 0, sizeof(int), sizeof(int), sizeof(int),
                                 sizeof(int), 0};
                    Launch(_ace_get_ags_moe_expert_gu_merged(),
                           (size_t)mc * topk * (inter / R) * 256, 256, am, szm, 19, "moe_gu");
                } else {
                    Launch(_ace_get_ags_moe_expert_gu(), (size_t)mc * topk * inter * split_gu, blk,
                           a, sz, 17, "moe_gu");
                }
            });
            timed(1, [&]() {
                int total = mc * topk * inter;
                void* a[] = {&total, &inter, guh_c, acth_c};
                int sz[] = {sizeof(int), sizeof(int), 0, 0};
                Launch(_ace_get_ags_moe_expert_act(), (size_t)total, 256, a, sz, 4,
                       "moe_act");
            });
            timed(2, [&]() {
                int mc2 = mc;
                void* a[] = {&mc2, &d, &inter, &topk, &fd, acth_c, idxh_c, wdnh, yeh_c,
                             &e_begin, &e_end, &e_shift, slh, &slot_count, &split_dn, sch};
                int sz[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                            0, 0, 0, 0, sizeof(int), sizeof(int), sizeof(int), 0, sizeof(int),
                            sizeof(int), 0};
                int Rd = ags_moe_down_merged_r(fd, d);
                if (const char* e = std::getenv("Q4_MODDOWNR")) Rd = std::atoi(e);
                if (!std::getenv("Q4_MODNODOWNMERGED") && M == 1 && (d % Rd) == 0 &&
                    (fd == 3 || fd == 4)) {
                    int lanes = 256 / Rd;
                    int grouped = 0;
                    void* ad[] = {&mc2, &d, &inter, &topk, &fd, acth_c, idxh_c, wdnh, yeh_c,
                                  &e_begin, &e_end, &e_shift, slh, &slot_count, &Rd, &lanes,
                                  &grouped, sch};
                    int szd[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                                 0, 0, 0, 0, sizeof(int), sizeof(int), sizeof(int), 0,
                                 sizeof(int), sizeof(int), sizeof(int), sizeof(int), 0};
                    Launch(_ace_get_ags_moe_expert_down_merged(),
                           (size_t)mc * topk * (d / Rd) * 256, 256, ad, szd, 18, "moe_down");
                } else {
                    Launch(_ace_get_ags_moe_expert_down(), (size_t)mc * topk * d * split_dn, 128,
                           a, sz, 16, "moe_down");
                }
            });
            }
        }
        timed(3, [&]() {
            // ye_other is aliased to ye; has_other = 0 so the kernel skips it.
            // w/sg are the full chunk-stride buffers, y is the full-batch output.
            void* a[] = {&m, &d, &topk, ye_c->handle(), ye_c->handle(), &has_other,
                         w_c->handle(), shyh, sg_c->handle(), yh};
            int sz[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, sizeof(int), 0, 0, 0, 0};
            Launch(_ace_get_ags_moe_merge(), (size_t)M * d, 256, a, sz, 10, "moe_merge");
        });
    };

    run_once(moe_tiled);
    modules::SyncFastStream(g_dev);
    modules::SyncFastStream(g_dev);

    MoeResult out;
    if (prof) { g_prof[0] = g_prof[1] = g_prof[2] = g_prof[3] = 0.0; }
    double t0 = NowMs();
    for (int i = 0; i < iters; ++i) run_once(moe_tiled);
    modules::SyncFastStream(g_dev);
    double t1 = NowMs();
    out.total_ms = (t1 - t0) / iters;
    if (prof) {
        std::printf("  [moeprof] M=%d gu=%.4f act=%.4f down=%.4f merge=%.4f ms\n",
                    M, g_prof[0] / iters, g_prof[1] / iters, g_prof[2] / iters,
                    g_prof[3] / iters);
    }
    // Routed bytes actually touched: topk experts' gate+up+down. Per-phase
    // breakdown is deferred; v1 reports the combined MoE-block bandwidth.
    double gu_expert_bytes = (double)c.topk * 2 * (double)(gu_bytes / gu_rows);
    double dn_expert_bytes = (double)c.topk * (double)(dn_bytes / dn_rows);
    out.gu_gbs = (gu_expert_bytes + dn_expert_bytes) / (out.total_ms / 1000.0) / 1e9;

    if (verify && use_group && moe_tiled && M > 1) {
        size_t ye_n = ye_c->bytes() / sizeof(float);
        size_t gu_n = gu_c->bytes() / sizeof(float);
        std::vector<float> tiled_ye(ye_n), tiled_gu(gu_n);
        ye_c->Download(tiled_ye.data(), tiled_ye.size() * sizeof(float));
        gu_c->Download(tiled_gu.data(), tiled_gu.size() * sizeof(float));
        run_once(false);
        modules::SyncFastStream(g_dev);
        std::vector<float> old_ye(ye_n), old_gu(gu_n);
        ye_c->Download(old_ye.data(), old_ye.size() * sizeof(float));
        gu_c->Download(old_gu.data(), old_gu.size() * sizeof(float));
        double md_ye = 0.0, mr_ye = 0.0, md_gu = 0.0, mr_gu = 0.0;
        double norm_ye = 0.0, diffn_ye = 0.0, norm_gu = 0.0, diffn_gu = 0.0;
        double max_ye = 0.0, max_gu = 0.0;
        for (size_t i = 0; i < ye_n; ++i) {
            double ad = std::fabs((double)tiled_ye[i] - (double)old_ye[i]);
            if (ad > md_ye) md_ye = ad;
            double av = std::fabs((double)old_ye[i]);
            if (av > max_ye) max_ye = av;
            norm_ye += av * av;
            diffn_ye += ad * ad;
            double den = av;
            if (den > 1e-6) {
                double r = ad / den;
                if (r > mr_ye) mr_ye = r;
            }
        }
        for (size_t i = 0; i < gu_n; ++i) {
            double ad = std::fabs((double)tiled_gu[i] - (double)old_gu[i]);
            if (ad > md_gu) md_gu = ad;
            double av = std::fabs((double)old_gu[i]);
            if (av > max_gu) max_gu = av;
            norm_gu += av * av;
            diffn_gu += ad * ad;
            double den = av;
            if (den > 1e-6) {
                double r = ad / den;
                if (r > mr_gu) mr_gu = r;
            }
        }
        std::printf("  [moe-cmp] M=%d gu maxabs=%.3e maxval=%.3e rmsratio=%.3e maxrel=%.3e"
                    " ye maxabs=%.3e maxval=%.3e rmsratio=%.3e maxrel=%.3e\n",
                    M, md_gu, max_gu, std::sqrt(diffn_gu / (norm_gu + 1e-300)), mr_gu,
                    md_ye, max_ye, std::sqrt(diffn_ye / (norm_ye + 1e-300)), mr_ye);
    }
    if (verify && M == 1) {
        // Check merge output y[0..D) against the host reference chain.
        // NOTE: the bench passes the same buffer as w_gate and w_up (saves
        // memory; performance is unaffected), so gate == up and the act
        // reference is swiglu(g)*g.
        std::vector<float> yh_full((size_t)M * d);
        y_b->Download(yh_full.data(), yh_full.size() * sizeof(float));
        std::vector<float> ref(d, 0.0f);
        for (int kk = 0; kk < topk; ++kk) {
            int e = idx[kk];
            std::vector<float> act_ref(inter, 0.0f);
            for (int n = 0; n < inter; ++n) {
                double g = RefRowDot(fmt_gu, wgu.data(), gu_nb, (int64_t)e * inter + n,
                                     x.data(), d);
                float gv = (float)g;
                act_ref[n] = gv / (1.0f + std::exp(-gv)) * gv;  // swiglu(g)*u, u==g
            }
            for (int dd = 0; dd < d; ++dd) {
                double acc = RefRowDot(fmt_down, wdn.data(), dn_nb, (int64_t)e * d + dd,
                                       act_ref.data(), inter);
                ref[dd] += rw_chunk[kk] * (float)acc;
            }
        }
        for (int dd = 0; dd < d; ++dd) ref[dd] += sgv[0] * shy[dd];
        double maxe = 0.0;
        for (int dd = 0; dd < d; ++dd) {
            double denom = std::fabs(ref[dd]) > 1e-6 ? std::fabs(ref[dd]) : 1.0;
            double e = std::fabs(yh_full[dd] - ref[dd]) / denom;
            if (!std::isfinite(e)) { maxe = 1e30; break; }
            if (e > maxe) maxe = e;
        }
        out.relerr = maxe;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Standalone verify mode: small dense shapes, all formats, tight check
// ---------------------------------------------------------------------------

void RunVerify() {
    struct VShape {
        int n;
        int k;
        int fmt;
    };
    const VShape shapes[] = {
        {16, 512, 0}, {16, 2048, 2}, {16, 2048, 3}, {16, 512, 4}, {16, 2048, 6},
        {256, 2048, 2}, {4, 8192, 0},
    };
    std::printf("%-28s %10s %10s\n", "shape", "relerr", "verdict");
    for (const auto& s : shapes) {
        char name[64];
        std::snprintf(name, sizeof(name), "n=%d k=%d fmt=%d", s.n, s.k, s.fmt);
        DenseShape ds{name, s.n, s.k, s.fmt, 1};
        BenchOut o = BenchDense(ds, 1, 1, true, false);
        std::printf("%-28s %10.3e %10s\n", name, o.relerr, o.relerr < 1e-3 ? "OK" : "FAIL");
    }
    // Fused HC pair (down n=256 + inject n=4, K=8192) against host reference.
    {
        const int K = 8192, N1 = 256, N2 = 4;
        int Mv = 1, N1v = N1, N2v = N2, Kv = K;
        Rng rng(0x1234);
        auto w1 = GenW(0, N1, K, &rng);
        auto w2 = GenW(0, N2, K, &rng);
        std::vector<float> x(K);
        for (auto& v : x) v = rng.Unit();
        std::vector<float> bias(N1 + N2, 0.0f);
        int64_t nb = (K + 31) / 32;
        auto w1b = Alloc(w1.size(), "w1"); w1b->Upload(w1.data(), w1.size());
        auto w2b = Alloc(w2.size(), "w2"); w2b->Upload(w2.data(), w2.size());
        auto xb = Alloc(x.size() * 4, "x"); xb->Upload(x.data(), x.size() * 4);
        auto bb = Alloc(bias.size() * 4, "b"); bb->Upload(bias.data(), bias.size() * 4);
        auto y1b = Alloc(N1 * 4, "y1");
        auto y2b = Alloc(N2 * 4, "y2");
        int R = ags_q8_0_merged_pair2_r(N1, N2, K);
        int lanes = 256 / R;
        int g1b = (N1 + R - 1) / R, g2b = (N2 + R - 1) / R;
        void* a[] = {&Mv, &N1v, &N2v, &Kv, &R, &lanes, xb->handle(), w1b->handle(),
                     w2b->handle(), bb->handle(), y1b->handle(), y2b->handle()};
        int sz[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                    sizeof(int), 0, 0, 0, 0, 0, 0};
        Launch(_ace_get_ags_linear_q8_0_merged_pair2(), (size_t)(g1b + g2b) * 256, 256,
               a, sz, 12, "hc_pair");
        modules::SyncFastStream(g_dev);
        std::vector<float> y1(N1), y2(N2);
        y1b->Download(y1.data(), y1.size() * 4);
        y2b->Download(y2.data(), y2.size() * 4);
        double maxe = 0.0;
        for (int r = 0; r < 8; ++r) {
            double ref = RefRowDot(0, w1.data(), nb, r, x.data(), K);
            double denom = std::fabs(ref) > 1e-6 ? std::fabs(ref) : 1.0;
            double e = std::fabs(y1[r] - ref) / denom;
            if (!std::isfinite(e)) { maxe = 1e30; break; }
            maxe = std::max(maxe, e);
        }
        for (int r = 0; r < N2; ++r) {
            double ref = RefRowDot(0, w2.data(), nb, r, x.data(), K);
            double denom = std::fabs(ref) > 1e-6 ? std::fabs(ref) : 1.0;
            double e = std::fabs(y2[r] - ref) / denom;
            if (!std::isfinite(e)) { maxe = 1e30; break; }
            maxe = std::max(maxe, e);
        }
        std::printf("%-28s %10.3e %10s\n", "hc_pair(256+4,k=8192)", maxe,
                    maxe < 1e-3 ? "OK" : "FAIL");
    }
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

}  // namespace

int main(int argc, char** argv) {
    core::DeviceKind kind = core::DeviceKind::kHip;
    std::string mode = "all";
    if (argc > 1) {
        std::string a = argv[1];
        if (a == "cuda") kind = core::DeviceKind::kCuda;
        else if (a == "vulkan") kind = core::DeviceKind::kVulkan;
        else if (a == "cpu") kind = core::DeviceKind::kCpu;
        else if (a == "hip") kind = core::DeviceKind::kHip;
        else if (a == "all" || a == "gemm" || a == "moe" || a == "verify" ||
                 a == "prefill") {
            mode = a;
        } else {
            std::fprintf(stderr, "unknown kind/mode: %s\n", a.c_str());
            return 1;
        }
    }
    if (argc > 2) mode = argv[2];
    int idx = 0;

    AceRuntime& rt = AceRuntime::Instance();
    const AceDeviceRef* dev = rt.Find(kind, idx);
    if (!dev) {
        std::fprintf(stderr, "device not found (kind %d)\n", static_cast<int>(kind));
        return 1;
    }
    g_dev = dev->handle;
    std::printf("device: %s\n", dev->name.c_str());

    if (mode == "verify") {
        RunVerify();
        return 0;
    }
    bool verify = (mode == "all" || std::getenv("Q4_MODVERIFY") != nullptr);

    if (mode == "all" || mode == "gemm") {
        std::printf("\n== decode dense GEMMs (M=1, sync timing) ==\n");
        std::printf("%-14s %8s %8s %5s %6s %10s %10s %10s\n", "shape", "N", "K", "fmt",
                    "cnt", "ms", "GB/s", "step_ms");
        double step_total = 0.0;
        double step_bytes = 0.0;
        int M_dense = 1;
        if (const char* mm = std::getenv("Q4_MOD_M")) M_dense = std::atoi(mm);
        for (const auto& s : kDecodeShapes) {
            int iters = (int64_t)s.n * s.k > 100000000 ? 10 : 50;
            if (M_dense > 1) iters = (int64_t)s.n * s.k * M_dense > 100000000000LL ? 1 : 2;
            if (M_dense > 1 && std::string(s.name) == "hcsub_inject") continue;
            BenchOut o = BenchDense(s, M_dense, iters, verify && s.k <= 4096, false);
            double step = o.ms * s.count;
            step_total += step;
            step_bytes += (double)s.n * ((s.k + 31) / 32) * 34 * s.count;
            std::printf("%-14s %8d %8d %5d %6d %10.4f %10.1f %10.3f\n", s.name, s.n, s.k,
                        s.fmt, s.count, o.ms, o.gbs, step);
            if (verify && s.k <= 4096 && o.relerr >= 0 && o.relerr > 1e-3) {
                std::printf("  !! %s verify relerr %.3e\n", s.name, o.relerr);
            }
        }
        std::printf("%-14s %36.3f ms  (%.2f GB weights/step)\n", "dense subtotal",
                    step_total, step_bytes / 1e9);
        if (std::getenv("Q4_PAIRBENCH")) {
            const int K = 8192, N1 = 256, N2 = 4, M = 1;
            Rng rng(0x1234);
            auto w1 = GenW(0, N1, K, &rng);
            auto w2 = GenW(0, N2, K, &rng);
            std::vector<float> x(M * K);
            for (auto& v : x) v = rng.Unit();
            std::vector<float> bias(N1 + N2, 0.0f);
            auto w1b = Alloc(w1.size(), "w1"); w1b->Upload(w1.data(), w1.size());
            auto w2b = Alloc(w2.size(), "w2"); w2b->Upload(w2.data(), w2.size());
            auto xb = Alloc(x.size() * 4, "x"); xb->Upload(x.data(), x.size() * 4);
            auto bb = Alloc(bias.size() * 4, "b"); bb->Upload(bias.data(), bias.size() * 4);
            auto y1b = Alloc(N1 * 4, "y1");
            auto y2b = Alloc(N2 * 4, "y2");
            int R = ags_q8_0_merged_pair2_r(N1, N2, K);
            int lanes = 256 / R;
            int g1b = (N1 + R - 1) / R, g2b = (N2 + R - 1) / R;
            int Mv = M, N1v = N1, N2v = N2, Kv = K;
            auto run = [&]() {
                void* a[] = {&Mv, &N1v, &N2v, &Kv, &R, &lanes, xb->handle(), w1b->handle(),
                             w2b->handle(), bb->handle(), y1b->handle(), y2b->handle()};
                int sz[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                            sizeof(int), 0, 0, 0, 0, 0, 0};
                Launch(_ace_get_ags_linear_q8_0_merged_pair2(),
                       (size_t)(g1b + g2b) * 256, 256, a, sz, 12, "hc_pair");
            };
            run(); modules::SyncFastStream(g_dev);
            int iters = 100;
            double t0 = NowMs();
            for (int i = 0; i < iters; ++i) run();
            modules::SyncFastStream(g_dev);
            std::printf("hcsub_pair fused R=%d: %.4f ms (vs separate ~0.0677 ms)\n", R,
                        (NowMs() - t0) / iters);
        }
    }

    if (mode == "all" || mode == "moe") {
        std::printf("\n== decode MoE (M=1, topk=8, per layer) ==\n");
        // Real per-layer formats: gu IQ4_XS(8L) / Q4_K(24L) / Q5_K(8L);
        // down Q5_K(32L) / Q6_K(8L).
        struct MoeLayerGroup {
            const char* name;
            int fmt_gu;
            int fmt_down;
            int layers;
        };
        const MoeLayerGroup groups[] = {
            {"gu_iq4xs_dn_q5k", 6, 3, 8},
            {"gu_q4k_dn_q5k", 2, 3, 24},
            {"gu_q5k_dn_q6k", 3, 4, 8},
        };
        double moe_total = 0.0;
        int moe_M = 1;
        if (const char* mm = std::getenv("Q4_MOD_MOE_M")) moe_M = std::atoi(mm);
        for (const auto& g : groups) {
            int mi = moe_M > 1 ? 2 : 30;
            MoeResult r = BenchMoe(moe_M, g.fmt_gu, g.fmt_down, mi, verify);
            double step = r.total_ms * g.layers;
            moe_total += step;
            std::printf("%-18s %8.4f ms/layer  %8.1f GB/s  x%d = %8.3f ms", g.name,
                        r.total_ms, r.gu_gbs, g.layers, step);
            if (verify) {
                std::printf("  verify=%.3e %s", r.relerr, r.relerr < 1e-3 ? "OK" : "FAIL");
            }
            std::printf("\n");
        }
        std::printf("%-18s %34.3f ms\n", "moe subtotal", moe_total);
    }

    if (mode == "all" || mode == "prefill") {
        std::printf("\n== prefill sample shapes (M=8192) ==\n");
        // head (248320x2048) at M=8192 is ~4e14 scalar MACs — skipped here;
        // prefill head needs a tiled GEMM redesign regardless of this bench.
        const DenseShape samples[] = {
            {"gdn_qkv", 8192, 2048, 0, 30},
            {"gdn_out", 2048, 4096, 0, 30},
            {"hcsub_up", 8192, 256, 0, 81},
        };
        for (const auto& s : samples) {
            BenchOut o = BenchDense(s, 8192, 2, false, false);
            std::printf("%-14s M=8192 %10.2f ms %8.1f GB/s\n", s.name, o.ms, o.gbs);
        }
        MoeResult r = BenchMoe(8192, 2, 3, 1, false);
        std::printf("moe gu_q4k/dn_q5k M=8192 %10.2f ms %8.1f GB/s\n", r.total_ms, r.gu_gbs);
    }

    return 0;
}