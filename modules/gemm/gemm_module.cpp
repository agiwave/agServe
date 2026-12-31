// Linear compute module: quantized / F32 / F16 matrix-vector and batched
// matrix-matrix multiplication (y = x * W^ACE_T + bias) using AgCompute kernels.
#include <ace.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <memory>

#include "agserve/core/backend/ace_bridge.h"
#include "agserve/core/module.h"
#include "agserve/core/op.h"
#include "agserve/core/registry.h"

// AgCompute kernels live in gemm_kernels.h (shared with tools/q4_modbench).
// AgCompute kernels are kept in this module source.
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
    float ags_iq4nl_value(int i) {
        if (i == 0) return -127.0f;
        if (i == 1) return -104.0f;
        if (i == 2) return -83.0f;
        if (i == 3) return -65.0f;
        if (i == 4) return -49.0f;
        if (i == 5) return -35.0f;
        if (i == 6) return -22.0f;
        if (i == 7) return -10.0f;
        if (i == 8) return 1.0f;
        if (i == 9) return 13.0f;
        if (i == 10) return 25.0f;
        if (i == 11) return 38.0f;
        if (i == 12) return 53.0f;
        if (i == 13) return 69.0f;
        if (i == 14) return 89.0f;
        return 113.0f;
    }
    float ags_dot_iq4xs(unsigned char* Wq, int row, int nb, int k0,
                        float x0, float x1, float x2, float x3,
                        float x4, float x5, float x6, float x7) {
        int base = (row * nb + (k0 >> 8)) * 136;
        int sub = (k0 & 255) >> 5;
        int hb = (int)Wq[base + 0] | ((int)Wq[base + 1] << 8);
        float d = k_f16_to_f32((unsigned short)hb);
        int sh = (int)Wq[base + 2] | ((int)Wq[base + 3] << 8);
        int sbyte = (int)Wq[base + 4 + (sub >> 1)];
        int sl = (sbyte >> ((sub & 1) * 4)) & 15;
        int ls = sl | (((sh >> (2 * sub)) & 3) << 4);
        float dl = d * (float)(ls - 32);
        int qs = base + 8 + sub * 16;
        int off = k0 & 31;
        int i0 = off & 15;
        int hi = off >> 4;
        int idx0 = (hi != 0) ? (((int)Wq[qs + i0]) >> 4) : (((int)Wq[qs + i0]) & 15);
        int idx1 = (hi != 0) ? (((int)Wq[qs + i0 + 1]) >> 4) : (((int)Wq[qs + i0 + 1]) & 15);
        int idx2 = (hi != 0) ? (((int)Wq[qs + i0 + 2]) >> 4) : (((int)Wq[qs + i0 + 2]) & 15);
        int idx3 = (hi != 0) ? (((int)Wq[qs + i0 + 3]) >> 4) : (((int)Wq[qs + i0 + 3]) & 15);
        int idx4 = (hi != 0) ? (((int)Wq[qs + i0 + 4]) >> 4) : (((int)Wq[qs + i0 + 4]) & 15);
        int idx5 = (hi != 0) ? (((int)Wq[qs + i0 + 5]) >> 4) : (((int)Wq[qs + i0 + 5]) & 15);
        int idx6 = (hi != 0) ? (((int)Wq[qs + i0 + 6]) >> 4) : (((int)Wq[qs + i0 + 6]) & 15);
        int idx7 = (hi != 0) ? (((int)Wq[qs + i0 + 7]) >> 4) : (((int)Wq[qs + i0 + 7]) & 15);
        float sq = x0 * ags_iq4nl_value(idx0) + x1 * ags_iq4nl_value(idx1) +
                   x2 * ags_iq4nl_value(idx2) + x3 * ags_iq4nl_value(idx3) +
                   x4 * ags_iq4nl_value(idx4) + x5 * ags_iq4nl_value(idx5) +
                   x6 * ags_iq4nl_value(idx6) + x7 * ags_iq4nl_value(idx7);
        return dl * sq;
    }
    float ags_dot_iq4nl(unsigned char* Wq, int row, int nb, int k0,
                        float x0, float x1, float x2, float x3,
                        float x4, float x5, float x6, float x7) {
        int base = (row * nb + (k0 >> 5)) * 18;
        int hb = (int)Wq[base + 0] | ((int)Wq[base + 1] << 8);
        float d = k_f16_to_f32((unsigned short)hb);
        int qs = base + 2;
        int l0 = k0 & 31;
        int hi = l0 >> 4;
        int i0 = l0 & 15;
        int idx0 = (hi != 0) ? (((int)Wq[qs + i0]) >> 4) : (((int)Wq[qs + i0]) & 15);
        int idx1 = (hi != 0) ? (((int)Wq[qs + i0 + 1]) >> 4) : (((int)Wq[qs + i0 + 1]) & 15);
        int idx2 = (hi != 0) ? (((int)Wq[qs + i0 + 2]) >> 4) : (((int)Wq[qs + i0 + 2]) & 15);
        int idx3 = (hi != 0) ? (((int)Wq[qs + i0 + 3]) >> 4) : (((int)Wq[qs + i0 + 3]) & 15);
        int idx4 = (hi != 0) ? (((int)Wq[qs + i0 + 4]) >> 4) : (((int)Wq[qs + i0 + 4]) & 15);
        int idx5 = (hi != 0) ? (((int)Wq[qs + i0 + 5]) >> 4) : (((int)Wq[qs + i0 + 5]) & 15);
        int idx6 = (hi != 0) ? (((int)Wq[qs + i0 + 6]) >> 4) : (((int)Wq[qs + i0 + 6]) & 15);
        int idx7 = (hi != 0) ? (((int)Wq[qs + i0 + 7]) >> 4) : (((int)Wq[qs + i0 + 7]) & 15);
        float sq = x0 * ags_iq4nl_value(idx0) + x1 * ags_iq4nl_value(idx1) +
                   x2 * ags_iq4nl_value(idx2) + x3 * ags_iq4nl_value(idx3) +
                   x4 * ags_iq4nl_value(idx4) + x5 * ags_iq4nl_value(idx5) +
                   x6 * ags_iq4nl_value(idx6) + x7 * ags_iq4nl_value(idx7);
        return d * sq;
    }
    // Q4_K fast path: decode the block header once per 32-element sub-block
    // (four 8-element dots) instead of re-decoding it every dot. Accumulation
    // stays in the original 8-element order so results are numerically the
    // same as ags_dot_q4k. The activation is addressed as X[m*K + k] so the
    // helper needs no pointer slice argument (GLSL has no pointer types; X is
    // the kernel's global activation buffer, m the activation row index).
    // k0 is 32-aligned.
    float ags_dot_q4k_32(unsigned char* Wq, int row, int nb, int K, int k0, ACE_T* X, int m) {
        int kk = k0 & 255;
        int j = kk >> 5;
        int g = j >> 1;
        int nib = j & 1;
        int base = (row * nb + (k0 >> 8)) * 144;
        int hb = (int)Wq[base] | ((int)Wq[base + 1] << 8);
        int mb = (int)Wq[base + 2] | ((int)Wq[base + 3] << 8);
        float d = k_f16_to_f32((unsigned short)hb);
        float dmin = k_f16_to_f32((unsigned short)mb);
        int sc = 0;
        int mn = 0;
        if (j < 4) {
            sc = ((int)Wq[base + 4 + j]) & 63;
            mn = ((int)Wq[base + 8 + j]) & 63;
        } else {
            sc = (((int)Wq[base + 8 + j]) & 15) | ((((int)Wq[base + j]) >> 6) << 4);
            mn = (((int)Wq[base + 8 + j]) >> 4) | ((((int)Wq[base + 4 + j]) >> 6) << 4);
        }
        int qbase = base + 16 + 32 * g;
        float total = 0.0f;
        for (int cc = 0; cc < 32; cc += 8) {
            float sq = 0.0f;
            float sx = 0.0f;
            for (int u = 0; u < 8; ++u) {
                if (k0 + cc + u < K) {
                    int q = (((int)Wq[qbase + cc + u]) >> (nib * 4)) & 15;
                    float xv = k_to_float(X[m * K + k0 + cc + u]);
                    sq += xv * (float)q;
                    sx += xv;
                }
            }
            total += d * (float)sc * sq - dmin * (float)mn * sx;
        }
        return total;
    }
    float ags_dot_bf16(unsigned char* Wq, int row, int k, int K,
                       float x0, float x1, float x2, float x3,
                       float x4, float x5, float x6, float x7) {
        int base = (row * K + k) * 2;
        int b0 = (int)Wq[base + 0] | ((int)Wq[base + 1] << 8);
        int b1 = (int)Wq[base + 2] | ((int)Wq[base + 3] << 8);
        int b2 = (int)Wq[base + 4] | ((int)Wq[base + 5] << 8);
        int b3 = (int)Wq[base + 6] | ((int)Wq[base + 7] << 8);
        int b4 = (int)Wq[base + 8] | ((int)Wq[base + 9] << 8);
        int b5 = (int)Wq[base + 10] | ((int)Wq[base + 11] << 8);
        int b6 = (int)Wq[base + 12] | ((int)Wq[base + 13] << 8);
        int b7 = (int)Wq[base + 14] | ((int)Wq[base + 15] << 8);
        return x0 * k_bf16_to_f32((unsigned short)b0) + x1 * k_bf16_to_f32((unsigned short)b1) +
               x2 * k_bf16_to_f32((unsigned short)b2) + x3 * k_bf16_to_f32((unsigned short)b3) +
               x4 * k_bf16_to_f32((unsigned short)b4) + x5 * k_bf16_to_f32((unsigned short)b5) +
               x6 * k_bf16_to_f32((unsigned short)b6) + x7 * k_bf16_to_f32((unsigned short)b7);
    }
    void ags_linear_quant(int M, int N, int K, int fmt, ACE_T* X, unsigned char* Wq,
                          ACE_T* bias, ACE_T* Y, ACE_T* scratch, int split) {
        int total = M * N * split;
        int gid = GID;
        /* LDS-resident activation (same rationale as the MoE gu/down kernels):
         * a decode GEMM has a small N (e.g. hcsub_down n=256), so all work
         * items of one block share the same activation row X[m] and would each
         * re-read it from global memory K times. Cooperative load once per
         * block; every item (including out-of-range ones) must reach BARRIER,
         * so the range check is deferred until after the load. The cache holds
         * up to 8192 floats (K <= 8192); larger K keeps the global path. */
        ACE_SHARED(ACE_T, xcache, 8192);
        int s0 = gid % split;
        int t0 = gid / split;
        int m0 = t0 / N;   /* activation row (same for all items in the block) */
        int tsafe = (m0 < M) ? m0 : 0;
        for (int i = LID; i < K && i < 8192; i += BSIZE) {
            xcache[i] = X[tsafe * K + i];
        }
        BARRIER();
        if (gid >= total) return;
        int s = s0;
        int t = t0;
        int row = t % N;
        int m = t / N;
        int nchunks = (K + 7) >> 3;
        int c0 = s * nchunks / split;
        int c1 = (s + 1) * nchunks / split;
        int nb = (K + 31) >> 5;
        if (fmt == 2 || fmt == 3 || fmt == 4 || fmt == 6) nb = (K + 255) >> 8;
        float acc = 0.0f;
        if (fmt == 0) {
            for (int c = c0; c < c1; c++) {
                int k0 = c << 3;
                float xv[8];
                for (int u = 0; u < 8; u++) {
                    xv[u] = (k0 + u < K) ? k_to_float(xcache[k0 + u]) : 0.0f;
                }
                acc += ags_dot_q8_0(Wq, row, nb, k0, xv[0], xv[1], xv[2], xv[3], xv[4], xv[5], xv[6], xv[7]);
            }
        } else if (fmt == 1) {
            for (int c = c0; c < c1; c++) {
                int k0 = c << 3;
                float xv[8];
                for (int u = 0; u < 8; u++) {
                    xv[u] = (k0 + u < K) ? k_to_float(xcache[k0 + u]) : 0.0f;
                }
                acc += ags_dot_q4_0(Wq, row, nb, k0, xv[0], xv[1], xv[2], xv[3], xv[4], xv[5], xv[6], xv[7]);
            }
        } else if (fmt == 2) {
            /* 32-element sub-block fast path: one header decode per 32 values.
             * c0/c1 are chunk (8-elem) indices; map them proportionally onto
             * 32-elem sub-blocks so the ranges tile [0, nsb) exactly once for
             * ANY split (the old round-out scheme double-counted sub-blocks
             * when split > nchunks/4). */
            int sbn = (K + 31) >> 5;
            /* NOTE: plain int32 math here on purpose. c0*c1 <= nchunks*sbn
             * ~= K^2/256, far below INT32_MAX for every real shape; a
             * (long long) cast would nest inside the outer (int) cast, and
             * the Vulkan C->GLSL cast rewrite is single-pass (the inner
             * C-style cast would survive and fail GLSL parsing). */
            int sb0 = c0 * sbn / nchunks;
            int sb1 = c1 * sbn / nchunks;
            for (int sb = sb0; sb < sb1 && sb < sbn; sb++) {
                acc += ags_dot_q4k_32(Wq, row, nb, K, sb << 5, xcache, 0);
            }
        } else if (fmt == 3) {
            for (int c = c0; c < c1; c++) {
                int k0 = c << 3;
                float xv[8];
                for (int u = 0; u < 8; u++) {
                    xv[u] = (k0 + u < K) ? k_to_float(xcache[k0 + u]) : 0.0f;
                }
                acc += ags_dot_q5k(Wq, row, nb, k0, xv[0], xv[1], xv[2], xv[3], xv[4], xv[5], xv[6], xv[7]);
            }
        } else if (fmt == 4) {
            for (int c = c0; c < c1; c++) {
                int k0 = c << 3;
                float xv[8];
                for (int u = 0; u < 8; u++) {
                    xv[u] = (k0 + u < K) ? k_to_float(xcache[k0 + u]) : 0.0f;
                }
                acc += ags_dot_q6k(Wq, row, nb, k0, xv[0], xv[1], xv[2], xv[3], xv[4], xv[5], xv[6], xv[7]);
            }
        } else if (fmt == 5) {
            for (int c = c0; c < c1; c++) {
                int k0 = c << 3;
                float xv[8];
                for (int u = 0; u < 8; u++) {
                    xv[u] = (k0 + u < K) ? k_to_float(xcache[k0 + u]) : 0.0f;
                }
                acc += ags_dot_q5_0(Wq, row, nb, k0, xv[0], xv[1], xv[2], xv[3], xv[4], xv[5], xv[6], xv[7]);
            }
        } else if (fmt == 6) {
            for (int c = c0; c < c1; c++) {
                int k0 = c << 3;
                float xv[8];
                for (int u = 0; u < 8; u++) {
                    xv[u] = (k0 + u < K) ? k_to_float(xcache[k0 + u]) : 0.0f;
                }
                acc += ags_dot_iq4xs(Wq, row, nb, k0, xv[0], xv[1], xv[2], xv[3], xv[4], xv[5], xv[6], xv[7]);
            }
        } else if (fmt == 7) {
            for (int c = c0; c < c1; c++) {
                int k0 = c << 3;
                float xv[8];
                for (int u = 0; u < 8; u++) {
                    xv[u] = (k0 + u < K) ? k_to_float(xcache[k0 + u]) : 0.0f;
                }
                acc += ags_dot_iq4nl(Wq, row, nb, k0, xv[0], xv[1], xv[2], xv[3], xv[4], xv[5], xv[6], xv[7]);
            }
        } else {
            for (int c = c0; c < c1; c++) {
                int k0 = c << 3;
                float xv[8];
                for (int u = 0; u < 8; u++) {
                    xv[u] = (k0 + u < K) ? k_to_float(xcache[k0 + u]) : 0.0f;
                }
                acc += ags_dot_bf16(Wq, row, k0, K, xv[0], xv[1], xv[2], xv[3], xv[4], xv[5], xv[6], xv[7]);
            }
        }
        if (split == 1) {
            Y[m * N + row] = k_from_float(acc + k_to_float(bias[row]));
        } else {
            scratch[(m * N + row) * split + s] = k_from_float(acc);
        }
    }
)

ACE_KERNEL(ags_linear_reduce,
    void ags_linear_reduce(int M, int N, int split, ACE_T* scratch, ACE_T* bias, ACE_T* Y) {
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

ACE_KERNEL(ags_linear_reduce_plane,
    void ags_linear_reduce_plane(int M, int N, int split, ACE_T* partial, ACE_T* bias, ACE_T* Y) {
        int total = M * N;
        int gid = GID;
        if (gid >= total) return;
        int row = gid % N;
        float acc = 0.0f;
        for (int s = 0; s < split; s++) {
            acc += k_to_float(partial[s * total + gid]);
        }
        Y[gid] = k_from_float(acc + k_to_float(bias[row]));
    }
)

// Vectorized plane reduce for split-K partials when N is a multiple of 4:
// four output elements per thread with 16B aligned loads/stores, including
// the per-row bias. Layout matches ags_linear_reduce_plane.
ACE_KERNEL(ags_linear_reduce_plane4,
    void ags_linear_reduce_plane4(int M, int N, int split, ACE_T* partial, ACE_T* bias, ACE_T* Y) {
        int total = M * N;
        int n4 = total >> 2;
        int gid = GID;
        if (gid >= n4) return;
        int base = gid * 4;
        int row = base % N;
        float s0 = 0.0f;
        float s1 = 0.0f;
        float s2 = 0.0f;
        float s3 = 0.0f;
        for (int sp = 0; sp < split; ++sp) {
            float v0;
            float v1;
            float v2;
            float v3;
            k_vload4f_a(partial, (sp * total + base) >> 2, v0, v1, v2, v3);
            s0 += v0;
            s1 += v1;
            s2 += v2;
            s3 += v3;
        }
        float b0;
        float b1;
        float b2;
        float b3;
        k_vload4f_a(bias, row >> 2, b0, b1, b2, b3);
        k_vstore4f_a(Y, gid, s0 + b0, s1 + b1, s2 + b2, s3 + b3);
    }
)

// Q4_K GEMV via int8 dot-product (dp4a / sdot4). Weights stay in raw GGUF
// Q4_K layout (no repack); the activation slice is quantized per 32-element
// block to signed int8 inside the kernel, then nibble×int8 dot products are
// accumulated with k_dot4_i8 (hardware dp4a on sm_61+/gfx906) and the Q4_K
// scale/min are compensated in fp32. Work items split K on 32-element block
// boundaries so the per-block activation scale is consistent. Numerically
// equivalent to the scalar Q4_K path within q8 quantization error (~0.05%).
ACE_KERNEL(ags_linear_q4k_dp4a,
    void ags_q4k_dp4a_block(unsigned char* Wq, int row, int nb, int blk,
                            ACE_T* x, int K, float* acc) {
        int base = (row * nb + blk) * 144;
        int hb = (int)Wq[base] | ((int)Wq[base + 1] << 8);
        int mb = (int)Wq[base + 2] | ((int)Wq[base + 3] << 8);
        float d = k_f16_to_f32((unsigned short)hb);
        float dmin = k_f16_to_f32((unsigned short)mb);
        // 8 sub-blocks of 32 elements per Q4_K block
        for (int sub = 0; sub < 8; ++sub) {
            int k0 = blk * 256 + sub * 32;
            if (k0 >= K) break;
            // per-32 activation scale (q8_1 style): amax/127
            float amax = 0.0f;
            for (int i = 0; i < 32 && k0 + i < K; ++i) {
                float v = k_to_float(x[k0 + i]);
                float a = v < 0.0f ? -v : v;
                if (a > amax) amax = a;
            }
            float xd = amax * (1.0f / 127.0f);
            int dot_sc = 0;
            int sum_act = 0;
            int ones = 0x01010101;
            int j = sub;
            int sc = 0;
            int mn = 0;
            if (j < 4) {
                sc = ((int)Wq[base + 4 + j]) & 63;
                mn = ((int)Wq[base + 8 + j]) & 63;
            } else {
                sc = (((int)Wq[base + 8 + j]) & 15) | ((((int)Wq[base + j]) >> 6) << 4);
                mn = (((int)Wq[base + 8 + j]) >> 4) | ((((int)Wq[base + 4 + j]) >> 6) << 4);
            }
            int g = j >> 1;
            int nib = j & 1;
            const unsigned char* qb = Wq + base + 16 + 32 * g;
            for (int w = 0; w < 8; ++w) {
                int kk = k0 + w * 4;
                int vbits = (int)qb[w * 4] | ((int)qb[w * 4 + 1] << 8) |
                            ((int)qb[w * 4 + 2] << 16) | ((int)qb[w * 4 + 3] << 24);
                unsigned int n = nib ? (((unsigned int)vbits >> 4) & 0x0f0f0f0fu)
                                     : (((unsigned int)vbits) & 0x0f0f0f0fu);
                int a0 = 0;
                int a1 = 0;
                int a2 = 0;
                int a3 = 0;
                if (xd > 0.0f) {
                    int qv;
                    qv = (int)(k_to_float(x[kk]) / xd + (k_to_float(x[kk]) >= 0.0f ? 0.5f : -0.5f));
                    if (qv > 127) qv = 127; if (qv < -127) qv = -127;
                    a0 = qv & 255;
                    qv = (int)(k_to_float(x[kk + 1]) / xd + (k_to_float(x[kk + 1]) >= 0.0f ? 0.5f : -0.5f));
                    if (qv > 127) qv = 127; if (qv < -127) qv = -127;
                    a1 = qv & 255;
                    qv = (int)(k_to_float(x[kk + 2]) / xd + (k_to_float(x[kk + 2]) >= 0.0f ? 0.5f : -0.5f));
                    if (qv > 127) qv = 127; if (qv < -127) qv = -127;
                    a2 = qv & 255;
                    qv = (int)(k_to_float(x[kk + 3]) / xd + (k_to_float(x[kk + 3]) >= 0.0f ? 0.5f : -0.5f));
                    if (qv > 127) qv = 127; if (qv < -127) qv = -127;
                    a3 = qv & 255;
                }
                int ubits = a0 | (a1 << 8) | (a2 << 16) | (a3 << 24);
                dot_sc = k_dot4_i8((int)n, ubits, dot_sc);
                sum_act = k_dot4_i8(ones, ubits, sum_act);
            }
            *acc += xd * d * (float)sc * (float)dot_sc -
                    xd * dmin * (float)mn * (float)sum_act;
        }
    }
    void ags_linear_q4k_dp4a(int M, int N, int K, ACE_T* X, unsigned char* Wq,
                             ACE_T* Y, ACE_T* scratch, int split) {
        ACE_SHARED(float, work, 256);
        int total = M * N * split;
        int gid = GID;
        if (gid >= total) return;
        int s = gid % split;
        int t = gid / split;
        int row = t % N;
        int m = t / N;
        int nblk = (K + 255) >> 8;
        float acc = 0.0f;
        ACE_T* xrow = X + m * K;
        // Each work item reduces its own K-slice of 256-element blocks; a
        // follow-up reduce kernel (same as the scalar path) folds the splits.
        // Plain int32 math (nblk*s <= K <= INT32_MAX); see the note in
        // ags_linear_quant about nested casts and the Vulkan GLSL rewrite.
        int b0 = nblk * s / split;
        int b1 = nblk * (s + 1) / split;
        for (int b = b0; b < b1; ++b) {
            ags_q4k_dp4a_block(Wq, row, nblk, b, xrow, K, &acc);
        }
        if (split > 1) {
            scratch[t * split + s] = k_from_float(acc);
        } else {
            Y[t] = k_from_float(acc);
        }
        (void)work;
    }
)

ACE_KERNEL(ags_linear_f32,
    void ags_linear_f32(int M, int N, int K, ACE_T* X, ACE_T* W, ACE_T* bias, ACE_T* Y,
                        ACE_T* scratch, int split) {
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
    void ags_linear_f16(int M, int N, int K, ACE_T* X, ACE_T2* W, ACE_T* bias, ACE_T* Y,
                        ACE_T* scratch, int split) {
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

// Coalesced Q8_0 decode GEMV: the scalar ags_linear_quant assigns one global
// thread to one output row, so the 32 threads of a warp read 32 different rows
// strided by nb*34 bytes (e.g. 2176 B for head) -- only ~10 B of each 128 B
// cache line is used, capping HBM efficiency around 160 GB/s on MI50.
// Here a workgroup cooperates on 4 rows, with 64 lanes per row splitting the
// K dimension on 32-element Q8_0 block boundaries. Lanes of one row read
// consecutive 34-byte blocks from the SAME row (coalesced), and the activation
// X[m] is loaded once into LDS and reused by all 4 rows. Partial sums are
// reduced through LDS. All primitives are backend-neutral (ACE_SHARED/BARRIER),
// so CPU/CUDA/HIP/OpenCL/Vulkan share the identical code path.
// Launch with block=256, grid=ceil(M*N/R)*256 where R*lanes=256 (R is a
// runtime parameter so the host can trade activation reuse against K-parallel
// lanes per row based on the problem shape, never on the device). M must be 1
// for the shared activation row; decode GEMV is M=1 by construction.
ACE_KERNEL(ags_linear_q8_0_merged,
    void ags_linear_q8_0_merged(int M, int N, int K, int R, int lanes, int split,
                                ACE_T* X, unsigned char* Wq, ACE_T* bias, ACE_T* Y,
                                ACE_T* scratch) {
        ACE_SHARED(ACE_T, xcache, 8192);
        ACE_SHARED(float, part, 256);
        int lid = LID;
        int bid = GID / BSIZE;
        int sp = bid % split;
        int bg = bid / split;
        int rg = lid / lanes;           // row group within the block (0..R-1)
        int ln = lid % lanes;           // lane within the row (0..lanes-1)
        int t0 = bg * R;
        int m0 = t0 / N;
        int tsafe = (m0 < M) ? m0 : 0;
        int nb = (K + 31) >> 5;
        int sb0 = nb * sp / split;
        int sb1 = nb * (sp + 1) / split;
        int kb0 = sb0 << 5;
        int kb1 = sb1 << 5;
        if (kb1 > K) kb1 = K;
        for (int i = lid; i < kb1 - kb0 && i < 8192; i += BSIZE) {
            xcache[i] = X[tsafe * K + kb0 + i];
        }
        BARRIER();
        int t = t0 + rg;
        if (t >= M * N) return;
        int row = t % N;
        float acc = 0.0f;
        for (int blk = sb0 + ln; blk < sb1; blk += lanes) {
            int base = (row * nb + blk) * 34;
            int hb = (int)Wq[base] | ((int)Wq[base + 1] << 8);
            float d = k_f16_to_f32((unsigned short)hb);
            int kk = (blk << 5) - kb0;
            const unsigned char* qp = Wq + base + 2;
            float sq = 0.0f;
            /* Assemble 4 offset bytes into one word so the compiler emits a
             * single 32-bit load per 4 weights instead of 4 byte loads; all
             * decode K are multiples of 32, so the tail check is unnecessary. */
            for (int w = 0; w < 8; ++w) {
                int v = (int)qp[w * 4] | ((int)qp[w * 4 + 1] << 8) |
                        ((int)qp[w * 4 + 2] << 16) | ((int)qp[w * 4 + 3] << 24);
                int u = w * 4;
                sq += k_to_float(xcache[kk + u + 0]) * (float)(((v & 255) ^ 128) - 128)
                    + k_to_float(xcache[kk + u + 1]) * (float)((((v >> 8) & 255) ^ 128) - 128)
                    + k_to_float(xcache[kk + u + 2]) * (float)((((v >> 16) & 255) ^ 128) - 128)
                    + k_to_float(xcache[kk + u + 3]) * (float)((((v >> 24) & 255) ^ 128) - 128);
            }
            acc += d * sq;
        }
        part[rg * lanes + ln] = acc;
        BARRIER();
        if (ln == 0) {
            float sum = 0.0f;
            for (int i = 0; i < lanes; ++i) sum += part[rg * lanes + i];
            if (split == 1) Y[t] = k_from_float(sum + k_to_float(bias[row]));
            else scratch[t * split + sp] = k_from_float(sum);
        }
    }
)

// Host-side launch geometry for ags_linear_q8_0_merged. Purely a function of
// the GEMM shape (N, K) -- never of the device name or type -- so every
// backend runs identical code and callers need no device-specific logic.
// R = rows per 256-thread block; lanes = 256/R split the K dimension on
// 32-element Q8_0 block boundaries. Larger N amortizes the shared activation
// LDS load over more rows; smaller K leaves more room to raise R.
inline int ags_q8_0_merged_r(int N, int K) {
    int R = 8;
    if (N >= 512) R = 16;
    if (N >= 2048) R = 64;
    if (K <= 256 && N >= 4096) R = 256;
    if (N >= 65536) R = 128;
    return R;
}

// K-split factor for ags_linear_q8_0_merged. Small-N, large-K decode GEMVs
// (e.g. HC down n=256 / inject n=4, K=8192) leave too few blocks to fill the
// device; splitting K across blocks adds parallelism at the cost of a small
// reduce pass. Purely a function of (N, K), never of the device.
inline int ags_q8_0_merged_split(int N, int K) {
    if (K >= 8192 && N <= 16) return 8;
    return 1;
}

// Fused pair of Q8_0 decode GEMVs sharing the same activation X and K (e.g.
// HC down n=256 + inject n=4, both K=8192). One launch writes both outputs,
// halving launch/LDS overhead for small-N pairs. Blocks in [0, ceil(N1/R))
// map to (W1, Y1) and the rest to (W2, Y2); all primitives are backend-neutral.
ACE_KERNEL(ags_linear_q8_0_merged_pair2,
    void ags_linear_q8_0_merged_pair2(int M, int N1, int N2, int K, int R, int lanes,
                                      ACE_T* X, unsigned char* W1, unsigned char* W2,
                                      ACE_T* bias, ACE_T* Y1, ACE_T* Y2) {
        ACE_SHARED(ACE_T, xcache, 8192);
        ACE_SHARED(float, part, 256);
        int lid = LID;
        int bid = GID / BSIZE;
        int g1b = (N1 + R - 1) / R;
        int g = (bid < g1b) ? 0 : 1;
        int bg = (g == 0) ? bid : (bid - g1b);
        int rg = lid / lanes;
        int ln = lid - rg * lanes;
        int row0 = bg * R;
        int N = (g == 0) ? N1 : N2;
        int m0 = row0 / N;
        int tsafe = (m0 < M) ? m0 : 0;
        for (int i = lid; i < K && i < 8192; i += BSIZE) {
            xcache[i] = X[tsafe * K + i];
        }
        BARRIER();
        int row = row0 + rg;
        if (row >= N) return;
        unsigned char* W = (g == 0) ? W1 : W2;
        ACE_T* Y = (g == 0) ? Y1 : Y2;
        int nb = (K + 31) >> 5;
        float acc = 0.0f;
        for (int blk = ln; blk < nb; blk += lanes) {
            int base = (row * nb + blk) * 34;
            int hb = (int)W[base] | ((int)W[base + 1] << 8);
            float d = k_f16_to_f32((unsigned short)hb);
            int k0 = blk << 5;
            const unsigned char* qp = W + base + 2;
            float sq = 0.0f;
            for (int w = 0; w < 8; ++w) {
                int v = (int)qp[w * 4] | ((int)qp[w * 4 + 1] << 8) |
                        ((int)qp[w * 4 + 2] << 16) | ((int)qp[w * 4 + 3] << 24);
                int u = w * 4;
                sq += k_to_float(xcache[k0 + u + 0]) * (float)(((v & 255) ^ 128) - 128)
                    + k_to_float(xcache[k0 + u + 1]) * (float)((((v >> 8) & 255) ^ 128) - 128)
                    + k_to_float(xcache[k0 + u + 2]) * (float)((((v >> 16) & 255) ^ 128) - 128)
                    + k_to_float(xcache[k0 + u + 3]) * (float)((((v >> 24) & 255) ^ 128) - 128);
            }
            acc += d * sq;
        }
        part[rg * lanes + ln] = acc;
        BARRIER();
        if (ln == 0) {
            float sum = 0.0f;
            for (int i = 0; i < lanes; ++i) sum += part[rg * lanes + i];
            Y[row] = k_from_float(sum + k_to_float(bias[row]));
        }
    }
)

inline int ags_q8_0_merged_pair2_r(int N1, int N2, int K) {
    return ags_q8_0_merged_r(N1 + N2, K);
}

// Batched (M > 1) Q8_0 GEMM for prefill. Each block owns an Mt x R output
// tile; one thread computes one (token, row) output. The Mt threads that
// share a row read the same weight block together, so the memory system
// broadcasts it once (weight reuse across tokens) and the activation rows
// stay hot in L2. No shared memory or barriers are needed, which keeps the
// kernel simple and portable across backends. Mt * R must equal 256.
ACE_KERNEL(ags_linear_q8_0_tiled_row,
    void ags_linear_q8_0_tiled_row(int M, int N, int K, int Mt, int R,
                                   ACE_T* X, unsigned char* Wq, ACE_T* bias, ACE_T* Y) {
        int gid = GID;
        int bid = gid / BSIZE;
        int lid = LID;
        int nblk = (N + R - 1) / R;
        int mb = bid / nblk;
        int rb = bid - mb * nblk;
        int tok = lid % Mt;
        int rl = lid / Mt;
        int row = rb * R + rl;
        int mrow = mb * Mt + tok;
        if (row >= N || mrow >= M) return;
        int nb = (K + 31) >> 5;
        int xbase = mrow * K;
        float acc = 0.0f;
        for (int blk = 0; blk < nb; ++blk) {
            int base = (row * nb + blk) * 34;
            int hb = (int)Wq[base] | ((int)Wq[base + 1] << 8);
            float d = k_f16_to_f32((unsigned short)hb);
            float sq = 0.0f;
            for (int w = 0; w < 8; ++w) {
                int off = base + 2 + w * 4;
                int v = (int)Wq[off] | ((int)Wq[off + 1] << 8) |
                        ((int)Wq[off + 2] << 16) | ((int)Wq[off + 3] << 24);
                int q0 = ((v & 255) ^ 128) - 128;
                int q1 = (((v >> 8) & 255) ^ 128) - 128;
                int q2 = (((v >> 16) & 255) ^ 128) - 128;
                int q3 = (((v >> 24) & 255) ^ 128) - 128;
                int xk = xbase + blk * 32 + w * 4;
                sq += k_to_float(X[xk]) * (float)q0 +
                      k_to_float(X[xk + 1]) * (float)q1 +
                      k_to_float(X[xk + 2]) * (float)q2 +
                      k_to_float(X[xk + 3]) * (float)q3;
            }
            acc += d * sq;
        }
        Y[mrow * N + row] = k_from_float(acc + k_to_float(bias[row]));
    }
)

inline int ags_q8_dp4a_lanes(int N, int K) {
    if (N <= 16) return 32;
    if (N <= 128) return 16;
    if (N <= 256 && K >= 4096) return 16;
    return 8;
}
inline int ags_q8_0_tiled_row_r(int N) {
    (void)N;
    return 16;
}
inline int ags_q8_0_tiled_row_mt(int M) {
    (void)M;
    return 16;
}

// Batched Q8_0 GEMM v2 (prefill main path). Block = 32 row-groups x 8 K
// lanes; each thread owns 2 output rows and 8 token accumulators. A weight
// block is decoded once and multiplied by all 8 tokens, and each activation
// load feeds both rows, cutting weight reads per token and ALU decode work
// while keeping lane reads coalesced.
ACE_KERNEL(ags_linear_q8_0_tiled,
    void ags_linear_q8_0_tiled(int M, int N, int K,
                               ACE_T* X, unsigned char* Wq, ACE_T* bias, ACE_T* Y) {
        ACE_SHARED(float, part, 4096);
        ACE_SHARED(ACE_T, xsh, 2112);
        int bid = GID / BSIZE;
        int lid = LID;
        int nblk = (N + 63) / 64;
        int mb = bid / nblk;
        int rb = bid - mb * nblk;
        int m0 = mb * 8;
        if (m0 >= M) return;
        int rg = lid / 8;
        int ln = lid - rg * 8;
        int row0 = rb * 64 + rg * 2;
        int row1 = row0 + 1;
        int r0s = row0;
        if (row0 >= N) r0s = 0;
        int r1s = row1;
        if (row1 >= N) r1s = 0;
        int nb = (K + 31) >> 5;
        int nt = M - m0;
        if (nt > 8) nt = 8;
        float acc0[8];
        float acc1[8];
        ACE_LOOP_UNROLL
        for (int t = 0; t < 8; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
        for (int base = 0; base < nb; base += 8) {
            int total = nt * 256;
            for (int i = lid; i < total; i += 256) {
                int tok = i >> 8;
                int rem = i & 255;
                int b = rem >> 5;
                int j = rem & 31;
                xsh[tok * 264 + b * 33 + j] = X[(m0 + tok) * K + (base + b) * 32 + j];
            }
            BARRIER();
            int blk = base + ln;
            int base0 = (r0s * nb + blk) * 34;
            int base1 = (r1s * nb + blk) * 34;
            int hb0 = (int)Wq[base0] | ((int)Wq[base0 + 1] << 8);
            int hb1 = (int)Wq[base1] | ((int)Wq[base1 + 1] << 8);
            float d0 = k_f16_to_f32((unsigned short)hb0);
            float d1 = k_f16_to_f32((unsigned short)hb1);
            for (int w = 0; w < 8; ++w) {
                int o0 = base0 + 2 + w * 4;
                int o1 = base1 + 2 + w * 4;
                int v0 = (int)Wq[o0] | ((int)Wq[o0 + 1] << 8) |
                         ((int)Wq[o0 + 2] << 16) | ((int)Wq[o0 + 3] << 24);
                int v1 = (int)Wq[o1] | ((int)Wq[o1 + 1] << 8) |
                         ((int)Wq[o1 + 2] << 16) | ((int)Wq[o1 + 3] << 24);
                int q00 = ((v0 & 255) ^ 128) - 128;
                int q01 = (((v0 >> 8) & 255) ^ 128) - 128;
                int q02 = (((v0 >> 16) & 255) ^ 128) - 128;
                int q03 = (((v0 >> 24) & 255) ^ 128) - 128;
                int q10 = ((v1 & 255) ^ 128) - 128;
                int q11 = (((v1 >> 8) & 255) ^ 128) - 128;
                int q12 = (((v1 >> 16) & 255) ^ 128) - 128;
                int q13 = (((v1 >> 24) & 255) ^ 128) - 128;
                ACE_LOOP_UNROLL
                for (int t = 0; t < 8; ++t) {
                    if (t < nt) {
                        int xb = t * 264 + ln * 33 + w * 4;
                        float x0 = k_to_float(xsh[xb]);
                        float x1 = k_to_float(xsh[xb + 1]);
                        float x2 = k_to_float(xsh[xb + 2]);
                        float x3 = k_to_float(xsh[xb + 3]);
                        acc0[t] += d0 * (x0 * (float)q00 + x1 * (float)q01 +
                                         x2 * (float)q02 + x3 * (float)q03);
                        acc1[t] += d1 * (x0 * (float)q10 + x1 * (float)q11 +
                                         x2 * (float)q12 + x3 * (float)q13);
                    }
                }
            }
            BARRIER();
        }
        ACE_LOOP_UNROLL
        for (int t = 0; t < 8; ++t) {
            part[rg * 128 + t * 8 + ln] = acc0[t];
            part[rg * 128 + 64 + t * 8 + ln] = acc1[t];
        }
        BARRIER();
        if (ln == 0) {
            for (int rr = 0; rr < 2; ++rr) {
                int row = row1;
                if (rr == 0) row = row0;
                if (row >= N) continue;
                int pbase = rg * 128 + rr * 64;
                ACE_LOOP_UNROLL
                for (int t = 0; t < 8; ++t) {
                    if (t < nt) {
                        float s = 0.0f;
                        ACE_LOOP_UNROLL
                        for (int l = 0; l < 8; ++l) s += part[pbase + t * 8 + l];
                        Y[(m0 + t) * N + row] =
                            k_from_float(s + k_to_float(bias[row]));
                    }
                }
            }
        }
    }
)

// F32 GEMV (M=1): lanes split K so reads are coalesced and the grid fills
// the device (e.g. router n=256,k=2048 -> 64 blocks).
ACE_KERNEL(ags_linear_f32_merged,
    void ags_linear_f32_merged(int N, int K, int R, int lanes,
                               ACE_T* X, ACE_T* W, ACE_T* bias, ACE_T* Y) {
        ACE_SHARED(ACE_T, xcache, 8192);
        ACE_SHARED(float, part, 256);
        int lid = LID;
        int bid = GID / BSIZE;
        int rg = lid / lanes;
        int ln = lid - rg * lanes;
        int row = bid * R + rg;
        for (int i = lid; i < K && i < 8192; i += BSIZE) xcache[i] = X[i];
        BARRIER();
        float acc = 0.0f;
        if (row < N) {
            for (int k = ln; k < K; k += lanes) {
                acc += k_to_float(xcache[k]) * k_to_float(W[row * K + k]);
            }
        }
        part[lid] = acc;
        BARRIER();
        if (ln == 0 && row < N) {
            float s = 0.0f;
            for (int i = 0; i < lanes; ++i) s += part[rg * lanes + i];
            Y[row] = k_from_float(s + k_to_float(bias[row]));
        }
    }
)

// F32 tiled (M>1): 16-token x 16-row block tile with K=64 shared-memory
// staging of both X and W (padded stride 65 to avoid bank conflicts).
// Greatly cuts global load instructions for the F32 router GEMM.
ACE_KERNEL(ags_linear_f32_tiled,
    void ags_linear_f32_tiled(int M, int N, int K, int Mt, int R,
                              ACE_T* X, ACE_T* W, ACE_T* bias, ACE_T* Y) {
        (void)Mt;
        (void)R;

        ACE_SHARED(float, xs, 2048);
        ACE_SHARED(float, ws, 2048);
        int bid = GID / BSIZE;
        int lid = LID;
        int nblk = (N + 64 - 1) / 64;
        int mb = bid / nblk;
        int rb = bid - mb * nblk;
        int m0 = mb * 64;
        int row0 = rb * 64;
        int tm = lid % 16;
        int tr = lid / 16;
        float a0_0 = 0.0f;
        float a0_1 = 0.0f;
        float a0_2 = 0.0f;
        float a0_3 = 0.0f;
        float a1_0 = 0.0f;
        float a1_1 = 0.0f;
        float a1_2 = 0.0f;
        float a1_3 = 0.0f;
        float a2_0 = 0.0f;
        float a2_1 = 0.0f;
        float a2_2 = 0.0f;
        float a2_3 = 0.0f;
        float a3_0 = 0.0f;
        float a3_1 = 0.0f;
        float a3_2 = 0.0f;
        float a3_3 = 0.0f;

        for (int k0 = 0; k0 < K; k0 += 32) {
            for (int idx = lid; idx < 512; idx += 256) {
                int mr = idx / 8;
                int kc = idx - mr * 8;
                int gm = m0 + mr;
                int gk = k0 + kc * 4;
                float a0; float a1; float a2; float a3;
                a0 = 0.0f; a1 = 0.0f; a2 = 0.0f; a3 = 0.0f;
                if (gm < M && gk + 3 < K) {
                    k_vload4f_a(X, (gm * K + gk) >> 2, a0, a1, a2, a3);
                } else if (gm < M) {
                    if (gk < K) a0 = k_to_float(X[gm * K + gk]);
                    if (gk + 1 < K) a1 = k_to_float(X[gm * K + gk + 1]);
                    if (gk + 2 < K) a2 = k_to_float(X[gm * K + gk + 2]);
                    if (gk + 3 < K) a3 = k_to_float(X[gm * K + gk + 3]);
                }
                int kb = kc * 4;
                int sw = ((kb >> 2) & 7) << 2;
                int mp = mr ^ sw;
                xs[kb * 64 + mp] = a0;
                xs[(kb + 1) * 64 + mp] = a1;
                xs[(kb + 2) * 64 + mp] = a2;
                xs[(kb + 3) * 64 + mp] = a3;
            }
            for (int idx = lid; idx < 512; idx += 256) {
                int nr = idx / 8;
                int kc = idx - nr * 8;
                int gr = row0 + nr;
                int gk = k0 + kc * 4;
                float a0; float a1; float a2; float a3;
                a0 = 0.0f; a1 = 0.0f; a2 = 0.0f; a3 = 0.0f;
                if (gr < N && gk + 3 < K) {
                    k_vload4f_a(W, (gr * K + gk) >> 2, a0, a1, a2, a3);
                } else if (gr < N) {
                    if (gk < K) a0 = k_to_float(W[gr * K + gk]);
                    if (gk + 1 < K) a1 = k_to_float(W[gr * K + gk + 1]);
                    if (gk + 2 < K) a2 = k_to_float(W[gr * K + gk + 2]);
                    if (gk + 3 < K) a3 = k_to_float(W[gr * K + gk + 3]);
                }
                int kb = kc * 4;
                int sw = ((kb >> 2) & 7) << 2;
                int np = nr ^ sw;
                ws[kb * 64 + np] = a0;
                ws[(kb + 1) * 64 + np] = a1;
                ws[(kb + 2) * 64 + np] = a2;
                ws[(kb + 3) * 64 + np] = a3;
            }
            BARRIER();
            ACE_LOOP_UNROLL
            for (int kk = 0; kk < 32; ++kk) {
                int sw = ((kk >> 2) & 7) << 2;
                float x0; float x1; float x2; float x3;
                k_vload4f_a(xs, (kk * 64 + ((tm * 4) ^ sw)) >> 2, x0, x1, x2, x3);
                float w0; float w1; float w2; float w3;
                k_vload4f_a(ws, (kk * 64 + ((tr * 4) ^ sw)) >> 2, w0, w1, w2, w3);
                a0_0 = k_fma(x0, w0, a0_0);
                a0_1 = k_fma(x0, w1, a0_1);
                a0_2 = k_fma(x0, w2, a0_2);
                a0_3 = k_fma(x0, w3, a0_3);
                a1_0 = k_fma(x1, w0, a1_0);
                a1_1 = k_fma(x1, w1, a1_1);
                a1_2 = k_fma(x1, w2, a1_2);
                a1_3 = k_fma(x1, w3, a1_3);
                a2_0 = k_fma(x2, w0, a2_0);
                a2_1 = k_fma(x2, w1, a2_1);
                a2_2 = k_fma(x2, w2, a2_2);
                a2_3 = k_fma(x2, w3, a2_3);
                a3_0 = k_fma(x3, w0, a3_0);
                a3_1 = k_fma(x3, w1, a3_1);
                a3_2 = k_fma(x3, w2, a3_2);
                a3_3 = k_fma(x3, w3, a3_3);
            }
            BARRIER();
        }
        if (m0 + tm * 4 + 0 < M) {
            if (row0 + tr * 4 + 0 < N) Y[(m0 + tm * 4 + 0) * N + row0 + tr * 4 + 0] = k_from_float(a0_0 + k_to_float(bias[row0 + tr * 4 + 0]));
            if (row0 + tr * 4 + 1 < N) Y[(m0 + tm * 4 + 0) * N + row0 + tr * 4 + 1] = k_from_float(a0_1 + k_to_float(bias[row0 + tr * 4 + 1]));
            if (row0 + tr * 4 + 2 < N) Y[(m0 + tm * 4 + 0) * N + row0 + tr * 4 + 2] = k_from_float(a0_2 + k_to_float(bias[row0 + tr * 4 + 2]));
            if (row0 + tr * 4 + 3 < N) Y[(m0 + tm * 4 + 0) * N + row0 + tr * 4 + 3] = k_from_float(a0_3 + k_to_float(bias[row0 + tr * 4 + 3]));
        }
        if (m0 + tm * 4 + 1 < M) {
            if (row0 + tr * 4 + 0 < N) Y[(m0 + tm * 4 + 1) * N + row0 + tr * 4 + 0] = k_from_float(a1_0 + k_to_float(bias[row0 + tr * 4 + 0]));
            if (row0 + tr * 4 + 1 < N) Y[(m0 + tm * 4 + 1) * N + row0 + tr * 4 + 1] = k_from_float(a1_1 + k_to_float(bias[row0 + tr * 4 + 1]));
            if (row0 + tr * 4 + 2 < N) Y[(m0 + tm * 4 + 1) * N + row0 + tr * 4 + 2] = k_from_float(a1_2 + k_to_float(bias[row0 + tr * 4 + 2]));
            if (row0 + tr * 4 + 3 < N) Y[(m0 + tm * 4 + 1) * N + row0 + tr * 4 + 3] = k_from_float(a1_3 + k_to_float(bias[row0 + tr * 4 + 3]));
        }
        if (m0 + tm * 4 + 2 < M) {
            if (row0 + tr * 4 + 0 < N) Y[(m0 + tm * 4 + 2) * N + row0 + tr * 4 + 0] = k_from_float(a2_0 + k_to_float(bias[row0 + tr * 4 + 0]));
            if (row0 + tr * 4 + 1 < N) Y[(m0 + tm * 4 + 2) * N + row0 + tr * 4 + 1] = k_from_float(a2_1 + k_to_float(bias[row0 + tr * 4 + 1]));
            if (row0 + tr * 4 + 2 < N) Y[(m0 + tm * 4 + 2) * N + row0 + tr * 4 + 2] = k_from_float(a2_2 + k_to_float(bias[row0 + tr * 4 + 2]));
            if (row0 + tr * 4 + 3 < N) Y[(m0 + tm * 4 + 2) * N + row0 + tr * 4 + 3] = k_from_float(a2_3 + k_to_float(bias[row0 + tr * 4 + 3]));
        }
        if (m0 + tm * 4 + 3 < M) {
            if (row0 + tr * 4 + 0 < N) Y[(m0 + tm * 4 + 3) * N + row0 + tr * 4 + 0] = k_from_float(a3_0 + k_to_float(bias[row0 + tr * 4 + 0]));
            if (row0 + tr * 4 + 1 < N) Y[(m0 + tm * 4 + 3) * N + row0 + tr * 4 + 1] = k_from_float(a3_1 + k_to_float(bias[row0 + tr * 4 + 1]));
            if (row0 + tr * 4 + 2 < N) Y[(m0 + tm * 4 + 3) * N + row0 + tr * 4 + 2] = k_from_float(a3_2 + k_to_float(bias[row0 + tr * 4 + 2]));
            if (row0 + tr * 4 + 3 < N) Y[(m0 + tm * 4 + 3) * N + row0 + tr * 4 + 3] = k_from_float(a3_3 + k_to_float(bias[row0 + tr * 4 + 3]));
        }
        }
)

// Split-K variant of ags_linear_f32_tiled for small grids (e.g. the MoE
// router at N=256). Each CTA handles one K slice and writes its partial to
// partial[sp * M * N]; the bias is added by the reduce pass. Keeping this in
// a separate kernel preserves the register footprint of the unsplit path.
ACE_KERNEL(ags_linear_f32_tiled_ks,
    void ags_linear_f32_tiled_ks(int M, int N, int K, int split, ACE_T* X, ACE_T* W,
                                 ACE_T* partial) {
        ACE_SHARED(float, xs, 2048);
        ACE_SHARED(float, ws, 2048);
        int bid = GID / BSIZE;
        int lid = LID;
        int nblk = (N + 63) / 64;
        int sp = bid % split;
        int tile = bid / split;
        int mb = tile / nblk;
        int rb = tile - mb * nblk;
        int m0 = mb * 64;
        int row0 = rb * 64;
        int tm = lid % 16;
        int tr = lid / 16;
        float a0_0 = 0.0f;
        float a0_1 = 0.0f;
        float a0_2 = 0.0f;
        float a0_3 = 0.0f;
        float a1_0 = 0.0f;
        float a1_1 = 0.0f;
        float a1_2 = 0.0f;
        float a1_3 = 0.0f;
        float a2_0 = 0.0f;
        float a2_1 = 0.0f;
        float a2_2 = 0.0f;
        float a2_3 = 0.0f;
        float a3_0 = 0.0f;
        float a3_1 = 0.0f;
        float a3_2 = 0.0f;
        float a3_3 = 0.0f;
        int kper = K / split;
        int k0_begin = sp * kper;
        int k0_end = k0_begin + kper;
        for (int k0 = k0_begin; k0 < k0_end; k0 += 32) {
            for (int idx = lid; idx < 512; idx += 256) {
                int mr = idx / 8;
                int kc = idx - mr * 8;
                int gm = m0 + mr;
                int gk = k0 + kc * 4;
                float b0 = 0.0f;
                float b1 = 0.0f;
                float b2 = 0.0f;
                float b3 = 0.0f;
                if (gm < M) {
                    k_vload4f_a(X, (gm * K + gk) >> 2, b0, b1, b2, b3);
                }
                int kb = kc * 4;
                int sw = ((kb >> 2) & 7) << 2;
                int mp = mr ^ sw;
                xs[kb * 64 + mp] = b0;
                xs[(kb + 1) * 64 + mp] = b1;
                xs[(kb + 2) * 64 + mp] = b2;
                xs[(kb + 3) * 64 + mp] = b3;
            }
            for (int idx = lid; idx < 512; idx += 256) {
                int nr = idx / 8;
                int kc = idx - nr * 8;
                int gr = row0 + nr;
                int gk = k0 + kc * 4;
                float b0 = 0.0f;
                float b1 = 0.0f;
                float b2 = 0.0f;
                float b3 = 0.0f;
                if (gr < N) {
                    k_vload4f_a(W, (gr * K + gk) >> 2, b0, b1, b2, b3);
                }
                int kb = kc * 4;
                int sw = ((kb >> 2) & 7) << 2;
                int np = nr ^ sw;
                ws[kb * 64 + np] = b0;
                ws[(kb + 1) * 64 + np] = b1;
                ws[(kb + 2) * 64 + np] = b2;
                ws[(kb + 3) * 64 + np] = b3;
            }
            BARRIER();
            ACE_LOOP_UNROLL
            for (int kk = 0; kk < 32; ++kk) {
                int sw = ((kk >> 2) & 7) << 2;
                float x0;
                float x1;
                float x2;
                float x3;
                k_vload4f_a(xs, (kk * 64 + ((tm * 4) ^ sw)) >> 2, x0, x1, x2, x3);
                float w0;
                float w1;
                float w2;
                float w3;
                k_vload4f_a(ws, (kk * 64 + ((tr * 4) ^ sw)) >> 2, w0, w1, w2, w3);
                a0_0 = k_fma(x0, w0, a0_0);
                a0_1 = k_fma(x0, w1, a0_1);
                a0_2 = k_fma(x0, w2, a0_2);
                a0_3 = k_fma(x0, w3, a0_3);
                a1_0 = k_fma(x1, w0, a1_0);
                a1_1 = k_fma(x1, w1, a1_1);
                a1_2 = k_fma(x1, w2, a1_2);
                a1_3 = k_fma(x1, w3, a1_3);
                a2_0 = k_fma(x2, w0, a2_0);
                a2_1 = k_fma(x2, w1, a2_1);
                a2_2 = k_fma(x2, w2, a2_2);
                a2_3 = k_fma(x2, w3, a2_3);
                a3_0 = k_fma(x3, w0, a3_0);
                a3_1 = k_fma(x3, w1, a3_1);
                a3_2 = k_fma(x3, w2, a3_2);
                a3_3 = k_fma(x3, w3, a3_3);
            }
            BARRIER();
        }
        int base = sp * M * N;
        if (m0 + tm * 4 + 0 < M) {
            if (row0 + tr * 4 + 0 < N) partial[base + (m0 + tm * 4 + 0) * N + row0 + tr * 4 + 0] = k_from_float(a0_0);
            if (row0 + tr * 4 + 1 < N) partial[base + (m0 + tm * 4 + 0) * N + row0 + tr * 4 + 1] = k_from_float(a0_1);
            if (row0 + tr * 4 + 2 < N) partial[base + (m0 + tm * 4 + 0) * N + row0 + tr * 4 + 2] = k_from_float(a0_2);
            if (row0 + tr * 4 + 3 < N) partial[base + (m0 + tm * 4 + 0) * N + row0 + tr * 4 + 3] = k_from_float(a0_3);
        }
        if (m0 + tm * 4 + 1 < M) {
            if (row0 + tr * 4 + 0 < N) partial[base + (m0 + tm * 4 + 1) * N + row0 + tr * 4 + 0] = k_from_float(a1_0);
            if (row0 + tr * 4 + 1 < N) partial[base + (m0 + tm * 4 + 1) * N + row0 + tr * 4 + 1] = k_from_float(a1_1);
            if (row0 + tr * 4 + 2 < N) partial[base + (m0 + tm * 4 + 1) * N + row0 + tr * 4 + 2] = k_from_float(a1_2);
            if (row0 + tr * 4 + 3 < N) partial[base + (m0 + tm * 4 + 1) * N + row0 + tr * 4 + 3] = k_from_float(a1_3);
        }
        if (m0 + tm * 4 + 2 < M) {
            if (row0 + tr * 4 + 0 < N) partial[base + (m0 + tm * 4 + 2) * N + row0 + tr * 4 + 0] = k_from_float(a2_0);
            if (row0 + tr * 4 + 1 < N) partial[base + (m0 + tm * 4 + 2) * N + row0 + tr * 4 + 1] = k_from_float(a2_1);
            if (row0 + tr * 4 + 2 < N) partial[base + (m0 + tm * 4 + 2) * N + row0 + tr * 4 + 2] = k_from_float(a2_2);
            if (row0 + tr * 4 + 3 < N) partial[base + (m0 + tm * 4 + 2) * N + row0 + tr * 4 + 3] = k_from_float(a2_3);
        }
        if (m0 + tm * 4 + 3 < M) {
            if (row0 + tr * 4 + 0 < N) partial[base + (m0 + tm * 4 + 3) * N + row0 + tr * 4 + 0] = k_from_float(a3_0);
            if (row0 + tr * 4 + 1 < N) partial[base + (m0 + tm * 4 + 3) * N + row0 + tr * 4 + 1] = k_from_float(a3_1);
            if (row0 + tr * 4 + 2 < N) partial[base + (m0 + tm * 4 + 3) * N + row0 + tr * 4 + 2] = k_from_float(a3_2);
            if (row0 + tr * 4 + 3 < N) partial[base + (m0 + tm * 4 + 3) * N + row0 + tr * 4 + 3] = k_from_float(a3_3);
        }
    }
)

ACE_KERNEL(ags_linear_f32_narrow,
    void ags_linear_f32_narrow(int M, int N, int K, ACE_T* X, ACE_T* W, ACE_T* bias, ACE_T* Y) {
        ACE_SHARED(float, red, 128);
        int bid = GID / BSIZE;
        int lid = LID;
        int m = bid / N;
        int n = bid - m * N;
        float acc = 0.0f;
        if (m < M) {
            for (int k = lid * 4; k + 3 < K; k += BSIZE * 4) {
                float x0; float x1; float x2; float x3;
                float w0; float w1; float w2; float w3;
                k_vload4f_a(X + (size_t)m * K, k >> 2, x0, x1, x2, x3);
                k_vload4f_a(W + (size_t)n * K, k >> 2, w0, w1, w2, w3);
                acc += x0 * w0 + x1 * w1 + (x2 * w2 + x3 * w3);
            }
            for (int k = ((K / 4) * 4) + lid; k < K; k += BSIZE) {
                acc += k_to_float(X[(size_t)m * K + k]) * k_to_float(W[(size_t)n * K + k]);
            }
        }
        red[lid] = acc;
        BARRIER();
        if (lid == 0 && m < M) {
            float sum = 0.0f;
            for (int i = 0; i < BSIZE; ++i) {
                sum += red[i];
            }
            Y[m * N + n] = k_from_float(sum + k_to_float(bias[n]));
        }
    }
)

// BF16 tiled (M>1) used by indexer projections and PLE matrices.
ACE_KERNEL(ags_linear_bf16_tiled,
    void ags_linear_bf16_tiled(int M, int N, int K, int Mt, int R,
                               ACE_T* X, unsigned char* Wq, ACE_T* bias, ACE_T* Y) {
        int bid = GID / BSIZE;
        int lid = LID;
        int nblk = (N + R - 1) / R;
        int mb = bid / nblk;
        int rb = bid - mb * nblk;
        int tok = lid % Mt;
        int rl = lid / Mt;
        int row = rb * R + rl;
        int m = mb * Mt + tok;
        if (row >= N || m >= M) return;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;
        float acc4 = 0.0f;
        float acc5 = 0.0f;
        float acc6 = 0.0f;
        float acc7 = 0.0f;
        int xb = m * K;
        int xi = xb >> 2;
        int wvi = (row * K) >> 3;
        int k = 0;
        for (; k + 7 < K; k += 8) {
            float x0;
            float x1;
            float x2;
            float x3;
            float x4;
            float x5;
            float x6;
            float x7;
            unsigned int a0;
            unsigned int a1;
            unsigned int a2;
            unsigned int a3;
            k_vload4f(X, xi, x0, x1, x2, x3);
            k_vload4f(X, xi + 1, x4, x5, x6, x7);
            k_vload4u(Wq, wvi, a0, a1, a2, a3);
            acc0 += k_to_float(x0) * k_bf16_to_f32((unsigned short)(a0 & 0xffffu));
            acc1 += k_to_float(x1) * k_bf16_to_f32((unsigned short)((a0 >> 16) & 0xffffu));
            acc2 += k_to_float(x2) * k_bf16_to_f32((unsigned short)(a1 & 0xffffu));
            acc3 += k_to_float(x3) * k_bf16_to_f32((unsigned short)((a1 >> 16) & 0xffffu));
            acc4 += k_to_float(x4) * k_bf16_to_f32((unsigned short)(a2 & 0xffffu));
            acc5 += k_to_float(x5) * k_bf16_to_f32((unsigned short)((a2 >> 16) & 0xffffu));
            acc6 += k_to_float(x6) * k_bf16_to_f32((unsigned short)(a3 & 0xffffu));
            acc7 += k_to_float(x7) * k_bf16_to_f32((unsigned short)((a3 >> 16) & 0xffffu));
            xi += 2;
            wvi += 1;
        }
        float acc = ((acc0 + acc1) + (acc2 + acc3)) + ((acc4 + acc5) + (acc6 + acc7));
        Y[m * N + row] = k_from_float(acc + k_to_float(bias[row]));
    }
)



// BF16 GEMM for prefill (M >= 32, K % 32 == 0): 64x64 C tile per 256-thread
// block, 16 accumulators per thread, X and W staged through shared memory.
ACE_KERNEL(ags_linear_bf16_mm,
    void ags_linear_bf16_mm(int M, int N, int K, ACE_T* X, unsigned char* Wq,
                            ACE_T* bias, ACE_T* Y) {
        ACE_SHARED(float, Xsh, 2112);
        ACE_SHARED(float, Wsh, 2176);
        int bid = GID / BSIZE;
        int lid = LID;
        int nt = (N + 63) >> 6;
        int mt = (M + 63) >> 6;
        if (bid >= mt * nt) return;
        int mb = bid / nt;
        int rb = bid - mb * nt;
        int m0 = mb * 64;
        int n0 = rb * 64;
        int xr = lid >> 3;
        int xc = (lid & 7) * 4;
        int wr = lid >> 2;
        int wc = (lid & 3) * 8;
        int r0 = (lid >> 4) * 4;
        int c0 = (lid & 15) * 4;
        float acc[16];
        for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
        for (int kc = 0; kc < K; kc += 32) {
            float x00 = 0.0f; float x01 = 0.0f; float x02 = 0.0f; float x03 = 0.0f;
            float x10 = 0.0f; float x11 = 0.0f; float x12 = 0.0f; float x13 = 0.0f;
            int gm0 = m0 + xr;
            int gm1 = m0 + xr + 32;
            if (gm0 < M) {
                k_vload4f(X, (gm0 * K + kc + xc) >> 2, x00, x01, x02, x03);
                x00 = k_to_float(x00); x01 = k_to_float(x01);
                x02 = k_to_float(x02); x03 = k_to_float(x03);
            }
            if (gm1 < M) {
                k_vload4f(X, (gm1 * K + kc + xc) >> 2, x10, x11, x12, x13);
                x10 = k_to_float(x10); x11 = k_to_float(x11);
                x12 = k_to_float(x12); x13 = k_to_float(x13);
            }
            Xsh[xr * 33 + xc + 0] = x00; Xsh[xr * 33 + xc + 1] = x01;
            Xsh[xr * 33 + xc + 2] = x02; Xsh[xr * 33 + xc + 3] = x03;
            Xsh[(xr + 32) * 33 + xc + 0] = x10; Xsh[(xr + 32) * 33 + xc + 1] = x11;
            Xsh[(xr + 32) * 33 + xc + 2] = x12; Xsh[(xr + 32) * 33 + xc + 3] = x13;
            unsigned int a0 = 0; unsigned int a1 = 0; unsigned int a2 = 0; unsigned int a3 = 0;
            if (n0 + wr < N) {
                int wu = ((((n0 + wr) * (K >> 1)) + (kc >> 1)) >> 2) + (wc >> 3);
                k_vload4u(Wq, wu, a0, a1, a2, a3);
            }
            float b0; float b1; float b2; float b3; float b4; float b5; float b6; float b7;
            k_bf16x2_to_f32(a0, b0, b1); k_bf16x2_to_f32(a1, b2, b3);
            k_bf16x2_to_f32(a2, b4, b5); k_bf16x2_to_f32(a3, b6, b7);
            Wsh[(wc + 0) * 68 + wr] = b0; Wsh[(wc + 1) * 68 + wr] = b1;
            Wsh[(wc + 2) * 68 + wr] = b2; Wsh[(wc + 3) * 68 + wr] = b3;
            Wsh[(wc + 4) * 68 + wr] = b4; Wsh[(wc + 5) * 68 + wr] = b5;
            Wsh[(wc + 6) * 68 + wr] = b6; Wsh[(wc + 7) * 68 + wr] = b7;
            BARRIER();
            for (int kk = 0; kk < 32; ++kk) {
                float x0 = Xsh[(r0 + 0) * 33 + kk];
                float x1 = Xsh[(r0 + 1) * 33 + kk];
                float x2 = Xsh[(r0 + 2) * 33 + kk];
                float x3 = Xsh[(r0 + 3) * 33 + kk];
                float w0 = Wsh[kk * 68 + c0 + 0];
                float w1 = Wsh[kk * 68 + c0 + 1];
                float w2 = Wsh[kk * 68 + c0 + 2];
                float w3 = Wsh[kk * 68 + c0 + 3];
                acc[0] = k_fma(x0, w0, acc[0]); acc[1] = k_fma(x0, w1, acc[1]);
                acc[2] = k_fma(x0, w2, acc[2]); acc[3] = k_fma(x0, w3, acc[3]);
                acc[4] = k_fma(x1, w0, acc[4]); acc[5] = k_fma(x1, w1, acc[5]);
                acc[6] = k_fma(x1, w2, acc[6]); acc[7] = k_fma(x1, w3, acc[7]);
                acc[8] = k_fma(x2, w0, acc[8]); acc[9] = k_fma(x2, w1, acc[9]);
                acc[10] = k_fma(x2, w2, acc[10]); acc[11] = k_fma(x2, w3, acc[11]);
                acc[12] = k_fma(x3, w0, acc[12]); acc[13] = k_fma(x3, w1, acc[13]);
                acc[14] = k_fma(x3, w2, acc[14]); acc[15] = k_fma(x3, w3, acc[15]);
            }
            BARRIER();
        }
        for (int i = 0; i < 4; ++i) {
            int m = m0 + r0 + i;
            if (m < M) {
                for (int j = 0; j < 4; ++j) {
                    int row = n0 + c0 + j;
                    if (row < N) {
                        Y[m * N + row] = k_from_float(acc[i * 4 + j] + k_to_float(bias[row]));
                    }
                }
            }
        }
    }
)

// Per-32-element symmetric activation quantization for the int8 dp4a
// prefill GEMMs. One thread per (token, 32-value block): writes signed int8
// codes [m, k] and the float scale / code-sum per block.
ACE_KERNEL(ags_quant_act_i8,
void ags_quant_act_i8(int M, int K, ACE_T* X, signed char* Xq, float* Xs,
                      float* Xsum) {
    int bid = GID;
    int total = M * (K >> 5);
    if (bid >= total) return;
    int base = bid * 8;
    float f0;
    float f1;
    float f2;
    float f3;
    k_vload4f(X, base + 0, f0, f1, f2, f3);
    float f4;
    float f5;
    float f6;
    float f7;
    k_vload4f(X, base + 1, f4, f5, f6, f7);
    float f8;
    float f9;
    float f10;
    float f11;
    k_vload4f(X, base + 2, f8, f9, f10, f11);
    float f12;
    float f13;
    float f14;
    float f15;
    k_vload4f(X, base + 3, f12, f13, f14, f15);
    float f16;
    float f17;
    float f18;
    float f19;
    k_vload4f(X, base + 4, f16, f17, f18, f19);
    float f20;
    float f21;
    float f22;
    float f23;
    k_vload4f(X, base + 5, f20, f21, f22, f23);
    float f24;
    float f25;
    float f26;
    float f27;
    k_vload4f(X, base + 6, f24, f25, f26, f27);
    float f28;
    float f29;
    float f30;
    float f31;
    k_vload4f(X, base + 7, f28, f29, f30, f31);
    float amax = 0.0f;
    { float av = f0; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f1; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f2; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f3; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f4; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f5; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f6; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f7; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f8; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f9; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f10; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f11; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f12; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f13; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f14; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f15; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f16; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f17; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f18; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f19; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f20; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f21; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f22; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f23; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f24; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f25; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f26; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f27; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f28; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f29; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f30; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    { float av = f31; if (av < 0.0f) av = -av; if (av > amax) amax = av; }
    float scale = amax / 127.0f;
    float inv = 0.0f;
    if (amax > 0.0f) inv = 127.0f / amax;
    int sum = 0;
    float s0 = f0 * inv;
    int q0 = 0;
    if (s0 >= 0.0f) q0 = (int)(s0 + 0.5f); else q0 = (int)(s0 - 0.5f);
    if (q0 > 127) q0 = 127;
    if (q0 < -127) q0 = -127;
    sum += q0;
    float s1 = f1 * inv;
    int q1 = 0;
    if (s1 >= 0.0f) q1 = (int)(s1 + 0.5f); else q1 = (int)(s1 - 0.5f);
    if (q1 > 127) q1 = 127;
    if (q1 < -127) q1 = -127;
    sum += q1;
    float s2 = f2 * inv;
    int q2 = 0;
    if (s2 >= 0.0f) q2 = (int)(s2 + 0.5f); else q2 = (int)(s2 - 0.5f);
    if (q2 > 127) q2 = 127;
    if (q2 < -127) q2 = -127;
    sum += q2;
    float s3 = f3 * inv;
    int q3 = 0;
    if (s3 >= 0.0f) q3 = (int)(s3 + 0.5f); else q3 = (int)(s3 - 0.5f);
    if (q3 > 127) q3 = 127;
    if (q3 < -127) q3 = -127;
    sum += q3;
    float s4 = f4 * inv;
    int q4 = 0;
    if (s4 >= 0.0f) q4 = (int)(s4 + 0.5f); else q4 = (int)(s4 - 0.5f);
    if (q4 > 127) q4 = 127;
    if (q4 < -127) q4 = -127;
    sum += q4;
    float s5 = f5 * inv;
    int q5 = 0;
    if (s5 >= 0.0f) q5 = (int)(s5 + 0.5f); else q5 = (int)(s5 - 0.5f);
    if (q5 > 127) q5 = 127;
    if (q5 < -127) q5 = -127;
    sum += q5;
    float s6 = f6 * inv;
    int q6 = 0;
    if (s6 >= 0.0f) q6 = (int)(s6 + 0.5f); else q6 = (int)(s6 - 0.5f);
    if (q6 > 127) q6 = 127;
    if (q6 < -127) q6 = -127;
    sum += q6;
    float s7 = f7 * inv;
    int q7 = 0;
    if (s7 >= 0.0f) q7 = (int)(s7 + 0.5f); else q7 = (int)(s7 - 0.5f);
    if (q7 > 127) q7 = 127;
    if (q7 < -127) q7 = -127;
    sum += q7;
    float s8 = f8 * inv;
    int q8 = 0;
    if (s8 >= 0.0f) q8 = (int)(s8 + 0.5f); else q8 = (int)(s8 - 0.5f);
    if (q8 > 127) q8 = 127;
    if (q8 < -127) q8 = -127;
    sum += q8;
    float s9 = f9 * inv;
    int q9 = 0;
    if (s9 >= 0.0f) q9 = (int)(s9 + 0.5f); else q9 = (int)(s9 - 0.5f);
    if (q9 > 127) q9 = 127;
    if (q9 < -127) q9 = -127;
    sum += q9;
    float s10 = f10 * inv;
    int q10 = 0;
    if (s10 >= 0.0f) q10 = (int)(s10 + 0.5f); else q10 = (int)(s10 - 0.5f);
    if (q10 > 127) q10 = 127;
    if (q10 < -127) q10 = -127;
    sum += q10;
    float s11 = f11 * inv;
    int q11 = 0;
    if (s11 >= 0.0f) q11 = (int)(s11 + 0.5f); else q11 = (int)(s11 - 0.5f);
    if (q11 > 127) q11 = 127;
    if (q11 < -127) q11 = -127;
    sum += q11;
    float s12 = f12 * inv;
    int q12 = 0;
    if (s12 >= 0.0f) q12 = (int)(s12 + 0.5f); else q12 = (int)(s12 - 0.5f);
    if (q12 > 127) q12 = 127;
    if (q12 < -127) q12 = -127;
    sum += q12;
    float s13 = f13 * inv;
    int q13 = 0;
    if (s13 >= 0.0f) q13 = (int)(s13 + 0.5f); else q13 = (int)(s13 - 0.5f);
    if (q13 > 127) q13 = 127;
    if (q13 < -127) q13 = -127;
    sum += q13;
    float s14 = f14 * inv;
    int q14 = 0;
    if (s14 >= 0.0f) q14 = (int)(s14 + 0.5f); else q14 = (int)(s14 - 0.5f);
    if (q14 > 127) q14 = 127;
    if (q14 < -127) q14 = -127;
    sum += q14;
    float s15 = f15 * inv;
    int q15 = 0;
    if (s15 >= 0.0f) q15 = (int)(s15 + 0.5f); else q15 = (int)(s15 - 0.5f);
    if (q15 > 127) q15 = 127;
    if (q15 < -127) q15 = -127;
    sum += q15;
    float s16 = f16 * inv;
    int q16 = 0;
    if (s16 >= 0.0f) q16 = (int)(s16 + 0.5f); else q16 = (int)(s16 - 0.5f);
    if (q16 > 127) q16 = 127;
    if (q16 < -127) q16 = -127;
    sum += q16;
    float s17 = f17 * inv;
    int q17 = 0;
    if (s17 >= 0.0f) q17 = (int)(s17 + 0.5f); else q17 = (int)(s17 - 0.5f);
    if (q17 > 127) q17 = 127;
    if (q17 < -127) q17 = -127;
    sum += q17;
    float s18 = f18 * inv;
    int q18 = 0;
    if (s18 >= 0.0f) q18 = (int)(s18 + 0.5f); else q18 = (int)(s18 - 0.5f);
    if (q18 > 127) q18 = 127;
    if (q18 < -127) q18 = -127;
    sum += q18;
    float s19 = f19 * inv;
    int q19 = 0;
    if (s19 >= 0.0f) q19 = (int)(s19 + 0.5f); else q19 = (int)(s19 - 0.5f);
    if (q19 > 127) q19 = 127;
    if (q19 < -127) q19 = -127;
    sum += q19;
    float s20 = f20 * inv;
    int q20 = 0;
    if (s20 >= 0.0f) q20 = (int)(s20 + 0.5f); else q20 = (int)(s20 - 0.5f);
    if (q20 > 127) q20 = 127;
    if (q20 < -127) q20 = -127;
    sum += q20;
    float s21 = f21 * inv;
    int q21 = 0;
    if (s21 >= 0.0f) q21 = (int)(s21 + 0.5f); else q21 = (int)(s21 - 0.5f);
    if (q21 > 127) q21 = 127;
    if (q21 < -127) q21 = -127;
    sum += q21;
    float s22 = f22 * inv;
    int q22 = 0;
    if (s22 >= 0.0f) q22 = (int)(s22 + 0.5f); else q22 = (int)(s22 - 0.5f);
    if (q22 > 127) q22 = 127;
    if (q22 < -127) q22 = -127;
    sum += q22;
    float s23 = f23 * inv;
    int q23 = 0;
    if (s23 >= 0.0f) q23 = (int)(s23 + 0.5f); else q23 = (int)(s23 - 0.5f);
    if (q23 > 127) q23 = 127;
    if (q23 < -127) q23 = -127;
    sum += q23;
    float s24 = f24 * inv;
    int q24 = 0;
    if (s24 >= 0.0f) q24 = (int)(s24 + 0.5f); else q24 = (int)(s24 - 0.5f);
    if (q24 > 127) q24 = 127;
    if (q24 < -127) q24 = -127;
    sum += q24;
    float s25 = f25 * inv;
    int q25 = 0;
    if (s25 >= 0.0f) q25 = (int)(s25 + 0.5f); else q25 = (int)(s25 - 0.5f);
    if (q25 > 127) q25 = 127;
    if (q25 < -127) q25 = -127;
    sum += q25;
    float s26 = f26 * inv;
    int q26 = 0;
    if (s26 >= 0.0f) q26 = (int)(s26 + 0.5f); else q26 = (int)(s26 - 0.5f);
    if (q26 > 127) q26 = 127;
    if (q26 < -127) q26 = -127;
    sum += q26;
    float s27 = f27 * inv;
    int q27 = 0;
    if (s27 >= 0.0f) q27 = (int)(s27 + 0.5f); else q27 = (int)(s27 - 0.5f);
    if (q27 > 127) q27 = 127;
    if (q27 < -127) q27 = -127;
    sum += q27;
    float s28 = f28 * inv;
    int q28 = 0;
    if (s28 >= 0.0f) q28 = (int)(s28 + 0.5f); else q28 = (int)(s28 - 0.5f);
    if (q28 > 127) q28 = 127;
    if (q28 < -127) q28 = -127;
    sum += q28;
    float s29 = f29 * inv;
    int q29 = 0;
    if (s29 >= 0.0f) q29 = (int)(s29 + 0.5f); else q29 = (int)(s29 - 0.5f);
    if (q29 > 127) q29 = 127;
    if (q29 < -127) q29 = -127;
    sum += q29;
    float s30 = f30 * inv;
    int q30 = 0;
    if (s30 >= 0.0f) q30 = (int)(s30 + 0.5f); else q30 = (int)(s30 - 0.5f);
    if (q30 > 127) q30 = 127;
    if (q30 < -127) q30 = -127;
    sum += q30;
    float s31 = f31 * inv;
    int q31 = 0;
    if (s31 >= 0.0f) q31 = (int)(s31 + 0.5f); else q31 = (int)(s31 - 0.5f);
    if (q31 > 127) q31 = 127;
    if (q31 < -127) q31 = -127;
    sum += q31;
    unsigned int u0 = (unsigned int)(q0 & 255) | (unsigned int)(q1 & 255) << 8 | (unsigned int)(q2 & 255) << 16 | (unsigned int)(q3 & 255) << 24;
    unsigned int u1 = (unsigned int)(q4 & 255) | (unsigned int)(q5 & 255) << 8 | (unsigned int)(q6 & 255) << 16 | (unsigned int)(q7 & 255) << 24;
    unsigned int u2 = (unsigned int)(q8 & 255) | (unsigned int)(q9 & 255) << 8 | (unsigned int)(q10 & 255) << 16 | (unsigned int)(q11 & 255) << 24;
    unsigned int u3 = (unsigned int)(q12 & 255) | (unsigned int)(q13 & 255) << 8 | (unsigned int)(q14 & 255) << 16 | (unsigned int)(q15 & 255) << 24;
    unsigned int u4 = (unsigned int)(q16 & 255) | (unsigned int)(q17 & 255) << 8 | (unsigned int)(q18 & 255) << 16 | (unsigned int)(q19 & 255) << 24;
    unsigned int u5 = (unsigned int)(q20 & 255) | (unsigned int)(q21 & 255) << 8 | (unsigned int)(q22 & 255) << 16 | (unsigned int)(q23 & 255) << 24;
    unsigned int u6 = (unsigned int)(q24 & 255) | (unsigned int)(q25 & 255) << 8 | (unsigned int)(q26 & 255) << 16 | (unsigned int)(q27 & 255) << 24;
    unsigned int u7 = (unsigned int)(q28 & 255) | (unsigned int)(q29 & 255) << 8 | (unsigned int)(q30 & 255) << 16 | (unsigned int)(q31 & 255) << 24;
    k_vstore4u(Xq, bid * 2, u0, u1, u2, u3);
    k_vstore4u(Xq, bid * 2 + 1, u4, u5, u6, u7);
    Xs[bid] = scale;
    Xsum[bid] = (float)sum;
}
)

// Q8_0 dp4a prefill GEMM: 8 tokens x 64 output rows per block, 32 row groups
// of 2 rows x 8 K-split lanes. Each thread decodes two Q8_0 rows once per
// 32-value block and reuses them across 8 tokens with k_vdot4_i8
// (int8xint8 -> int32, 16 MACs per call). Activations stay int8.
ACE_KERNEL(ags_linear_q8_0_dp4a,
void ags_linear_q8_0_dp4a(int M, int N, int K, int lanes, unsigned char* Xq, float* Xs,
                          unsigned char* Wq, ACE_T* bias, ACE_T* Y) {
    ACE_SHARED(float, part, 4096);
    int bid = GID / BSIZE;
    int lid = LID;
    int rowgroups = BSIZE / lanes;
    int rows_per_block = rowgroups * 2;
    int nblk = (N + rows_per_block - 1) / rows_per_block;
    int mb = bid / nblk;
    int rb = bid - mb * nblk;
    int m0 = mb * 8;
    if (m0 >= M) return;
    int rg = lid / lanes;
    int ln = lid - rg * lanes;
    int row0 = rb * rows_per_block + rg * 2;
    int row1 = row0 + 1;
    int r0s = row0;
    if (r0s >= N) r0s = 0;
    int r1s = row1;
    if (r1s >= N) r1s = 0;
    int nb = K >> 5;
    int kw4 = K >> 4;
    int nt = M - m0;
    if (nt > 8) nt = 8;
    float acc0[8];
    float acc1[8];
    ACE_LOOP_UNROLL
    for (int t = 0; t < 8; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }
    if (row0 < N) {
    for (int blk = ln; blk < nb; blk += lanes) {
        int base0 = (r0s * nb + blk) * 34;
        int base1 = (r1s * nb + blk) * 34;
        float d0 = k_f16_to_f32((unsigned short)((unsigned int)Wq[base0] |
                              ((unsigned int)Wq[base0 + 1] << 8)));
        float d1 = k_f16_to_f32((unsigned short)((unsigned int)Wq[base1] |
                              ((unsigned int)Wq[base1 + 1] << 8)));
        unsigned int w0[8];
        unsigned int w1[8];
        ACE_LOOP_UNROLL
        for (int w = 0; w < 8; ++w) {
            int o0 = base0 + 2 + w * 4;
            w0[w] = (unsigned int)((int)Wq[o0] | ((int)Wq[o0 + 1] << 8) |
                                   ((int)Wq[o0 + 2] << 16) | ((int)Wq[o0 + 3] << 24));
            int o1 = base1 + 2 + w * 4;
            w1[w] = (unsigned int)((int)Wq[o1] | ((int)Wq[o1 + 1] << 8) |
                                   ((int)Wq[o1 + 2] << 16) | ((int)Wq[o1 + 3] << 24));
        }
        ACE_LOOP_UNROLL
        for (int t = 0; t < 8; ++t) {
            if (t < nt) {
                int vi = (m0 + t) * kw4 + blk * 2;
                unsigned int a0;
                unsigned int a1;
                unsigned int a2;
                unsigned int a3;
                unsigned int b0;
                unsigned int b1;
                unsigned int b2;
                unsigned int b3;
                k_vload4u(Xq, vi, a0, a1, a2, a3);
                k_vload4u(Xq, vi + 1, b0, b1, b2, b3);
                int d0a = k_vdot4_i8(a0, a1, a2, a3, w0[0], w0[1], w0[2], w0[3]);
                int d0b = k_vdot4_i8(b0, b1, b2, b3, w0[4], w0[5], w0[6], w0[7]);
                int d1a = k_vdot4_i8(a0, a1, a2, a3, w1[0], w1[1], w1[2], w1[3]);
                int d1b = k_vdot4_i8(b0, b1, b2, b3, w1[4], w1[5], w1[6], w1[7]);
                float sx = Xs[(m0 + t) * nb + blk];
                acc0[t] += sx * d0 * (float)(d0a + d0b);
                acc1[t] += sx * d1 * (float)(d1a + d1b);
            }
        }
    }
    }
    int pi_base = rg * 16 * lanes;
    ACE_LOOP_UNROLL
    for (int t = 0; t < 8; ++t) {
        if (t < nt) {
            part[pi_base + t * 2 * lanes + ln] = acc0[t];
            part[pi_base + t * 2 * lanes + lanes + ln] = acc1[t];
        }
    }
    BARRIER();
    if (ln == 0 && row0 < N) {
        ACE_LOOP_UNROLL
        for (int t = 0; t < 8; ++t) {
            if (t < nt) {
                float s0 = 0.0f;
                float s1 = 0.0f;
                ACE_LOOP_UNROLL
                for (int l = 0; l < lanes; ++l) {
                    s0 += part[pi_base + t * 2 * lanes + l];
                    s1 += part[pi_base + t * 2 * lanes + lanes + l];
                }
                Y[(m0 + t) * N + row0] = k_to_float(bias[row0]) + s0;
                if (row1 < N) Y[(m0 + t) * N + row1] = k_to_float(bias[row1]) + s1;
            }
        }
    }
}
)

// Shared-memory tiled Q8_0 dp4a GEMM for prefill: block tile M=64 tokens x
// N=32 rows, K chunk 128. Weight rows are decoded once per 64-token tile into
// shared packed-int8 words (instead of once per 8 tokens), while the activation
// tile is loaded once per N=32 tile. Each thread accumulates 2 rows x 4 tokens
// in registers; four sub-blocks of 32 values per K chunk.
ACE_KERNEL(ags_linear_q8_0_dp4a_tiled,
void ags_linear_q8_0_dp4a_tiled(int M, int N, int K, unsigned char* Xq, float* Xs,
                                unsigned char* Wq, ACE_T* bias, ACE_T* Y) {
    ACE_SHARED(int, Wsh, 1056);
    ACE_SHARED(int, Xsh, 2112);
    ACE_SHARED(float, Wsc, 128);
    ACE_SHARED(float, Xsc, 256);
    int lid = LID;
    int bid = GID / BSIZE;
    int ntiles = (N + 31) >> 5;
    int mtiles = (M + 63) >> 6;
    int mb = bid / ntiles;
    int rb = bid - mb * ntiles;
    if (mb >= mtiles || rb >= ntiles) return;
    int m0 = mb * 64;
    int n0 = rb * 32;
    int nb = K >> 5;
    int rpair = lid >> 4;
    int tquad = lid & 15;
    int row0 = n0 + rpair * 2;
    int row1 = row0 + 1;
    int t0 = m0 + tquad * 4;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    float acc4 = 0.0f;
    float acc5 = 0.0f;
    float acc6 = 0.0f;
    float acc7 = 0.0f;
    for (int kc = 0; kc < K; kc += 128) {
        int kblk = kc >> 5;
        if (lid < 128) {
            int wr = lid >> 2;
            int sb = lid & 3;
            int grow = n0 + wr;
            int gblk = kblk + sb;
            int dst = wr * 33 + sb * 8;
            if (grow < N) {
                int off = (grow * nb + gblk) * 34;
                Wsc[wr * 4 + sb] = k_f16_to_f32((unsigned short)((int)Wq[off] |
                                   ((int)Wq[off + 1] << 8)));
                for (int w = 0; w < 8; ++w) {
                    int o = off + 2 + w * 4;
                    Wsh[dst + w] = (int)((unsigned int)Wq[o] |
                                         ((unsigned int)Wq[o + 1] << 8) |
                                         ((unsigned int)Wq[o + 2] << 16) |
                                         ((unsigned int)Wq[o + 3] << 24));
                }
            } else {
                Wsc[wr * 4 + sb] = 0.0f;
                for (int w = 0; w < 8; ++w) Wsh[dst + w] = 0;
            }
        }
        {
            int xr = lid >> 2;
            int sb = lid & 3;
            int grow_t = m0 + xr;
            int gblk = kblk + sb;
            int dst = xr * 33 + sb * 8;
            if (grow_t < M) {
                Xsc[lid] = Xs[grow_t * nb + gblk];
                int off = grow_t * K + gblk * 32;
                for (int w = 0; w < 8; ++w) {
                    Xsh[dst + w] = (int)(((const unsigned int*)(Xq + off))[w]);
                }
            } else {
                Xsc[lid] = 0.0f;
                for (int w = 0; w < 8; ++w) Xsh[dst + w] = 0;
            }
        }
        BARRIER();
        if (t0 < M) {
            ACE_LOOP_UNROLL_N(1)
            for (int sb = 0; sb < 4; ++sb) {
                float xs0 = Xsc[(tquad + 0) * 4 + sb];
                float xs1 = Xsc[(tquad + 16) * 4 + sb];
                float xs2 = Xsc[(tquad + 32) * 4 + sb];
                float xs3 = Xsc[(tquad + 48) * 4 + sb];
                float ws0 = Wsc[(rpair * 2 + 0) * 4 + sb];
                float ws1 = Wsc[(rpair * 2 + 1) * 4 + sb];
                int wbase0 = (rpair * 2 + 0) * 33 + sb * 8;
                int wbase1 = (rpair * 2 + 1) * 33 + sb * 8;
                unsigned int a0 = (unsigned int)Wsh[wbase0 + 0];
                unsigned int a1 = (unsigned int)Wsh[wbase0 + 1];
                unsigned int a2 = (unsigned int)Wsh[wbase0 + 2];
                unsigned int a3 = (unsigned int)Wsh[wbase0 + 3];
                unsigned int a4 = (unsigned int)Wsh[wbase0 + 4];
                unsigned int a5 = (unsigned int)Wsh[wbase0 + 5];
                unsigned int a6 = (unsigned int)Wsh[wbase0 + 6];
                unsigned int a7 = (unsigned int)Wsh[wbase0 + 7];
                unsigned int b0 = (unsigned int)Wsh[wbase1 + 0];
                unsigned int b1 = (unsigned int)Wsh[wbase1 + 1];
                unsigned int b2 = (unsigned int)Wsh[wbase1 + 2];
                unsigned int b3 = (unsigned int)Wsh[wbase1 + 3];
                unsigned int b4 = (unsigned int)Wsh[wbase1 + 4];
                unsigned int b5 = (unsigned int)Wsh[wbase1 + 5];
                unsigned int b6 = (unsigned int)Wsh[wbase1 + 6];
                unsigned int b7 = (unsigned int)Wsh[wbase1 + 7];
                for (int q = 0; q < 4; ++q) {
                    int xt = tquad + q * 16;
                    int xb = xt * 33 + sb * 8;
                    unsigned int x0 = (unsigned int)Xsh[xb + 0];
                    unsigned int x1 = (unsigned int)Xsh[xb + 1];
                    unsigned int x2 = (unsigned int)Xsh[xb + 2];
                    unsigned int x3 = (unsigned int)Xsh[xb + 3];
                    unsigned int x4 = (unsigned int)Xsh[xb + 4];
                    unsigned int x5 = (unsigned int)Xsh[xb + 5];
                    unsigned int x6 = (unsigned int)Xsh[xb + 6];
                    unsigned int x7 = (unsigned int)Xsh[xb + 7];
                    int d0a = k_vdot4_i8(x0, x1, x2, x3, a0, a1, a2, a3);
                    int d0b = k_vdot4_i8(x4, x5, x6, x7, a4, a5, a6, a7);
                    int d1a = k_vdot4_i8(x0, x1, x2, x3, b0, b1, b2, b3);
                    int d1b = k_vdot4_i8(x4, x5, x6, x7, b4, b5, b6, b7);
                    float sxv = xs0;
                    if (q == 1) sxv = xs1;
                    else if (q == 2) sxv = xs2;
                    else if (q == 3) sxv = xs3;
                    float p0 = sxv * ws0 * (float)(d0a + d0b);
                    float p1 = sxv * ws1 * (float)(d1a + d1b);
                    if (q == 0) {
                        acc0 += p0;
                        acc4 += p1;
                    } else if (q == 1) {
                        acc1 += p0;
                        acc5 += p1;
                    } else if (q == 2) {
                        acc2 += p0;
                        acc6 += p1;
                    } else {
                        acc3 += p0;
                        acc7 += p1;
                    }
                }
            }
        }
        BARRIER();
    }
    float bias0 = 0.0f;
    float bias1 = 0.0f;
    if (row0 < N) bias0 = k_to_float(bias[row0]);
    if (row1 < N) bias1 = k_to_float(bias[row1]);
    for (int q = 0; q < 4; ++q) {
        int tr = m0 + tquad + q * 16;
        if (tr < M) {
            float v0 = bias0;
            float v1 = bias1;
            if (q == 0) {
                v0 += acc0;
                v1 += acc4;
            } else if (q == 1) {
                v0 += acc1;
                v1 += acc5;
            } else if (q == 2) {
                v0 += acc2;
                v1 += acc6;
            } else {
                v0 += acc3;
                v1 += acc7;
            }
            if (row0 < N) Y[tr * N + row0] = k_from_float(v0);
            if (row1 < N) Y[tr * N + row1] = k_from_float(v1);
        }
    }
}
)

// v4 shared-memory tiled Q8_0 dp4a GEMM for prefill: block tile M=64 tokens x
// N=32 rows, 256 threads, thread tile 2 rows x 4 tokens. Shared weights and
// activations use the same aligned 16-byte word-group layout as tiled3 so
// every shared read is a single 128-bit load. Each 32-value dot product is
// split into four independent length-2 sdot4 chains to hide instruction
// latency while keeping VGPR use low enough for four resident blocks per CU.
ACE_KERNEL(ags_linear_q8_0_dp4a_tiled4,
unsigned int ags_q8_cw_u32(unsigned int a, unsigned int b, int mis) {
    unsigned int r = (a >> 16) | (b << 16);
    if (mis != 0) r = b;
    return r;
}
void ags_linear_q8_0_dp4a_tiled4(int M, int N, int K, unsigned int* Xq, float* Xs,
                                 unsigned char* Wq, ACE_T* bias, ACE_T* Y) {
    ACE_SHARED(unsigned int, Wsh, 1024);
    ACE_SHARED(unsigned int, Xsh, 2048);
    ACE_SHARED(float, Wsc, 128);
    ACE_SHARED(float, Xsc, 256);
    int lid = LID;
    int bid = GID / BSIZE;
    int ntiles = (N + 31) >> 5;
    int mtiles = (M + 63) >> 6;
    int mb = bid / ntiles;
    int rb = bid - mb * ntiles;
    if (mb >= mtiles || rb >= ntiles) return;
    int m0 = mb * 64;
    int n0 = rb * 32;
    int nb = K >> 5;
    int stage_r = lid >> 2;
    int stage_sb = lid & 3;
    int tquad = lid & 15;
    int rpair = lid >> 4;
    int row0 = rpair * 2;
    int row1 = row0 + 1;
    float acc0[4];
    float acc1[4];
    ACE_LOOP_UNROLL
    for (int q = 0; q < 4; ++q) {
        acc0[q] = 0.0f;
        acc1[q] = 0.0f;
    }
    for (int kc = 0; kc < K; kc += 128) {
        int kblk = kc >> 5;
        if (lid < 128) {
            int grow = n0 + stage_r;
            int gblk = kblk + stage_sb;
            unsigned int w0 = 0;
            unsigned int w1 = 0;
            unsigned int w2 = 0;
            unsigned int w3 = 0;
            unsigned int w4 = 0;
            unsigned int w5 = 0;
            unsigned int w6 = 0;
            unsigned int w7 = 0;
            float wsc = 0.0f;
            if (grow < N) {
                int bo = (grow * nb + gblk) * 34;
                int al = bo & ~15;
                int total_bytes = N * nb * 34;
                if (al + 48 <= total_bytes) {
                    int sh = bo - al;
                    int qw = sh >> 2;
                    int mis = sh & 2;
                    unsigned int u0;
                    unsigned int u1;
                    unsigned int u2;
                    unsigned int u3;
                    unsigned int u4;
                    unsigned int u5;
                    unsigned int u6;
                    unsigned int u7;
                    unsigned int u8;
                    unsigned int u9;
                    unsigned int u10;
                    unsigned int u11;
                    unsigned int t0;
                    unsigned int t1;
                    unsigned int t2;
                    unsigned int t3;
                    unsigned int t4;
                    unsigned int t5;
                    unsigned int t6;
                    unsigned int t7;
                    unsigned int t8;
                    k_vload4u_a(Wq, al >> 4, u0, u1, u2, u3);
                    k_vload4u_a(Wq, (al >> 4) + 1, u4, u5, u6, u7);
                    k_vload4u_a(Wq, (al >> 4) + 2, u8, u9, u10, u11);
                    t0 = u0;
                    t1 = u1;
                    t2 = u2;
                    t3 = u3;
                    t4 = u4;
                    t5 = u5;
                    t6 = u6;
                    t7 = u7;
                    t8 = u8;
                    if (qw >= 1) {
                        t0 = u1;
                        t1 = u2;
                        t2 = u3;
                        t3 = u4;
                        t4 = u5;
                        t5 = u6;
                        t6 = u7;
                        t7 = u8;
                        t8 = u9;
                    }
                    if (qw >= 2) {
                        t0 = u2;
                        t1 = u3;
                        t2 = u4;
                        t3 = u5;
                        t4 = u6;
                        t5 = u7;
                        t6 = u8;
                        t7 = u9;
                        t8 = u10;
                    }
                    if (qw >= 3) {
                        t0 = u3;
                        t1 = u4;
                        t2 = u5;
                        t3 = u6;
                        t4 = u7;
                        t5 = u8;
                        t6 = u9;
                        t7 = u10;
                        t8 = u11;
                    }
                    unsigned int hs;
                    hs = t0 & 65535u;
                    if (mis != 0) hs = t0 >> 16;
                    wsc = k_f16_to_f32((unsigned short)hs);
                    w0 = ags_q8_cw_u32(t0, t1, mis);
                    w1 = ags_q8_cw_u32(t1, t2, mis);
                    w2 = ags_q8_cw_u32(t2, t3, mis);
                    w3 = ags_q8_cw_u32(t3, t4, mis);
                    w4 = ags_q8_cw_u32(t4, t5, mis);
                    w5 = ags_q8_cw_u32(t5, t6, mis);
                    w6 = ags_q8_cw_u32(t6, t7, mis);
                    w7 = ags_q8_cw_u32(t7, t8, mis);
                } else {
                    int off = bo;
                    wsc = k_f16_to_f32((unsigned short)(int(Wq[off]) | (int(Wq[off + 1]) << 8)));
                    int o = off + 2;
                    w0 = (unsigned int)(int(Wq[o + 0]) | (int(Wq[o + 1]) << 8) | (int(Wq[o + 2]) << 16) | (int(Wq[o + 3]) << 24));
                    w1 = (unsigned int)(int(Wq[o + 4]) | (int(Wq[o + 5]) << 8) | (int(Wq[o + 6]) << 16) | (int(Wq[o + 7]) << 24));
                    w2 = (unsigned int)(int(Wq[o + 8]) | (int(Wq[o + 9]) << 8) | (int(Wq[o + 10]) << 16) | (int(Wq[o + 11]) << 24));
                    w3 = (unsigned int)(int(Wq[o + 12]) | (int(Wq[o + 13]) << 8) | (int(Wq[o + 14]) << 16) | (int(Wq[o + 15]) << 24));
                    w4 = (unsigned int)(int(Wq[o + 16]) | (int(Wq[o + 17]) << 8) | (int(Wq[o + 18]) << 16) | (int(Wq[o + 19]) << 24));
                    w5 = (unsigned int)(int(Wq[o + 20]) | (int(Wq[o + 21]) << 8) | (int(Wq[o + 22]) << 16) | (int(Wq[o + 23]) << 24));
                    w6 = (unsigned int)(int(Wq[o + 24]) | (int(Wq[o + 25]) << 8) | (int(Wq[o + 26]) << 16) | (int(Wq[o + 27]) << 24));
                    w7 = (unsigned int)(int(Wq[o + 28]) | (int(Wq[o + 29]) << 8) | (int(Wq[o + 30]) << 16) | (int(Wq[o + 31]) << 24));
                }
            }
            Wsc[stage_sb * 32 + stage_r] = wsc;
            int base = (stage_sb * 2) * 32 + stage_r;
            k_vstore4u_a(Wsh, base, w0, w1, w2, w3);
            k_vstore4u_a(Wsh, base + 32, w4, w5, w6, w7);
        }

        {
            int grow_t = m0 + stage_r;
            int gblk = kblk + stage_sb;
            unsigned int x0 = 0;
            unsigned int x1 = 0;
            unsigned int x2 = 0;
            unsigned int x3 = 0;
            unsigned int x4 = 0;
            unsigned int x5 = 0;
            unsigned int x6 = 0;
            unsigned int x7 = 0;
            if (grow_t < M) {
                Xsc[stage_sb * 64 + stage_r] = Xs[grow_t * nb + gblk];
                int off = grow_t * K + gblk * 32;
                int xv = off >> 4;
                k_vload4u_a(Xq, xv, x0, x1, x2, x3);
                k_vload4u_a(Xq, xv + 1, x4, x5, x6, x7);
            } else {
                Xsc[stage_sb * 64 + stage_r] = 0.0f;
            }
            int base = (stage_sb * 2) * 64 + stage_r;
            k_vstore4u_a(Xsh, base, x0, x1, x2, x3);
            k_vstore4u_a(Xsh, base + 64, x4, x5, x6, x7);
        }
        BARRIER();
        ACE_LOOP_UNROLL_N(1)
        for (int sb = 0; sb < 4; ++sb) {
            int wb0 = (sb * 2) * 32 + row0;
            int wb1 = wb0 + 1;
            unsigned int w00;
            unsigned int w01;
            unsigned int w02;
            unsigned int w03;
            unsigned int w04;
            unsigned int w05;
            unsigned int w06;
            unsigned int w07;
            unsigned int w10;
            unsigned int w11;
            unsigned int w12;
            unsigned int w13;
            unsigned int w14;
            unsigned int w15;
            unsigned int w16;
            unsigned int w17;
            k_vload4u_a(Wsh, wb0, w00, w01, w02, w03);
            k_vload4u_a(Wsh, wb0 + 32, w04, w05, w06, w07);
            k_vload4u_a(Wsh, wb1, w10, w11, w12, w13);
            k_vload4u_a(Wsh, wb1 + 32, w14, w15, w16, w17);
            float ws0 = Wsc[sb * 32 + row0];
            float ws1 = Wsc[sb * 32 + row1];
            for (int q = 0; q < 4; ++q) {
                int tok = tquad + q * 16;
                int xb = (sb * 2) * 64 + tok;
                unsigned int x0;
                unsigned int x1;
                unsigned int x2;
                unsigned int x3;
                unsigned int x4;
                unsigned int x5;
                unsigned int x6;
                unsigned int x7;
                k_vload4u_a(Xsh, xb, x0, x1, x2, x3);
                k_vload4u_a(Xsh, xb + 64, x4, x5, x6, x7);
                float xs = Xsc[sb * 64 + tok];
                int a0 = k_dot4_i8((int)x0, (int)w00, 0);
                a0 = k_dot4_i8((int)x1, (int)w01, a0);
                a0 = k_dot4_i8((int)x2, (int)w02, a0);
                a0 = k_dot4_i8((int)x3, (int)w03, a0);
                a0 = k_dot4_i8((int)x4, (int)w04, a0);
                a0 = k_dot4_i8((int)x5, (int)w05, a0);
                a0 = k_dot4_i8((int)x6, (int)w06, a0);
                a0 = k_dot4_i8((int)x7, (int)w07, a0);
                float d0 = (float)a0;
                int b0 = k_dot4_i8((int)x0, (int)w10, 0);
                b0 = k_dot4_i8((int)x1, (int)w11, b0);
                b0 = k_dot4_i8((int)x2, (int)w12, b0);
                b0 = k_dot4_i8((int)x3, (int)w13, b0);
                b0 = k_dot4_i8((int)x4, (int)w14, b0);
                b0 = k_dot4_i8((int)x5, (int)w15, b0);
                b0 = k_dot4_i8((int)x6, (int)w16, b0);
                b0 = k_dot4_i8((int)x7, (int)w17, b0);
                float d1 = (float)b0;
                acc0[q] += (xs * ws0) * d0;
                acc1[q] += (xs * ws1) * d1;
            }
        }
        BARRIER();
    }
    for (int q = 0; q < 4; ++q) {
        int tr = m0 + tquad + q * 16;
        if (tr < M) {
            int gr0 = n0 + row0;
            int gr1 = n0 + row1;
            if (gr0 < N) Y[tr * N + gr0] = k_from_float(k_to_float(bias[gr0]) + acc0[q]);
            if (gr1 < N) Y[tr * N + gr1] = k_from_float(k_to_float(bias[gr1]) + acc1[q]);
        }
    }
}
)

ACE_KERNEL(ags_linear_q8_0_dp4a_tiled5,
unsigned int ags_q8_cw_u32_t5(unsigned int a, unsigned int b, int mis) {
    unsigned int r = (a >> 16) | (b << 16);
    if (mis != 0) r = b;
    return r;
}
void ags_linear_q8_0_dp4a_tiled5(int M, int N, int K, unsigned int* Xq, float* Xs, unsigned char* Wq, ACE_T* bias, ACE_T* Y) {
    ACE_SHARED(unsigned int, WA0, 1024);
    ACE_SHARED(unsigned int, WA1, 1024);
    ACE_SHARED(unsigned int, XA0, 1024);
    ACE_SHARED(unsigned int, XA1, 1024);
    ACE_SHARED(float, Wsc, 256);
    ACE_SHARED(float, Xsc, 256);
    int lid = LID;
    int bid = GID / BSIZE;
    int ntiles = (N + 63) / 64;
    int mtiles = (M + 63) / 64;
    int mb = bid / ntiles;
    int rb = bid - mb * ntiles;
    if (mb >= mtiles || rb >= ntiles) return;
    int m0 = mb * 64;
    int n0 = rb * 64;
    int nb = K >> 5;
    int tx = lid & 15;
    int ty = lid >> 4;
    int row_0 = tx + 0;
    int row_1 = tx + 16;
    int row_2 = tx + 32;
    int row_3 = tx + 48;
    int tok_0 = ty + 0;
    int tok_1 = ty + 16;
    int tok_2 = ty + 32;
    int tok_3 = ty + 48;
    float acc_0_0 = 0.0f;
    float acc_0_1 = 0.0f;
    float acc_0_2 = 0.0f;
    float acc_0_3 = 0.0f;
    float acc_1_0 = 0.0f;
    float acc_1_1 = 0.0f;
    float acc_1_2 = 0.0f;
    float acc_1_3 = 0.0f;
    float acc_2_0 = 0.0f;
    float acc_2_1 = 0.0f;
    float acc_2_2 = 0.0f;
    float acc_2_3 = 0.0f;
    float acc_3_0 = 0.0f;
    float acc_3_1 = 0.0f;
    float acc_3_2 = 0.0f;
    float acc_3_3 = 0.0f;
    int sb = lid & 3;
    int sr = lid >> 2;
    for (int kc = 0; kc < K; kc += 128) {
        int kblk = kc >> 5;
        int grow = n0 + sr;
        int gblk = kblk + sb;
        unsigned int w0 = 0u;
        unsigned int w1 = 0u;
        unsigned int w2 = 0u;
        unsigned int w3 = 0u;
        unsigned int w4 = 0u;
        unsigned int w5 = 0u;
        unsigned int w6 = 0u;
        unsigned int w7 = 0u;
        float wsc = 0.0f;
        if (grow < N) {
        int bo = (grow * nb + gblk) * 34;
        int al = bo & ~15;
        int total_bytes = N * nb * 34;
        if (al + 48 <= total_bytes) {
        int sh = bo - al;
        int qw = sh >> 2;
        int mis = sh & 2;
        unsigned int u0;
        unsigned int u1;
        unsigned int u2;
        unsigned int u3;
        unsigned int u4;
        unsigned int u5;
        unsigned int u6;
        unsigned int u7;
        unsigned int u8;
        unsigned int u9;
        unsigned int u10;
        unsigned int u11;
        unsigned int t0;
        unsigned int t1;
        unsigned int t2;
        unsigned int t3;
        unsigned int t4;
        unsigned int t5;
        unsigned int t6;
        unsigned int t7;
        unsigned int t8;
        k_vload4u_a(Wq, al >> 4, u0, u1, u2, u3);
        k_vload4u_a(Wq, (al >> 4) + 1, u4, u5, u6, u7);
        k_vload4u_a(Wq, (al >> 4) + 2, u8, u9, u10, u11);
        t0 = u0;
        t1 = u1;
        t2 = u2;
        t3 = u3;
        t4 = u4;
        t5 = u5;
        t6 = u6;
        t7 = u7;
        t8 = u8;
        if (qw >= 1) {
        t0 = u1;
        t1 = u2;
        t2 = u3;
        t3 = u4;
        t4 = u5;
        t5 = u6;
        t6 = u7;
        t7 = u8;
        t8 = u9;
       
        } if (qw >= 2) {
        t0 = u2;
        t1 = u3;
        t2 = u4;
        t3 = u5;
        t4 = u6;
        t5 = u7;
        t6 = u8;
        t7 = u9;
        t8 = u10;
       
        } if (qw >= 3) {
        t0 = u3;
        t1 = u4;
        t2 = u5;
        t3 = u6;
        t4 = u7;
        t5 = u8;
        t6 = u9;
        t7 = u10;
        t8 = u11;
       
        } unsigned int hs;
        hs = t0 & 65535u;
        if (mis != 0) hs = t0 >> 16;
        wsc = k_f16_to_f32((unsigned short)hs);
        w0 = ags_q8_cw_u32_t5(t0, t1, mis);
        w1 = ags_q8_cw_u32_t5(t1, t2, mis);
        w2 = ags_q8_cw_u32_t5(t2, t3, mis);
        w3 = ags_q8_cw_u32_t5(t3, t4, mis);
        w4 = ags_q8_cw_u32_t5(t4, t5, mis);
        w5 = ags_q8_cw_u32_t5(t5, t6, mis);
        w6 = ags_q8_cw_u32_t5(t6, t7, mis);
        w7 = ags_q8_cw_u32_t5(t7, t8, mis);
       
        } else {
        int off = bo;
        wsc = k_f16_to_f32((unsigned short)(int(Wq[off]) | (int(Wq[off + 1]) << 8)));
        int o = off + 2;
        w0 = (unsigned int)(int(Wq[o + 0]) | (int(Wq[o + 1]) << 8) | (int(Wq[o + 2]) << 16) | (int(Wq[o + 3]) << 24));
        w1 = (unsigned int)(int(Wq[o + 4]) | (int(Wq[o + 5]) << 8) | (int(Wq[o + 6]) << 16) | (int(Wq[o + 7]) << 24));
        w2 = (unsigned int)(int(Wq[o + 8]) | (int(Wq[o + 9]) << 8) | (int(Wq[o + 10]) << 16) | (int(Wq[o + 11]) << 24));
        w3 = (unsigned int)(int(Wq[o + 12]) | (int(Wq[o + 13]) << 8) | (int(Wq[o + 14]) << 16) | (int(Wq[o + 15]) << 24));
        w4 = (unsigned int)(int(Wq[o + 16]) | (int(Wq[o + 17]) << 8) | (int(Wq[o + 18]) << 16) | (int(Wq[o + 19]) << 24));
        w5 = (unsigned int)(int(Wq[o + 20]) | (int(Wq[o + 21]) << 8) | (int(Wq[o + 22]) << 16) | (int(Wq[o + 23]) << 24));
        w6 = (unsigned int)(int(Wq[o + 24]) | (int(Wq[o + 25]) << 8) | (int(Wq[o + 26]) << 16) | (int(Wq[o + 27]) << 24));
        w7 = (unsigned int)(int(Wq[o + 28]) | (int(Wq[o + 29]) << 8) | (int(Wq[o + 30]) << 16) | (int(Wq[o + 31]) << 24));
       
        }
        } 
        Wsc[sb * 64 + sr] = wsc;
        k_vstore4u_a(WA0, sb * 64 + sr, w0, w1, w2, w3);
        k_vstore4u_a(WA1, sb * 64 + sr, w4, w5, w6, w7);
        {
            int grow_t = m0 + sr;
            int gblk2 = kblk + sb;
            unsigned int x0 = 0u;
            unsigned int x1 = 0u;
            unsigned int x2 = 0u;
            unsigned int x3 = 0u;
            unsigned int x4 = 0u;
            unsigned int x5 = 0u;
            unsigned int x6 = 0u;
            unsigned int x7 = 0u;
            if (grow_t < M) {
                Xsc[sb * 64 + sr] = Xs[grow_t * nb + gblk2];
                int off = grow_t * K + gblk2 * 32;
                int xv = off >> 4;
                k_vload4u_a(Xq, xv, x0, x1, x2, x3);
                k_vload4u_a(Xq, xv + 1, x4, x5, x6, x7);
            } else {
                Xsc[sb * 64 + sr] = 0.0f;
            }
            k_vstore4u_a(XA0, sb * 64 + sr, x0, x1, x2, x3);
            k_vstore4u_a(XA1, sb * 64 + sr, x4, x5, x6, x7);
        }
        BARRIER();
        ACE_LOOP_UNROLL_N(1)
        for (int sb_i = 0; sb_i < 4; ++sb_i) {
            unsigned int xb_0_0;
            unsigned int xb_0_1;
            unsigned int xb_0_2;
            unsigned int xb_0_3;
            unsigned int xb_0_4;
            unsigned int xb_0_5;
            unsigned int xb_0_6;
            unsigned int xb_0_7;
            k_vload4u_a(XA0, sb_i * 64 + tok_0, xb_0_0, xb_0_1, xb_0_2, xb_0_3);
            k_vload4u_a(XA1, sb_i * 64 + tok_0, xb_0_4, xb_0_5, xb_0_6, xb_0_7);
            float xs_0 = Xsc[sb_i * 64 + tok_0];
            unsigned int xb_1_0;
            unsigned int xb_1_1;
            unsigned int xb_1_2;
            unsigned int xb_1_3;
            unsigned int xb_1_4;
            unsigned int xb_1_5;
            unsigned int xb_1_6;
            unsigned int xb_1_7;
            k_vload4u_a(XA0, sb_i * 64 + tok_1, xb_1_0, xb_1_1, xb_1_2, xb_1_3);
            k_vload4u_a(XA1, sb_i * 64 + tok_1, xb_1_4, xb_1_5, xb_1_6, xb_1_7);
            float xs_1 = Xsc[sb_i * 64 + tok_1];
            unsigned int xb_2_0;
            unsigned int xb_2_1;
            unsigned int xb_2_2;
            unsigned int xb_2_3;
            unsigned int xb_2_4;
            unsigned int xb_2_5;
            unsigned int xb_2_6;
            unsigned int xb_2_7;
            k_vload4u_a(XA0, sb_i * 64 + tok_2, xb_2_0, xb_2_1, xb_2_2, xb_2_3);
            k_vload4u_a(XA1, sb_i * 64 + tok_2, xb_2_4, xb_2_5, xb_2_6, xb_2_7);
            float xs_2 = Xsc[sb_i * 64 + tok_2];
            unsigned int xb_3_0;
            unsigned int xb_3_1;
            unsigned int xb_3_2;
            unsigned int xb_3_3;
            unsigned int xb_3_4;
            unsigned int xb_3_5;
            unsigned int xb_3_6;
            unsigned int xb_3_7;
            k_vload4u_a(XA0, sb_i * 64 + tok_3, xb_3_0, xb_3_1, xb_3_2, xb_3_3);
            k_vload4u_a(XA1, sb_i * 64 + tok_3, xb_3_4, xb_3_5, xb_3_6, xb_3_7);
            float xs_3 = Xsc[sb_i * 64 + tok_3];
            {
                unsigned int w0t;
                unsigned int w1t;
                unsigned int w2t;
                unsigned int w3t;
                unsigned int w4t;
                unsigned int w5t;
                unsigned int w6t;
                unsigned int w7t;
                k_vload4u_a(WA0, sb_i * 64 + row_0, w0t, w1t, w2t, w3t);
                k_vload4u_a(WA1, sb_i * 64 + row_0, w4t, w5t, w6t, w7t);
                float ws_t = Wsc[sb_i * 64 + row_0];
                acc_0_0 += (xs_0 * ws_t) * (float)(k_dot4_i8((int)xb_0_7, (int)w7t, k_dot4_i8((int)xb_0_6, (int)w6t, k_dot4_i8((int)xb_0_5, (int)w5t, k_dot4_i8((int)xb_0_4, (int)w4t, k_dot4_i8((int)xb_0_3, (int)w3t, k_dot4_i8((int)xb_0_2, (int)w2t, k_dot4_i8((int)xb_0_1, (int)w1t, k_dot4_i8((int)xb_0_0, (int)w0t, 0)))))))));
                acc_0_1 += (xs_1 * ws_t) * (float)(k_dot4_i8((int)xb_1_7, (int)w7t, k_dot4_i8((int)xb_1_6, (int)w6t, k_dot4_i8((int)xb_1_5, (int)w5t, k_dot4_i8((int)xb_1_4, (int)w4t, k_dot4_i8((int)xb_1_3, (int)w3t, k_dot4_i8((int)xb_1_2, (int)w2t, k_dot4_i8((int)xb_1_1, (int)w1t, k_dot4_i8((int)xb_1_0, (int)w0t, 0)))))))));
                acc_0_2 += (xs_2 * ws_t) * (float)(k_dot4_i8((int)xb_2_7, (int)w7t, k_dot4_i8((int)xb_2_6, (int)w6t, k_dot4_i8((int)xb_2_5, (int)w5t, k_dot4_i8((int)xb_2_4, (int)w4t, k_dot4_i8((int)xb_2_3, (int)w3t, k_dot4_i8((int)xb_2_2, (int)w2t, k_dot4_i8((int)xb_2_1, (int)w1t, k_dot4_i8((int)xb_2_0, (int)w0t, 0)))))))));
                acc_0_3 += (xs_3 * ws_t) * (float)(k_dot4_i8((int)xb_3_7, (int)w7t, k_dot4_i8((int)xb_3_6, (int)w6t, k_dot4_i8((int)xb_3_5, (int)w5t, k_dot4_i8((int)xb_3_4, (int)w4t, k_dot4_i8((int)xb_3_3, (int)w3t, k_dot4_i8((int)xb_3_2, (int)w2t, k_dot4_i8((int)xb_3_1, (int)w1t, k_dot4_i8((int)xb_3_0, (int)w0t, 0)))))))));
            }
            {
                unsigned int w0t;
                unsigned int w1t;
                unsigned int w2t;
                unsigned int w3t;
                unsigned int w4t;
                unsigned int w5t;
                unsigned int w6t;
                unsigned int w7t;
                k_vload4u_a(WA0, sb_i * 64 + row_1, w0t, w1t, w2t, w3t);
                k_vload4u_a(WA1, sb_i * 64 + row_1, w4t, w5t, w6t, w7t);
                float ws_t = Wsc[sb_i * 64 + row_1];
                acc_1_0 += (xs_0 * ws_t) * (float)(k_dot4_i8((int)xb_0_7, (int)w7t, k_dot4_i8((int)xb_0_6, (int)w6t, k_dot4_i8((int)xb_0_5, (int)w5t, k_dot4_i8((int)xb_0_4, (int)w4t, k_dot4_i8((int)xb_0_3, (int)w3t, k_dot4_i8((int)xb_0_2, (int)w2t, k_dot4_i8((int)xb_0_1, (int)w1t, k_dot4_i8((int)xb_0_0, (int)w0t, 0)))))))));
                acc_1_1 += (xs_1 * ws_t) * (float)(k_dot4_i8((int)xb_1_7, (int)w7t, k_dot4_i8((int)xb_1_6, (int)w6t, k_dot4_i8((int)xb_1_5, (int)w5t, k_dot4_i8((int)xb_1_4, (int)w4t, k_dot4_i8((int)xb_1_3, (int)w3t, k_dot4_i8((int)xb_1_2, (int)w2t, k_dot4_i8((int)xb_1_1, (int)w1t, k_dot4_i8((int)xb_1_0, (int)w0t, 0)))))))));
                acc_1_2 += (xs_2 * ws_t) * (float)(k_dot4_i8((int)xb_2_7, (int)w7t, k_dot4_i8((int)xb_2_6, (int)w6t, k_dot4_i8((int)xb_2_5, (int)w5t, k_dot4_i8((int)xb_2_4, (int)w4t, k_dot4_i8((int)xb_2_3, (int)w3t, k_dot4_i8((int)xb_2_2, (int)w2t, k_dot4_i8((int)xb_2_1, (int)w1t, k_dot4_i8((int)xb_2_0, (int)w0t, 0)))))))));
                acc_1_3 += (xs_3 * ws_t) * (float)(k_dot4_i8((int)xb_3_7, (int)w7t, k_dot4_i8((int)xb_3_6, (int)w6t, k_dot4_i8((int)xb_3_5, (int)w5t, k_dot4_i8((int)xb_3_4, (int)w4t, k_dot4_i8((int)xb_3_3, (int)w3t, k_dot4_i8((int)xb_3_2, (int)w2t, k_dot4_i8((int)xb_3_1, (int)w1t, k_dot4_i8((int)xb_3_0, (int)w0t, 0)))))))));
            }
            {
                unsigned int w0t;
                unsigned int w1t;
                unsigned int w2t;
                unsigned int w3t;
                unsigned int w4t;
                unsigned int w5t;
                unsigned int w6t;
                unsigned int w7t;
                k_vload4u_a(WA0, sb_i * 64 + row_2, w0t, w1t, w2t, w3t);
                k_vload4u_a(WA1, sb_i * 64 + row_2, w4t, w5t, w6t, w7t);
                float ws_t = Wsc[sb_i * 64 + row_2];
                acc_2_0 += (xs_0 * ws_t) * (float)(k_dot4_i8((int)xb_0_7, (int)w7t, k_dot4_i8((int)xb_0_6, (int)w6t, k_dot4_i8((int)xb_0_5, (int)w5t, k_dot4_i8((int)xb_0_4, (int)w4t, k_dot4_i8((int)xb_0_3, (int)w3t, k_dot4_i8((int)xb_0_2, (int)w2t, k_dot4_i8((int)xb_0_1, (int)w1t, k_dot4_i8((int)xb_0_0, (int)w0t, 0)))))))));
                acc_2_1 += (xs_1 * ws_t) * (float)(k_dot4_i8((int)xb_1_7, (int)w7t, k_dot4_i8((int)xb_1_6, (int)w6t, k_dot4_i8((int)xb_1_5, (int)w5t, k_dot4_i8((int)xb_1_4, (int)w4t, k_dot4_i8((int)xb_1_3, (int)w3t, k_dot4_i8((int)xb_1_2, (int)w2t, k_dot4_i8((int)xb_1_1, (int)w1t, k_dot4_i8((int)xb_1_0, (int)w0t, 0)))))))));
                acc_2_2 += (xs_2 * ws_t) * (float)(k_dot4_i8((int)xb_2_7, (int)w7t, k_dot4_i8((int)xb_2_6, (int)w6t, k_dot4_i8((int)xb_2_5, (int)w5t, k_dot4_i8((int)xb_2_4, (int)w4t, k_dot4_i8((int)xb_2_3, (int)w3t, k_dot4_i8((int)xb_2_2, (int)w2t, k_dot4_i8((int)xb_2_1, (int)w1t, k_dot4_i8((int)xb_2_0, (int)w0t, 0)))))))));
                acc_2_3 += (xs_3 * ws_t) * (float)(k_dot4_i8((int)xb_3_7, (int)w7t, k_dot4_i8((int)xb_3_6, (int)w6t, k_dot4_i8((int)xb_3_5, (int)w5t, k_dot4_i8((int)xb_3_4, (int)w4t, k_dot4_i8((int)xb_3_3, (int)w3t, k_dot4_i8((int)xb_3_2, (int)w2t, k_dot4_i8((int)xb_3_1, (int)w1t, k_dot4_i8((int)xb_3_0, (int)w0t, 0)))))))));
            }
            {
                unsigned int w0t;
                unsigned int w1t;
                unsigned int w2t;
                unsigned int w3t;
                unsigned int w4t;
                unsigned int w5t;
                unsigned int w6t;
                unsigned int w7t;
                k_vload4u_a(WA0, sb_i * 64 + row_3, w0t, w1t, w2t, w3t);
                k_vload4u_a(WA1, sb_i * 64 + row_3, w4t, w5t, w6t, w7t);
                float ws_t = Wsc[sb_i * 64 + row_3];
                acc_3_0 += (xs_0 * ws_t) * (float)(k_dot4_i8((int)xb_0_7, (int)w7t, k_dot4_i8((int)xb_0_6, (int)w6t, k_dot4_i8((int)xb_0_5, (int)w5t, k_dot4_i8((int)xb_0_4, (int)w4t, k_dot4_i8((int)xb_0_3, (int)w3t, k_dot4_i8((int)xb_0_2, (int)w2t, k_dot4_i8((int)xb_0_1, (int)w1t, k_dot4_i8((int)xb_0_0, (int)w0t, 0)))))))));
                acc_3_1 += (xs_1 * ws_t) * (float)(k_dot4_i8((int)xb_1_7, (int)w7t, k_dot4_i8((int)xb_1_6, (int)w6t, k_dot4_i8((int)xb_1_5, (int)w5t, k_dot4_i8((int)xb_1_4, (int)w4t, k_dot4_i8((int)xb_1_3, (int)w3t, k_dot4_i8((int)xb_1_2, (int)w2t, k_dot4_i8((int)xb_1_1, (int)w1t, k_dot4_i8((int)xb_1_0, (int)w0t, 0)))))))));
                acc_3_2 += (xs_2 * ws_t) * (float)(k_dot4_i8((int)xb_2_7, (int)w7t, k_dot4_i8((int)xb_2_6, (int)w6t, k_dot4_i8((int)xb_2_5, (int)w5t, k_dot4_i8((int)xb_2_4, (int)w4t, k_dot4_i8((int)xb_2_3, (int)w3t, k_dot4_i8((int)xb_2_2, (int)w2t, k_dot4_i8((int)xb_2_1, (int)w1t, k_dot4_i8((int)xb_2_0, (int)w0t, 0)))))))));
                acc_3_3 += (xs_3 * ws_t) * (float)(k_dot4_i8((int)xb_3_7, (int)w7t, k_dot4_i8((int)xb_3_6, (int)w6t, k_dot4_i8((int)xb_3_5, (int)w5t, k_dot4_i8((int)xb_3_4, (int)w4t, k_dot4_i8((int)xb_3_3, (int)w3t, k_dot4_i8((int)xb_3_2, (int)w2t, k_dot4_i8((int)xb_3_1, (int)w1t, k_dot4_i8((int)xb_3_0, (int)w0t, 0)))))))));
            }
        }
        BARRIER();
    }
    { int tr = m0 + tok_0; int gr = n0 + row_0; if (tr < M && gr < N) Y[tr * N + gr] = k_from_float(k_to_float(bias[gr]) + acc_0_0); }
    { int tr = m0 + tok_1; int gr = n0 + row_0; if (tr < M && gr < N) Y[tr * N + gr] = k_from_float(k_to_float(bias[gr]) + acc_0_1); }
    { int tr = m0 + tok_2; int gr = n0 + row_0; if (tr < M && gr < N) Y[tr * N + gr] = k_from_float(k_to_float(bias[gr]) + acc_0_2); }
    { int tr = m0 + tok_3; int gr = n0 + row_0; if (tr < M && gr < N) Y[tr * N + gr] = k_from_float(k_to_float(bias[gr]) + acc_0_3); }
    { int tr = m0 + tok_0; int gr = n0 + row_1; if (tr < M && gr < N) Y[tr * N + gr] = k_from_float(k_to_float(bias[gr]) + acc_1_0); }
    { int tr = m0 + tok_1; int gr = n0 + row_1; if (tr < M && gr < N) Y[tr * N + gr] = k_from_float(k_to_float(bias[gr]) + acc_1_1); }
    { int tr = m0 + tok_2; int gr = n0 + row_1; if (tr < M && gr < N) Y[tr * N + gr] = k_from_float(k_to_float(bias[gr]) + acc_1_2); }
    { int tr = m0 + tok_3; int gr = n0 + row_1; if (tr < M && gr < N) Y[tr * N + gr] = k_from_float(k_to_float(bias[gr]) + acc_1_3); }
    { int tr = m0 + tok_0; int gr = n0 + row_2; if (tr < M && gr < N) Y[tr * N + gr] = k_from_float(k_to_float(bias[gr]) + acc_2_0); }
    { int tr = m0 + tok_1; int gr = n0 + row_2; if (tr < M && gr < N) Y[tr * N + gr] = k_from_float(k_to_float(bias[gr]) + acc_2_1); }
    { int tr = m0 + tok_2; int gr = n0 + row_2; if (tr < M && gr < N) Y[tr * N + gr] = k_from_float(k_to_float(bias[gr]) + acc_2_2); }
    { int tr = m0 + tok_3; int gr = n0 + row_2; if (tr < M && gr < N) Y[tr * N + gr] = k_from_float(k_to_float(bias[gr]) + acc_2_3); }
    { int tr = m0 + tok_0; int gr = n0 + row_3; if (tr < M && gr < N) Y[tr * N + gr] = k_from_float(k_to_float(bias[gr]) + acc_3_0); }
    { int tr = m0 + tok_1; int gr = n0 + row_3; if (tr < M && gr < N) Y[tr * N + gr] = k_from_float(k_to_float(bias[gr]) + acc_3_1); }
    { int tr = m0 + tok_2; int gr = n0 + row_3; if (tr < M && gr < N) Y[tr * N + gr] = k_from_float(k_to_float(bias[gr]) + acc_3_2); }
    { int tr = m0 + tok_3; int gr = n0 + row_3; if (tr < M && gr < N) Y[tr * N + gr] = k_from_float(k_to_float(bias[gr]) + acc_3_3); }
}
)

ACE_KERNEL(ags_linear_q8_0_dp4a_tiled5_ks,
unsigned int ags_q8_cw_u32_t5(unsigned int a, unsigned int b, int mis) {
    unsigned int r = (a >> 16) | (b << 16);
    if (mis != 0) r = b;
    return r;
}
void ags_linear_q8_0_dp4a_tiled5_ks(int M, int N, int K, unsigned int* Xq, float* Xs, unsigned char* Wq, ACE_T* partial, int split) {
    ACE_SHARED(unsigned int, WA0, 1024);
    ACE_SHARED(unsigned int, WA1, 1024);
    ACE_SHARED(unsigned int, XA0, 1024);
    ACE_SHARED(unsigned int, XA1, 1024);
    ACE_SHARED(float, Wsc, 256);
    ACE_SHARED(float, Xsc, 256);
    int lid = LID;
    int bid = GID / BSIZE;
    int ntiles = (N + 63) / 64;
    int mtiles = (M + 63) / 64;
    int sp = bid % split;
    int tile = bid / split;
    int mb = tile / ntiles;
    int rb = tile - mb * ntiles;
    if (mb >= mtiles || rb >= ntiles) return;
    int m0 = mb * 64;
    int n0 = rb * 64;
    int nb = K >> 5;
    int tx = lid & 15;
    int ty = lid >> 4;
    int row_0 = tx + 0;
    int row_1 = tx + 16;
    int row_2 = tx + 32;
    int row_3 = tx + 48;
    int tok_0 = ty + 0;
    int tok_1 = ty + 16;
    int tok_2 = ty + 32;
    int tok_3 = ty + 48;
    float acc_0_0 = 0.0f;
    float acc_0_1 = 0.0f;
    float acc_0_2 = 0.0f;
    float acc_0_3 = 0.0f;
    float acc_1_0 = 0.0f;
    float acc_1_1 = 0.0f;
    float acc_1_2 = 0.0f;
    float acc_1_3 = 0.0f;
    float acc_2_0 = 0.0f;
    float acc_2_1 = 0.0f;
    float acc_2_2 = 0.0f;
    float acc_2_3 = 0.0f;
    float acc_3_0 = 0.0f;
    float acc_3_1 = 0.0f;
    float acc_3_2 = 0.0f;
    float acc_3_3 = 0.0f;
    int sb = lid & 3;
    int sr = lid >> 2;
    int per = (K >> 7) / split;
    int kc_begin = sp * per * 128;
    int kc_end = kc_begin + per * 128;
    for (int kc = kc_begin; kc < kc_end; kc += 128) {
        int kblk = kc >> 5;
        int grow = n0 + sr;
        int gblk = kblk + sb;
        unsigned int w0 = 0u;
        unsigned int w1 = 0u;
        unsigned int w2 = 0u;
        unsigned int w3 = 0u;
        unsigned int w4 = 0u;
        unsigned int w5 = 0u;
        unsigned int w6 = 0u;
        unsigned int w7 = 0u;
        float wsc = 0.0f;
        if (grow < N) {
        int bo = (grow * nb + gblk) * 34;
        int al = bo & ~15;
        int total_bytes = N * nb * 34;
        if (al + 48 <= total_bytes) {
        int sh = bo - al;
        int qw = sh >> 2;
        int mis = sh & 2;
        unsigned int u0;
        unsigned int u1;
        unsigned int u2;
        unsigned int u3;
        unsigned int u4;
        unsigned int u5;
        unsigned int u6;
        unsigned int u7;
        unsigned int u8;
        unsigned int u9;
        unsigned int u10;
        unsigned int u11;
        unsigned int t0;
        unsigned int t1;
        unsigned int t2;
        unsigned int t3;
        unsigned int t4;
        unsigned int t5;
        unsigned int t6;
        unsigned int t7;
        unsigned int t8;
        k_vload4u_a(Wq, al >> 4, u0, u1, u2, u3);
        k_vload4u_a(Wq, (al >> 4) + 1, u4, u5, u6, u7);
        k_vload4u_a(Wq, (al >> 4) + 2, u8, u9, u10, u11);
        t0 = u0;
        t1 = u1;
        t2 = u2;
        t3 = u3;
        t4 = u4;
        t5 = u5;
        t6 = u6;
        t7 = u7;
        t8 = u8;
        if (qw >= 1) {
        t0 = u1;
        t1 = u2;
        t2 = u3;
        t3 = u4;
        t4 = u5;
        t5 = u6;
        t6 = u7;
        t7 = u8;
        t8 = u9;
       
        } if (qw >= 2) {
        t0 = u2;
        t1 = u3;
        t2 = u4;
        t3 = u5;
        t4 = u6;
        t5 = u7;
        t6 = u8;
        t7 = u9;
        t8 = u10;
       
        } if (qw >= 3) {
        t0 = u3;
        t1 = u4;
        t2 = u5;
        t3 = u6;
        t4 = u7;
        t5 = u8;
        t6 = u9;
        t7 = u10;
        t8 = u11;
       
        } unsigned int hs;
        hs = t0 & 65535u;
        if (mis != 0) hs = t0 >> 16;
        wsc = k_f16_to_f32((unsigned short)hs);
        w0 = ags_q8_cw_u32_t5(t0, t1, mis);
        w1 = ags_q8_cw_u32_t5(t1, t2, mis);
        w2 = ags_q8_cw_u32_t5(t2, t3, mis);
        w3 = ags_q8_cw_u32_t5(t3, t4, mis);
        w4 = ags_q8_cw_u32_t5(t4, t5, mis);
        w5 = ags_q8_cw_u32_t5(t5, t6, mis);
        w6 = ags_q8_cw_u32_t5(t6, t7, mis);
        w7 = ags_q8_cw_u32_t5(t7, t8, mis);
       
        } else {
        int off = bo;
        wsc = k_f16_to_f32((unsigned short)(int(Wq[off]) | (int(Wq[off + 1]) << 8)));
        int o = off + 2;
        w0 = (unsigned int)(int(Wq[o + 0]) | (int(Wq[o + 1]) << 8) | (int(Wq[o + 2]) << 16) | (int(Wq[o + 3]) << 24));
        w1 = (unsigned int)(int(Wq[o + 4]) | (int(Wq[o + 5]) << 8) | (int(Wq[o + 6]) << 16) | (int(Wq[o + 7]) << 24));
        w2 = (unsigned int)(int(Wq[o + 8]) | (int(Wq[o + 9]) << 8) | (int(Wq[o + 10]) << 16) | (int(Wq[o + 11]) << 24));
        w3 = (unsigned int)(int(Wq[o + 12]) | (int(Wq[o + 13]) << 8) | (int(Wq[o + 14]) << 16) | (int(Wq[o + 15]) << 24));
        w4 = (unsigned int)(int(Wq[o + 16]) | (int(Wq[o + 17]) << 8) | (int(Wq[o + 18]) << 16) | (int(Wq[o + 19]) << 24));
        w5 = (unsigned int)(int(Wq[o + 20]) | (int(Wq[o + 21]) << 8) | (int(Wq[o + 22]) << 16) | (int(Wq[o + 23]) << 24));
        w6 = (unsigned int)(int(Wq[o + 24]) | (int(Wq[o + 25]) << 8) | (int(Wq[o + 26]) << 16) | (int(Wq[o + 27]) << 24));
        w7 = (unsigned int)(int(Wq[o + 28]) | (int(Wq[o + 29]) << 8) | (int(Wq[o + 30]) << 16) | (int(Wq[o + 31]) << 24));
       
        }
        } 
        Wsc[sb * 64 + sr] = wsc;
        k_vstore4u_a(WA0, sb * 64 + sr, w0, w1, w2, w3);
        k_vstore4u_a(WA1, sb * 64 + sr, w4, w5, w6, w7);
        {
            int grow_t = m0 + sr;
            int gblk2 = kblk + sb;
            unsigned int x0 = 0u;
            unsigned int x1 = 0u;
            unsigned int x2 = 0u;
            unsigned int x3 = 0u;
            unsigned int x4 = 0u;
            unsigned int x5 = 0u;
            unsigned int x6 = 0u;
            unsigned int x7 = 0u;
            if (grow_t < M) {
                Xsc[sb * 64 + sr] = Xs[grow_t * nb + gblk2];
                int off = grow_t * K + gblk2 * 32;
                int xv = off >> 4;
                k_vload4u_a(Xq, xv, x0, x1, x2, x3);
                k_vload4u_a(Xq, xv + 1, x4, x5, x6, x7);
            } else {
                Xsc[sb * 64 + sr] = 0.0f;
            }
            k_vstore4u_a(XA0, sb * 64 + sr, x0, x1, x2, x3);
            k_vstore4u_a(XA1, sb * 64 + sr, x4, x5, x6, x7);
        }
        BARRIER();
        ACE_LOOP_UNROLL_N(1)
        for (int sb_i = 0; sb_i < 4; ++sb_i) {
            unsigned int xb_0_0;
            unsigned int xb_0_1;
            unsigned int xb_0_2;
            unsigned int xb_0_3;
            unsigned int xb_0_4;
            unsigned int xb_0_5;
            unsigned int xb_0_6;
            unsigned int xb_0_7;
            k_vload4u_a(XA0, sb_i * 64 + tok_0, xb_0_0, xb_0_1, xb_0_2, xb_0_3);
            k_vload4u_a(XA1, sb_i * 64 + tok_0, xb_0_4, xb_0_5, xb_0_6, xb_0_7);
            float xs_0 = Xsc[sb_i * 64 + tok_0];
            unsigned int xb_1_0;
            unsigned int xb_1_1;
            unsigned int xb_1_2;
            unsigned int xb_1_3;
            unsigned int xb_1_4;
            unsigned int xb_1_5;
            unsigned int xb_1_6;
            unsigned int xb_1_7;
            k_vload4u_a(XA0, sb_i * 64 + tok_1, xb_1_0, xb_1_1, xb_1_2, xb_1_3);
            k_vload4u_a(XA1, sb_i * 64 + tok_1, xb_1_4, xb_1_5, xb_1_6, xb_1_7);
            float xs_1 = Xsc[sb_i * 64 + tok_1];
            unsigned int xb_2_0;
            unsigned int xb_2_1;
            unsigned int xb_2_2;
            unsigned int xb_2_3;
            unsigned int xb_2_4;
            unsigned int xb_2_5;
            unsigned int xb_2_6;
            unsigned int xb_2_7;
            k_vload4u_a(XA0, sb_i * 64 + tok_2, xb_2_0, xb_2_1, xb_2_2, xb_2_3);
            k_vload4u_a(XA1, sb_i * 64 + tok_2, xb_2_4, xb_2_5, xb_2_6, xb_2_7);
            float xs_2 = Xsc[sb_i * 64 + tok_2];
            unsigned int xb_3_0;
            unsigned int xb_3_1;
            unsigned int xb_3_2;
            unsigned int xb_3_3;
            unsigned int xb_3_4;
            unsigned int xb_3_5;
            unsigned int xb_3_6;
            unsigned int xb_3_7;
            k_vload4u_a(XA0, sb_i * 64 + tok_3, xb_3_0, xb_3_1, xb_3_2, xb_3_3);
            k_vload4u_a(XA1, sb_i * 64 + tok_3, xb_3_4, xb_3_5, xb_3_6, xb_3_7);
            float xs_3 = Xsc[sb_i * 64 + tok_3];
            {
                unsigned int w0t;
                unsigned int w1t;
                unsigned int w2t;
                unsigned int w3t;
                unsigned int w4t;
                unsigned int w5t;
                unsigned int w6t;
                unsigned int w7t;
                k_vload4u_a(WA0, sb_i * 64 + row_0, w0t, w1t, w2t, w3t);
                k_vload4u_a(WA1, sb_i * 64 + row_0, w4t, w5t, w6t, w7t);
                float ws_t = Wsc[sb_i * 64 + row_0];
                acc_0_0 += (xs_0 * ws_t) * (float)(k_dot4_i8((int)xb_0_7, (int)w7t, k_dot4_i8((int)xb_0_6, (int)w6t, k_dot4_i8((int)xb_0_5, (int)w5t, k_dot4_i8((int)xb_0_4, (int)w4t, k_dot4_i8((int)xb_0_3, (int)w3t, k_dot4_i8((int)xb_0_2, (int)w2t, k_dot4_i8((int)xb_0_1, (int)w1t, k_dot4_i8((int)xb_0_0, (int)w0t, 0)))))))));
                acc_0_1 += (xs_1 * ws_t) * (float)(k_dot4_i8((int)xb_1_7, (int)w7t, k_dot4_i8((int)xb_1_6, (int)w6t, k_dot4_i8((int)xb_1_5, (int)w5t, k_dot4_i8((int)xb_1_4, (int)w4t, k_dot4_i8((int)xb_1_3, (int)w3t, k_dot4_i8((int)xb_1_2, (int)w2t, k_dot4_i8((int)xb_1_1, (int)w1t, k_dot4_i8((int)xb_1_0, (int)w0t, 0)))))))));
                acc_0_2 += (xs_2 * ws_t) * (float)(k_dot4_i8((int)xb_2_7, (int)w7t, k_dot4_i8((int)xb_2_6, (int)w6t, k_dot4_i8((int)xb_2_5, (int)w5t, k_dot4_i8((int)xb_2_4, (int)w4t, k_dot4_i8((int)xb_2_3, (int)w3t, k_dot4_i8((int)xb_2_2, (int)w2t, k_dot4_i8((int)xb_2_1, (int)w1t, k_dot4_i8((int)xb_2_0, (int)w0t, 0)))))))));
                acc_0_3 += (xs_3 * ws_t) * (float)(k_dot4_i8((int)xb_3_7, (int)w7t, k_dot4_i8((int)xb_3_6, (int)w6t, k_dot4_i8((int)xb_3_5, (int)w5t, k_dot4_i8((int)xb_3_4, (int)w4t, k_dot4_i8((int)xb_3_3, (int)w3t, k_dot4_i8((int)xb_3_2, (int)w2t, k_dot4_i8((int)xb_3_1, (int)w1t, k_dot4_i8((int)xb_3_0, (int)w0t, 0)))))))));
            }
            {
                unsigned int w0t;
                unsigned int w1t;
                unsigned int w2t;
                unsigned int w3t;
                unsigned int w4t;
                unsigned int w5t;
                unsigned int w6t;
                unsigned int w7t;
                k_vload4u_a(WA0, sb_i * 64 + row_1, w0t, w1t, w2t, w3t);
                k_vload4u_a(WA1, sb_i * 64 + row_1, w4t, w5t, w6t, w7t);
                float ws_t = Wsc[sb_i * 64 + row_1];
                acc_1_0 += (xs_0 * ws_t) * (float)(k_dot4_i8((int)xb_0_7, (int)w7t, k_dot4_i8((int)xb_0_6, (int)w6t, k_dot4_i8((int)xb_0_5, (int)w5t, k_dot4_i8((int)xb_0_4, (int)w4t, k_dot4_i8((int)xb_0_3, (int)w3t, k_dot4_i8((int)xb_0_2, (int)w2t, k_dot4_i8((int)xb_0_1, (int)w1t, k_dot4_i8((int)xb_0_0, (int)w0t, 0)))))))));
                acc_1_1 += (xs_1 * ws_t) * (float)(k_dot4_i8((int)xb_1_7, (int)w7t, k_dot4_i8((int)xb_1_6, (int)w6t, k_dot4_i8((int)xb_1_5, (int)w5t, k_dot4_i8((int)xb_1_4, (int)w4t, k_dot4_i8((int)xb_1_3, (int)w3t, k_dot4_i8((int)xb_1_2, (int)w2t, k_dot4_i8((int)xb_1_1, (int)w1t, k_dot4_i8((int)xb_1_0, (int)w0t, 0)))))))));
                acc_1_2 += (xs_2 * ws_t) * (float)(k_dot4_i8((int)xb_2_7, (int)w7t, k_dot4_i8((int)xb_2_6, (int)w6t, k_dot4_i8((int)xb_2_5, (int)w5t, k_dot4_i8((int)xb_2_4, (int)w4t, k_dot4_i8((int)xb_2_3, (int)w3t, k_dot4_i8((int)xb_2_2, (int)w2t, k_dot4_i8((int)xb_2_1, (int)w1t, k_dot4_i8((int)xb_2_0, (int)w0t, 0)))))))));
                acc_1_3 += (xs_3 * ws_t) * (float)(k_dot4_i8((int)xb_3_7, (int)w7t, k_dot4_i8((int)xb_3_6, (int)w6t, k_dot4_i8((int)xb_3_5, (int)w5t, k_dot4_i8((int)xb_3_4, (int)w4t, k_dot4_i8((int)xb_3_3, (int)w3t, k_dot4_i8((int)xb_3_2, (int)w2t, k_dot4_i8((int)xb_3_1, (int)w1t, k_dot4_i8((int)xb_3_0, (int)w0t, 0)))))))));
            }
            {
                unsigned int w0t;
                unsigned int w1t;
                unsigned int w2t;
                unsigned int w3t;
                unsigned int w4t;
                unsigned int w5t;
                unsigned int w6t;
                unsigned int w7t;
                k_vload4u_a(WA0, sb_i * 64 + row_2, w0t, w1t, w2t, w3t);
                k_vload4u_a(WA1, sb_i * 64 + row_2, w4t, w5t, w6t, w7t);
                float ws_t = Wsc[sb_i * 64 + row_2];
                acc_2_0 += (xs_0 * ws_t) * (float)(k_dot4_i8((int)xb_0_7, (int)w7t, k_dot4_i8((int)xb_0_6, (int)w6t, k_dot4_i8((int)xb_0_5, (int)w5t, k_dot4_i8((int)xb_0_4, (int)w4t, k_dot4_i8((int)xb_0_3, (int)w3t, k_dot4_i8((int)xb_0_2, (int)w2t, k_dot4_i8((int)xb_0_1, (int)w1t, k_dot4_i8((int)xb_0_0, (int)w0t, 0)))))))));
                acc_2_1 += (xs_1 * ws_t) * (float)(k_dot4_i8((int)xb_1_7, (int)w7t, k_dot4_i8((int)xb_1_6, (int)w6t, k_dot4_i8((int)xb_1_5, (int)w5t, k_dot4_i8((int)xb_1_4, (int)w4t, k_dot4_i8((int)xb_1_3, (int)w3t, k_dot4_i8((int)xb_1_2, (int)w2t, k_dot4_i8((int)xb_1_1, (int)w1t, k_dot4_i8((int)xb_1_0, (int)w0t, 0)))))))));
                acc_2_2 += (xs_2 * ws_t) * (float)(k_dot4_i8((int)xb_2_7, (int)w7t, k_dot4_i8((int)xb_2_6, (int)w6t, k_dot4_i8((int)xb_2_5, (int)w5t, k_dot4_i8((int)xb_2_4, (int)w4t, k_dot4_i8((int)xb_2_3, (int)w3t, k_dot4_i8((int)xb_2_2, (int)w2t, k_dot4_i8((int)xb_2_1, (int)w1t, k_dot4_i8((int)xb_2_0, (int)w0t, 0)))))))));
                acc_2_3 += (xs_3 * ws_t) * (float)(k_dot4_i8((int)xb_3_7, (int)w7t, k_dot4_i8((int)xb_3_6, (int)w6t, k_dot4_i8((int)xb_3_5, (int)w5t, k_dot4_i8((int)xb_3_4, (int)w4t, k_dot4_i8((int)xb_3_3, (int)w3t, k_dot4_i8((int)xb_3_2, (int)w2t, k_dot4_i8((int)xb_3_1, (int)w1t, k_dot4_i8((int)xb_3_0, (int)w0t, 0)))))))));
            }
            {
                unsigned int w0t;
                unsigned int w1t;
                unsigned int w2t;
                unsigned int w3t;
                unsigned int w4t;
                unsigned int w5t;
                unsigned int w6t;
                unsigned int w7t;
                k_vload4u_a(WA0, sb_i * 64 + row_3, w0t, w1t, w2t, w3t);
                k_vload4u_a(WA1, sb_i * 64 + row_3, w4t, w5t, w6t, w7t);
                float ws_t = Wsc[sb_i * 64 + row_3];
                acc_3_0 += (xs_0 * ws_t) * (float)(k_dot4_i8((int)xb_0_7, (int)w7t, k_dot4_i8((int)xb_0_6, (int)w6t, k_dot4_i8((int)xb_0_5, (int)w5t, k_dot4_i8((int)xb_0_4, (int)w4t, k_dot4_i8((int)xb_0_3, (int)w3t, k_dot4_i8((int)xb_0_2, (int)w2t, k_dot4_i8((int)xb_0_1, (int)w1t, k_dot4_i8((int)xb_0_0, (int)w0t, 0)))))))));
                acc_3_1 += (xs_1 * ws_t) * (float)(k_dot4_i8((int)xb_1_7, (int)w7t, k_dot4_i8((int)xb_1_6, (int)w6t, k_dot4_i8((int)xb_1_5, (int)w5t, k_dot4_i8((int)xb_1_4, (int)w4t, k_dot4_i8((int)xb_1_3, (int)w3t, k_dot4_i8((int)xb_1_2, (int)w2t, k_dot4_i8((int)xb_1_1, (int)w1t, k_dot4_i8((int)xb_1_0, (int)w0t, 0)))))))));
                acc_3_2 += (xs_2 * ws_t) * (float)(k_dot4_i8((int)xb_2_7, (int)w7t, k_dot4_i8((int)xb_2_6, (int)w6t, k_dot4_i8((int)xb_2_5, (int)w5t, k_dot4_i8((int)xb_2_4, (int)w4t, k_dot4_i8((int)xb_2_3, (int)w3t, k_dot4_i8((int)xb_2_2, (int)w2t, k_dot4_i8((int)xb_2_1, (int)w1t, k_dot4_i8((int)xb_2_0, (int)w0t, 0)))))))));
                acc_3_3 += (xs_3 * ws_t) * (float)(k_dot4_i8((int)xb_3_7, (int)w7t, k_dot4_i8((int)xb_3_6, (int)w6t, k_dot4_i8((int)xb_3_5, (int)w5t, k_dot4_i8((int)xb_3_4, (int)w4t, k_dot4_i8((int)xb_3_3, (int)w3t, k_dot4_i8((int)xb_3_2, (int)w2t, k_dot4_i8((int)xb_3_1, (int)w1t, k_dot4_i8((int)xb_3_0, (int)w0t, 0)))))))));
            }
        }
        BARRIER();
    }
    { int tr = m0 + tok_0; int gr = n0 + row_0; if (tr < M && gr < N) partial[sp * M * N + tr * N + gr] = k_from_float(acc_0_0); }
    { int tr = m0 + tok_1; int gr = n0 + row_0; if (tr < M && gr < N) partial[sp * M * N + tr * N + gr] = k_from_float(acc_0_1); }
    { int tr = m0 + tok_2; int gr = n0 + row_0; if (tr < M && gr < N) partial[sp * M * N + tr * N + gr] = k_from_float(acc_0_2); }
    { int tr = m0 + tok_3; int gr = n0 + row_0; if (tr < M && gr < N) partial[sp * M * N + tr * N + gr] = k_from_float(acc_0_3); }
    { int tr = m0 + tok_0; int gr = n0 + row_1; if (tr < M && gr < N) partial[sp * M * N + tr * N + gr] = k_from_float(acc_1_0); }
    { int tr = m0 + tok_1; int gr = n0 + row_1; if (tr < M && gr < N) partial[sp * M * N + tr * N + gr] = k_from_float(acc_1_1); }
    { int tr = m0 + tok_2; int gr = n0 + row_1; if (tr < M && gr < N) partial[sp * M * N + tr * N + gr] = k_from_float(acc_1_2); }
    { int tr = m0 + tok_3; int gr = n0 + row_1; if (tr < M && gr < N) partial[sp * M * N + tr * N + gr] = k_from_float(acc_1_3); }
    { int tr = m0 + tok_0; int gr = n0 + row_2; if (tr < M && gr < N) partial[sp * M * N + tr * N + gr] = k_from_float(acc_2_0); }
    { int tr = m0 + tok_1; int gr = n0 + row_2; if (tr < M && gr < N) partial[sp * M * N + tr * N + gr] = k_from_float(acc_2_1); }
    { int tr = m0 + tok_2; int gr = n0 + row_2; if (tr < M && gr < N) partial[sp * M * N + tr * N + gr] = k_from_float(acc_2_2); }
    { int tr = m0 + tok_3; int gr = n0 + row_2; if (tr < M && gr < N) partial[sp * M * N + tr * N + gr] = k_from_float(acc_2_3); }
    { int tr = m0 + tok_0; int gr = n0 + row_3; if (tr < M && gr < N) partial[sp * M * N + tr * N + gr] = k_from_float(acc_3_0); }
    { int tr = m0 + tok_1; int gr = n0 + row_3; if (tr < M && gr < N) partial[sp * M * N + tr * N + gr] = k_from_float(acc_3_1); }
    { int tr = m0 + tok_2; int gr = n0 + row_3; if (tr < M && gr < N) partial[sp * M * N + tr * N + gr] = k_from_float(acc_3_2); }
    { int tr = m0 + tok_3; int gr = n0 + row_3; if (tr < M && gr < N) partial[sp * M * N + tr * N + gr] = k_from_float(acc_3_3); }
}
)


ACE_KERNEL(ags_gemm_apply_down_act,
void ags_gemm_apply_down_act(int total, int div, ACE_T* t) {
    int gid = GID;
    if (gid >= total) return;
    float v = k_to_float(t[gid]) / (float)div;
    t[gid] = k_from_float(v / (1.0f + kexp(-v)));
}
)

ACE_KERNEL(ags_linear_f32_vec1,
void ags_linear_f32_vec1(int N1, int N2, int K, ACE_T* X, ACE_T* W1, ACE_T* W2, ACE_T* bias, ACE_T* Y1, ACE_T* Y2) {
    ACE_SHARED(ACE_T, Xsh, 512);
    ACE_SHARED(float, part, 256);
    int lid = LID;
    int row = GID / BSIZE;
    int ntot = N1 + N2;
    int rs = row;
    if (rs >= ntot) rs = ntot - 1;
    int wrow = rs;
    if (rs >= N1) wrow = rs - N1;
    int k4 = K >> 2;
    float a0 = 0.0f;
    float a1 = 0.0f;
    float a2 = 0.0f;
    float a3 = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 512) {
        int k1 = k0 + 512;
        if (k1 > K) k1 = K;
        int kv4 = (k1 - k0) >> 2;
        for (int v = lid; v < kv4; v += 256) {
            float x0; float x1; float x2; float x3;
            k_vload4f(X, (k0 >> 2) + v, x0, x1, x2, x3);
            Xsh[v * 4] = x0;
            Xsh[v * 4 + 1] = x1;
            Xsh[v * 4 + 2] = x2;
            Xsh[v * 4 + 3] = x3;
        }
        BARRIER();
        if (row < ntot) {
            int kbase = (k0 >> 2) + lid;
            int kend = k1 >> 2;
            int wbase = wrow * k4;
            for (int kv = kbase; kv < kend; kv += 256) {
                float x0; float x1; float x2; float x3;
                k_vload4f(Xsh, kv - (k0 >> 2), x0, x1, x2, x3);
                float w0; float w1; float w2; float w3;
                if (rs < N1) {
                    k_vload4f(W1, wbase + kv, w0, w1, w2, w3);
                } else {
                    k_vload4f(W2, wbase + kv, w0, w1, w2, w3);
                }
                a0 += w0 * x0;
                a1 += w1 * x1;
                a2 += w2 * x2;
                a3 += w3 * x3;
            }
        }
        BARRIER();
    }
    part[lid] = (a0 + a1) + (a2 + a3);
    BARRIER();
    if (lid == 0 && row < ntot) {
        float s = 0.0f;
        for (int l = 0; l < 256; ++l) s += part[l];
        float outv = s + k_to_float(bias[wrow]);
        if (rs < N1) Y1[wrow] = k_from_float(outv);
        else Y2[wrow] = k_from_float(outv);
    }
}
)

ACE_KERNEL(ags_linear_q8_0_f32m_l8,
void ags_linear_q8_0_f32m_l8(int N1, int N2, int N3, int K, int ep_act, int ep_div, ACE_T* X, unsigned char* W1, unsigned char* W2, unsigned char* W3, ACE_T* bias, ACE_T* Y1, ACE_T* Y2, ACE_T* Y3) {
    ACE_SHARED(float, Xsh, 2112);
    ACE_SHARED(float, part, 256);
    int lid = LID;
    int bid = GID / BSIZE;
    int nb = K >> 5;
    int n12 = N1 + N2;
    int ntot = n12 + N3;
    int rg = lid / 8;
    int ln = lid - rg * 8;
    int row = bid * 32 + rg;
    int rs = row;
    if (rs >= ntot) rs = ntot - 1;
    int mid = 0;
    int wrow = rs;
    if (rs >= N1) { mid = 1; wrow = rs - N1; }
    if (rs >= n12) { mid = 2; wrow = rs - n12; }
    float acc = 0.0f;
    for (int c0 = 0; c0 < nb; c0 += 64) {
        int c1 = c0 + 64;
        if (c1 > nb) c1 = nb;
        for (int bb = lid; bb < c1 - c0; bb += 256) {
            int src = (c0 + bb) << 5;
            int dst = bb * 33;
            float f0;
            float f1;
            float f2;
            float f3;
            k_vload4f(X, src / 4 + 0, f0, f1, f2, f3);
            Xsh[dst + 0] = f0;
            Xsh[dst + 1] = f1;
            Xsh[dst + 2] = f2;
            Xsh[dst + 3] = f3;
            float f4;
            float f5;
            float f6;
            float f7;
            k_vload4f(X, src / 4 + 1, f4, f5, f6, f7);
            Xsh[dst + 4] = f4;
            Xsh[dst + 5] = f5;
            Xsh[dst + 6] = f6;
            Xsh[dst + 7] = f7;
            float f8;
            float f9;
            float f10;
            float f11;
            k_vload4f(X, src / 4 + 2, f8, f9, f10, f11);
            Xsh[dst + 8] = f8;
            Xsh[dst + 9] = f9;
            Xsh[dst + 10] = f10;
            Xsh[dst + 11] = f11;
            float f12;
            float f13;
            float f14;
            float f15;
            k_vload4f(X, src / 4 + 3, f12, f13, f14, f15);
            Xsh[dst + 12] = f12;
            Xsh[dst + 13] = f13;
            Xsh[dst + 14] = f14;
            Xsh[dst + 15] = f15;
            float f16;
            float f17;
            float f18;
            float f19;
            k_vload4f(X, src / 4 + 4, f16, f17, f18, f19);
            Xsh[dst + 16] = f16;
            Xsh[dst + 17] = f17;
            Xsh[dst + 18] = f18;
            Xsh[dst + 19] = f19;
            float f20;
            float f21;
            float f22;
            float f23;
            k_vload4f(X, src / 4 + 5, f20, f21, f22, f23);
            Xsh[dst + 20] = f20;
            Xsh[dst + 21] = f21;
            Xsh[dst + 22] = f22;
            Xsh[dst + 23] = f23;
            float f24;
            float f25;
            float f26;
            float f27;
            k_vload4f(X, src / 4 + 6, f24, f25, f26, f27);
            Xsh[dst + 24] = f24;
            Xsh[dst + 25] = f25;
            Xsh[dst + 26] = f26;
            Xsh[dst + 27] = f27;
            float f28;
            float f29;
            float f30;
            float f31;
            k_vload4f(X, src / 4 + 7, f28, f29, f30, f31);
            Xsh[dst + 28] = f28;
            Xsh[dst + 29] = f29;
            Xsh[dst + 30] = f30;
            Xsh[dst + 31] = f31;
        }
        BARRIER();
        if (row < ntot) {
            for (int blk = c0 + ln; blk < c1; blk += 8) {
            int base = (wrow * nb + blk) * 34;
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
            if (mid == 0) {
                hb = (int)W1[base] | ((int)W1[base + 1] << 8);
                int v0 = (base + 2) >> 4;
                k_vload4u_a(W1, v0 + 0, v0_0, v0_1, v0_2, v0_3);
                k_vload4u_a(W1, v0 + 1, v1_0, v1_1, v1_2, v1_3);
                k_vload4u_a(W1, v0 + 2, v2_0, v2_1, v2_2, v2_3);
            }
            else if (mid == 1) {
                hb = (int)W2[base] | ((int)W2[base + 1] << 8);
                int v0 = (base + 2) >> 4;
                k_vload4u_a(W2, v0 + 0, v0_0, v0_1, v0_2, v0_3);
                k_vload4u_a(W2, v0 + 1, v1_0, v1_1, v1_2, v1_3);
                k_vload4u_a(W2, v0 + 2, v2_0, v2_1, v2_2, v2_3);
            }
            else {
                hb = (int)W3[base] | ((int)W3[base + 1] << 8);
                int v0 = (base + 2) >> 4;
                k_vload4u_a(W3, v0 + 0, v0_0, v0_1, v0_2, v0_3);
                k_vload4u_a(W3, v0 + 1, v1_0, v1_1, v1_2, v1_3);
                k_vload4u_a(W3, v0 + 2, v2_0, v2_1, v2_2, v2_3);
            }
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
            sq += Xsh[(blk - c0) * 33 + 0] * (float)(((int)((w0 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 1] * (float)(((int)((w0 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 2] * (float)(((int)((w0 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 3] * (float)(((int)((w0 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 4] * (float)(((int)((w1 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 5] * (float)(((int)((w1 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 6] * (float)(((int)((w1 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 7] * (float)(((int)((w1 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 8] * (float)(((int)((w2 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 9] * (float)(((int)((w2 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 10] * (float)(((int)((w2 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 11] * (float)(((int)((w2 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 12] * (float)(((int)((w3 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 13] * (float)(((int)((w3 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 14] * (float)(((int)((w3 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 15] * (float)(((int)((w3 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 16] * (float)(((int)((w4 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 17] * (float)(((int)((w4 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 18] * (float)(((int)((w4 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 19] * (float)(((int)((w4 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 20] * (float)(((int)((w5 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 21] * (float)(((int)((w5 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 22] * (float)(((int)((w5 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 23] * (float)(((int)((w5 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 24] * (float)(((int)((w6 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 25] * (float)(((int)((w6 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 26] * (float)(((int)((w6 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 27] * (float)(((int)((w6 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 28] * (float)(((int)((w7 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 29] * (float)(((int)((w7 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 30] * (float)(((int)((w7 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 31] * (float)(((int)((w7 >> 24) & 255) ^ 128) - 128);
            acc += dw * sq;
            }
        }
        BARRIER();
    }
    part[lid] = acc;
    BARRIER();
    if (ln == 0 && row < ntot) {
        float sum = 0.0f;
        for (int l = 0; l < 8; ++l) sum += part[rg * 8 + l];
        float outv = sum + k_to_float(bias[wrow]);
        if (ep_act == 1 && rs < N1) {
            float vv = outv / (float)ep_div;
            outv = vv / (1.0f + kexp(-vv));
        }
        if (rs < N1) Y1[wrow] = k_from_float(outv);
        else if (rs < n12) Y2[wrow] = k_from_float(outv);
        else Y3[wrow] = k_from_float(outv);
    }
}
)

ACE_KERNEL(ags_linear_q8_0_f32m_l16,
void ags_linear_q8_0_f32m_l16(int N1, int N2, int N3, int K, int ep_act, int ep_div, ACE_T* X, unsigned char* W1, unsigned char* W2, unsigned char* W3, ACE_T* bias, ACE_T* Y1, ACE_T* Y2, ACE_T* Y3) {
    ACE_SHARED(float, Xsh, 2112);
    ACE_SHARED(float, part, 256);
    int lid = LID;
    int bid = GID / BSIZE;
    int nb = K >> 5;
    int n12 = N1 + N2;
    int ntot = n12 + N3;
    int rg = lid / 16;
    int ln = lid - rg * 16;
    int row = bid * 16 + rg;
    int rs = row;
    if (rs >= ntot) rs = ntot - 1;
    int mid = 0;
    int wrow = rs;
    if (rs >= N1) { mid = 1; wrow = rs - N1; }
    if (rs >= n12) { mid = 2; wrow = rs - n12; }
    float acc = 0.0f;
    for (int c0 = 0; c0 < nb; c0 += 64) {
        int c1 = c0 + 64;
        if (c1 > nb) c1 = nb;
        for (int bb = lid; bb < c1 - c0; bb += 256) {
            int src = (c0 + bb) << 5;
            int dst = bb * 33;
            float f0;
            float f1;
            float f2;
            float f3;
            k_vload4f(X, src / 4 + 0, f0, f1, f2, f3);
            Xsh[dst + 0] = f0;
            Xsh[dst + 1] = f1;
            Xsh[dst + 2] = f2;
            Xsh[dst + 3] = f3;
            float f4;
            float f5;
            float f6;
            float f7;
            k_vload4f(X, src / 4 + 1, f4, f5, f6, f7);
            Xsh[dst + 4] = f4;
            Xsh[dst + 5] = f5;
            Xsh[dst + 6] = f6;
            Xsh[dst + 7] = f7;
            float f8;
            float f9;
            float f10;
            float f11;
            k_vload4f(X, src / 4 + 2, f8, f9, f10, f11);
            Xsh[dst + 8] = f8;
            Xsh[dst + 9] = f9;
            Xsh[dst + 10] = f10;
            Xsh[dst + 11] = f11;
            float f12;
            float f13;
            float f14;
            float f15;
            k_vload4f(X, src / 4 + 3, f12, f13, f14, f15);
            Xsh[dst + 12] = f12;
            Xsh[dst + 13] = f13;
            Xsh[dst + 14] = f14;
            Xsh[dst + 15] = f15;
            float f16;
            float f17;
            float f18;
            float f19;
            k_vload4f(X, src / 4 + 4, f16, f17, f18, f19);
            Xsh[dst + 16] = f16;
            Xsh[dst + 17] = f17;
            Xsh[dst + 18] = f18;
            Xsh[dst + 19] = f19;
            float f20;
            float f21;
            float f22;
            float f23;
            k_vload4f(X, src / 4 + 5, f20, f21, f22, f23);
            Xsh[dst + 20] = f20;
            Xsh[dst + 21] = f21;
            Xsh[dst + 22] = f22;
            Xsh[dst + 23] = f23;
            float f24;
            float f25;
            float f26;
            float f27;
            k_vload4f(X, src / 4 + 6, f24, f25, f26, f27);
            Xsh[dst + 24] = f24;
            Xsh[dst + 25] = f25;
            Xsh[dst + 26] = f26;
            Xsh[dst + 27] = f27;
            float f28;
            float f29;
            float f30;
            float f31;
            k_vload4f(X, src / 4 + 7, f28, f29, f30, f31);
            Xsh[dst + 28] = f28;
            Xsh[dst + 29] = f29;
            Xsh[dst + 30] = f30;
            Xsh[dst + 31] = f31;
        }
        BARRIER();
        if (row < ntot) {
            for (int blk = c0 + ln; blk < c1; blk += 16) {
            int base = (wrow * nb + blk) * 34;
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
            if (mid == 0) {
                hb = (int)W1[base] | ((int)W1[base + 1] << 8);
                int v0 = (base + 2) >> 4;
                k_vload4u_a(W1, v0 + 0, v0_0, v0_1, v0_2, v0_3);
                k_vload4u_a(W1, v0 + 1, v1_0, v1_1, v1_2, v1_3);
                k_vload4u_a(W1, v0 + 2, v2_0, v2_1, v2_2, v2_3);
            }
            else if (mid == 1) {
                hb = (int)W2[base] | ((int)W2[base + 1] << 8);
                int v0 = (base + 2) >> 4;
                k_vload4u_a(W2, v0 + 0, v0_0, v0_1, v0_2, v0_3);
                k_vload4u_a(W2, v0 + 1, v1_0, v1_1, v1_2, v1_3);
                k_vload4u_a(W2, v0 + 2, v2_0, v2_1, v2_2, v2_3);
            }
            else {
                hb = (int)W3[base] | ((int)W3[base + 1] << 8);
                int v0 = (base + 2) >> 4;
                k_vload4u_a(W3, v0 + 0, v0_0, v0_1, v0_2, v0_3);
                k_vload4u_a(W3, v0 + 1, v1_0, v1_1, v1_2, v1_3);
                k_vload4u_a(W3, v0 + 2, v2_0, v2_1, v2_2, v2_3);
            }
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
            sq += Xsh[(blk - c0) * 33 + 0] * (float)(((int)((w0 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 1] * (float)(((int)((w0 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 2] * (float)(((int)((w0 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 3] * (float)(((int)((w0 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 4] * (float)(((int)((w1 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 5] * (float)(((int)((w1 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 6] * (float)(((int)((w1 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 7] * (float)(((int)((w1 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 8] * (float)(((int)((w2 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 9] * (float)(((int)((w2 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 10] * (float)(((int)((w2 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 11] * (float)(((int)((w2 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 12] * (float)(((int)((w3 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 13] * (float)(((int)((w3 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 14] * (float)(((int)((w3 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 15] * (float)(((int)((w3 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 16] * (float)(((int)((w4 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 17] * (float)(((int)((w4 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 18] * (float)(((int)((w4 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 19] * (float)(((int)((w4 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 20] * (float)(((int)((w5 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 21] * (float)(((int)((w5 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 22] * (float)(((int)((w5 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 23] * (float)(((int)((w5 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 24] * (float)(((int)((w6 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 25] * (float)(((int)((w6 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 26] * (float)(((int)((w6 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 27] * (float)(((int)((w6 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 28] * (float)(((int)((w7 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 29] * (float)(((int)((w7 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 30] * (float)(((int)((w7 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 31] * (float)(((int)((w7 >> 24) & 255) ^ 128) - 128);
            acc += dw * sq;
            }
        }
        BARRIER();
    }
    part[lid] = acc;
    BARRIER();
    if (ln == 0 && row < ntot) {
        float sum = 0.0f;
        for (int l = 0; l < 16; ++l) sum += part[rg * 16 + l];
        float outv = sum + k_to_float(bias[wrow]);
        if (ep_act == 1 && rs < N1) {
            float vv = outv / (float)ep_div;
            outv = vv / (1.0f + kexp(-vv));
        }
        if (rs < N1) Y1[wrow] = k_from_float(outv);
        else if (rs < n12) Y2[wrow] = k_from_float(outv);
        else Y3[wrow] = k_from_float(outv);
    }
}
)

ACE_KERNEL(ags_linear_q8_0_f32m_l32,
void ags_linear_q8_0_f32m_l32(int N1, int N2, int N3, int K, int ep_act, int ep_div, ACE_T* X, unsigned char* W1, unsigned char* W2, unsigned char* W3, ACE_T* bias, ACE_T* Y1, ACE_T* Y2, ACE_T* Y3) {
    ACE_SHARED(float, Xsh, 2112);
    ACE_SHARED(float, part, 256);
    int lid = LID;
    int bid = GID / BSIZE;
    int nb = K >> 5;
    int n12 = N1 + N2;
    int ntot = n12 + N3;
    int rg = lid / 32;
    int ln = lid - rg * 32;
    int row = bid * 8 + rg;
    int rs = row;
    if (rs >= ntot) rs = ntot - 1;
    int mid = 0;
    int wrow = rs;
    if (rs >= N1) { mid = 1; wrow = rs - N1; }
    if (rs >= n12) { mid = 2; wrow = rs - n12; }
    float acc = 0.0f;
    for (int c0 = 0; c0 < nb; c0 += 64) {
        int c1 = c0 + 64;
        if (c1 > nb) c1 = nb;
        for (int bb = lid; bb < c1 - c0; bb += 256) {
            int src = (c0 + bb) << 5;
            int dst = bb * 33;
            float f0;
            float f1;
            float f2;
            float f3;
            k_vload4f(X, src / 4 + 0, f0, f1, f2, f3);
            Xsh[dst + 0] = f0;
            Xsh[dst + 1] = f1;
            Xsh[dst + 2] = f2;
            Xsh[dst + 3] = f3;
            float f4;
            float f5;
            float f6;
            float f7;
            k_vload4f(X, src / 4 + 1, f4, f5, f6, f7);
            Xsh[dst + 4] = f4;
            Xsh[dst + 5] = f5;
            Xsh[dst + 6] = f6;
            Xsh[dst + 7] = f7;
            float f8;
            float f9;
            float f10;
            float f11;
            k_vload4f(X, src / 4 + 2, f8, f9, f10, f11);
            Xsh[dst + 8] = f8;
            Xsh[dst + 9] = f9;
            Xsh[dst + 10] = f10;
            Xsh[dst + 11] = f11;
            float f12;
            float f13;
            float f14;
            float f15;
            k_vload4f(X, src / 4 + 3, f12, f13, f14, f15);
            Xsh[dst + 12] = f12;
            Xsh[dst + 13] = f13;
            Xsh[dst + 14] = f14;
            Xsh[dst + 15] = f15;
            float f16;
            float f17;
            float f18;
            float f19;
            k_vload4f(X, src / 4 + 4, f16, f17, f18, f19);
            Xsh[dst + 16] = f16;
            Xsh[dst + 17] = f17;
            Xsh[dst + 18] = f18;
            Xsh[dst + 19] = f19;
            float f20;
            float f21;
            float f22;
            float f23;
            k_vload4f(X, src / 4 + 5, f20, f21, f22, f23);
            Xsh[dst + 20] = f20;
            Xsh[dst + 21] = f21;
            Xsh[dst + 22] = f22;
            Xsh[dst + 23] = f23;
            float f24;
            float f25;
            float f26;
            float f27;
            k_vload4f(X, src / 4 + 6, f24, f25, f26, f27);
            Xsh[dst + 24] = f24;
            Xsh[dst + 25] = f25;
            Xsh[dst + 26] = f26;
            Xsh[dst + 27] = f27;
            float f28;
            float f29;
            float f30;
            float f31;
            k_vload4f(X, src / 4 + 7, f28, f29, f30, f31);
            Xsh[dst + 28] = f28;
            Xsh[dst + 29] = f29;
            Xsh[dst + 30] = f30;
            Xsh[dst + 31] = f31;
        }
        BARRIER();
        if (row < ntot) {
            for (int blk = c0 + ln; blk < c1; blk += 32) {
            int base = (wrow * nb + blk) * 34;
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
            if (mid == 0) {
                hb = (int)W1[base] | ((int)W1[base + 1] << 8);
                int v0 = (base + 2) >> 4;
                k_vload4u_a(W1, v0 + 0, v0_0, v0_1, v0_2, v0_3);
                k_vload4u_a(W1, v0 + 1, v1_0, v1_1, v1_2, v1_3);
                k_vload4u_a(W1, v0 + 2, v2_0, v2_1, v2_2, v2_3);
            }
            else if (mid == 1) {
                hb = (int)W2[base] | ((int)W2[base + 1] << 8);
                int v0 = (base + 2) >> 4;
                k_vload4u_a(W2, v0 + 0, v0_0, v0_1, v0_2, v0_3);
                k_vload4u_a(W2, v0 + 1, v1_0, v1_1, v1_2, v1_3);
                k_vload4u_a(W2, v0 + 2, v2_0, v2_1, v2_2, v2_3);
            }
            else {
                hb = (int)W3[base] | ((int)W3[base + 1] << 8);
                int v0 = (base + 2) >> 4;
                k_vload4u_a(W3, v0 + 0, v0_0, v0_1, v0_2, v0_3);
                k_vload4u_a(W3, v0 + 1, v1_0, v1_1, v1_2, v1_3);
                k_vload4u_a(W3, v0 + 2, v2_0, v2_1, v2_2, v2_3);
            }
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
            sq += Xsh[(blk - c0) * 33 + 0] * (float)(((int)((w0 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 1] * (float)(((int)((w0 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 2] * (float)(((int)((w0 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 3] * (float)(((int)((w0 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 4] * (float)(((int)((w1 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 5] * (float)(((int)((w1 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 6] * (float)(((int)((w1 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 7] * (float)(((int)((w1 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 8] * (float)(((int)((w2 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 9] * (float)(((int)((w2 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 10] * (float)(((int)((w2 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 11] * (float)(((int)((w2 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 12] * (float)(((int)((w3 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 13] * (float)(((int)((w3 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 14] * (float)(((int)((w3 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 15] * (float)(((int)((w3 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 16] * (float)(((int)((w4 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 17] * (float)(((int)((w4 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 18] * (float)(((int)((w4 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 19] * (float)(((int)((w4 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 20] * (float)(((int)((w5 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 21] * (float)(((int)((w5 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 22] * (float)(((int)((w5 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 23] * (float)(((int)((w5 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 24] * (float)(((int)((w6 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 25] * (float)(((int)((w6 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 26] * (float)(((int)((w6 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 27] * (float)(((int)((w6 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 28] * (float)(((int)((w7 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 29] * (float)(((int)((w7 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 30] * (float)(((int)((w7 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 31] * (float)(((int)((w7 >> 24) & 255) ^ 128) - 128);
            acc += dw * sq;
            }
        }
        BARRIER();
    }
    part[lid] = acc;
    BARRIER();
    if (ln == 0 && row < ntot) {
        float sum = 0.0f;
        for (int l = 0; l < 32; ++l) sum += part[rg * 32 + l];
        float outv = sum + k_to_float(bias[wrow]);
        if (ep_act == 1 && rs < N1) {
            float vv = outv / (float)ep_div;
            outv = vv / (1.0f + kexp(-vv));
        }
        if (rs < N1) Y1[wrow] = k_from_float(outv);
        else if (rs < n12) Y2[wrow] = k_from_float(outv);
        else Y3[wrow] = k_from_float(outv);
    }
}
)

ACE_KERNEL(ags_linear_q8_0_f32m_l64,
void ags_linear_q8_0_f32m_l64(int N1, int N2, int N3, int K, int ep_act, int ep_div, ACE_T* X, unsigned char* W1, unsigned char* W2, unsigned char* W3, ACE_T* bias, ACE_T* Y1, ACE_T* Y2, ACE_T* Y3) {
    ACE_SHARED(float, Xsh, 2112);
    ACE_SHARED(float, part, 256);
    int lid = LID;
    int bid = GID / BSIZE;
    int nb = K >> 5;
    int n12 = N1 + N2;
    int ntot = n12 + N3;
    int rg = lid / 64;
    int ln = lid - rg * 64;
    int row = bid * 4 + rg;
    int rs = row;
    if (rs >= ntot) rs = ntot - 1;
    int mid = 0;
    int wrow = rs;
    if (rs >= N1) { mid = 1; wrow = rs - N1; }
    if (rs >= n12) { mid = 2; wrow = rs - n12; }
    float acc = 0.0f;
    for (int c0 = 0; c0 < nb; c0 += 64) {
        int c1 = c0 + 64;
        if (c1 > nb) c1 = nb;
        for (int bb = lid; bb < c1 - c0; bb += 256) {
            int src = (c0 + bb) << 5;
            int dst = bb * 33;
            float f0;
            float f1;
            float f2;
            float f3;
            k_vload4f(X, src / 4 + 0, f0, f1, f2, f3);
            Xsh[dst + 0] = f0;
            Xsh[dst + 1] = f1;
            Xsh[dst + 2] = f2;
            Xsh[dst + 3] = f3;
            float f4;
            float f5;
            float f6;
            float f7;
            k_vload4f(X, src / 4 + 1, f4, f5, f6, f7);
            Xsh[dst + 4] = f4;
            Xsh[dst + 5] = f5;
            Xsh[dst + 6] = f6;
            Xsh[dst + 7] = f7;
            float f8;
            float f9;
            float f10;
            float f11;
            k_vload4f(X, src / 4 + 2, f8, f9, f10, f11);
            Xsh[dst + 8] = f8;
            Xsh[dst + 9] = f9;
            Xsh[dst + 10] = f10;
            Xsh[dst + 11] = f11;
            float f12;
            float f13;
            float f14;
            float f15;
            k_vload4f(X, src / 4 + 3, f12, f13, f14, f15);
            Xsh[dst + 12] = f12;
            Xsh[dst + 13] = f13;
            Xsh[dst + 14] = f14;
            Xsh[dst + 15] = f15;
            float f16;
            float f17;
            float f18;
            float f19;
            k_vload4f(X, src / 4 + 4, f16, f17, f18, f19);
            Xsh[dst + 16] = f16;
            Xsh[dst + 17] = f17;
            Xsh[dst + 18] = f18;
            Xsh[dst + 19] = f19;
            float f20;
            float f21;
            float f22;
            float f23;
            k_vload4f(X, src / 4 + 5, f20, f21, f22, f23);
            Xsh[dst + 20] = f20;
            Xsh[dst + 21] = f21;
            Xsh[dst + 22] = f22;
            Xsh[dst + 23] = f23;
            float f24;
            float f25;
            float f26;
            float f27;
            k_vload4f(X, src / 4 + 6, f24, f25, f26, f27);
            Xsh[dst + 24] = f24;
            Xsh[dst + 25] = f25;
            Xsh[dst + 26] = f26;
            Xsh[dst + 27] = f27;
            float f28;
            float f29;
            float f30;
            float f31;
            k_vload4f(X, src / 4 + 7, f28, f29, f30, f31);
            Xsh[dst + 28] = f28;
            Xsh[dst + 29] = f29;
            Xsh[dst + 30] = f30;
            Xsh[dst + 31] = f31;
        }
        BARRIER();
        if (row < ntot) {
            for (int blk = c0 + ln; blk < c1; blk += 64) {
            int base = (wrow * nb + blk) * 34;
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
            if (mid == 0) {
                hb = (int)W1[base] | ((int)W1[base + 1] << 8);
                int v0 = (base + 2) >> 4;
                k_vload4u_a(W1, v0 + 0, v0_0, v0_1, v0_2, v0_3);
                k_vload4u_a(W1, v0 + 1, v1_0, v1_1, v1_2, v1_3);
                k_vload4u_a(W1, v0 + 2, v2_0, v2_1, v2_2, v2_3);
            }
            else if (mid == 1) {
                hb = (int)W2[base] | ((int)W2[base + 1] << 8);
                int v0 = (base + 2) >> 4;
                k_vload4u_a(W2, v0 + 0, v0_0, v0_1, v0_2, v0_3);
                k_vload4u_a(W2, v0 + 1, v1_0, v1_1, v1_2, v1_3);
                k_vload4u_a(W2, v0 + 2, v2_0, v2_1, v2_2, v2_3);
            }
            else {
                hb = (int)W3[base] | ((int)W3[base + 1] << 8);
                int v0 = (base + 2) >> 4;
                k_vload4u_a(W3, v0 + 0, v0_0, v0_1, v0_2, v0_3);
                k_vload4u_a(W3, v0 + 1, v1_0, v1_1, v1_2, v1_3);
                k_vload4u_a(W3, v0 + 2, v2_0, v2_1, v2_2, v2_3);
            }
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
            sq += Xsh[(blk - c0) * 33 + 0] * (float)(((int)((w0 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 1] * (float)(((int)((w0 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 2] * (float)(((int)((w0 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 3] * (float)(((int)((w0 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 4] * (float)(((int)((w1 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 5] * (float)(((int)((w1 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 6] * (float)(((int)((w1 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 7] * (float)(((int)((w1 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 8] * (float)(((int)((w2 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 9] * (float)(((int)((w2 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 10] * (float)(((int)((w2 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 11] * (float)(((int)((w2 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 12] * (float)(((int)((w3 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 13] * (float)(((int)((w3 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 14] * (float)(((int)((w3 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 15] * (float)(((int)((w3 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 16] * (float)(((int)((w4 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 17] * (float)(((int)((w4 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 18] * (float)(((int)((w4 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 19] * (float)(((int)((w4 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 20] * (float)(((int)((w5 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 21] * (float)(((int)((w5 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 22] * (float)(((int)((w5 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 23] * (float)(((int)((w5 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 24] * (float)(((int)((w6 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 25] * (float)(((int)((w6 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 26] * (float)(((int)((w6 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 27] * (float)(((int)((w6 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 28] * (float)(((int)((w7 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 29] * (float)(((int)((w7 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 30] * (float)(((int)((w7 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 31] * (float)(((int)((w7 >> 24) & 255) ^ 128) - 128);
            acc += dw * sq;
            }
        }
        BARRIER();
    }
    part[lid] = acc;
    BARRIER();
    if (ln == 0 && row < ntot) {
        float sum = 0.0f;
        for (int l = 0; l < 64; ++l) sum += part[rg * 64 + l];
        float outv = sum + k_to_float(bias[wrow]);
        if (ep_act == 1 && rs < N1) {
            float vv = outv / (float)ep_div;
            outv = vv / (1.0f + kexp(-vv));
        }
        if (rs < N1) Y1[wrow] = k_from_float(outv);
        else if (rs < n12) Y2[wrow] = k_from_float(outv);
        else Y3[wrow] = k_from_float(outv);
    }
}
)

ACE_KERNEL(ags_q8_f32m_swiglu,
void ags_q8_f32m_swiglu(int N, int K, ACE_T* X, unsigned char* W1, unsigned char* W2, ACE_T* bias, ACE_T* Y) {
    ACE_SHARED(float, Xsh, 2112);
    ACE_SHARED(float, part, 256);
    ACE_SHARED(float, sred, 16);
    int lid = LID;
    int bid = GID / BSIZE;
    int nb = K >> 5;
    int rg = lid >> 4;
    int ln = lid & 15;
    int rloc = rg & 7;
    int row = bid * 8 + rloc;
    int rs = row;
    if (rs >= N) rs = N - 1;
    int is_up = rg >> 3;
    float acc = 0.0f;
    for (int c0 = 0; c0 < nb; c0 += 64) {
        int c1 = c0 + 64;
        if (c1 > nb) c1 = nb;
        for (int bb = lid; bb < c1 - c0; bb += 256) {
            int src = (c0 + bb) << 5;
            int dst = bb * 33;
            float f0;
            float f1;
            float f2;
            float f3;
            k_vload4f(X, src / 4 + 0, f0, f1, f2, f3);
            Xsh[dst + 0] = f0;
            Xsh[dst + 1] = f1;
            Xsh[dst + 2] = f2;
            Xsh[dst + 3] = f3;
            float f4;
            float f5;
            float f6;
            float f7;
            k_vload4f(X, src / 4 + 1, f4, f5, f6, f7);
            Xsh[dst + 4] = f4;
            Xsh[dst + 5] = f5;
            Xsh[dst + 6] = f6;
            Xsh[dst + 7] = f7;
            float f8;
            float f9;
            float f10;
            float f11;
            k_vload4f(X, src / 4 + 2, f8, f9, f10, f11);
            Xsh[dst + 8] = f8;
            Xsh[dst + 9] = f9;
            Xsh[dst + 10] = f10;
            Xsh[dst + 11] = f11;
            float f12;
            float f13;
            float f14;
            float f15;
            k_vload4f(X, src / 4 + 3, f12, f13, f14, f15);
            Xsh[dst + 12] = f12;
            Xsh[dst + 13] = f13;
            Xsh[dst + 14] = f14;
            Xsh[dst + 15] = f15;
            float f16;
            float f17;
            float f18;
            float f19;
            k_vload4f(X, src / 4 + 4, f16, f17, f18, f19);
            Xsh[dst + 16] = f16;
            Xsh[dst + 17] = f17;
            Xsh[dst + 18] = f18;
            Xsh[dst + 19] = f19;
            float f20;
            float f21;
            float f22;
            float f23;
            k_vload4f(X, src / 4 + 5, f20, f21, f22, f23);
            Xsh[dst + 20] = f20;
            Xsh[dst + 21] = f21;
            Xsh[dst + 22] = f22;
            Xsh[dst + 23] = f23;
            float f24;
            float f25;
            float f26;
            float f27;
            k_vload4f(X, src / 4 + 6, f24, f25, f26, f27);
            Xsh[dst + 24] = f24;
            Xsh[dst + 25] = f25;
            Xsh[dst + 26] = f26;
            Xsh[dst + 27] = f27;
            float f28;
            float f29;
            float f30;
            float f31;
            k_vload4f(X, src / 4 + 7, f28, f29, f30, f31);
            Xsh[dst + 28] = f28;
            Xsh[dst + 29] = f29;
            Xsh[dst + 30] = f30;
            Xsh[dst + 31] = f31;
        }
        BARRIER();
        for (int blk = c0 + ln; blk < c1; blk += 16) {
            int base = (rs * nb + blk) * 34;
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
            if (is_up == 0) {
                hb = (int)W1[base] | ((int)W1[base + 1] << 8);
                int v0 = (base + 2) >> 4;
                k_vload4u_a(W1, v0 + 0, v0_0, v0_1, v0_2, v0_3);
                k_vload4u_a(W1, v0 + 1, v1_0, v1_1, v1_2, v1_3);
                k_vload4u_a(W1, v0 + 2, v2_0, v2_1, v2_2, v2_3);
            } else {
                hb = (int)W2[base] | ((int)W2[base + 1] << 8);
                int v0 = (base + 2) >> 4;
                k_vload4u_a(W2, v0 + 0, v0_0, v0_1, v0_2, v0_3);
                k_vload4u_a(W2, v0 + 1, v1_0, v1_1, v1_2, v1_3);
                k_vload4u_a(W2, v0 + 2, v2_0, v2_1, v2_2, v2_3);
            }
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
            sq += Xsh[(blk - c0) * 33 + 0] * (float)(((int)((w0 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 1] * (float)(((int)((w0 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 2] * (float)(((int)((w0 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 3] * (float)(((int)((w0 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 4] * (float)(((int)((w1 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 5] * (float)(((int)((w1 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 6] * (float)(((int)((w1 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 7] * (float)(((int)((w1 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 8] * (float)(((int)((w2 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 9] * (float)(((int)((w2 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 10] * (float)(((int)((w2 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 11] * (float)(((int)((w2 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 12] * (float)(((int)((w3 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 13] * (float)(((int)((w3 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 14] * (float)(((int)((w3 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 15] * (float)(((int)((w3 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 16] * (float)(((int)((w4 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 17] * (float)(((int)((w4 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 18] * (float)(((int)((w4 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 19] * (float)(((int)((w4 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 20] * (float)(((int)((w5 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 21] * (float)(((int)((w5 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 22] * (float)(((int)((w5 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 23] * (float)(((int)((w5 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 24] * (float)(((int)((w6 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 25] * (float)(((int)((w6 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 26] * (float)(((int)((w6 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 27] * (float)(((int)((w6 >> 24) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 28] * (float)(((int)((w7 >> 0) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 29] * (float)(((int)((w7 >> 8) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 30] * (float)(((int)((w7 >> 16) & 255) ^ 128) - 128);
            sq += Xsh[(blk - c0) * 33 + 31] * (float)(((int)((w7 >> 24) & 255) ^ 128) - 128);
            acc += dw * sq;
        }
        BARRIER();
    }
    part[lid] = acc;
    BARRIER();
    if (ln == 0) {
        float s = 0.0f;
        for (int i = 0; i < 16; ++i) s += part[rg * 16 + i];
        sred[rg] = s;
    }
    BARRIER();
    if (lid < 8) {
        int n = bid * 8 + lid;
        float g = sred[lid] + k_to_float(bias[n]);
        float u = sred[8 + lid] + k_to_float(bias[n]);
        Y[n] = k_from_float((g / (1.0f + kexp(-g))) * u);
    }
}
)

ACE_KERNEL(ags_linear_bf16_vec,
void ags_linear_bf16_vec(int N1, int N2, int K, ACE_T* X, unsigned char* W1, unsigned char* W2, ACE_T* bias, ACE_T* Y1, ACE_T* Y2) {
    ACE_SHARED(float, Xsh, 2112);
    ACE_SHARED(float, part, 256);
    int lid = LID;
    int bid = GID / BSIZE;
    int nb = K >> 5;
    int ntot = N1 + N2;
    int rg = lid / 32;
    int ln = lid - rg * 32;
    int row = bid * 8 + rg;
    int rs = row;
    if (rs >= ntot) rs = ntot - 1;
    int wrow = rs;
    if (rs >= N1) wrow = rs - N1;
    float acc = 0.0f;
    for (int c0 = 0; c0 < nb; c0 += 64) {
        int c1 = c0 + 64;
        if (c1 > nb) c1 = nb;
        for (int bb = lid; bb < c1 - c0; bb += 256) {
            int src = (c0 + bb) << 5;
            int dst = bb * 33;
            float f0;
            float f1;
            float f2;
            float f3;
            k_vload4f(X, src / 4 + 0, f0, f1, f2, f3);
            Xsh[dst + 0] = f0;
            Xsh[dst + 1] = f1;
            Xsh[dst + 2] = f2;
            Xsh[dst + 3] = f3;
            float f4;
            float f5;
            float f6;
            float f7;
            k_vload4f(X, src / 4 + 1, f4, f5, f6, f7);
            Xsh[dst + 4] = f4;
            Xsh[dst + 5] = f5;
            Xsh[dst + 6] = f6;
            Xsh[dst + 7] = f7;
            float f8;
            float f9;
            float f10;
            float f11;
            k_vload4f(X, src / 4 + 2, f8, f9, f10, f11);
            Xsh[dst + 8] = f8;
            Xsh[dst + 9] = f9;
            Xsh[dst + 10] = f10;
            Xsh[dst + 11] = f11;
            float f12;
            float f13;
            float f14;
            float f15;
            k_vload4f(X, src / 4 + 3, f12, f13, f14, f15);
            Xsh[dst + 12] = f12;
            Xsh[dst + 13] = f13;
            Xsh[dst + 14] = f14;
            Xsh[dst + 15] = f15;
            float f16;
            float f17;
            float f18;
            float f19;
            k_vload4f(X, src / 4 + 4, f16, f17, f18, f19);
            Xsh[dst + 16] = f16;
            Xsh[dst + 17] = f17;
            Xsh[dst + 18] = f18;
            Xsh[dst + 19] = f19;
            float f20;
            float f21;
            float f22;
            float f23;
            k_vload4f(X, src / 4 + 5, f20, f21, f22, f23);
            Xsh[dst + 20] = f20;
            Xsh[dst + 21] = f21;
            Xsh[dst + 22] = f22;
            Xsh[dst + 23] = f23;
            float f24;
            float f25;
            float f26;
            float f27;
            k_vload4f(X, src / 4 + 6, f24, f25, f26, f27);
            Xsh[dst + 24] = f24;
            Xsh[dst + 25] = f25;
            Xsh[dst + 26] = f26;
            Xsh[dst + 27] = f27;
            float f28;
            float f29;
            float f30;
            float f31;
            k_vload4f(X, src / 4 + 7, f28, f29, f30, f31);
            Xsh[dst + 28] = f28;
            Xsh[dst + 29] = f29;
            Xsh[dst + 30] = f30;
            Xsh[dst + 31] = f31;
        }
        BARRIER();
        if (row < ntot) {
            for (int blk = c0 + ln; blk < c1; blk += 32) {
                int base = (wrow * nb + blk) * 64;
                unsigned int u0 = 0;
                unsigned int u1 = 0;
                unsigned int u2 = 0;
                unsigned int u3 = 0;
                unsigned int u4 = 0;
                unsigned int u5 = 0;
                unsigned int u6 = 0;
                unsigned int u7 = 0;
                unsigned int u8 = 0;
                unsigned int u9 = 0;
                unsigned int u10 = 0;
                unsigned int u11 = 0;
                unsigned int u12 = 0;
                unsigned int u13 = 0;
                unsigned int u14 = 0;
                unsigned int u15 = 0;
                if (rs < N1) {
                    k_vload4u_a(W1, (base >> 4) + 0, u0, u1, u2, u3);
                    k_vload4u_a(W1, (base >> 4) + 1, u4, u5, u6, u7);
                    k_vload4u_a(W1, (base >> 4) + 2, u8, u9, u10, u11);
                    k_vload4u_a(W1, (base >> 4) + 3, u12, u13, u14, u15);
                }
                else {
                    k_vload4u_a(W2, (base >> 4) + 0, u0, u1, u2, u3);
                    k_vload4u_a(W2, (base >> 4) + 1, u4, u5, u6, u7);
                    k_vload4u_a(W2, (base >> 4) + 2, u8, u9, u10, u11);
                    k_vload4u_a(W2, (base >> 4) + 3, u12, u13, u14, u15);
                }
                float sq = 0.0f;
                sq += Xsh[(blk - c0) * 33 + 0] * k_bf16_to_f32((unsigned short)(u0 & 65535u)) + Xsh[(blk - c0) * 33 + 1] * k_bf16_to_f32((unsigned short)(u0 >> 16));
                sq += Xsh[(blk - c0) * 33 + 2] * k_bf16_to_f32((unsigned short)(u1 & 65535u)) + Xsh[(blk - c0) * 33 + 3] * k_bf16_to_f32((unsigned short)(u1 >> 16));
                sq += Xsh[(blk - c0) * 33 + 4] * k_bf16_to_f32((unsigned short)(u2 & 65535u)) + Xsh[(blk - c0) * 33 + 5] * k_bf16_to_f32((unsigned short)(u2 >> 16));
                sq += Xsh[(blk - c0) * 33 + 6] * k_bf16_to_f32((unsigned short)(u3 & 65535u)) + Xsh[(blk - c0) * 33 + 7] * k_bf16_to_f32((unsigned short)(u3 >> 16));
                sq += Xsh[(blk - c0) * 33 + 8] * k_bf16_to_f32((unsigned short)(u4 & 65535u)) + Xsh[(blk - c0) * 33 + 9] * k_bf16_to_f32((unsigned short)(u4 >> 16));
                sq += Xsh[(blk - c0) * 33 + 10] * k_bf16_to_f32((unsigned short)(u5 & 65535u)) + Xsh[(blk - c0) * 33 + 11] * k_bf16_to_f32((unsigned short)(u5 >> 16));
                sq += Xsh[(blk - c0) * 33 + 12] * k_bf16_to_f32((unsigned short)(u6 & 65535u)) + Xsh[(blk - c0) * 33 + 13] * k_bf16_to_f32((unsigned short)(u6 >> 16));
                sq += Xsh[(blk - c0) * 33 + 14] * k_bf16_to_f32((unsigned short)(u7 & 65535u)) + Xsh[(blk - c0) * 33 + 15] * k_bf16_to_f32((unsigned short)(u7 >> 16));
                sq += Xsh[(blk - c0) * 33 + 16] * k_bf16_to_f32((unsigned short)(u8 & 65535u)) + Xsh[(blk - c0) * 33 + 17] * k_bf16_to_f32((unsigned short)(u8 >> 16));
                sq += Xsh[(blk - c0) * 33 + 18] * k_bf16_to_f32((unsigned short)(u9 & 65535u)) + Xsh[(blk - c0) * 33 + 19] * k_bf16_to_f32((unsigned short)(u9 >> 16));
                sq += Xsh[(blk - c0) * 33 + 20] * k_bf16_to_f32((unsigned short)(u10 & 65535u)) + Xsh[(blk - c0) * 33 + 21] * k_bf16_to_f32((unsigned short)(u10 >> 16));
                sq += Xsh[(blk - c0) * 33 + 22] * k_bf16_to_f32((unsigned short)(u11 & 65535u)) + Xsh[(blk - c0) * 33 + 23] * k_bf16_to_f32((unsigned short)(u11 >> 16));
                sq += Xsh[(blk - c0) * 33 + 24] * k_bf16_to_f32((unsigned short)(u12 & 65535u)) + Xsh[(blk - c0) * 33 + 25] * k_bf16_to_f32((unsigned short)(u12 >> 16));
                sq += Xsh[(blk - c0) * 33 + 26] * k_bf16_to_f32((unsigned short)(u13 & 65535u)) + Xsh[(blk - c0) * 33 + 27] * k_bf16_to_f32((unsigned short)(u13 >> 16));
                sq += Xsh[(blk - c0) * 33 + 28] * k_bf16_to_f32((unsigned short)(u14 & 65535u)) + Xsh[(blk - c0) * 33 + 29] * k_bf16_to_f32((unsigned short)(u14 >> 16));
                sq += Xsh[(blk - c0) * 33 + 30] * k_bf16_to_f32((unsigned short)(u15 & 65535u)) + Xsh[(blk - c0) * 33 + 31] * k_bf16_to_f32((unsigned short)(u15 >> 16));
                acc += sq;
            }
        }
        BARRIER();
    }
    part[lid] = acc;
    BARRIER();
    if (ln == 0 && row < ntot) {
        float s = 0.0f;
        for (int i = 0; i < 32; ++i) s += part[rg * 32 + i];
        float outv = s + k_to_float(bias[wrow]);
        if (rs < N1) Y1[wrow] = k_from_float(outv);
        else Y2[wrow] = k_from_float(outv);
    }
}
)

#ifndef AGSERVE_KERNELS_ONLY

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
            // Preserve the original small-batch scratch cap so the larger
            // shared buffer used by the prefill split-K paths does not change
            // decode split counts.
            int64_t small_cap = args->scratch_elems < 16384 ? args->scratch_elems : 16384;
            int64_t max_by_scratch = small_cap / std::max<int64_t>(1, mn);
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
            if (M == 1 && K <= 8192 && (K % 4) == 0) {
                static const bool no_f32_vec1 = std::getenv("Q4_F32_NO_VEC1") != nullptr;
                if (!no_f32_vec1) {
                    int N1v = N;
                    int N2v = 0;
                    ace_buffer_t w2v = w;
                    ace_buffer_t y2v = y;
                    if (args->n2 > 0 && args->weight2 && args->y2) {
                        N2v = static_cast<int>(args->n2);
                        w2v = AceBuffer(args->weight2);
                        y2v = AceBuffer(args->y2);
                    }
                    void* vargs[] = {&N1v, &N2v, &K, x, w, w2v, bias, y, y2v};
                    int vsizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0};
                    err = LaunchKernelAsync(dev, call.stream, _ace_get_ags_linear_f32_vec1(),
                                            ACE_DTYPE_FLOAT32,
                                            static_cast<size_t>(N1v + N2v) * 256, 256,
                                            vargs, vsizes, 9);
                    return CheckAce(err, "f32 vec1 launch");
                }
            }
            if (M == 1 && K <= 8192) {
                int R = 1;
                int lanes = 256;
                if (N >= 64) { R = 4; lanes = 64; }
                else if (N >= 16) { R = 2; lanes = 128; }
                void* margs[] = {&N, &K, &R, &lanes, x, w, bias, y};
                int msizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0};
                err = LaunchKernelAsync(dev, call.stream, _ace_get_ags_linear_f32_merged(),
                                        ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>((N + R - 1) / R) * R * (256 / R), 256,
                                        margs, msizes, 8);
                return CheckAce(err, "f32 merged launch");
            }
            if (M > 1 && N <= 4 && (K % 4) == 0) {
                void* nargs[] = {&M, &N, &K, x, w, bias, y};
                int nsizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0};
                err = LaunchKernelAsync(dev, call.stream, _ace_get_ags_linear_f32_narrow(),
                                        ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(M) * N * 128, 128,
                                        nargs, nsizes, 7);
                return CheckAce(err, "f32 narrow launch");
            }
            if (M > 1 && (K % 4) == 0) {
                int Mt = 64;
                int R = 64;
                int nblk = (N + R - 1) / R;
                int mblk = (M + Mt - 1) / Mt;
                int ctas = nblk * mblk;
                int sp = 1;
                ace_device_props_t f32props = agserve::modules::DeviceProps(dev);
                if (f32props.type != ACE_DEVICE_CPU && f32props.compute_units > 0 &&
                    (N % 4) == 0 && ctas < f32props.compute_units * 2) {
                    long long target = static_cast<long long>(f32props.compute_units) * 8;
                    while (sp < 16 && static_cast<long long>(ctas) * sp < target) {
                        int nsp = sp * 2;
                        if ((K % (32 * nsp)) != 0) break;
                        if (mn * nsp > args->scratch_elems) break;
                        sp = nsp;
                    }
                }
                if (sp > 1) {
                    void* sargs[] = {&M, &N, &K, &sp, x, w, scratch};
                    int ssizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                                    0, 0, 0};
                    err = LaunchKernelAsync(dev, call.stream,
                                            _ace_get_ags_linear_f32_tiled_ks(),
                                            ACE_DTYPE_FLOAT32,
                                            static_cast<size_t>(ctas) * sp * 256, 256,
                                            sargs, ssizes, 7);
                    if (err == ACE_OK) {
                        void* rargs[] = {&M, &N, &sp, scratch, bias, y};
                        int rsizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0};
                        err = LaunchKernelAsync(dev, call.stream,
                                                _ace_get_ags_linear_reduce_plane4(),
                                                ACE_DTYPE_FLOAT32,
                                                static_cast<size_t>(mn >> 2), 256, rargs,
                                                rsizes, 6);
                    }
                    return CheckAce(err, "f32 tiled splitk launch");
                }
                void* targs[] = {&M, &N, &K, &Mt, &R, x, w, bias, y};
                int tsizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                                0, 0, 0, 0};
                err = LaunchKernelAsync(dev, call.stream, _ace_get_ags_linear_f32_tiled(),
                                        ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(nblk) * mblk * 256, 256,
                                        targs, tsizes, 9);
                return CheckAce(err, "f32 tiled launch");
            }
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
            if (fmt == 8 && args->m == 1 && K >= 32 && (K % 32) == 0 &&
                std::getenv("Q4_BF16_NO_VEC1") == nullptr &&
                (args->n2 == 0 || (args->weight2 && args->y2)) && args->n3 == 0) {
                int N1b = N;
                int N2b = (args->n2 > 0) ? static_cast<int>(args->n2) : 0;
                ace_buffer_t w2b = w;
                ace_buffer_t y2b = y;
                if (N2b > 0) {
                    w2b = AceBuffer(args->weight2);
                    y2b = AceBuffer(args->y2);
                }
                int ntotb = N1b + N2b;
                int Rb = 8;
                int nbb = (ntotb + Rb - 1) / Rb;
                void* bargs[] = {&N1b, &N2b, &K, x, w, w2b, bias, y, y2b};
                int bsizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0};
                err = LaunchKernelAsync(dev, call.stream, _ace_get_ags_linear_bf16_vec(),
                                        ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(nbb) * 256, 256, bargs, bsizes, 9);
                return CheckAce(err, "bf16 vec launch");
            }
            if (fmt == 8 && args->m > 1 && (K % 8) == 0) {
                if ((K % 32) == 0 && M >= 32) {
                    int nblk = (N + 63) / 64;
                    int mblk = (M + 63) / 64;
                    void* targs[] = {&M, &N, &K, x, w, bias, y};
                    int tsizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0};
                    err = LaunchKernelAsync(dev, call.stream, _ace_get_ags_linear_bf16_mm(),
                                            ACE_DTYPE_FLOAT32,
                                            static_cast<size_t>(nblk) * mblk * 256, 256,
                                            targs, tsizes, 7);
                    return CheckAce(err, "bf16 mm launch");
                }
                int Mt = 16;
                int R = 16;
                int nblk = (N + R - 1) / R;
                int mblk = (M + Mt - 1) / Mt;
                void* targs[] = {&M, &N, &K, &Mt, &R, x, w, bias, y};
                int tsizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                                0, 0, 0, 0};
                err = LaunchKernelAsync(dev, call.stream, _ace_get_ags_linear_bf16_tiled(),
                                        ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(nblk) * mblk * 256, 256,
                                        targs, tsizes, 9);
                return CheckAce(err, "bf16 tiled launch");
            }
            // Keep small batches (<= 8 concurrent decode tokens) on the exact
            // FP32 path so batched decode stays bit-consistent with single-token
            // decode; prefill chunks (M >= 16) use the int8 dp4a path.
            if (fmt == 0 && M >= 16 && N >= 1 && K <= 8192 && (K % 256) == 0 &&
                args->xq && args->xs && args->xsum) {
                // Int8 dp4a prefill path: quantize activations once per GEMM,
                // then reuse each decoded Q8_0 weight row across 8 tokens.
                ace_buffer_t xq = AceBuffer(args->xq);
                ace_buffer_t xs = AceBuffer(args->xs);
                ace_buffer_t xsum = AceBuffer(args->xsum);
                if (args->xq_reuse == 0) {
                    void* qargs[] = {&M, &K, x, xq, xs, xsum};
                    int qsizes[] = {sizeof(int), sizeof(int), 0, 0, 0, 0};
                    err = LaunchKernelAsync(dev, call.stream, _ace_get_ags_quant_act_i8(),
                                            ACE_DTYPE_FLOAT32,
                                            static_cast<size_t>(M) * (K >> 5), 256,
                                            qargs, qsizes, 6);
                    if (err != ACE_OK) return CheckAce(err, "quant act launch");
                }
                // Shared-memory tiled path (64-token x 32-row blocks, 256
                // threads): decode each Q8_0 weight row once per 64 tokens
                // and stage the activation tile once per N=32 tile. It beats
                // the 8-token dp4a kernel from M=64 upward for every N>=32
                // (including small K and N=64/128); keep N<32 on the old
                // path where a 32-row tile would mostly be masked.
                static const bool no_t5 = std::getenv("Q4_T4_NO_T5") != nullptr;
                if (M >= 64 && N >= 256 && !no_t5) {
                    int ntiles = (N + 63) / 64;
                    int mtiles = (M + 63) / 64;
                    int ctas = ntiles * mtiles;
                    int sp = 1;
                    ace_device_props_t props = agserve::modules::DeviceProps(dev);
                    if (props.type != ACE_DEVICE_CPU && props.compute_units > 0 &&
                        ctas < props.compute_units * 2) {
                        long long target = static_cast<long long>(props.compute_units) * 4;
                        while (sp < 8 && static_cast<long long>(ctas) * sp < target) {
                            int nsp = sp * 2;
                            if ((K % (128 * nsp)) != 0) break;
                            if (mn * nsp > args->scratch_elems) break;
                            sp = nsp;
                        }
                    }
                    if (sp > 1) {
                        void* sargs[] = {&M, &N, &K, xq, xs, w, scratch, &sp};
                        int ssizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0,
                                        sizeof(int)};
                        err = LaunchKernelAsync(dev, call.stream,
                                                _ace_get_ags_linear_q8_0_dp4a_tiled5_ks(),
                                                ACE_DTYPE_FLOAT32,
                                                static_cast<size_t>(ctas) * sp * 256, 256,
                                                sargs, ssizes, 8);
                        if (err == ACE_OK) {
                            void* rargs[] = {&M, &N, &sp, scratch, bias, y};
                            int rsizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0};
                            if ((N % 4) == 0) {
                                err = LaunchKernelAsync(dev, call.stream,
                                                        _ace_get_ags_linear_reduce_plane4(),
                                                        ACE_DTYPE_FLOAT32,
                                                        static_cast<size_t>(mn >> 2), 256,
                                                        rargs, rsizes, 6);
                            } else {
                                err = LaunchKernelAsync(dev, call.stream,
                                                        _ace_get_ags_linear_reduce_plane(),
                                                        ACE_DTYPE_FLOAT32,
                                                        static_cast<size_t>(mn), 256, rargs,
                                                        rsizes, 6);
                            }
                        }
                        return CheckAce(err, "gemm dp4a tiled5 splitk launch");
                    }
                    void* targs[] = {&M, &N, &K, xq, xs, w, bias, y};
                    int tsizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0};
                    err = LaunchKernelAsync(dev, call.stream,
                                            _ace_get_ags_linear_q8_0_dp4a_tiled5(),
                                            ACE_DTYPE_FLOAT32,
                                            static_cast<size_t>(ntiles) * mtiles * 256, 256,
                                            targs, tsizes, 8);
                    return CheckAce(err, "gemm dp4a tiled5 launch");
                }
                if (M >= 64 && N >= 32) {
                    int ntiles = (N + 31) / 32;
                    int mtiles = (M + 63) / 64;
                    void* targs[] = {&M, &N, &K, xq, xs, w, bias, y};
                    int tsizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0};
                    err = LaunchKernelAsync(dev, call.stream,
                                            _ace_get_ags_linear_q8_0_dp4a_tiled4(),
                                            ACE_DTYPE_FLOAT32,
                                            static_cast<size_t>(ntiles) * mtiles * 256, 256,
                                            targs, tsizes, 8);
                    return CheckAce(err, "gemm dp4a tiled launch");
                }
                int lanes = ags_q8_dp4a_lanes(N, K);
                int rows_per_block = (256 / lanes) * 2;
                int nblk = (N + rows_per_block - 1) / rows_per_block;
                int mblk = (M + 7) / 8;
                void* dargs[] = {&M, &N, &K, &lanes, xq, xs, w, bias, y};
                int dsizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                                0, 0, 0, 0, 0};
                err = LaunchKernelAsync(dev, call.stream, _ace_get_ags_linear_q8_0_dp4a(),
                                        ACE_DTYPE_FLOAT32,
                                        static_cast<size_t>(nblk) * mblk * 256, 256,
                                        dargs, dsizes, 9);
                return CheckAce(err, "gemm dp4a launch");
            }
            if (fmt == 0 && args->m > 1 && (K % 32) == 0 && (K % 256) == 0) {
                if (N >= 256) {
                    // v2 batched kernel: 8-token x 2-row register tiling.
                    int nblk = (N + 63) / 64;
                    int mblk = (M + 7) / 8;
                    void* targs[] = {&M, &N, &K, x, w, bias, y};
                    int tsizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0};
                    err = LaunchKernelAsync(dev, call.stream,
                                            _ace_get_ags_linear_q8_0_tiled(),
                                            ACE_DTYPE_FLOAT32,
                                            static_cast<size_t>(nblk) * mblk * 256, 256,
                                            targs, tsizes, 7);
                } else {
                    int mt = ags_q8_0_tiled_row_mt(M);
                    int rt = ags_q8_0_tiled_row_r(N);
                    int nblk = (N + rt - 1) / rt;
                    int mblk = (M + mt - 1) / mt;
                    void* targs[] = {&M, &N, &K, &mt, &rt, x, w, bias, y};
                    int tsizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                                    0, 0, 0, 0};
                    err = LaunchKernelAsync(dev, call.stream,
                                            _ace_get_ags_linear_q8_0_tiled_row(),
                                            ACE_DTYPE_FLOAT32,
                                            static_cast<size_t>(nblk) * mblk * 256, 256,
                                            targs, tsizes, 9);
                }
                return CheckAce(err, "gemm tiled launch");
            }
            if (fmt == 0 && args->m == 1 && K >= 32 && K <= 65536 && (K % 32) == 0) {
                static const bool no_q8_f32m = std::getenv("Q4_Q8_NO_F32M_GEMV") != nullptr;
                static const bool no_q8_swiglu = std::getenv("Q4_Q8_NO_SWIGLU_GEMV") != nullptr;
                if (!no_q8_swiglu && args->ep_act == 2 && args->n2 == N &&
                    args->n3 == 0 && (N % 8) == 0 && args->weight2) {
                    int Nq = N;
                    int Kq = K;
                    ace_buffer_t w2s = AceBuffer(args->weight2);
                    void* gargs[] = {&Nq, &Kq, x, w, w2s, bias, y};
                    int gsizes[] = {sizeof(int), sizeof(int), 0, 0, 0, 0, 0};
                    err = LaunchKernelAsync(dev, call.stream,
                                            _ace_get_ags_q8_f32m_swiglu(),
                                            ACE_DTYPE_FLOAT32,
                                            static_cast<size_t>((Nq + 7) / 8) * 256, 256,
                                            gargs, gsizes, 7);
                    return CheckAce(err, "q8_0 swiglu launch");
                }
                if (!no_q8_f32m && args->ep_act != 2 &&
                    (args->n2 == 0 || (args->weight2 && args->y2)) &&
                    (args->n3 == 0 || (args->weight3 && args->y3))) {
                    int N1q = N;
                    int N2q = (args->n2 > 0) ? static_cast<int>(args->n2) : 0;
                    int N3q = (args->n3 > 0) ? static_cast<int>(args->n3) : 0;
                    int ep_act_q = args->ep_act;
                    int ep_div_q = args->ep_div > 0 ? args->ep_div : 1;
                    ace_buffer_t w2q = w;
                    ace_buffer_t y2q = y;
                    if (N2q > 0) {
                        w2q = AceBuffer(args->weight2);
                        y2q = AceBuffer(args->y2);
                    }
                    ace_buffer_t w3q = w;
                    ace_buffer_t y3q = y;
                    if (N3q > 0) {
                        w3q = AceBuffer(args->weight3);
                        y3q = AceBuffer(args->y3);
                    }
                    int ntot_q = N1q + N2q + N3q;
                    int lanes_sel = (K <= 256) ? 8 : ((K <= 512) ? 16 : 32);
                    // Narrow-output long-K GEMVs (e.g. HC down/inject pair:
                    // ntot=260, K=8192) leave too few CTAs at 32 lanes. A
                    // compile-time 64-lane variant doubles CTA count while
                    // keeping all stride/shift constants folded.
                    bool use_l64 = (lanes_sel == 32 && ntot_q <= 512 && K >= 1024);
                    int R_sel = 256 / (use_l64 ? 64 : lanes_sel);
                    int nb_q = (ntot_q + R_sel - 1) / R_sel;
                    void* sargs[] = {&N1q, &N2q, &N3q, &K, &ep_act_q, &ep_div_q, x, w, w2q, w3q, bias, y, y2q, y3q};
                    int ssizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                                    0, 0, 0, 0, 0, 0, 0, 0};
                    ace_kernel_t kfn = _ace_get_ags_linear_q8_0_f32m_l32();
                    if (lanes_sel == 8) kfn = _ace_get_ags_linear_q8_0_f32m_l8();
                    else if (lanes_sel == 16) kfn = _ace_get_ags_linear_q8_0_f32m_l16();
                    else if (use_l64) kfn = _ace_get_ags_linear_q8_0_f32m_l64();
                    err = LaunchKernelAsync(dev, call.stream, kfn, ACE_DTYPE_FLOAT32,
                                            static_cast<size_t>(nb_q) * 256, 256, sargs, ssizes, 14);
                    return CheckAce(err, "q8_0 f32m launch");
                }
                // Fused pair of Q8_0 GEMVs sharing x/k (e.g. HC down+inject).
                // Its activation staging holds the whole K in 8K shared memory.
                if (K <= 8192 && args->n2 > 0 && args->weight2 && args->y2) {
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
                    if (err == ACE_OK && args->ep_act != 0) {
                        int tot_da = M * N;
                        int dv_da = args->ep_div > 0 ? args->ep_div : 1;
                        void* da_args[] = {&tot_da, &dv_da, y};
                        int da_sizes[] = {sizeof(int), sizeof(int), 0};
                        err = LaunchKernelAsync(dev, call.stream, _ace_get_ags_gemm_apply_down_act(),
                                                ACE_DTYPE_FLOAT32, static_cast<size_t>(tot_da), 256,
                                                da_args, da_sizes, 3);
                    }
                    return CheckAce(err, "gemm pair launch");
                }
                if (K > 8192) {
                    // The merged GEMV stages a whole split chunk in 8K shared
                    // memory; K > 8192 is only served by the chunked f32m /
                    // swiglu paths above.
                    return Status::Error(StatusCode::kUnsupported,
                                         "gemm: q8_0 decode K > 8192 requires f32m path");
                }
                int R = ags_q8_0_merged_r(N, K);
                int lanes = 256 / R;
                int sp = ags_q8_0_merged_split(N, K);
                int64_t small_cap = args->scratch_elems < 16384 ? args->scratch_elems : 16384;
                if (sp > 1 && small_cap < mn * sp) sp = 1;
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
                if (err == ACE_OK && args->ep_act != 0) {
                    int tot_da = M * N;
                    int dv_da = args->ep_div > 0 ? args->ep_div : 1;
                    void* da_args[] = {&tot_da, &dv_da, y};
                    int da_sizes[] = {sizeof(int), sizeof(int), 0};
                    err = LaunchKernelAsync(dev, call.stream, _ace_get_ags_gemm_apply_down_act(),
                                            ACE_DTYPE_FLOAT32, static_cast<size_t>(tot_da), 256,
                                            da_args, da_sizes, 3);
                }
                return CheckAce(err, "gemm launch");
            }
            if (K > 8192) {
                // ags_linear_quant stages K in an 8K-element shared cache;
                // longer K must be handled by a chunked specialized kernel.
                return Status::Error(StatusCode::kUnsupported,
                                     "gemm: quantized K > 8192 requires a specialized kernel");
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

#endif  // AGSERVE_KERNELS_ONLY
