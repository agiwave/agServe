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
        int idx0 = hi ? (((int)Wq[qs + i0]) >> 4) : (((int)Wq[qs + i0]) & 15);
        int idx1 = hi ? (((int)Wq[qs + i0 + 1]) >> 4) : (((int)Wq[qs + i0 + 1]) & 15);
        int idx2 = hi ? (((int)Wq[qs + i0 + 2]) >> 4) : (((int)Wq[qs + i0 + 2]) & 15);
        int idx3 = hi ? (((int)Wq[qs + i0 + 3]) >> 4) : (((int)Wq[qs + i0 + 3]) & 15);
        int idx4 = hi ? (((int)Wq[qs + i0 + 4]) >> 4) : (((int)Wq[qs + i0 + 4]) & 15);
        int idx5 = hi ? (((int)Wq[qs + i0 + 5]) >> 4) : (((int)Wq[qs + i0 + 5]) & 15);
        int idx6 = hi ? (((int)Wq[qs + i0 + 6]) >> 4) : (((int)Wq[qs + i0 + 6]) & 15);
        int idx7 = hi ? (((int)Wq[qs + i0 + 7]) >> 4) : (((int)Wq[qs + i0 + 7]) & 15);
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
        int idx0 = hi ? (((int)Wq[qs + i0]) >> 4) : (((int)Wq[qs + i0]) & 15);
        int idx1 = hi ? (((int)Wq[qs + i0 + 1]) >> 4) : (((int)Wq[qs + i0 + 1]) & 15);
        int idx2 = hi ? (((int)Wq[qs + i0 + 2]) >> 4) : (((int)Wq[qs + i0 + 2]) & 15);
        int idx3 = hi ? (((int)Wq[qs + i0 + 3]) >> 4) : (((int)Wq[qs + i0 + 3]) & 15);
        int idx4 = hi ? (((int)Wq[qs + i0 + 4]) >> 4) : (((int)Wq[qs + i0 + 4]) & 15);
        int idx5 = hi ? (((int)Wq[qs + i0 + 5]) >> 4) : (((int)Wq[qs + i0 + 5]) & 15);
        int idx6 = hi ? (((int)Wq[qs + i0 + 6]) >> 4) : (((int)Wq[qs + i0 + 6]) & 15);
        int idx7 = hi ? (((int)Wq[qs + i0 + 7]) >> 4) : (((int)Wq[qs + i0 + 7]) & 15);
        float sq = x0 * ags_iq4nl_value(idx0) + x1 * ags_iq4nl_value(idx1) +
                   x2 * ags_iq4nl_value(idx2) + x3 * ags_iq4nl_value(idx3) +
                   x4 * ags_iq4nl_value(idx4) + x5 * ags_iq4nl_value(idx5) +
                   x6 * ags_iq4nl_value(idx6) + x7 * ags_iq4nl_value(idx7);
        return d * sq;
    }
    // Q4_K fast path: decode the block header once per 32-element sub-block
    // (four 8-element dots) instead of re-decoding it every dot. Accumulation
    // stays in the original 8-element order so results are numerically the
    // same as ags_dot_q4k. `x` is the row's activation slice; k0 is 32-aligned.
    float ags_dot_q4k_32(unsigned char* Wq, int row, int nb, int K, int k0, ACE_T* x) {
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
                    float xv = k_to_float(x[k0 + cc + u]);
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
        if (gid >= total) return;
        int s = gid % split;
        int t = gid / split;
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
                    xv[u] = (k0 + u < K) ? k_to_float(X[m * K + k0 + u]) : 0.0f;
                }
                acc += ags_dot_q8_0(Wq, row, nb, k0, xv[0], xv[1], xv[2], xv[3], xv[4], xv[5], xv[6], xv[7]);
            }
        } else if (fmt == 1) {
            for (int c = c0; c < c1; c++) {
                int k0 = c << 3;
                float xv[8];
                for (int u = 0; u < 8; u++) {
                    xv[u] = (k0 + u < K) ? k_to_float(X[m * K + k0 + u]) : 0.0f;
                }
                acc += ags_dot_q4_0(Wq, row, nb, k0, xv[0], xv[1], xv[2], xv[3], xv[4], xv[5], xv[6], xv[7]);
            }
        } else if (fmt == 2) {
            // 32-element sub-block fast path: one header decode per 32 values.
            // c0/c1 are chunk (8-elem) indices; align out to sub-block edges.
            // With K a multiple of 256 and split a power of two <= 16 the
            // split boundaries already land on 32-elem edges.
            int sb0 = c0 >> 2;
            int sb1 = (c1 + 3) >> 2;
            int sbn = (K + 31) >> 5;
            ACE_T* xrow = X + m * K;
            for (int sb = sb0; sb < sb1 && sb < sbn; sb++) {
                acc += ags_dot_q4k_32(Wq, row, nb, K, sb << 5, xrow);
            }
        } else if (fmt == 3) {
            for (int c = c0; c < c1; c++) {
                int k0 = c << 3;
                float xv[8];
                for (int u = 0; u < 8; u++) {
                    xv[u] = (k0 + u < K) ? k_to_float(X[m * K + k0 + u]) : 0.0f;
                }
                acc += ags_dot_q5k(Wq, row, nb, k0, xv[0], xv[1], xv[2], xv[3], xv[4], xv[5], xv[6], xv[7]);
            }
        } else if (fmt == 4) {
            for (int c = c0; c < c1; c++) {
                int k0 = c << 3;
                float xv[8];
                for (int u = 0; u < 8; u++) {
                    xv[u] = (k0 + u < K) ? k_to_float(X[m * K + k0 + u]) : 0.0f;
                }
                acc += ags_dot_q6k(Wq, row, nb, k0, xv[0], xv[1], xv[2], xv[3], xv[4], xv[5], xv[6], xv[7]);
            }
        } else if (fmt == 5) {
            for (int c = c0; c < c1; c++) {
                int k0 = c << 3;
                float xv[8];
                for (int u = 0; u < 8; u++) {
                    xv[u] = (k0 + u < K) ? k_to_float(X[m * K + k0 + u]) : 0.0f;
                }
                acc += ags_dot_q5_0(Wq, row, nb, k0, xv[0], xv[1], xv[2], xv[3], xv[4], xv[5], xv[6], xv[7]);
            }
        } else if (fmt == 6) {
            for (int c = c0; c < c1; c++) {
                int k0 = c << 3;
                float xv[8];
                for (int u = 0; u < 8; u++) {
                    xv[u] = (k0 + u < K) ? k_to_float(X[m * K + k0 + u]) : 0.0f;
                }
                acc += ags_dot_iq4xs(Wq, row, nb, k0, xv[0], xv[1], xv[2], xv[3], xv[4], xv[5], xv[6], xv[7]);
            }
        } else if (fmt == 7) {
            for (int c = c0; c < c1; c++) {
                int k0 = c << 3;
                float xv[8];
                for (int u = 0; u < 8; u++) {
                    xv[u] = (k0 + u < K) ? k_to_float(X[m * K + k0 + u]) : 0.0f;
                }
                acc += ags_dot_iq4nl(Wq, row, nb, k0, xv[0], xv[1], xv[2], xv[3], xv[4], xv[5], xv[6], xv[7]);
            }
        } else {
            for (int c = c0; c < c1; c++) {
                int k0 = c << 3;
                float xv[8];
                for (int u = 0; u < 8; u++) {
                    xv[u] = (k0 + u < K) ? k_to_float(X[m * K + k0 + u]) : 0.0f;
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
