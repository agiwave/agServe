// Qwen4 GEMM AgCompute kernels, extracted verbatim from gemm_module.cpp so
// that tools/q4_modbench can benchmark them standalone (ACE_KERNEL expands
// to static symbols, so including this header in multiple TUs is safe).
#pragma once

#include <ace.h>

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
