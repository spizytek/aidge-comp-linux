/* ==========================================================================
 * accel.c -- weight-cached PL spatial-conv engine for GDN64 conv2 & conv4
 * ==========================================================================
 * Key optimization vs first version: weight streaming from DDR happened
 * once per (4x4 spatial tile) -> ~32 MB of AXI reads for conv2+conv4.
 * Now:
 *   1. entire quantized input q1/q2 (131 KB / 32 KB) is copied once into
 *      local BRAM;
 *   2. for each 16-output-channel block, its 51.2 KB weight block is copied
 *      once from DDR into local BRAM;
 *   3. all spatial pixels for those 16 channels are computed from local
 *      weight tile using 16ch x 4px = 64 int8 MAC lanes.
 * Total DDR weight reads drop to 2 x 410 KB (~0.82 MB instead of ~33 MB).
 * Both the 131 KB input cache and 51.2 KB weight cache fit in ~45 of the
 * 140 RAMB36 tiles on XC7Z020; full weights stay in DDR (not all in BRAM).
 * ========================================================================== */
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "io.h"

typedef union { float f; uint32_t u; } u32f_t;

static inline float rd_word_float(const uint32_t *base, uint32_t word_idx)
{
    u32f_t v;
    v.u = base[word_idx];
    return v.f;
}

static inline int32_t rd_word_i32(const uint32_t *base, uint32_t word_idx)
{
    return (int32_t)base[word_idx];
}

#define DECL16(P) int32_t P##0=0, P##1=0, P##2=0, P##3=0, P##4=0, P##5=0, \
    P##6=0, P##7=0, P##8=0, P##9=0, P##10=0, P##11=0, P##12=0, \
    P##13=0, P##14=0, P##15=0;
#define MAC16(P, D) do { \
    P##0 += (int32_t)(int16_t)((D) * wt0); \
    P##1 += (int32_t)(int16_t)((D) * wt1); \
    P##2 += (int32_t)(int16_t)((D) * wt2); \
    P##3 += (int32_t)(int16_t)((D) * wt3); \
    P##4 += (int32_t)(int16_t)((D) * wt4); \
    P##5 += (int32_t)(int16_t)((D) * wt5); \
    P##6 += (int32_t)(int16_t)((D) * wt6); \
    P##7 += (int32_t)(int16_t)((D) * wt7); \
    P##8 += (int32_t)(int16_t)((D) * wt8); \
    P##9 += (int32_t)(int16_t)((D) * wt9); \
    P##10 += (int32_t)(int16_t)((D) * wt10); \
    P##11 += (int32_t)(int16_t)((D) * wt11); \
    P##12 += (int32_t)(int16_t)((D) * wt12); \
    P##13 += (int32_t)(int16_t)((D) * wt13); \
    P##14 += (int32_t)(int16_t)((D) * wt14); \
    P##15 += (int32_t)(int16_t)((D) * wt15); \
} while (0)

#define STORE16(P, J) do { \
    fout[(size_t)(c + 0) * hw_out + (m * wout + n + (J))] = \
        rd_word_float(W, meta_bias + c + 0) + \
        (float)(P##0) * rd_word_float(W, meta_osc + c + 0); \
    fout[(size_t)(c + 1) * hw_out + (m * wout + n + (J))] = \
        rd_word_float(W, meta_bias + c + 1) + \
        (float)(P##1) * rd_word_float(W, meta_osc + c + 1); \
    fout[(size_t)(c + 2) * hw_out + (m * wout + n + (J))] = \
        rd_word_float(W, meta_bias + c + 2) + \
        (float)(P##2) * rd_word_float(W, meta_osc + c + 2); \
    fout[(size_t)(c + 3) * hw_out + (m * wout + n + (J))] = \
        rd_word_float(W, meta_bias + c + 3) + \
        (float)(P##3) * rd_word_float(W, meta_osc + c + 3); \
    fout[(size_t)(c + 4) * hw_out + (m * wout + n + (J))] = \
        rd_word_float(W, meta_bias + c + 4) + \
        (float)(P##4) * rd_word_float(W, meta_osc + c + 4); \
    fout[(size_t)(c + 5) * hw_out + (m * wout + n + (J))] = \
        rd_word_float(W, meta_bias + c + 5) + \
        (float)(P##5) * rd_word_float(W, meta_osc + c + 5); \
    fout[(size_t)(c + 6) * hw_out + (m * wout + n + (J))] = \
        rd_word_float(W, meta_bias + c + 6) + \
        (float)(P##6) * rd_word_float(W, meta_osc + c + 6); \
    fout[(size_t)(c + 7) * hw_out + (m * wout + n + (J))] = \
        rd_word_float(W, meta_bias + c + 7) + \
        (float)(P##7) * rd_word_float(W, meta_osc + c + 7); \
    fout[(size_t)(c + 8) * hw_out + (m * wout + n + (J))] = \
        rd_word_float(W, meta_bias + c + 8) + \
        (float)(P##8) * rd_word_float(W, meta_osc + c + 8); \
    fout[(size_t)(c + 9) * hw_out + (m * wout + n + (J))] = \
        rd_word_float(W, meta_bias + c + 9) + \
        (float)(P##9) * rd_word_float(W, meta_osc + c + 9); \
    fout[(size_t)(c + 10) * hw_out + (m * wout + n + (J))] = \
        rd_word_float(W, meta_bias + c + 10) + \
        (float)(P##10) * rd_word_float(W, meta_osc + c + 10); \
    fout[(size_t)(c + 11) * hw_out + (m * wout + n + (J))] = \
        rd_word_float(W, meta_bias + c + 11) + \
        (float)(P##11) * rd_word_float(W, meta_osc + c + 11); \
    fout[(size_t)(c + 12) * hw_out + (m * wout + n + (J))] = \
        rd_word_float(W, meta_bias + c + 12) + \
        (float)(P##12) * rd_word_float(W, meta_osc + c + 12); \
    fout[(size_t)(c + 13) * hw_out + (m * wout + n + (J))] = \
        rd_word_float(W, meta_bias + c + 13) + \
        (float)(P##13) * rd_word_float(W, meta_osc + c + 13); \
    fout[(size_t)(c + 14) * hw_out + (m * wout + n + (J))] = \
        rd_word_float(W, meta_bias + c + 14) + \
        (float)(P##14) * rd_word_float(W, meta_osc + c + 14); \
    fout[(size_t)(c + 15) * hw_out + (m * wout + n + (J))] = \
        rd_word_float(W, meta_bias + c + 15) + \
        (float)(P##15) * rd_word_float(W, meta_osc + c + 15); \
} while (0)

void forward(struct param_encoder *param, struct result_encoder *result)
{
    unsigned char *ws = (unsigned char *)param + param->ws_off;
    const uint32_t *W = (const uint32_t *)((const unsigned char *)param + param->w_off);

    uint32_t layer = param->layer;
    if (layer != 2u && layer != 4u)
        return;

    const uint32_t cin = 128u, cout = 128u;
    uint32_t hin, win, hout, wout, in_off, out_off;
    uint32_t w_off_word, meta_osc, meta_bias, meta_az;
    if (layer == 2u) {
        hin = 32u; win = 32u; hout = 16u; wout = 16u;
        in_off = WS_Q1_OFF; out_off = WS_F1_OFF;
        w_off_word = W_OFF_S2_WORD;
        meta_osc = W_META_OSC2; meta_bias = W_META_BIAS2; meta_az = W_META_AZ2;
    } else {
        hin = 16u; win = 16u; hout = 8u; wout = 8u;
        in_off = WS_Q2_OFF; out_off = WS_F2_OFF;
        w_off_word = W_OFF_S4_WORD;
        meta_osc = W_META_OSC4; meta_bias = W_META_BIAS4; meta_az = W_META_AZ4;
    }
    const uint32_t hw_in = hin * win;
    const uint32_t hw_out = hout * wout;
    const uint32_t in_bytes = cin * hw_in;

    /* Local BRAM buffers: full input activation (~131 KB max) and one
     * 16-channel weight block (51.2 KB).  Total ~182 KB = ~41 RAMB36 tiles. */
    uint8_t qbuf[128u * 32u * 32u];
    uint32_t wtile[128u * 25u * 4u];

    /* 1. Copy input workspace q1/q2 into local BRAM once.
     * IMPORTANT: use 32-bit DDR reads + explicit byte extraction.  Bambu's
     * byte load from the AXI workspace returns lane 0 of the word for all
     * four byte addresses; constant-input tests mask this, real inputs do
     * not.  Reading uint32 words and shifting fixes it. */
    {
        const uint32_t *qinw = (const uint32_t *)(const void *)(ws + in_off);
        const uint32_t nwords = in_bytes >> 2;
        for (uint32_t k = 0; k < nwords; ++k) {
            const uint32_t w = qinw[k];
            qbuf[4u * k + 0u] = (uint8_t)(w & 0xffu);
            qbuf[4u * k + 1u] = (uint8_t)((w >> 8) & 0xffu);
            qbuf[4u * k + 2u] = (uint8_t)((w >> 16) & 0xffu);
            qbuf[4u * k + 3u] = (uint8_t)((w >> 24) & 0xffu);
        }
    }

    float *fout = (float *)(void *)(ws + out_off);
    const int32_t zp = rd_word_i32(W, meta_az);

    /* 2. Output channel block outermost: load weights once per block. */
    for (uint32_t c = 0; c < cout; c += 16u) {
        for (uint32_t i = 0; i < cin; ++i) {
            for (uint32_t h = 0; h < 5u; ++h) {
                for (uint32_t ww = 0; ww < 5u; ++ww) {
                    uint32_t tap = (i * 25u + h * 5u + ww) * 4u;
                    uint32_t wb = w_off_word +
                        ((((i * 25u + h * 5u + ww) * cout) + c) >> 2);
                    wtile[tap + 0u] = W[wb + 0u];
                    wtile[tap + 1u] = W[wb + 1u];
                    wtile[tap + 2u] = W[wb + 2u];
                    wtile[tap + 3u] = W[wb + 3u];
                }
            }
        }

        /* 3. Compute all spatial pixels for these 16 output channels. */
        for (uint32_t m = 0; m < hout; ++m) {
            for (uint32_t n = 0; n < wout; n += 4u) {
                DECL16(a0)
                DECL16(a1)
                DECL16(a2)
                DECL16(a3)
                for (uint32_t i = 0; i < cin; ++i) {
                    for (uint32_t h = 0; h < 5u; ++h) {
                        int32_t ih = (int32_t)(2u * m + h) - 2;
                        int row_ok = (ih >= 0 && ih < (int32_t)hin);
                        for (uint32_t ww = 0; ww < 5u; ++ww) {
                            const uint32_t *wt = wtile +
                                (i * 25u + h * 5u + ww) * 4u;
                            uint32_t w0w = wt[0], w1w = wt[1];
                            uint32_t w2w = wt[2], w3w = wt[3];
                            int16_t wt0 = (int16_t)(int8_t)(w0w & 0xffu);
                            int16_t wt1 = (int16_t)(int8_t)((w0w >> 8) & 0xffu);
                            int16_t wt2 = (int16_t)(int8_t)((w0w >> 16) & 0xffu);
                            int16_t wt3 = (int16_t)(int8_t)((w0w >> 24) & 0xffu);
                            int16_t wt4 = (int16_t)(int8_t)(w1w & 0xffu);
                            int16_t wt5 = (int16_t)(int8_t)((w1w >> 8) & 0xffu);
                            int16_t wt6 = (int16_t)(int8_t)((w1w >> 16) & 0xffu);
                            int16_t wt7 = (int16_t)(int8_t)((w1w >> 24) & 0xffu);
                            int16_t wt8 = (int16_t)(int8_t)(w2w & 0xffu);
                            int16_t wt9 = (int16_t)(int8_t)((w2w >> 8) & 0xffu);
                            int16_t wt10 = (int16_t)(int8_t)((w2w >> 16) & 0xffu);
                            int16_t wt11 = (int16_t)(int8_t)((w2w >> 24) & 0xffu);
                            int16_t wt12 = (int16_t)(int8_t)(w3w & 0xffu);
                            int16_t wt13 = (int16_t)(int8_t)((w3w >> 8) & 0xffu);
                            int16_t wt14 = (int16_t)(int8_t)((w3w >> 16) & 0xffu);
                            int16_t wt15 = (int16_t)(int8_t)((w3w >> 24) & 0xffu);
                            int16_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                            if (row_ok) {
                                const uint8_t *qr = qbuf + i * hw_in + (uint32_t)ih * win;
                                int32_t iw0 = (int32_t)(2u * (n + 0u) + ww) - 2;
                                int32_t iw1 = iw0 + 2;
                                int32_t iw2 = iw0 + 4;
                                int32_t iw3 = iw0 + 6;
                                if (iw0 >= 0 && iw0 < (int32_t)win)
                                    d0 = (int16_t)((int32_t)qr[iw0] - zp);
                                if (iw1 >= 0 && iw1 < (int32_t)win)
                                    d1 = (int16_t)((int32_t)qr[iw1] - zp);
                                if (iw2 >= 0 && iw2 < (int32_t)win)
                                    d2 = (int16_t)((int32_t)qr[iw2] - zp);
                                if (iw3 >= 0 && iw3 < (int32_t)win)
                                    d3 = (int16_t)((int32_t)qr[iw3] - zp);
                            }
                            MAC16(a0, d0);
                            MAC16(a1, d1);
                            MAC16(a2, d2);
                            MAC16(a3, d3);
                        }
                    }
                }
                STORE16(a0, 0);
                STORE16(a1, 1);
                STORE16(a2, 2);
                STORE16(a3, 3);
            }
        }
    }
    (void)result;
}
