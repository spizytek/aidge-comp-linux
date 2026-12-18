/* ==========================================================================
 * accel.c -- PL 16-channel x 4-pixel int8 spatial-conv engine (LoCod/Bambu)
 * ==========================================================================
 * One shared spatial-conv code path serves all 4 spatial layers (0/2/4/6),
 * selected at run time by param->layer and output channel range
 * [param->c_start, param->c_end) (multiples of 16).  The same code site has
 * 64 int8 multiply lanes (16 output channels x 4 output pixels) = ~64
 * DSP48E1s total instead of duplicating per layer.  Weights are packed
 * 4 int8 per 32-bit DDR word in [Cin,5,5,Cout] order; 4 words = 16 channels;
 * the 4 output pixels share the loaded weight words (4 weight word reads +
 * 4 qx byte reads per 64 MACs).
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
static inline int8_t q8_from_f32_pl(float x, float inv_scale, int32_t zp)
{
    float v = x * inv_scale + (float)zp;
    if (v >= 127.0f) return (int8_t)127;
    if (v <= -128.0f) return (int8_t)-128;
    int32_t q = (int32_t)(v + (v >= 0.0f ? 0.5f : -0.5f));
    if (q > 127) q = 127;
    if (q < -128) q = -128;
    return (int8_t)q;
}

#define DECL16(P) int32_t P##0=0, P##1=0, P##2=0, P##3=0, P##4=0, P##5=0, P##6=0, P##7=0, P##8=0, P##9=0, P##10=0, P##11=0, P##12=0, P##13=0, P##14=0, P##15=0;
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
    ws[out_base + (((c + 0) * hfull + (out_m0 + m)) * wfull + (out_n0 + n + (J)))] = \
        rd_word_float(W, meta_bias + c + 0) + \
        (float)(P##0) * rd_word_float(W, meta_osc + c + 0); \
    ws[out_base + (((c + 1) * hfull + (out_m0 + m)) * wfull + (out_n0 + n + (J)))] = \
        rd_word_float(W, meta_bias + c + 1) + \
        (float)(P##1) * rd_word_float(W, meta_osc + c + 1); \
    ws[out_base + (((c + 2) * hfull + (out_m0 + m)) * wfull + (out_n0 + n + (J)))] = \
        rd_word_float(W, meta_bias + c + 2) + \
        (float)(P##2) * rd_word_float(W, meta_osc + c + 2); \
    ws[out_base + (((c + 3) * hfull + (out_m0 + m)) * wfull + (out_n0 + n + (J)))] = \
        rd_word_float(W, meta_bias + c + 3) + \
        (float)(P##3) * rd_word_float(W, meta_osc + c + 3); \
    ws[out_base + (((c + 4) * hfull + (out_m0 + m)) * wfull + (out_n0 + n + (J)))] = \
        rd_word_float(W, meta_bias + c + 4) + \
        (float)(P##4) * rd_word_float(W, meta_osc + c + 4); \
    ws[out_base + (((c + 5) * hfull + (out_m0 + m)) * wfull + (out_n0 + n + (J)))] = \
        rd_word_float(W, meta_bias + c + 5) + \
        (float)(P##5) * rd_word_float(W, meta_osc + c + 5); \
    ws[out_base + (((c + 6) * hfull + (out_m0 + m)) * wfull + (out_n0 + n + (J)))] = \
        rd_word_float(W, meta_bias + c + 6) + \
        (float)(P##6) * rd_word_float(W, meta_osc + c + 6); \
    ws[out_base + (((c + 7) * hfull + (out_m0 + m)) * wfull + (out_n0 + n + (J)))] = \
        rd_word_float(W, meta_bias + c + 7) + \
        (float)(P##7) * rd_word_float(W, meta_osc + c + 7); \
    ws[out_base + (((c + 8) * hfull + (out_m0 + m)) * wfull + (out_n0 + n + (J)))] = \
        rd_word_float(W, meta_bias + c + 8) + \
        (float)(P##8) * rd_word_float(W, meta_osc + c + 8); \
    ws[out_base + (((c + 9) * hfull + (out_m0 + m)) * wfull + (out_n0 + n + (J)))] = \
        rd_word_float(W, meta_bias + c + 9) + \
        (float)(P##9) * rd_word_float(W, meta_osc + c + 9); \
    ws[out_base + (((c + 10) * hfull + (out_m0 + m)) * wfull + (out_n0 + n + (J)))] = \
        rd_word_float(W, meta_bias + c + 10) + \
        (float)(P##10) * rd_word_float(W, meta_osc + c + 10); \
    ws[out_base + (((c + 11) * hfull + (out_m0 + m)) * wfull + (out_n0 + n + (J)))] = \
        rd_word_float(W, meta_bias + c + 11) + \
        (float)(P##11) * rd_word_float(W, meta_osc + c + 11); \
    ws[out_base + (((c + 12) * hfull + (out_m0 + m)) * wfull + (out_n0 + n + (J)))] = \
        rd_word_float(W, meta_bias + c + 12) + \
        (float)(P##12) * rd_word_float(W, meta_osc + c + 12); \
    ws[out_base + (((c + 13) * hfull + (out_m0 + m)) * wfull + (out_n0 + n + (J)))] = \
        rd_word_float(W, meta_bias + c + 13) + \
        (float)(P##13) * rd_word_float(W, meta_osc + c + 13); \
    ws[out_base + (((c + 14) * hfull + (out_m0 + m)) * wfull + (out_n0 + n + (J)))] = \
        rd_word_float(W, meta_bias + c + 14) + \
        (float)(P##14) * rd_word_float(W, meta_osc + c + 14); \
    ws[out_base + (((c + 15) * hfull + (out_m0 + m)) * wfull + (out_n0 + n + (J)))] = \
        rd_word_float(W, meta_bias + c + 15) + \
        (float)(P##15) * rd_word_float(W, meta_osc + c + 15); \
} while (0)

void forward(struct param_encoder *param, struct result_encoder *result)
{
    float *ws = (float *)((char *)param + param->ws_off);
    const uint32_t *W = (const uint32_t *)((char *)param + param->w_off);
    int8_t qtile[27648];

    uint32_t layer = param->layer;
    uint32_t cin, cout, td, hout, wout, hfull, wfull, hin, win;
    uint32_t in_base, out_base, w_off_word, meta_osc, meta_bias, meta_as, meta_az;
    uint32_t tiles_m, tiles_n, tile_px;
    if (layer == 0) {
        cin=3; cout=192; td=68; hout=32; wout=32; hfull=32; wfull=32;
        hin=64; win=64; in_base=WS_IN_E; out_base=0;
        w_off_word=W_OFF_S0_WORD; meta_osc=W_META_OSC0; meta_bias=W_META_BIAS0;
        meta_as=W_META_AS0; meta_az=W_META_AZ0; tiles_m=1; tiles_n=1; tile_px=0;
    } else if (layer == 2) {
        cin=192; cout=192; td=11; hout=4; wout=4; hfull=16; wfull=16;
        hin=32; win=32; in_base=983040u; out_base=1179648u;
        w_off_word=W_OFF_S2_WORD; meta_osc=W_META_OSC2; meta_bias=W_META_BIAS2;
        meta_as=W_META_AS2; meta_az=W_META_AZ2; tiles_m=4; tiles_n=4; tile_px=4;
    } else if (layer == 4) {
        cin=192; cout=192; td=11; hout=4; wout=4; hfull=8; wfull=8;
        hin=16; win=16; in_base=1425408u; out_base=1474560u;
        w_off_word=W_OFF_S4_WORD; meta_osc=W_META_OSC4; meta_bias=W_META_BIAS4;
        meta_as=W_META_AS4; meta_az=W_META_AZ4; tiles_m=2; tiles_n=2; tile_px=4;
    } else { /* layer == 6 */
        cin=192; cout=320; td=12; hout=4; wout=4; hfull=4; wfull=4;
        hin=8; win=8; in_base=1536000u; out_base=1548288u;
        w_off_word=W_OFF_S6_WORD; meta_osc=W_META_OSC6; meta_bias=W_META_BIAS6;
        meta_as=W_META_AS6; meta_az=W_META_AZ6; tiles_m=1; tiles_n=1; tile_px=0;
    }

    uint32_t c_begin = param->c_start & ~15u;
    uint32_t c_end = param->c_end & ~15u;
    if (c_end > cout) c_end = cout;
    (void)result;

    if (c_begin < c_end) {
    float inv_scale = 1.0f / rd_word_float(W, meta_as);
    int32_t zp = rd_word_i32(W, meta_az);

    for (uint32_t tm = 0; tm < tiles_m; ++tm) {
        for (uint32_t tn = 0; tn < tiles_n; ++tn) {
            uint32_t out_m0 = tm * tile_px;
            uint32_t out_n0 = tn * tile_px;
            int32_t r0 = (int32_t)(2u * out_m0) - 2;
            int32_t s0 = (int32_t)(2u * out_n0) - 2;

            /* quantize padded input patch [cin][td][td] into local qtile */
            for (uint32_t i = 0; i < cin; ++i) {
                for (uint32_t r = 0; r < td; ++r) {
                    int32_t gi = r0 + (int32_t)r;
                    for (uint32_t s = 0; s < td; ++s) {
                        int32_t gj = s0 + (int32_t)s;
                        float v = 0.0f;
                        if (gi >= 0 && gi < (int32_t)hin && gj >= 0 && gj < (int32_t)win)
                            v = ws[in_base + (i * hin + (uint32_t)gi) * win + (uint32_t)gj];
                        qtile[(i * td + r) * td + s] = q8_from_f32_pl(v, inv_scale, zp);
                    }
                }
            }

            /* shared spatial conv: 16 output channels x 4 pixels per pass */
            for (uint32_t c = c_begin; c < c_end; c += 16) {
                for (uint32_t m = 0; m < hout; ++m) {
                    for (uint32_t n = 0; n < wout; n += 4) {
                        DECL16(a0)
                        DECL16(a1)
                        DECL16(a2)
                        DECL16(a3)
                        for (uint32_t i = 0; i < cin; ++i) {
                            for (uint32_t h = 0; h < 5; ++h) {
                                uint32_t qrowbase = (i * td + (2u * m + h)) * td + 2u * n;
                                for (uint32_t ww = 0; ww < 5; ++ww) {
                                    uint32_t wb = w_off_word + ((((i * 25u + h * 5u + ww) * cout) + c) >> 2);
                                    uint32_t w0w = W[wb + 0];
                                    uint32_t w1w = W[wb + 1];
                                    uint32_t w2w = W[wb + 2];
                                    uint32_t w3w = W[wb + 3];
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
                                    uint32_t qo = qrowbase + ww;
                                    int16_t d0 = (int16_t)((int32_t)qtile[qo] - zp);
                                    int16_t d1 = (int16_t)((int32_t)qtile[qo + 2] - zp);
                                    int16_t d2 = (int16_t)((int32_t)qtile[qo + 4] - zp);
                                    int16_t d3 = (int16_t)((int32_t)qtile[qo + 6] - zp);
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
        }
    }
    }
}
