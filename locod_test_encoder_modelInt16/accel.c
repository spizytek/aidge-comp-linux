/* ==========================================================================
 * accel.c  --  int16 factorized-prior encoder for LoCod (PYNQ-Z2)
 * ==========================================================================
 * Model: encoder_allconv16_noout.onnx (ORT QDQ int16 operands, float outputs)
 *   - all 7 convs: int16 weights (per-channel scale, zp=0) + int16 input
 *     activations (per-tensor scale/zp) -> int32 accumulation (product >> 8) -> float32
 *     output = bias + acc * act_scale * weight_scale[c]
 *   - GDN Pow/Sqrt/Div/Mul: float32
 *   - workspace: float32 activation layout (6.21 MB) + 48 KB input copy
 *   - DDR weights: int16 packed 2 per aligned uint32_t word, followed by
 *     float32 metadata (weight scales, biases, act scales/zp)
 *   - local tiles: int16_t qtile in BRAM (LSS), int32 accumulators (product >> 8)
 * ========================================================================== */

#include <stddef.h>
#include <string.h>
#include <math.h>

#include "io.h"

#ifndef LOCOD_FPGA
#include "params_int16.h"
#endif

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

static inline int16_t rd_i16(const uint32_t *base, uint32_t elem_idx)
{
    uint32_t word = base[elem_idx >> 1];
    if (elem_idx & 1u)
        return (int16_t)(word >> 16);
    return (int16_t)(word & 0xffffu);
}

static inline int16_t q16_from_f32(float x, float inv_scale, int32_t zp)
{
    float v = x * inv_scale + (float)zp;
    if (v >= 32767.0f)
        return (int16_t)32767;
    if (v <= -32768.0f)
        return (int16_t)-32768;
    int32_t q = (int32_t)(v + (v >= 0.0f ? 0.5f : -0.5f));
    if (q > 32767)
        q = 32767;
    if (q < -32768)
        q = -32768;
    return (int16_t)q;
}

/* fp32 Newton sqrt (no sqrt FU in Bambu) */
#define SQRT_ITER 5
static inline float sqrt_fp32(float x)
{
    float y, scale, r;
    int i;
    if (x <= 0.0f)
        return 0.0f;
    y = x;
    scale = 1.0f;
    while (y >= 4.0f) { y *= 0.25f; scale *= 2.0f; }
    while (y <  1.0f) { y *= 4.0f;  scale *= 0.5f; }
    r = 0.5f * (1.0f + y);
    for (i = 0; i < SQRT_ITER; ++i)
        r = 0.5f * (r + y / r);
    return r * scale;
}

/* Shift each 32-bit product by ACC_SHIFT before accumulating in int32.
 * Keeps accumulators within int32 (DSP48-friendly) with negligible loss:
 * product is ~30 bits, shift 8 keeps ~22 bits per term; out_scale is
 * multiplied by 2^ACC_SHIFT on store. */
#define ACC_SHIFT 8
static inline int32_t mac_shifted(int32_t qx, int32_t zp, int16_t wt)
{
    int32_t prod = (qx - zp) * (int32_t)wt;
    return (prod + (1 << (ACC_SHIFT - 1))) >> ACC_SHIFT;
}

/* GDN float32 elementwise ops on the float workspace */
static inline void op_pow2(float *ws, uint32_t out_e, uint32_t in_e, uint32_t n)
{
    for (uint32_t i = 0; i < n; ++i) {
        float x = ws[in_e + i];
        ws[out_e + i] = x * x;
    }
}
static inline void op_sqrt(float *ws, uint32_t out_e, uint32_t in_e, uint32_t n)
{
    for (uint32_t i = 0; i < n; ++i)
        ws[out_e + i] = sqrt_fp32(ws[in_e + i]);
}
static inline void op_div1(float *ws, uint32_t out_e, uint32_t in_e, uint32_t n)
{
    for (uint32_t i = 0; i < n; ++i)
        ws[out_e + i] = 1.0f / ws[in_e + i];
}
static inline void op_mul(float *ws, uint32_t out_e, uint32_t a_e, uint32_t b_e,
                          uint32_t n)
{
    for (uint32_t i = 0; i < n; ++i)
        ws[out_e + i] = ws[a_e + i] * ws[b_e + i];
}

/* quantized tile loading from float workspace */
#define LOAD_PAD_Q(IN_BASE, CIN, HIN, WIN, PAD, TD, INV, ZP)          \
    for (uint32_t i = 0; i < (CIN); ++i)                               \
        for (uint32_t r = 0; r < (TD); ++r)                            \
            for (uint32_t s = 0; s < (TD); ++s) {                      \
                int gi = (int)r - (int)(PAD);                          \
                int gj = (int)s - (int)(PAD);                          \
                float v = 0.0f;                                        \
                if (gi >= 0 && gi < (int)(HIN) && gj >= 0 && gj < (int)(WIN)) \
                    v = ws[(IN_BASE) + (i * (HIN) + (uint32_t)gi) * (WIN) + \
                           (uint32_t)gj];                              \
                qtile[(i * (TD) + r) * (TD) + s] =                     \
                    q16_from_f32(v, INV, ZP);                          \
            }

#define LOAD_FULL_Q(IN_BASE, CIN, HH, WW, INV, ZP)                     \
    for (uint32_t i = 0; i < (CIN); ++i)                               \
        for (uint32_t r = 0; r < (HH); ++r)                            \
            for (uint32_t s = 0; s < (WW); ++s)                        \
                qtile[(i * (HH) + r) * (WW) + s] =                     \
                    q16_from_f32(ws[(IN_BASE) + (i * (HH) + r) * (WW) + s], INV, ZP);

/* padded 5x5 stride-2 conv (conv0/4/6) */
#define CONV_PADDED(OUT_BASE, WOFF, MWS, MB, ASV, AZV, CIN, COUT, HOUT, WOUT, TD) \
    for (uint32_t c = 0; c < (COUT); ++c) {                            \
        float bias = rd_word_float(W, (MB) + c);                       \
        float out_scale = (ASV) * rd_word_float(W, (MWS) + c);         \
        int32_t zp = rd_word_i32(W, (AZV));                            \
        for (uint32_t m = 0; m < (HOUT); ++m)                          \
            for (uint32_t n = 0; n < (WOUT); ++n)                      \
                acc[m * (WOUT) + n] = 0;                               \
        for (uint32_t i = 0; i < (CIN); ++i)                           \
            for (uint32_t h = 0; h < 5; ++h)                           \
                for (uint32_t w = 0; w < 5; ++w) {                     \
                    int16_t wt = rd_i16(W, (WOFF) +                   \
                        ((((c * (CIN) + i) * 5 + h) * 5) + w));         \
                    for (uint32_t m = 0; m < (HOUT); ++m)              \
                        for (uint32_t n = 0; n < (WOUT); ++n) {        \
                            int32_t qx = (int32_t)qtile[(i * (TD) +    \
                                         (2 * m + h)) * (TD) +        \
                                         (2 * n + w)];                \
                            acc[m * (WOUT) + n] += mac_shifted(qx, zp, wt); \
                        }                                              \
                }                                                      \
        for (uint32_t m = 0; m < (HOUT); ++m)                          \
            for (uint32_t n = 0; n < (WOUT); ++n)                      \
                ws[(OUT_BASE) + ((c * (HOUT) + m) * (WOUT) + n)] =     \
                    bias + (float)acc[m * (WOUT) + n] * (out_scale * (float)(1 << ACC_SHIFT));     \
    }

/* full 1x1 conv on a loaded tile (GDN5) */
#define CONV1X1_FULL(OUT_BASE, WOFF, MWS, MB, ASV, AZV, CIN, COUT, HH, WW) \
    for (uint32_t c = 0; c < (COUT); ++c) {                            \
        float bias = rd_word_float(W, (MB) + c);                       \
        float out_scale = (ASV) * rd_word_float(W, (MWS) + c);         \
        int32_t zp = rd_word_i32(W, (AZV));                            \
        for (uint32_t m = 0; m < (HH); ++m)                            \
            for (uint32_t n = 0; n < (WW); ++n)                        \
                acc[m * (WW) + n] = 0;                                 \
        for (uint32_t i = 0; i < (CIN); ++i) {                         \
            int16_t wt = rd_i16(W, (WOFF) + c * (CIN) + i);            \
            for (uint32_t m = 0; m < (HH); ++m)                        \
                for (uint32_t n = 0; n < (WW); ++n) {                  \
                    int32_t qx = (int32_t)qtile[(i * (HH) + m) * (WW) + n]; \
                    acc[m * (WW) + n] += mac_shifted(qx, zp, wt);      \
                }                                                      \
        }                                                              \
        for (uint32_t m = 0; m < (HH); ++m)                            \
            for (uint32_t n = 0; n < (WW); ++n)                        \
                ws[(OUT_BASE) + ((c * (HH) + m) * (WW) + n)] =         \
                    bias + (float)acc[m * (WW) + n] * (out_scale * (float)(1 << ACC_SHIFT));       \
    }

void forward(struct param_encoder *param, struct result_encoder *result)
{
    float *ws = (float *) ((char *) param + param->ws_off);
    const uint32_t *W = (const uint32_t *) ((char *) param + param->w_off);

    enum {
        E_CONV0 = 0,
        E_POW1 = 196608,
        E_CONV1 = 393216,
        E_SQRT1 = 589824,
        E_DIV1 = 786432,
        E_MUL1 = 983040,
        E_CONV2 = 1179648,
        E_POW3 = 1228800,
        E_CONV3 = 1277952,
        E_SQRT3 = 1327104,
        E_DIV3 = 1376256,
        E_MUL3 = 1425408,
        E_CONV4 = 1474560,
        E_POW5 = 1486848,
        E_CONV5 = 1499136,
        E_SQRT5 = 1511424,
        E_DIV5 = 1523712,
        E_MUL5 = 1536000,
        E_CONV6 = 1548288
    };

    /* Local BRAM-backed tiles under LSS (int16 tile = ~55 KB max, int32 acc = 4 KB) */
    int16_t qtile[27648];
    int32_t acc[1024];

    for (uint32_t i = 0; i < ENC_IN_SIZE; ++i)
        ws[WS_IN_E + i] = param->in[i];

    /* conv0: int16 3->192 5x5 stride2, 64x64 -> 32x32 */
    {
        float inv0 = 1.0f / rd_word_float(W, W_META_AS0);
        int32_t zp0 = rd_word_i32(W, W_META_AZ0);
        LOAD_PAD_Q(WS_IN_E, 3, 64, 64, 2, 68, inv0, zp0);
        CONV_PADDED(E_CONV0, W_OFF_W0, W_META_WS0, W_META_B0,
                    rd_word_float(W, W_META_AS0), W_META_AZ0,
                    3, 192, 32, 32, 68);
    }
    op_pow2(ws, E_POW1, E_CONV0, 196608);

    /* GDN1 1x1 conv 192->192, 32x32, spatial 8x8 tiles */
    {
        float as1 = rd_word_float(W, W_META_AS1);
        float inv1 = 1.0f / as1;
        int32_t zp1 = rd_word_i32(W, W_META_AZ1);
        for (uint32_t m0 = 0; m0 < 32; m0 += 8)
            for (uint32_t n0 = 0; n0 < 32; n0 += 8) {
                for (uint32_t i = 0; i < 192; ++i)
                    for (uint32_t tm = 0; tm < 8; ++tm)
                        for (uint32_t tn = 0; tn < 8; ++tn)
                            qtile[(i * 8 + tm) * 8 + tn] = q16_from_f32(
                                ws[E_POW1 + (i * 32 + (m0 + tm)) * 32 + (n0 + tn)],
                                inv1, zp1);
                for (uint32_t c = 0; c < 192; ++c) {
                    float bias = rd_word_float(W, W_META_B1 + c);
                    float out_scale = as1 * rd_word_float(W, W_META_WS1 + c);
                    for (uint32_t k = 0; k < 64; ++k) acc[k] = 0;
                    for (uint32_t i = 0; i < 192; ++i) {
                        int16_t wt = rd_i16(W, W_OFF_W1 + c * 192 + i);
                        for (uint32_t tm = 0; tm < 8; ++tm)
                            for (uint32_t tn = 0; tn < 8; ++tn) {
                                int32_t qx = (int32_t)qtile[(i * 8 + tm) * 8 + tn];
                                                                acc[tm * 8 + tn] += mac_shifted(qx, zp1, wt);
                            }
                    }
                    for (uint32_t tm = 0; tm < 8; ++tm)
                        for (uint32_t tn = 0; tn < 8; ++tn)
                            ws[E_CONV1 + (c * 32 + (m0 + tm)) * 32 + (n0 + tn)] =
                                bias + (float)acc[tm * 8 + tn] * (out_scale * (float)(1 << ACC_SHIFT));
                }
            }
    }
    op_sqrt(ws, E_SQRT1, E_CONV1, 196608);
    op_div1(ws, E_DIV1, E_SQRT1, 196608);
    op_mul(ws, E_MUL1, E_CONV0, E_DIV1, 196608);

    /* conv2: int16 192->192 5x5 stride2, 32x32 -> 16x16, spatial 4x4 tiles */
    {
        float as2 = rd_word_float(W, W_META_AS2);
        float inv2 = 1.0f / as2;
        int32_t zp2 = rd_word_i32(W, W_META_AZ2);
        for (uint32_t m0 = 0; m0 < 16; m0 += 4)
            for (uint32_t n0 = 0; n0 < 16; n0 += 4) {
                for (uint32_t i = 0; i < 192; ++i)
                    for (uint32_t r = 0; r < 11; ++r)
                        for (uint32_t s = 0; s < 11; ++s) {
                            int gi = (int)(2u * m0) - 2 + (int)r;
                            int gj = (int)(2u * n0) - 2 + (int)s;
                            float v = 0.0f;
                            if (gi >= 0 && gi < 32 && gj >= 0 && gj < 32)
                                v = ws[E_MUL1 + (i * 32 + (uint32_t)gi) * 32 + (uint32_t)gj];
                            qtile[(i * 11 + r) * 11 + s] = q16_from_f32(v, inv2, zp2);
                        }
                for (uint32_t c = 0; c < 192; ++c) {
                    float bias = rd_word_float(W, W_META_B2 + c);
                    float out_scale = as2 * rd_word_float(W, W_META_WS2 + c);
                    for (uint32_t k = 0; k < 16; ++k) acc[k] = 0;
                    for (uint32_t i = 0; i < 192; ++i)
                        for (uint32_t h = 0; h < 5; ++h)
                            for (uint32_t w = 0; w < 5; ++w) {
                                int16_t wt = rd_i16(W, W_OFF_W2 +
                                    (((c * 192 + i) * 5 + h) * 5 + w));
                                for (uint32_t tm = 0; tm < 4; ++tm)
                                    for (uint32_t tn = 0; tn < 4; ++tn) {
                                        int32_t qx = (int32_t)qtile[
                                            (i * 11 + (2 * tm + h)) * 11 + (2 * tn + w)];
                                                                                acc[tm * 4 + tn] += mac_shifted(qx, zp2, wt);
                                    }
                            }
                    for (uint32_t tm = 0; tm < 4; ++tm)
                        for (uint32_t tn = 0; tn < 4; ++tn)
                            ws[E_CONV2 + (c * 16 + (m0 + tm)) * 16 + (n0 + tn)] =
                                bias + (float)acc[tm * 4 + tn] * (out_scale * (float)(1 << ACC_SHIFT));
                }
            }
    }
    op_pow2(ws, E_POW3, E_CONV2, 49152);

    /* GDN3 1x1 conv 192->192, 16x16, spatial 8x8 tiles */
    {
        float as3 = rd_word_float(W, W_META_AS3);
        float inv3 = 1.0f / as3;
        int32_t zp3 = rd_word_i32(W, W_META_AZ3);
        for (uint32_t m0 = 0; m0 < 16; m0 += 8)
            for (uint32_t n0 = 0; n0 < 16; n0 += 8) {
                for (uint32_t i = 0; i < 192; ++i)
                    for (uint32_t tm = 0; tm < 8; ++tm)
                        for (uint32_t tn = 0; tn < 8; ++tn)
                            qtile[(i * 8 + tm) * 8 + tn] = q16_from_f32(
                                ws[E_POW3 + (i * 16 + (m0 + tm)) * 16 + (n0 + tn)],
                                inv3, zp3);
                for (uint32_t c = 0; c < 192; ++c) {
                    float bias = rd_word_float(W, W_META_B3 + c);
                    float out_scale = as3 * rd_word_float(W, W_META_WS3 + c);
                    for (uint32_t k = 0; k < 64; ++k) acc[k] = 0;
                    for (uint32_t i = 0; i < 192; ++i) {
                        int16_t wt = rd_i16(W, W_OFF_W3 + c * 192 + i);
                        for (uint32_t tm = 0; tm < 8; ++tm)
                            for (uint32_t tn = 0; tn < 8; ++tn) {
                                int32_t qx = (int32_t)qtile[(i * 8 + tm) * 8 + tn];
                                                                acc[tm * 8 + tn] += mac_shifted(qx, zp3, wt);
                            }
                    }
                    for (uint32_t tm = 0; tm < 8; ++tm)
                        for (uint32_t tn = 0; tn < 8; ++tn)
                            ws[E_CONV3 + (c * 16 + (m0 + tm)) * 16 + (n0 + tn)] =
                                bias + (float)acc[tm * 8 + tn] * (out_scale * (float)(1 << ACC_SHIFT));
                }
            }
    }
    op_sqrt(ws, E_SQRT3, E_CONV3, 49152);
    op_div1(ws, E_DIV3, E_SQRT3, 49152);
    op_mul(ws, E_MUL3, E_CONV2, E_DIV3, 49152);

    /* conv4: int16 192->192 5x5 stride2, 16x16 -> 8x8, spatial 4x4 tiles */
    {
        float as4 = rd_word_float(W, W_META_AS4);
        float inv4 = 1.0f / as4;
        int32_t zp4 = rd_word_i32(W, W_META_AZ4);
        for (uint32_t m0 = 0; m0 < 8; m0 += 4)
            for (uint32_t n0 = 0; n0 < 8; n0 += 4) {
                for (uint32_t i = 0; i < 192; ++i)
                    for (uint32_t r = 0; r < 11; ++r)
                        for (uint32_t s = 0; s < 11; ++s) {
                            int gi = (int)(2u * m0) - 2 + (int)r;
                            int gj = (int)(2u * n0) - 2 + (int)s;
                            float v = 0.0f;
                            if (gi >= 0 && gi < 16 && gj >= 0 && gj < 16)
                                v = ws[E_MUL3 + (i * 16 + (uint32_t)gi) * 16 + (uint32_t)gj];
                            qtile[(i * 11 + r) * 11 + s] = q16_from_f32(v, inv4, zp4);
                        }
                for (uint32_t c = 0; c < 192; ++c) {
                    float bias = rd_word_float(W, W_META_B4 + c);
                    float out_scale = as4 * rd_word_float(W, W_META_WS4 + c);
                    for (uint32_t k = 0; k < 16; ++k) acc[k] = 0;
                    for (uint32_t i = 0; i < 192; ++i)
                        for (uint32_t h = 0; h < 5; ++h)
                            for (uint32_t w = 0; w < 5; ++w) {
                                int16_t wt = rd_i16(W, W_OFF_W4 +
                                    (((c * 192 + i) * 5 + h) * 5 + w));
                                for (uint32_t tm = 0; tm < 4; ++tm)
                                    for (uint32_t tn = 0; tn < 4; ++tn) {
                                        int32_t qx = (int32_t)qtile[
                                            (i * 11 + (2 * tm + h)) * 11 + (2 * tn + w)];
                                                                                acc[tm * 4 + tn] += mac_shifted(qx, zp4, wt);
                                    }
                            }
                    for (uint32_t tm = 0; tm < 4; ++tm)
                        for (uint32_t tn = 0; tn < 4; ++tn)
                            ws[E_CONV4 + (c * 8 + (m0 + tm)) * 8 + (n0 + tn)] =
                                bias + (float)acc[tm * 4 + tn] * (out_scale * (float)(1 << ACC_SHIFT));
                }
            }
    }
    op_pow2(ws, E_POW5, E_CONV4, 12288);

    /* GDN5 1x1 conv 192->192, 8x8 whole input */
    {
        float as5 = rd_word_float(W, W_META_AS5);
        float inv5 = 1.0f / as5;
        int32_t zp5 = rd_word_i32(W, W_META_AZ5);
        LOAD_FULL_Q(E_POW5, 192, 8, 8, inv5, zp5);
        CONV1X1_FULL(E_CONV5, W_OFF_W5, W_META_WS5, W_META_B5,
                     as5, W_META_AZ5, 192, 192, 8, 8);
    }
    op_sqrt(ws, E_SQRT5, E_CONV5, 12288);
    op_div1(ws, E_DIV5, E_SQRT5, 12288);
    op_mul(ws, E_MUL5, E_CONV4, E_DIV5, 12288);

    /* conv6: int16 192->320 5x5 stride2, 8x8 -> 4x4 */
    {
        float as6 = rd_word_float(W, W_META_AS6);
        float inv6 = 1.0f / as6;
        int32_t zp6 = rd_word_i32(W, W_META_AZ6);
        LOAD_PAD_Q(E_MUL5, 192, 8, 8, 2, 12, inv6, zp6);
        CONV_PADDED(E_CONV6, W_OFF_W6, W_META_WS6, W_META_B6,
                    as6, W_META_AZ6, 192, 320, 4, 4, 12);
    }

    for (uint32_t i = 0; i < ENC_OUT_SIZE; ++i)
        result->out[i] = ws[E_CONV6 + i];
}

#ifndef LOCOD_FPGA
/* Host-only: build the DDR weight+metadata blob from params_int16.h */
void aidge_load_weights(int16_t *dst)
{
    unsigned char *b = (unsigned char *) dst;
#define CPW(k) memcpy(b + (size_t)W_OFF_W##k * 2, w##k, sizeof(w##k))
    CPW(0); CPW(1); CPW(2); CPW(3); CPW(4); CPW(5); CPW(6);
#undef CPW
#define CPF(k) do { \
        memcpy(b + (size_t)W_META_WS##k * 4, ws##k, sizeof(ws##k)); \
        memcpy(b + (size_t)W_META_B##k * 4, b##k, sizeof(b##k)); \
        float _as = as##k; int32_t _az = az##k; \
        memcpy(b + (size_t)W_META_AS##k * 4, &_as, 4); \
        memcpy(b + (size_t)W_META_AZ##k * 4, &_az, 4); \
    } while (0)
    CPF(0); CPF(1); CPF(2); CPF(3); CPF(4); CPF(5); CPF(6);
#undef CPF
    _Static_assert(sizeof(w0) == 14400 * 2, "layout w0");
    _Static_assert(sizeof(w2) == 921600 * 2, "layout w2");
    _Static_assert(sizeof(w4) == 921600 * 2, "layout w4");
    _Static_assert(sizeof(w6) == 1536000 * 2, "layout w6");
    _Static_assert(W_BLOB_BYTES == 7020216u, "layout blob");
}
#endif /* LOCOD_FPGA */
