/* ==========================================================================
 * kernel_cpu.c -- fixed-point int8 spatial convs + float GDN CPU kernel
 * ==========================================================================
 * Bit-exact reference for the CPU/FPGA split architecture:
 *   - conv0/2/4/6: int8 operands, int32 integer accumulation, float dequant
 *     output = bias + (float)acc * (act_scale * weight_scale[c])
 *   - conv1/3/5 (GDN 1x1) and Pow/Sqrt/Div/Mul: float32 on CPU
 *   - weight layout matches the PL blob (spatial weights [Cin,5,5,Cout],
 *     packed 4 int8 per word), so CPU and PL consume identical values.
 * ========================================================================== */
#ifndef LOCOD_FPGA

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#include "io.h"
#include "params_int8.h"

#if defined(__GNUC__) && !defined(__clang__)
#  define CPU_O3 __attribute__((optimize("O3")))
#else
#  define CPU_O3
#endif

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#  include <arm_neon.h>
#  define HAVE_NEON 1
#else
#  define HAVE_NEON 0
#endif

/* ---------------------------------------------------------------- helpers */

static inline int8_t q8_from_f32(float x, float inv_scale, int32_t zp)
{
    float v = x * inv_scale + (float)zp;
    if (v >= 127.0f)
        return (int8_t)127;
    if (v <= -128.0f)
        return (int8_t)-128;
    int32_t q = (int32_t)(v + (v >= 0.0f ? 0.5f : -0.5f));
    if (q > 127)
        q = 127;
    if (q < -128)
        q = -128;
    return (int8_t)q;
}

static inline float rd_word_float(const uint32_t *base, uint32_t word_idx)
{
    union { uint32_t u; float f; } v;
    v.u = base[word_idx];
    return v.f;
}

static inline int32_t rd_word_i32(const uint32_t *base, uint32_t word_idx)
{
    return (int32_t)base[word_idx];
}

/* Quantize a padded td x td input patch from float workspace CHW into qtile.
 * Global top-left of the patch is (r0, s0) in the hin x win image; out-of-
 * bounds positions are zero (ONNX Conv padding=2). */
static CPU_O3 void load_patch_q(int8_t *qtile, const float *ws, uint32_t base,
                         int cin, int hin, int win, int r0, int s0, int td,
                         float inv_scale, int32_t zp)
{
    for (int i = 0; i < cin; ++i) {
        const float *src = ws + base + (size_t)i * hin * win;
        int8_t *dst = qtile + (size_t)i * td * td;
        for (int r = 0; r < td; ++r) {
            int gi = r0 + r;
            for (int s = 0; s < td; ++s) {
                int gj = s0 + s;
                float v = 0.0f;
                if ((unsigned)gi < (unsigned)hin && (unsigned)gj < (unsigned)win)
                    v = src[(size_t)gi * win + gj];
                dst[(size_t)r * td + s] = q8_from_f32(v, inv_scale, zp);
            }
        }
    }
}

/* Scalar spatial 5x5 stride-2 conv on one tile. */
static void spatial_tile_scalar(float *out, const int8_t *qtile,
                                const int8_t *w, const float *bias,
                                const float *osc, int cin, int cout, int td,
                                int hout, int wout, int hfull, int wfull,
                                int m0, int n0, int32_t zp,
                                int c_begin, int c_end)
{
    int32_t acc[1024];
    const int npix = hout * wout;
    for (int c = c_begin; c < c_end; ++c) {
        for (int k = 0; k < npix; ++k)
            acc[k] = 0;
        for (int i = 0; i < cin; ++i) {
            const int8_t *qci = qtile + (size_t)i * td * td;
            const int8_t *wci = w + (size_t)i * 25 * cout + c;
            for (int h = 0; h < 5; ++h) {
                for (int ww = 0; ww < 5; ++ww) {
                    int32_t wt = (int32_t)wci[(size_t)(h * 5 + ww) * cout];
                    for (int m = 0; m < hout; ++m) {
                        const int8_t *qr = qci + (size_t)(2 * m + h) * td + ww;
                        for (int n = 0; n < wout; ++n) {
                            int32_t d = (int32_t)qr[2 * n] - zp;
                            acc[m * wout + n] += d * wt;
                        }
                    }
                }
            }
        }
        for (int m = 0; m < hout; ++m) {
            float *orow = out + ((size_t)c * hfull + (m0 + m)) * wfull + n0;
            for (int n = 0; n < wout; ++n)
                orow[n] = bias[c] + (float)acc[m * wout + n] * osc[c];
        }
    }
}

/* GDN 1x1 float conv: input/out CHW [C,HW], weight reordered [Cin,Cout]. */
static void gdn_conv1x1_scalar(float *out, const float *in,
                               const float *w, const float *bias,
                               int cin, int cout, int hw,
                               int p_begin, int p_end)
{
    float acc[320];
    for (int p = p_begin; p < p_end; ++p) {
        for (int c = 0; c < cout; ++c)
            acc[c] = bias[c];
        for (int i = 0; i < cin; ++i) {
            float x = in[(size_t)i * hw + p];
            const float *wr = w + (size_t)i * cout;
            for (int c = 0; c < cout; ++c)
                acc[c] += x * wr[c];
        }
        for (int c = 0; c < cout; ++c)
            out[(size_t)c * hw + p] = acc[c];
    }
}

#if HAVE_NEON
/* 16 output channels x 2 spatial pixels per pass; shares weight loads. */
#define NEON_TAP(WW) do { \
    int8x16_t wv = vld1q_s8(wrow + (size_t)(WW) * cout); \
    int16x8_t wlo = vmovl_s8(vget_low_s8(wv)); \
    int16x8_t whi = vmovl_s8(vget_high_s8(wv)); \
    int16x4_t w0 = vget_low_s16(wlo); \
    int16x4_t w1 = vget_high_s16(wlo); \
    int16x4_t w2 = vget_low_s16(whi); \
    int16x4_t w3 = vget_high_s16(whi); \
    int16x4_t d0 = vdup_n_s16((int16_t)((int32_t)qrow[(WW)] - zp)); \
    int16x4_t d1 = vdup_n_s16((int16_t)((int32_t)qrow[(WW) + 2] - zp)); \
    a0 = vmlal_s16(a0, w0, d0); a1 = vmlal_s16(a1, w1, d0); \
    a2 = vmlal_s16(a2, w2, d0); a3 = vmlal_s16(a3, w3, d0); \
    b0 = vmlal_s16(b0, w0, d1); b1 = vmlal_s16(b1, w1, d1); \
    b2 = vmlal_s16(b2, w2, d1); b3 = vmlal_s16(b3, w3, d1); \
} while (0)


static CPU_O3 void spatial_tile_neon(float *out, const int8_t *qtile,
                              const int8_t *w, const float *bias,
                              const float *osc, int cin, int cout, int td,
                              int hout, int wout, int hfull, int wfull,
                              int m0, int n0, int32_t zp,
                              int c_begin, int c_end)
{
    const int npix = hout * wout;
    for (int c0 = c_begin; c0 < c_end; c0 += 16) {
        for (int p0 = 0; p0 < npix; p0 += 2) {
            int m = p0 / wout;
            int n = p0 - m * wout;
            int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
            int32x4_t a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
            int32x4_t b0 = vdupq_n_s32(0), b1 = vdupq_n_s32(0);
            int32x4_t b2 = vdupq_n_s32(0), b3 = vdupq_n_s32(0);
            for (int i = 0; i < cin; ++i) {
                const int8_t *qci = qtile + (size_t)i * td * td;
                const int8_t *wci = w + (size_t)i * 25 * cout + c0;
                for (int h = 0; h < 5; ++h) {
                    const int8_t *qrow = qci + (size_t)(2 * m + h) * td + 2 * n;
                    const int8_t *wrow = wci + (size_t)(h * 5) * cout;
                    NEON_TAP(0);
                    NEON_TAP(1);
                    NEON_TAP(2);
                    NEON_TAP(3);
                    NEON_TAP(4);
                }
            }
            int32_t ta[16], tb[16];
            vst1q_s32(ta + 0, a0);
            vst1q_s32(ta + 4, a1);
            vst1q_s32(ta + 8, a2);
            vst1q_s32(ta + 12, a3);
            vst1q_s32(tb + 0, b0);
            vst1q_s32(tb + 4, b1);
            vst1q_s32(tb + 8, b2);
            vst1q_s32(tb + 12, b3);
            for (int k = 0; k < 16; ++k) {
                int c = c0 + k;
                float *orow = out + ((size_t)c * hfull + (m0 + m)) * wfull + n0 + n;
                orow[0] = bias[c] + (float)ta[k] * osc[c];
                orow[1] = bias[c] + (float)tb[k] * osc[c];
            }
        }
    }
}

/* GDN 1x1 float conv: 16 output channels x 2 pixels per pass. */
static CPU_O3 void gdn_conv1x1_neon(float *out, const float *in,
                             const float *w, const float *bias,
                             int cin, int cout, int hw,
                             int p_begin, int p_end)
{
    for (int c0 = 0; c0 < cout; c0 += 16) {
        for (int p = p_begin; p < p_end; p += 2) {
            float32x4_t a0 = vld1q_f32(bias + c0 + 0);
            float32x4_t a1 = vld1q_f32(bias + c0 + 4);
            float32x4_t a2 = vld1q_f32(bias + c0 + 8);
            float32x4_t a3 = vld1q_f32(bias + c0 + 12);
            float32x4_t b0 = a0, b1 = a1, b2 = a2, b3 = a3;
            for (int i = 0; i < cin; ++i) {
                float x0 = in[(size_t)i * hw + p];
                float x1 = in[(size_t)i * hw + p + 1];
                const float *wr = w + (size_t)i * cout + c0;
                float32x4_t w0 = vld1q_f32(wr + 0);
                float32x4_t w1 = vld1q_f32(wr + 4);
                float32x4_t w2 = vld1q_f32(wr + 8);
                float32x4_t w3 = vld1q_f32(wr + 12);
                a0 = vmlaq_n_f32(a0, w0, x0);
                a1 = vmlaq_n_f32(a1, w1, x0);
                a2 = vmlaq_n_f32(a2, w2, x0);
                a3 = vmlaq_n_f32(a3, w3, x0);
                b0 = vmlaq_n_f32(b0, w0, x1);
                b1 = vmlaq_n_f32(b1, w1, x1);
                b2 = vmlaq_n_f32(b2, w2, x1);
                b3 = vmlaq_n_f32(b3, w3, x1);
            }
            float ta[16], tb[16];
            vst1q_f32(ta + 0, a0);
            vst1q_f32(ta + 4, a1);
            vst1q_f32(ta + 8, a2);
            vst1q_f32(ta + 12, a3);
            vst1q_f32(tb + 0, b0);
            vst1q_f32(tb + 4, b1);
            vst1q_f32(tb + 8, b2);
            vst1q_f32(tb + 12, b3);
            for (int k = 0; k < 16; ++k) {
                out[(size_t)(c0 + k) * hw + p] = ta[k];
                out[(size_t)(c0 + k) * hw + p + 1] = tb[k];
            }
        }
    }
}
#endif /* HAVE_NEON */

static inline void spatial_tile(float *out, const int8_t *qtile,
                                const int8_t *w, const float *bias,
                                const float *osc, int cin, int cout, int td,
                                int hout, int wout, int hfull, int wfull,
                                int m0, int n0, int32_t zp,
                                int c_begin, int c_end)
{
#if HAVE_NEON
    spatial_tile_neon(out, qtile, w, bias, osc, cin, cout, td,
                      hout, wout, hfull, wfull, m0, n0, zp, c_begin, c_end);
#else
    spatial_tile_scalar(out, qtile, w, bias, osc, cin, cout, td,
                        hout, wout, hfull, wfull, m0, n0, zp, c_begin, c_end);
#endif
}

static inline void gdn_conv1x1_range(float *out, const float *in,
                                     const float *w, const float *bias,
                                     int cin, int cout, int hw,
                                     int p_begin, int p_end)
{
#if HAVE_NEON
    gdn_conv1x1_neon(out, in, w, bias, cin, cout, hw, p_begin, p_end);
#else
    gdn_conv1x1_scalar(out, in, w, bias, cin, cout, hw, p_begin, p_end);
#endif
}
static inline void gdn_conv1x1(float *out, const float *in,
                               const float *w, const float *bias,
                               int cin, int cout, int hw)
{
    gdn_conv1x1_range(out, in, w, bias, cin, cout, hw, 0, hw);
}

static CPU_O3 void op_pow2_pix(float *ws, uint32_t out_e, uint32_t in_e,
                               int nch, int hw, int p_begin, int p_end)
{
    for (int c = 0; c < nch; ++c) {
        uint32_t off = (uint32_t)c * (uint32_t)hw;
        for (int p = p_begin; p < p_end; ++p) {
            float x = ws[in_e + off + (uint32_t)p];
            ws[out_e + off + (uint32_t)p] = x * x;
        }
    }
}
static CPU_O3 void op_sqrt_pix(float *ws, uint32_t out_e, uint32_t in_e,
                               int nch, int hw, int p_begin, int p_end)
{
    for (int c = 0; c < nch; ++c) {
        uint32_t off = (uint32_t)c * (uint32_t)hw;
        for (int p = p_begin; p < p_end; ++p) {
            float x = ws[in_e + off + (uint32_t)p];
            ws[out_e + off + (uint32_t)p] = x > 0.0f ? sqrtf(x) : 0.0f;
        }
    }
}
static CPU_O3 void op_div1_pix(float *ws, uint32_t out_e, uint32_t in_e,
                               int nch, int hw, int p_begin, int p_end)
{
    for (int c = 0; c < nch; ++c) {
        uint32_t off = (uint32_t)c * (uint32_t)hw;
        for (int p = p_begin; p < p_end; ++p)
            ws[out_e + off + (uint32_t)p] = 1.0f / ws[in_e + off + (uint32_t)p];
    }
}
static CPU_O3 void op_mul_pix(float *ws, uint32_t out_e, uint32_t a_e,
                              uint32_t b_e, int nch, int hw,
                              int p_begin, int p_end)
{
    for (int c = 0; c < nch; ++c) {
        uint32_t off = (uint32_t)c * (uint32_t)hw;
        for (int p = p_begin; p < p_end; ++p)
            ws[out_e + off + (uint32_t)p] =
                ws[a_e + off + (uint32_t)p] * ws[b_e + off + (uint32_t)p];
    }
}

/* ------------------------------------------------------------- main path */

enum ws_offsets {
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

/* Run one spatial layer (0/2/4/6) for output channels [c_begin,c_end). */
void forward_cpu_spatial(float *ws, int layer, int c_begin, int c_end)
{
    int8_t qtile[27648];
    int cout_full = (layer == 6) ? 320 : 192;
    if (c_begin < 0) c_begin = 0;
    if (c_end > cout_full) c_end = cout_full;
    if (c_begin >= c_end) return;

    if (layer == 0) {
        load_patch_q(qtile, ws, WS_IN_E, 3, 64, 64, -2, -2, 68, 1.0f / as0, az0);
        spatial_tile(ws + E_CONV0, qtile, wS0_I8, biasS0, oscS0,
                     3, 192, 68, 32, 32, 32, 32, 0, 0, az0, c_begin, c_end);
    } else if (layer == 2) {
        for (int m0 = 0; m0 < 16; m0 += 4) {
            for (int n0 = 0; n0 < 16; n0 += 4) {
                load_patch_q(qtile, ws, E_MUL1, 192, 32, 32, 2 * m0 - 2,
                             2 * n0 - 2, 11, 1.0f / as2, az2);
                spatial_tile(ws + E_CONV2, qtile, wS2_I8, biasS2, oscS2,
                             192, 192, 11, 4, 4, 16, 16, m0, n0, az2,
                             c_begin, c_end);
            }
        }
    } else if (layer == 4) {
        for (int m0 = 0; m0 < 8; m0 += 4) {
            for (int n0 = 0; n0 < 8; n0 += 4) {
                load_patch_q(qtile, ws, E_MUL3, 192, 16, 16, 2 * m0 - 2,
                             2 * n0 - 2, 11, 1.0f / as4, az4);
                spatial_tile(ws + E_CONV4, qtile, wS4_I8, biasS4, oscS4,
                             192, 192, 11, 4, 4, 8, 8, m0, n0, az4,
                             c_begin, c_end);
            }
        }
    } else if (layer == 6) {
        load_patch_q(qtile, ws, E_MUL5, 192, 8, 8, -2, -2, 12, 1.0f / as6, az6);
        spatial_tile(ws + E_CONV6, qtile, wS6_I8, biasS6, oscS6,
                     192, 320, 12, 4, 4, 4, 4, 0, 0, az6, c_begin, c_end);
    }
}

/* Same but for a range of spatial tiles of tiled layers 2/4 (all channels
 * or [c_begin,c_end)); used to split work across the two ARM cores. */
void forward_cpu_spatial_tiles(float *ws, int layer, int tile_begin,
                               int tile_end, int c_begin, int c_end)
{
    int8_t qtile[27648];
    int cout_full = (layer == 6) ? 320 : 192;
    if (c_begin < 0) c_begin = 0;
    if (c_end > cout_full) c_end = cout_full;
    if (c_begin >= c_end) return;

    if (layer == 2) {
        int ntiles = 16;
        if (tile_begin < 0) tile_begin = 0;
        if (tile_end > ntiles) tile_end = ntiles;
        for (int t = tile_begin; t < tile_end; ++t) {
            int m0 = 4 * (t / 4);
            int n0 = 4 * (t % 4);
            load_patch_q(qtile, ws, E_MUL1, 192, 32, 32, 2 * m0 - 2,
                         2 * n0 - 2, 11, 1.0f / as2, az2);
            spatial_tile(ws + E_CONV2, qtile, wS2_I8, biasS2, oscS2,
                         192, 192, 11, 4, 4, 16, 16, m0, n0, az2,
                         c_begin, c_end);
        }
    } else if (layer == 4) {
        int ntiles = 4;
        if (tile_begin < 0) tile_begin = 0;
        if (tile_end > ntiles) tile_end = ntiles;
        for (int t = tile_begin; t < tile_end; ++t) {
            int m0 = 4 * (t / 2);
            int n0 = 4 * (t % 2);
            load_patch_q(qtile, ws, E_MUL3, 192, 16, 16, 2 * m0 - 2,
                         2 * n0 - 2, 11, 1.0f / as4, az4);
            spatial_tile(ws + E_CONV4, qtile, wS4_I8, biasS4, oscS4,
                         192, 192, 11, 4, 4, 8, 8, m0, n0, az4,
                         c_begin, c_end);
        }
    } else {
        forward_cpu_spatial(ws, layer, c_begin, c_end);
    }
}

/* Run GDN stage 1/3/5 on a pixel range [p_begin,p_end); all channels. */
void forward_cpu_gdn_range(float *ws, int stage, int p_begin, int p_end)
{
    if (stage == 1) {
        op_pow2_pix(ws, E_POW1, E_CONV0, 192, 1024, p_begin, p_end);
        gdn_conv1x1_range(ws + E_CONV1, ws + E_POW1, wG1, biasG1, 192, 192,
                          1024, p_begin, p_end);
        op_sqrt_pix(ws, E_SQRT1, E_CONV1, 192, 1024, p_begin, p_end);
        op_div1_pix(ws, E_DIV1, E_SQRT1, 192, 1024, p_begin, p_end);
        op_mul_pix(ws, E_MUL1, E_CONV0, E_DIV1, 192, 1024, p_begin, p_end);
    } else if (stage == 3) {
        op_pow2_pix(ws, E_POW3, E_CONV2, 192, 256, p_begin, p_end);
        gdn_conv1x1_range(ws + E_CONV3, ws + E_POW3, wG3, biasG3, 192, 192,
                          256, p_begin, p_end);
        op_sqrt_pix(ws, E_SQRT3, E_CONV3, 192, 256, p_begin, p_end);
        op_div1_pix(ws, E_DIV3, E_SQRT3, 192, 256, p_begin, p_end);
        op_mul_pix(ws, E_MUL3, E_CONV2, E_DIV3, 192, 256, p_begin, p_end);
    } else if (stage == 5) {
        op_pow2_pix(ws, E_POW5, E_CONV4, 192, 64, p_begin, p_end);
        gdn_conv1x1_range(ws + E_CONV5, ws + E_POW5, wG5, biasG5, 192, 192,
                          64, p_begin, p_end);
        op_sqrt_pix(ws, E_SQRT5, E_CONV5, 192, 64, p_begin, p_end);
        op_div1_pix(ws, E_DIV5, E_SQRT5, 192, 64, p_begin, p_end);
        op_mul_pix(ws, E_MUL5, E_CONV4, E_DIV5, 192, 64, p_begin, p_end);
    }
}

void forward_cpu_gdn(float *ws, int stage)
{
    int hw = (stage == 1) ? 1024 : (stage == 3 ? 256 : 64);
    forward_cpu_gdn_range(ws, stage, 0, hw);
}

void forward_cpu_finish(float *ws, struct result_encoder *result)
{
    for (uint32_t i = 0; i < ENC_OUT_SIZE; ++i)
        result->out[i] = ws[E_CONV6 + i];
}

void forward_cpu(struct param_encoder *param, struct result_encoder *result)
{
    float *ws = (float *)((char *)param + param->ws_off);
    for (uint32_t i = 0; i < ENC_IN_SIZE; ++i)
        ws[WS_IN_E + i] = param->in[i];
    forward_cpu_spatial(ws, 0, 0, 192);
    forward_cpu_gdn(ws, 1);
    forward_cpu_spatial(ws, 2, 0, 192);
    forward_cpu_gdn(ws, 3);
    forward_cpu_spatial(ws, 4, 0, 192);
    forward_cpu_gdn(ws, 5);
    forward_cpu_spatial(ws, 6, 0, 320);
    forward_cpu_finish(ws, result);
}

/* Build the PL DDR weight+metadata blob from the generated header arrays. */
void aidge_load_weights(void *dst)
{
    uint8_t *b = (uint8_t *)dst;
#define CPW(k) memcpy(b + (size_t)W_OFF_S##k##_BYTES, wS##k, sizeof(wS##k))
    CPW(0);
    CPW(2);
    CPW(4);
    CPW(6);
#undef CPW
#define CPF(k) do { \
        memcpy(b + (size_t)W_META_OSC##k * 4, oscS##k, sizeof(oscS##k)); \
        memcpy(b + (size_t)W_META_BIAS##k * 4, biasS##k, sizeof(biasS##k)); \
        float _as = as##k; int32_t _az = az##k; \
        memcpy(b + (size_t)W_META_AS##k * 4, &_as, 4); \
        memcpy(b + (size_t)W_META_AZ##k * 4, &_az, 4); \
    } while (0)
    CPF(0);
    CPF(2);
    CPF(4);
    CPF(6);
#undef CPF
    (void)rd_word_float;
    (void)rd_word_i32;
    _Static_assert(sizeof(wS0) == 14400 / 4 * sizeof(uint32_t), "wS0");
    _Static_assert(sizeof(wS2) == 921600 / 4 * sizeof(uint32_t), "wS2");
    _Static_assert(sizeof(wS4) == 921600 / 4 * sizeof(uint32_t), "wS4");
    _Static_assert(sizeof(wS6) == 1536000 / 4 * sizeof(uint32_t), "wS6");
    _Static_assert(W_BLOB_BYTES == 3400800u, "blob layout");
}

#endif /* !LOCOD_FPGA */
