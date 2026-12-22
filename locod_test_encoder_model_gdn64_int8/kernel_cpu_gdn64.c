/* ==========================================================================
 * kernel_cpu_gdn64.c -- PS-side helpers + NEON conv0/conv6 for GDN64 split
 * ==========================================================================
 * Only weights for the two PL layers (conv2, conv4) live in the DDR blob.
 * CPU stage kernels for conv0/conv6 are accelerated with ARM NEON when
 * available (16 output channels x 2 pixels per pass); scalar fallback comes
 * from g_a_gdn64_int8.c for desktop verification.
 * ========================================================================== */
#ifndef LOCOD_FPGA

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "io.h"
#include "params_gdn64_pl.h"
#include "params_gdn64_cpu.h"
#include "g_a_gdn64_int8.h"

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define GDN64_HAVE_NEON 1
#else
#define GDN64_HAVE_NEON 0
#endif

#if defined(__GNUC__) && !defined(__clang__)
#define GDN64_O3 __attribute__((optimize("O3")))
#else
#define GDN64_O3
#endif

void aidge_load_weights(void *dst)
{
    uint8_t *b = (uint8_t *)dst;
#define CPW(k) memcpy(b + (size_t)W_OFF_S##k##_BYTES, wS##k, sizeof(wS##k))
    CPW(2);
    CPW(4);
#undef CPW
#define CPF(k) do { \
        memcpy(b + (size_t)W_META_OSC##k * 4u, oscS##k, sizeof(oscS##k)); \
        memcpy(b + (size_t)W_META_BIAS##k * 4u, biasS##k, sizeof(biasS##k)); \
        float _as = as##k; int32_t _az = az##k; \
        memcpy(b + (size_t)W_META_AS##k * 4u, &_as, 4); \
        memcpy(b + (size_t)W_META_AZ##k * 4u, &_az, 4); \
    } while (0)
    CPF(2);
    CPF(4);
#undef CPF
    _Static_assert(sizeof(wS2) == 409600u / 4u * sizeof(uint32_t), "wS2 size");
    _Static_assert(sizeof(wS4) == 409600u / 4u * sizeof(uint32_t), "wS4 size");
    _Static_assert(W_BLOB_BYTES == 821264u, "blob layout");
    (void)oscC0; (void)oscC6;
}

#if GDN64_HAVE_NEON
/* 5x5 stride-2 uint8 input -> float32 output, int8 per-channel weights packed
 * [Cin,5,5,Cout].  16 output channels x 2 pixels per pass using vmlal_s16. */
static GDN64_O3 void conv_i8_to_f32_neon(
    const uint8_t *restrict x, float *restrict y,
    int cin, int hin, int win, int cout, int stride, int pad,
    int32_t zp, const int8_t *restrict w,
    const float *restrict osc, const float *restrict bias)
{
    const int k = 5;
    const int hout = (hin + 2 * pad - k) / stride + 1;
    const int wout = (win + 2 * pad - k) / stride + 1;
    const size_t hw_in = (size_t)hin * win;
    const size_t hw_out = (size_t)hout * wout;
    for (int c0 = 0; c0 < cout; c0 += 16) {
        for (int m = 0; m < hout; ++m) {
            for (int n = 0; n < wout; n += 2) {
                int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
                int32x4_t a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
                int32x4_t b0 = vdupq_n_s32(0), b1 = vdupq_n_s32(0);
                int32x4_t b2 = vdupq_n_s32(0), b3 = vdupq_n_s32(0);
                for (int i = 0; i < cin; ++i) {
                    for (int h = 0; h < 5; ++h) {
                        const int ih = m * stride - pad + h;
                        if (ih < 0 || ih >= hin) continue;
                        const uint8_t *xrow = x + (size_t)i * hw_in + (size_t)ih * win;
                        for (int ww = 0; ww < 5; ++ww) {
                            const int iwA = n * stride - pad + ww;
                            const int iwB = (n + 1) * stride - pad + ww;
                            const int32_t dA = (iwA >= 0 && iwA < win)
                                ? (int32_t)xrow[iwA] - zp : 0;
                            const int32_t dB = (iwB >= 0 && iwB < win)
                                ? (int32_t)xrow[iwB] - zp : 0;
                            const int8_t *wr = w +
                                ((size_t)(i * 25 + h * 5 + ww) * (size_t)cout) + c0;
                            int8x16_t wv = vld1q_s8(wr);
                            int16x8_t wlo = vmovl_s8(vget_low_s8(wv));
                            int16x8_t whi = vmovl_s8(vget_high_s8(wv));
                            int16x4_t w0 = vget_low_s16(wlo);
                            int16x4_t w1 = vget_high_s16(wlo);
                            int16x4_t w2 = vget_low_s16(whi);
                            int16x4_t w3 = vget_high_s16(whi);
                            int16x4_t vdA = vdup_n_s16((int16_t)dA);
                            int16x4_t vdB = vdup_n_s16((int16_t)dB);
                            a0 = vmlal_s16(a0, w0, vdA);
                            a1 = vmlal_s16(a1, w1, vdA);
                            a2 = vmlal_s16(a2, w2, vdA);
                            a3 = vmlal_s16(a3, w3, vdA);
                            b0 = vmlal_s16(b0, w0, vdB);
                            b1 = vmlal_s16(b1, w1, vdB);
                            b2 = vmlal_s16(b2, w2, vdB);
                            b3 = vmlal_s16(b3, w3, vdB);
                        }
                    }
                }
                int32_t ta[16], tb[16];
                vst1q_s32(ta + 0, a0); vst1q_s32(ta + 4, a1);
                vst1q_s32(ta + 8, a2); vst1q_s32(ta + 12, a3);
                vst1q_s32(tb + 0, b0); vst1q_s32(tb + 4, b1);
                vst1q_s32(tb + 8, b2); vst1q_s32(tb + 12, b3);
                for (int c = 0; c < 16; ++c) {
                    const int cc = c0 + c;
                    const size_t off = (size_t)cc * hw_out +
                                       (size_t)m * wout + (size_t)n;
                    y[off] = (float)ta[c] * osc[cc] + bias[cc];
                    y[off + 1] = (float)tb[c] * osc[cc] + bias[cc];
                }
            }
        }
    }
}
#endif

void gdn64_opt_conv0(const uint8_t *x, float *y)
{
#if GDN64_HAVE_NEON
    conv_i8_to_f32_neon(x, y, 3, 64, 64, 128, 2, 2, azC0,
                        wC0_I8, oscC0, biasC0);
#else
    gdn64_cpu_conv0(x, y);
#endif
}

void gdn64_opt_conv6(const uint8_t *x, float *y)
{
#if GDN64_HAVE_NEON
    conv_i8_to_f32_neon(x, y, 128, 8, 8, 192, 2, 2, azC6,
                        wC6_I8, oscC6, biasC6);
#else
    gdn64_cpu_conv6(x, y);
#endif
}

#endif /* !LOCOD_FPGA */
