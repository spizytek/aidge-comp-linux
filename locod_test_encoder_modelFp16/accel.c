/* ==========================================================================
 * accel.c  --  fp16 factorized-prior encoder for LoCod (PYNQ-Z2)
 * ==========================================================================
 * Tiled version: local input tiles are decoded to float in on-chip memory
 * (BRAM under --memory-allocation-policy=LSS) and reused across output
 * channels / spatial outputs. External DDR access remains 32-bit packed
 * (two fp16 values per aligned uint32_t word; 16-bit scalar DDR accesses
 * alias adjacent halves on this memory port).
 *
 * Numerics are unchanged from the untiled fp16 port:
 *   - weights/activations stored as IEEE-754 binary16 (uint16_t fp16_t)
 *   - conv/GDN arithmetic in float32 with fp16 round-to-nearest-even on
 *     every store
 *   - pow(x,2) -> x*x; sqrt -> sqrt_fp32
 *   - per-output accumulation order (i, h, w) preserved
 *
 * Tiling (every local array kept below 32768 words so the BRAM address
 * never uses ADDR15; larger arrays tripped Vivado DRC REQP-1962):
 *   conv0  : whole padded input  3 x 68 x 68  floats (tile[13872])
 *   GDN1   : spatial 8x8 tiles of 32x32 activation (patch 192 x 8 x 8)
 *   conv2  : spatial 4x4 output tiles (16 tiles), padded patch 192 x 11 x 11 (23232)
 *   GDN3   : spatial 8x8 tiles of 16x16 activation (patch 192 x 8 x 8 = 12288)
 *   conv4  : spatial 4x4 output tiles (4 tiles), padded patch 192 x 11 x 11 (23232)
 *   GDN5   : whole input 192 x 8 x 8 (12288)
 *   conv6  : whole padded input 192 x 12 x 12 (27648 = tile max)
 * ========================================================================== */

#include <stddef.h>
#include <string.h>
#include <math.h>

#include "io.h"

#ifndef LOCOD_FPGA
#include "params.h"
#endif

/* --- IEEE-754 binary16 <-> float, pure bit operations ------------------- */
typedef union { float f; uint32_t u; } f32_bits_t;

static inline float f16_to_f32(fp16_t h)
{
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t bits;
    f32_bits_t v;

    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t e = 113u;          /* 127 - 14 */
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                e--;
            }
            mant &= 0x03ffu;
            bits = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | (mant ? 0x00400000u : 0u);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    v.u = bits;
    return v.f;
}

static inline fp16_t f32_to_f16(float f)
{
    f32_bits_t v;
    uint32_t u, abs;
    uint16_t sign;
    int exp;

    v.f = f;
    u = v.u;
    sign = (uint16_t)((u >> 16) & 0x8000u);
    abs = u & 0x7fffffffu;

    if (abs >= 0x7f800000u) {
        if (abs > 0x7f800000u)
            return (fp16_t)(sign | 0x7e00u);
        return (fp16_t)(sign | 0x7c00u);
    }
    if (abs == 0u)
        return sign;

    exp = (int)(abs >> 23) - 127;

    if (abs < 0x38800000u) {                   /* subnormal or underflow */
        uint32_t mant, remmask, rem, q, half;
        int d;
        if (exp < -25)
            return sign;
        mant = (abs & 0x007fffffu) | 0x00800000u;
        d = -1 - exp;
        remmask = (1u << d) - 1u;
        rem = mant & remmask;
        q = mant >> d;
        half = 1u << (d - 1);
        if (rem > half || (rem == half && (q & 1u)))
            q++;
        if (q > 0x0400u)
            q = 0x0400u;
        return (fp16_t)(sign | (uint16_t)q);
    }

    if (exp > 15)
        return (fp16_t)(sign | 0x7c00u);

    {
        uint32_t mant = abs & 0x007fffffu;
        uint32_t h_exp = (uint32_t)(exp + 15);
        uint32_t m = mant >> 13;
        uint32_t rem = mant & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
            m++;
            if (m == 0x0400u) {
                m = 0;
                h_exp++;
                if (h_exp >= 31u)
                    return (fp16_t)(sign | 0x7c00u);
            }
        }
        return (fp16_t)(sign | (h_exp << 10) | m);
    }
}

/* --- 32-bit aligned external-memory access, two fp16 per word ----------- */
static inline fp16_t rd16(const uint32_t *base, uint32_t idx)
{
    uint32_t word = base[idx >> 1];
    if (idx & 1u)
        return (fp16_t)(word >> 16);
    return (fp16_t)(word & 0xffffu);
}

static inline void wr16(uint32_t *base, uint32_t idx, fp16_t val)
{
    uint32_t k = idx >> 1;
    uint32_t cur = base[k];
    if (idx & 1u)
        base[k] = (cur & 0x0000ffffu) | ((uint32_t)val << 16);
    else
        base[k] = (cur & 0xffff0000u) | (uint32_t)val;
}

static inline float rd_f32(const uint32_t *base, uint32_t idx)
{
    return f16_to_f32(rd16(base, idx));
}

static inline void wr_f32(uint32_t *base, uint32_t idx, float val)
{
    wr16(base, idx, f32_to_f16(val));
}

/* --- sqrt_fp32: same Newton iteration as the fp32 encoder port ---------- */
#define SQRT_ITER 5

static inline float sqrt_fp32(float x)
{
    float y;
    float scale;
    float r;
    int i;

    if (x <= 0.0f)
        return 0.0f;

    y     = x;
    scale = 1.0f;
    while (y >= 4.0f) { y *= 0.25f; scale *= 2.0f; }
    while (y <  1.0f) { y *= 4.0f;  scale *= 0.5f; }

    r = 0.5f * (1.0f + y);
    for (i = 0; i < SQRT_ITER; ++i)
        r = 0.5f * (r + y / r);

    return r * scale;
}

/* --- elementwise GDN helpers on packed DDR workspace --------------------- */
static inline void op_pow2(uint32_t *ws, uint32_t out_e, uint32_t in_e, uint32_t n)
{
    uint32_t ob = out_e >> 1, ib = in_e >> 1;
    for (uint32_t k = 0; k < (n >> 1); ++k) {
        uint32_t iw = ws[ib + k];
        float a = f16_to_f32((fp16_t)(iw & 0xffffu));
        float b = f16_to_f32((fp16_t)(iw >> 16));
        uint32_t lo = (uint32_t) f32_to_f16(a * a);
        uint32_t hi = (uint32_t) f32_to_f16(b * b);
        ws[ob + k] = lo | (hi << 16);
    }
}

static inline void op_sqrt(uint32_t *ws, uint32_t out_e, uint32_t in_e, uint32_t n)
{
    uint32_t ob = out_e >> 1, ib = in_e >> 1;
    for (uint32_t k = 0; k < (n >> 1); ++k) {
        uint32_t iw = ws[ib + k];
        float a = sqrt_fp32(f16_to_f32((fp16_t)(iw & 0xffffu)));
        float b = sqrt_fp32(f16_to_f32((fp16_t)(iw >> 16)));
        uint32_t lo = (uint32_t) f32_to_f16(a);
        uint32_t hi = (uint32_t) f32_to_f16(b);
        ws[ob + k] = lo | (hi << 16);
    }
}

static inline void op_div_const(uint32_t *ws, const uint32_t *W,
                                uint32_t out_e, uint32_t in_e, uint32_t n,
                                uint32_t const_off)
{
    uint32_t ob = out_e >> 1, ib = in_e >> 1;
    float c = f16_to_f32(rd16(W, const_off));
    for (uint32_t k = 0; k < (n >> 1); ++k) {
        uint32_t iw = ws[ib + k];
        float a = c / f16_to_f32((fp16_t)(iw & 0xffffu));
        float b = c / f16_to_f32((fp16_t)(iw >> 16));
        uint32_t lo = (uint32_t) f32_to_f16(a);
        uint32_t hi = (uint32_t) f32_to_f16(b);
        ws[ob + k] = lo | (hi << 16);
    }
}

static inline void op_mul(uint32_t *ws, uint32_t out_e,
                          uint32_t in_a_e, uint32_t in_b_e, uint32_t n)
{
    uint32_t ob = out_e >> 1, ab = in_a_e >> 1, bb = in_b_e >> 1;
    for (uint32_t k = 0; k < (n >> 1); ++k) {
        uint32_t aw = ws[ab + k], bw = ws[bb + k];
        float a = f16_to_f32((fp16_t)(aw & 0xffffu)) *
                  f16_to_f32((fp16_t)(bw & 0xffffu));
        float b = f16_to_f32((fp16_t)(aw >> 16)) *
                  f16_to_f32((fp16_t)(bw >> 16));
        uint32_t lo = (uint32_t) f32_to_f16(a);
        uint32_t hi = (uint32_t) f32_to_f16(b);
        ws[ob + k] = lo | (hi << 16);
    }
}

/* --- tile load helpers (tile is a local BRAM-backed array) --------------- */
#define LOAD_FULL(IN_BASE, CIN, HH, WW)                               \
    for (uint32_t i = 0; i < (CIN); ++i)                              \
        for (uint32_t r = 0; r < (HH); ++r)                           \
            for (uint32_t s = 0; s < (WW); ++s)                       \
                tile[(i * (HH) + r) * (WW) + s] =                     \
                    rd_f32(ws, (IN_BASE) + (i * (HH) + r) * (WW) + s);

#define LOAD_PAD(IN_BASE, CIN, HIN, WIN, PAD, TD)                     \
    for (uint32_t i = 0; i < (CIN); ++i)                              \
        for (uint32_t r = 0; r < (TD); ++r)                           \
            for (uint32_t s = 0; s < (TD); ++s) {                     \
                int gi = (int)r - (int)(PAD);                         \
                int gj = (int)s - (int)(PAD);                         \
                float v = 0.0f;                                       \
                if (gi >= 0 && gi < (int)(HIN) &&                     \
                    gj >= 0 && gj < (int)(WIN))                       \
                    v = rd_f32(ws, (IN_BASE) +                        \
                        (i * (HIN) + (uint32_t)gi) * (WIN) +          \
                        (uint32_t)gj);                                \
                tile[(i * (TD) + r) * (TD) + s] = v;                  \
            }

/* --- tiled padded 5x5 stride-2 conv (conv0, conv4, conv6) --------------- */
#define CONV_PADDED(OUT_BASE, W_OFF_W, W_OFF_B, CIN, COUT, HOUT, WOUT, TD) \
    for (uint32_t c = 0; c < (COUT); ++c) {                           \
        float bias = rd_f32(W, (W_OFF_B) + c);                        \
        for (uint32_t m = 0; m < (HOUT); ++m)                         \
            for (uint32_t n = 0; n < (WOUT); ++n)                     \
                acc[m * (WOUT) + n] = bias;                           \
        for (uint32_t i = 0; i < (CIN); ++i)                          \
            for (uint32_t h = 0; h < 5; ++h)                          \
                for (uint32_t w = 0; w < 5; ++w) {                    \
                    float wt = rd_f32(W, (W_OFF_W) +                  \
                        ((((c * (CIN) + i) * 5 + h) * 5) + w));       \
                    for (uint32_t m = 0; m < (HOUT); ++m)             \
                        for (uint32_t n = 0; n < (WOUT); ++n)         \
                            acc[m * (WOUT) + n] +=                    \
                                tile[(i * (TD) + (2 * m + h)) * (TD) + \
                                     (2 * n + w)] * wt;               \
                }                                                     \
        for (uint32_t m = 0; m < (HOUT); ++m)                         \
            for (uint32_t n = 0; n < (WOUT); ++n)                     \
                wr_f32(ws, (OUT_BASE) +                               \
                    ((c * (HOUT) + m) * (WOUT) + n),                  \
                    acc[m * (WOUT) + n]);                             \
    }

/* --- tiled 1x1 conv on a whole input tile (GDN3 16x16, GDN5 8x8) -------- */
#define CONV1X1_FULL(OUT_BASE, W_OFF_W, W_OFF_B, CIN, COUT, HH, WW)   \
    for (uint32_t c = 0; c < (COUT); ++c) {                           \
        float bias = rd_f32(W, (W_OFF_B) + c);                        \
        for (uint32_t m = 0; m < (HH); ++m)                           \
            for (uint32_t n = 0; n < (WW); ++n)                       \
                acc[m * (WW) + n] = bias;                             \
        for (uint32_t i = 0; i < (CIN); ++i) {                        \
            float wt = rd_f32(W, (W_OFF_W) + c * (CIN) + i);          \
            for (uint32_t m = 0; m < (HH); ++m)                       \
                for (uint32_t n = 0; n < (WW); ++n)                   \
                    acc[m * (WW) + n] +=                              \
                        tile[(i * (HH) + m) * (WW) + n] * wt;         \
        }                                                             \
        for (uint32_t m = 0; m < (HH); ++m)                           \
            for (uint32_t n = 0; n < (WW); ++n)                       \
                wr_f32(ws, (OUT_BASE) +                               \
                    ((c * (HH) + m) * (WW) + n),                      \
                    acc[m * (WW) + n]);                               \
    }

void forward(struct param_encoder *param, struct result_encoder *result)
{
    unsigned char *ws_raw = (unsigned char *) ((char *) param + param->ws_off);
    uint32_t *ws = (uint32_t *) ws_raw;
    const uint32_t *W = (const uint32_t *) ((char *) param + param->w_off);

    /* Local tiles -> BRAM with --memory-allocation-policy=LSS.
     * tile: max 192 x 12 x 12 floats (conv6 padded input) = 27,648 floats
     *       (< 32,768 so the BRAM address stays within ADDR[14:0]).
     * acc : max 32 x 32 floats (conv0 per-channel output) = 1,024 floats. */
    float tile[27648];
    float acc[1024];

    /* Workspace element offsets (bytes / 2) from the fp16 export layout. */
    enum {
        WS_IN_E    = WS_IN_OFF / 2,
        E_CONV0    = 0,
        E_POW1     = 196608,
        E_CONV1    = 393216,
        E_SQRT1    = 589824,
        E_DIV1     = 786432,
        E_MUL1     = 983040,
        E_CONV2    = 1179648,
        E_POW3     = 1228800,
        E_CONV3    = 1277952,
        E_SQRT3    = 1327104,
        E_DIV3     = 1376256,
        E_MUL3     = 1425408,
        E_CONV4    = 1474560,
        E_POW5     = 1486848,
        E_CONV5    = 1499136,
        E_SQRT5    = 1511424,
        E_DIV5     = 1523712,
        E_MUL5     = 1536000,
        E_CONV6    = 1548288
    };

    /* Convert the float input once into packed fp16 at the workspace tail. */
    for (uint32_t k = 0; k < (ENC_IN_SIZE / 2); ++k) {
        uint32_t lo = (uint32_t) f32_to_f16(param->in[2u * k]);
        uint32_t hi = (uint32_t) f32_to_f16(param->in[2u * k + 1u]);
        ws[(WS_IN_OFF / 4) + k] = lo | (hi << 16);
    }

    /* g_a.0 conv 3->192, 64x64 -> 32x32 (whole padded input fits tile) */
    LOAD_PAD(WS_IN_E, 3, 64, 64, 2, 68);
    CONV_PADDED(E_CONV0,
                W_OFF_g_a_0_weight_output_0, W_OFF_g_a_0_bias_output_0,
                3, 192, 32, 32, 68);
    op_pow2(ws, E_POW1, E_CONV0, 196608);

    /* g_a.1 GDN: 1x1 conv 192->192 at 32x32, spatial 8x8 tiles */
    for (uint32_t m0 = 0; m0 < 32; m0 += 8) {
        for (uint32_t n0 = 0; n0 < 32; n0 += 8) {
            for (uint32_t i = 0; i < 192; ++i)
                for (uint32_t tm = 0; tm < 8; ++tm)
                    for (uint32_t tn = 0; tn < 8; ++tn)
                        tile[(i * 8 + tm) * 8 + tn] =
                            rd_f32(ws, E_POW1 +
                                (i * 32 + (m0 + tm)) * 32 + (n0 + tn));
            for (uint32_t c = 0; c < 192; ++c) {
                float bias = rd_f32(W,
                    W_OFF_g_a_g_a_1_beta_reparam_Sub_output_0 + c);
                for (uint32_t k = 0; k < 64; ++k)
                    acc[k] = bias;
                for (uint32_t i = 0; i < 192; ++i) {
                    float wt = rd_f32(W,
                        W_OFF_g_a_g_a_1_Reshape_output_0 + c * 192 + i);
                    for (uint32_t tm = 0; tm < 8; ++tm)
                        for (uint32_t tn = 0; tn < 8; ++tn)
                            acc[tm * 8 + tn] +=
                                tile[(i * 8 + tm) * 8 + tn] * wt;
                }
                for (uint32_t tm = 0; tm < 8; ++tm)
                    for (uint32_t tn = 0; tn < 8; ++tn)
                        wr_f32(ws, E_CONV1 +
                            (c * 32 + (m0 + tm)) * 32 + (n0 + tn),
                            acc[tm * 8 + tn]);
            }
        }
    }
    op_sqrt(ws, E_SQRT1, E_CONV1, 196608);
    op_div_const(ws, W, E_DIV1, E_SQRT1, 196608,
                 W_OFF_g_a_g_a_1_Constant_4_output_0);
    op_mul(ws, E_MUL1, E_CONV0, E_DIV1, 196608);

    /* g_a.2 conv 192->192, 32x32 -> 16x16, spatial 4x4 output tiles */
    for (uint32_t m0 = 0; m0 < 16; m0 += 4) {
        for (uint32_t n0 = 0; n0 < 16; n0 += 4) {
            /* padded 11x11 input patch, all 192 input channels */
            for (uint32_t i = 0; i < 192; ++i)
                for (uint32_t r = 0; r < 11; ++r)
                    for (uint32_t s = 0; s < 11; ++s) {
                        int gi = (int)(2u * m0) - 2 + (int)r;
                        int gj = (int)(2u * n0) - 2 + (int)s;
                        float v = 0.0f;
                        if (gi >= 0 && gi < 32 && gj >= 0 && gj < 32)
                            v = rd_f32(ws, E_MUL1 +
                                (i * 32 + (uint32_t)gi) * 32 +
                                (uint32_t)gj);
                        tile[(i * 11 + r) * 11 + s] = v;
                    }
            for (uint32_t c = 0; c < 192; ++c) {
                float bias = rd_f32(W, W_OFF_g_a_2_bias_output_0 + c);
                for (uint32_t k = 0; k < 16; ++k)
                    acc[k] = bias;
                for (uint32_t i = 0; i < 192; ++i)
                    for (uint32_t h = 0; h < 5; ++h)
                        for (uint32_t w = 0; w < 5; ++w) {
                            float wt = rd_f32(W, W_OFF_g_a_2_weight_output_0 +
                                (((c * 192 + i) * 5 + h) * 5 + w));
                            for (uint32_t tm = 0; tm < 4; ++tm)
                                for (uint32_t tn = 0; tn < 4; ++tn)
                                    acc[tm * 4 + tn] +=
                                        tile[(i * 11 + (2 * tm + h)) * 11 +
                                             (2 * tn + w)] * wt;
                        }
                for (uint32_t tm = 0; tm < 4; ++tm)
                    for (uint32_t tn = 0; tn < 4; ++tn)
                        wr_f32(ws, E_CONV2 +
                            (c * 16 + (m0 + tm)) * 16 + (n0 + tn),
                            acc[tm * 4 + tn]);
            }
        }
    }
    op_pow2(ws, E_POW3, E_CONV2, 49152);

    /* g_a.3 GDN: 1x1 conv 192->192 at 16x16, spatial 8x8 tiles */
    for (uint32_t m0 = 0; m0 < 16; m0 += 8) {
        for (uint32_t n0 = 0; n0 < 16; n0 += 8) {
            for (uint32_t i = 0; i < 192; ++i)
                for (uint32_t tm = 0; tm < 8; ++tm)
                    for (uint32_t tn = 0; tn < 8; ++tn)
                        tile[(i * 8 + tm) * 8 + tn] =
                            rd_f32(ws, E_POW3 +
                                (i * 16 + (m0 + tm)) * 16 + (n0 + tn));
            for (uint32_t c = 0; c < 192; ++c) {
                float bias = rd_f32(W,
                    W_OFF_g_a_g_a_3_beta_reparam_Sub_output_0 + c);
                for (uint32_t k = 0; k < 64; ++k)
                    acc[k] = bias;
                for (uint32_t i = 0; i < 192; ++i) {
                    float wt = rd_f32(W,
                        W_OFF_g_a_g_a_3_Reshape_output_0 + c * 192 + i);
                    for (uint32_t tm = 0; tm < 8; ++tm)
                        for (uint32_t tn = 0; tn < 8; ++tn)
                            acc[tm * 8 + tn] +=
                                tile[(i * 8 + tm) * 8 + tn] * wt;
                }
                for (uint32_t tm = 0; tm < 8; ++tm)
                    for (uint32_t tn = 0; tn < 8; ++tn)
                        wr_f32(ws, E_CONV3 +
                            (c * 16 + (m0 + tm)) * 16 + (n0 + tn),
                            acc[tm * 8 + tn]);
            }
        }
    }
    op_sqrt(ws, E_SQRT3, E_CONV3, 49152);
    op_div_const(ws, W, E_DIV3, E_SQRT3, 49152,
                 W_OFF_g_a_g_a_3_Constant_4_output_0);
    op_mul(ws, E_MUL3, E_CONV2, E_DIV3, 49152);

    /* g_a.4 conv 192->192, 16x16 -> 8x8, spatial 4x4 output tiles */
    for (uint32_t m0 = 0; m0 < 8; m0 += 4) {
        for (uint32_t n0 = 0; n0 < 8; n0 += 4) {
            /* padded 11x11 input patch, all 192 input channels */
            for (uint32_t i = 0; i < 192; ++i)
                for (uint32_t r = 0; r < 11; ++r)
                    for (uint32_t s = 0; s < 11; ++s) {
                        int gi = (int)(2u * m0) - 2 + (int)r;
                        int gj = (int)(2u * n0) - 2 + (int)s;
                        float v = 0.0f;
                        if (gi >= 0 && gi < 16 && gj >= 0 && gj < 16)
                            v = rd_f32(ws, E_MUL3 +
                                (i * 16 + (uint32_t)gi) * 16 +
                                (uint32_t)gj);
                        tile[(i * 11 + r) * 11 + s] = v;
                    }
            for (uint32_t c = 0; c < 192; ++c) {
                float bias = rd_f32(W, W_OFF_g_a_4_bias_output_0 + c);
                for (uint32_t k = 0; k < 16; ++k)
                    acc[k] = bias;
                for (uint32_t i = 0; i < 192; ++i)
                    for (uint32_t h = 0; h < 5; ++h)
                        for (uint32_t w = 0; w < 5; ++w) {
                            float wt = rd_f32(W, W_OFF_g_a_4_weight_output_0 +
                                (((c * 192 + i) * 5 + h) * 5 + w));
                            for (uint32_t tm = 0; tm < 4; ++tm)
                                for (uint32_t tn = 0; tn < 4; ++tn)
                                    acc[tm * 4 + tn] +=
                                        tile[(i * 11 + (2 * tm + h)) * 11 +
                                             (2 * tn + w)] * wt;
                        }
                for (uint32_t tm = 0; tm < 4; ++tm)
                    for (uint32_t tn = 0; tn < 4; ++tn)
                        wr_f32(ws, E_CONV4 +
                            (c * 8 + (m0 + tm)) * 8 + (n0 + tn),
                            acc[tm * 4 + tn]);
            }
        }
    }
    op_pow2(ws, E_POW5, E_CONV4, 12288);

    /* g_a.5 GDN: 1x1 conv 192->192 at 8x8 (whole input tile) */
    LOAD_FULL(E_POW5, 192, 8, 8);
    CONV1X1_FULL(E_CONV5,
                 W_OFF_g_a_g_a_5_Reshape_output_0,
                 W_OFF_g_a_g_a_5_beta_reparam_Sub_output_0,
                 192, 192, 8, 8);
    op_sqrt(ws, E_SQRT5, E_CONV5, 12288);
    op_div_const(ws, W, E_DIV5, E_SQRT5, 12288,
                 W_OFF_g_a_g_a_5_Constant_4_output_0);
    op_mul(ws, E_MUL5, E_CONV4, E_DIV5, 12288);

    /* g_a.6 conv 192->320, 8x8 -> 4x4 (whole padded input tile) */
    LOAD_PAD(E_MUL5, 192, 8, 8, 2, 12);
    CONV_PADDED(E_CONV6,
                W_OFF_g_a_6_weight_output_0, W_OFF_g_a_6_bias_output_0,
                192, 320, 4, 4, 12);

    /* fp16 latent output -> float result for the host / packet codec. */
    for (uint32_t k = 0; k < (ENC_OUT_SIZE / 2); ++k) {
        uint32_t word = ws[(E_CONV6 >> 1) + k];
        result->out[2u * k]      = f16_to_f32((fp16_t)(word & 0xffffu));
        result->out[2u * k + 1u] = f16_to_f32((fp16_t)(word >> 16));
    }
}

#ifndef LOCOD_FPGA
/* Host-only: flatten all 20 fp16 parameter arrays into the blob the
 * accelerator reads over AXI. Sizes must match the W_OFF_* layout in io.h. */
void aidge_load_weights(fp16_t *dst)
{
    memcpy(dst + W_OFF_g_a_0_bias_output_0,
           g_a_0_bias__f16_output_0, 192 * sizeof(fp16_t));
    memcpy(dst + W_OFF_g_a_0_weight_output_0,
           g_a_0_weight__f16_output_0, 14400 * sizeof(fp16_t));
    memcpy(dst + W_OFF_g_a_2_bias_output_0,
           g_a_2_bias__f16_output_0, 192 * sizeof(fp16_t));
    memcpy(dst + W_OFF_g_a_2_weight_output_0,
           g_a_2_weight__f16_output_0, 921600 * sizeof(fp16_t));
    memcpy(dst + W_OFF_g_a_4_bias_output_0,
           g_a_4_bias__f16_output_0, 192 * sizeof(fp16_t));
    memcpy(dst + W_OFF_g_a_4_weight_output_0,
           g_a_4_weight__f16_output_0, 921600 * sizeof(fp16_t));
    memcpy(dst + W_OFF_g_a_6_bias_output_0,
           g_a_6_bias__f16_output_0, 320 * sizeof(fp16_t));
    memcpy(dst + W_OFF_g_a_6_weight_output_0,
           g_a_6_weight__f16_output_0, 1536000 * sizeof(fp16_t));
    memcpy(dst + W_OFF_g_a_g_a_1_beta_reparam_Sub_output_0,
           g_a_g_a_1_beta_reparam_Sub_output_0, 192 * sizeof(fp16_t));
    memcpy(dst + W_OFF_g_a_g_a_1_Constant_3_output_0,
           g_a_g_a_1_Constant_3_output_0, 1 * sizeof(fp16_t));
    memcpy(dst + W_OFF_g_a_g_a_1_Constant_4_output_0,
           g_a_g_a_1_Constant_4_output_0, 1 * sizeof(fp16_t));
    memcpy(dst + W_OFF_g_a_g_a_1_Reshape_output_0,
           g_a_g_a_1_Reshape_output_0, 36864 * sizeof(fp16_t));
    memcpy(dst + W_OFF_g_a_g_a_3_beta_reparam_Sub_output_0,
           g_a_g_a_3_beta_reparam_Sub_output_0, 192 * sizeof(fp16_t));
    memcpy(dst + W_OFF_g_a_g_a_3_Constant_3_output_0,
           g_a_g_a_3_Constant_3_output_0, 1 * sizeof(fp16_t));
    memcpy(dst + W_OFF_g_a_g_a_3_Constant_4_output_0,
           g_a_g_a_3_Constant_4_output_0, 1 * sizeof(fp16_t));
    memcpy(dst + W_OFF_g_a_g_a_3_Reshape_output_0,
           g_a_g_a_3_Reshape_output_0, 36864 * sizeof(fp16_t));
    memcpy(dst + W_OFF_g_a_g_a_5_beta_reparam_Sub_output_0,
           g_a_g_a_5_beta_reparam_Sub_output_0, 192 * sizeof(fp16_t));
    memcpy(dst + W_OFF_g_a_g_a_5_Constant_3_output_0,
           g_a_g_a_5_Constant_3_output_0, 1 * sizeof(fp16_t));
    memcpy(dst + W_OFF_g_a_g_a_5_Constant_4_output_0,
           g_a_g_a_5_Constant_4_output_0, 1 * sizeof(fp16_t));
    memcpy(dst + W_OFF_g_a_g_a_5_Reshape_output_0,
           g_a_g_a_5_Reshape_output_0, 36864 * sizeof(fp16_t));

    /* Layout guards: fail the build if params.h and io.h ever disagree. */
    _Static_assert(sizeof(g_a_0_bias__f16_output_0) == 192 * 2, "layout: g_a_0_bias");
    _Static_assert(sizeof(g_a_0_weight__f16_output_0) == 14400 * 2, "layout: g_a_0_weight");
    _Static_assert(sizeof(g_a_2_weight__f16_output_0) == 921600 * 2, "layout: g_a_2_weight");
    _Static_assert(sizeof(g_a_4_weight__f16_output_0) == 921600 * 2, "layout: g_a_4_weight");
    _Static_assert(sizeof(g_a_6_bias__f16_output_0) == 320 * 2, "layout: g_a_6_bias");
    _Static_assert(sizeof(g_a_6_weight__f16_output_0) == 1536000 * 2, "layout: g_a_6_weight");
    _Static_assert(sizeof(g_a_g_a_1_Reshape_output_0) == 36864 * 2, "layout: reshape 1");
    _Static_assert(sizeof(g_a_g_a_3_Reshape_output_0) == 36864 * 2, "layout: reshape 3");
    _Static_assert(sizeof(g_a_g_a_5_Reshape_output_0) == 36864 * 2, "layout: reshape 5");
    _Static_assert(W_OFF_g_a_g_a_5_Reshape_output_0 + 36864 == W_TOTAL_ELEMS, "layout: total");
}
#endif /* LOCOD_FPGA */
