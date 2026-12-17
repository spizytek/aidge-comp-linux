/* ==========================================================================
 * accel.c  --  fp16 factorized-prior encoder for LoCod (PYNQ-Z2)
 * ==========================================================================
 * Ported from output_acetone_fp16/export/dnn/src/forward.c (fp16 weights,
 * fp16 activations, fp32 accumulation).
 *
 * fp16 storage is raw IEEE-754 binary16 bits in uint16_t (fp16_t in io.h).
 * On the FPGA the external DDR port is 32-bit: 16-bit scalar accesses are
 * NOT reliable (observed as duplicated/aliased half words on PYNQ-Z2), so
 * every DDR access here is an aligned uint32_t word containing two fp16
 * values (little-endian: low half = even index). Workspace and weight
 * footprint stay 2 bytes/value (7,011,340 B weights, 3,106,816 B layout).
 *
 * Everything stays 32-bit: uint32_t element indices, 32-bit shifts/masks,
 * software binary16<->float helpers (bit-exact vs GCC _Float16, tested on
 * all 65,536 halves + 5M random floats). No _Float16 needed.
 *
 * Numerics/loop order are identical to the generated fp16 code:
 *   - convs: fp16 operands promoted to float, fp32 sum, rounded to fp16
 *   - GDN elementwise: fp16 storage, float op, rounded to fp16
 *   - pow(x,2) -> x*x; sqrt -> sqrt_fp32 (Bambu has no pow/sqrt FU)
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
            return (fp16_t)(sign | 0x7e00u);   /* quiet NaN */
        return (fp16_t)(sign | 0x7c00u);       /* infinity  */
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
        return (fp16_t)(sign | 0x7c00u);       /* overflow */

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

static float sqrt_fp32(float x)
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

/* --- elementwise GDN helpers (tensors are even-sized, word-aligned) ----- */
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

/* --- 5x5 stride-2 conv with padding=2, and 1x1 conv (padding=0) -------- */
#define CONV2D(IN_BASE, OUT_BASE, W_WEIGHT, W_BIAS, CIN, COUT, HIN, WIN, \
               HOUT, WOUT, STRIDE, KSIZE, PAD)                          \
    do {                                                                \
        for (uint32_t c = 0; c < (COUT); ++c) {                         \
            float bias = rd_f32(W, (W_BIAS) + c);                       \
            for (uint32_t m = 0; m < (HOUT); ++m) {                     \
                for (uint32_t n = 0; n < (WOUT); ++n) {                 \
                    float sum = bias;                                   \
                    for (uint32_t i = 0; i < (CIN); ++i) {              \
                        for (uint32_t h = 0; h < (KSIZE); ++h) {        \
                            for (uint32_t w = 0; w < (KSIZE); ++w) {    \
                                uint32_t ii = m * (STRIDE) + h;         \
                                uint32_t jj = n * (STRIDE) + w;         \
                                float in_val = 0.0f;                    \
                                if (ii >= (PAD) && jj >= (PAD) &&       \
                                    (ii - (PAD)) < (HIN) &&             \
                                    (jj - (PAD)) < (WIN)) {             \
                                    in_val = rd_f32(ws, (IN_BASE) +     \
                                        ((i * (HIN) + (ii - (PAD))) *   \
                                         (WIN) + (jj - (PAD))));        \
                                }                                       \
                                float wt = rd_f32(W, (W_WEIGHT) +       \
                                    ((((c * (CIN) + i) * (KSIZE) + h) * \
                                      (KSIZE)) + w));                   \
                                sum += in_val * wt;                     \
                            }                                           \
                        }                                               \
                    }                                                   \
                    wr_f32(ws, (OUT_BASE) +                             \
                        ((c * (HOUT) + m) * (WOUT) + n), sum);          \
                }                                                       \
            }                                                           \
        }                                                               \
    } while (0)

void forward(struct param_encoder *param, struct result_encoder *result)
{
    unsigned char *ws_raw = (unsigned char *) ((char *) param + param->ws_off);
    uint32_t *ws = (uint32_t *) ws_raw;
    const uint32_t *W = (const uint32_t *) ((char *) param + param->w_off);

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

    /* g_a.0 conv 3->192, 64x64 -> 32x32 */
    CONV2D(WS_IN_E, E_CONV0,
           W_OFF_g_a_0_weight_output_0, W_OFF_g_a_0_bias_output_0,
           3, 192, 64, 64, 32, 32, 2, 5, 2);
    op_pow2(ws, E_POW1, E_CONV0, 196608);
    /* g_a.1 GDN: 1x1 conv 192->192 at 32x32 */
    CONV2D(E_POW1, E_CONV1,
           W_OFF_g_a_g_a_1_Reshape_output_0,
           W_OFF_g_a_g_a_1_beta_reparam_Sub_output_0,
           192, 192, 32, 32, 32, 32, 1, 1, 0);
    op_sqrt(ws, E_SQRT1, E_CONV1, 196608);
    op_div_const(ws, W, E_DIV1, E_SQRT1, 196608,
                 W_OFF_g_a_g_a_1_Constant_4_output_0);
    op_mul(ws, E_MUL1, E_CONV0, E_DIV1, 196608);

    /* g_a.2 conv 192->192, 32x32 -> 16x16 */
    CONV2D(E_MUL1, E_CONV2,
           W_OFF_g_a_2_weight_output_0, W_OFF_g_a_2_bias_output_0,
           192, 192, 32, 32, 16, 16, 2, 5, 2);
    op_pow2(ws, E_POW3, E_CONV2, 49152);
    CONV2D(E_POW3, E_CONV3,
           W_OFF_g_a_g_a_3_Reshape_output_0,
           W_OFF_g_a_g_a_3_beta_reparam_Sub_output_0,
           192, 192, 16, 16, 16, 16, 1, 1, 0);
    op_sqrt(ws, E_SQRT3, E_CONV3, 49152);
    op_div_const(ws, W, E_DIV3, E_SQRT3, 49152,
                 W_OFF_g_a_g_a_3_Constant_4_output_0);
    op_mul(ws, E_MUL3, E_CONV2, E_DIV3, 49152);

    /* g_a.4 conv 192->192, 16x16 -> 8x8 */
    CONV2D(E_MUL3, E_CONV4,
           W_OFF_g_a_4_weight_output_0, W_OFF_g_a_4_bias_output_0,
           192, 192, 16, 16, 8, 8, 2, 5, 2);
    op_pow2(ws, E_POW5, E_CONV4, 12288);
    CONV2D(E_POW5, E_CONV5,
           W_OFF_g_a_g_a_5_Reshape_output_0,
           W_OFF_g_a_g_a_5_beta_reparam_Sub_output_0,
           192, 192, 8, 8, 8, 8, 1, 1, 0);
    op_sqrt(ws, E_SQRT5, E_CONV5, 12288);
    op_div_const(ws, W, E_DIV5, E_SQRT5, 12288,
                 W_OFF_g_a_g_a_5_Constant_4_output_0);
    op_mul(ws, E_MUL5, E_CONV4, E_DIV5, 12288);

    /* g_a.6 conv 192->320, 8x8 -> 4x4 */
    CONV2D(E_MUL5, E_CONV6,
           W_OFF_g_a_6_weight_output_0, W_OFF_g_a_6_bias_output_0,
           192, 320, 8, 8, 4, 4, 2, 5, 2);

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
