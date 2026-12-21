/* ======================= packet codec: per-channel Laplace + range =======
 * Alternative to packet_codec.c (LC01 Rice), packet format LC02.
 * Existing packet_codec.c / packet_codec.h are left untouched.
 *
 * Model/format must match Ground_station/packet_codec_cdf.py:
 *   - q = round_even(latents)
 *   - per channel (16 values): zero-centred discrete Laplace on |q|,
 *     dead scale 0 = all 16 values zero (no payload bits),
 *     active scales 1..15 = log-spaced b in [2^-3, 2^7]
 *   - 320 scale indices coded first with an adaptive order-0 range model
 *   - each magnitude coded with per-channel CDF (+ escape 24-bit raw if
 *     CDF interval is zero or |q| > KMAX), sign bit if |q| > 0
 * ======================================================================== */

#ifndef LOCOD_FPGA

#include <math.h>
#include <string.h>
#include <stdint.h>

#include "io.h"
#include "packet_codec.h"
#include "packet_codec_cdf.h"

#define CDF_CH      PKT_CH          /* 192 channels */
#define CDF_CPP     (ENC_OUT_SIZE / CDF_CH)  /* 64 values per channel */
#define CDF_HDR     PKT_HDR         /* 22 bytes */
#define CDF_KMAX    512
#define CDF_NSCALE  16
#define CDF_TOT     16384u
#define CDF_SHIFT   14
#define CDF_NSYM    (CDF_KMAX + 2)  /* magnitudes 0..KMAX + escape */
#define CDF_ESC     (CDF_KMAX + 1)

static const uint32_t CDF_R_Q[CDF_NSCALE] = {
    0u, 22u, 500u, 3356u, 10710u, 21726u, 33437u, 43486u,
    51039u, 56273u, 59723u, 61929u, 63313u, 64172u, 64701u, 65026u
};

static uint16_t cdf_tables[CDF_NSCALE][CDF_NSYM + 1];
static int cdf_ready = 0;

static void cdf_build_tables(void)
{
    if (cdf_ready)
        return;
    memset(cdf_tables, 0, sizeof cdf_tables);
    for (int s = 1; s < CDF_NSCALE; ++s) {
        uint64_t R = CDF_R_Q[s];
        uint64_t w0 = (1ull << 30);
        uint64_t w1 = (2ull * w0 * R) >> 16;
        uint64_t w = w0;
        uint64_t sum_w = 0;
        for (int k = 0; k <= CDF_KMAX; ++k) {
            if (k == 0)
                w = w0;
            else if (k == 1)
                w = w1;
            else
                w = (w * R) >> 16;
            sum_w += w;
        }
        uint64_t cum = 0;
        cdf_tables[s][0] = 0;
        for (int k = 0; k <= CDF_KMAX; ++k) {
            if (k == 0)
                w = w0;
            else if (k == 1)
                w = w1;
            else
                w = (w * R) >> 16;
            cum += w;
            cdf_tables[s][k + 1] =
                (uint16_t)((cum * (CDF_TOT - 1u)) / sum_w);
        }
        cdf_tables[s][CDF_NSYM] = (uint16_t)CDF_TOT;
    }
    cdf_ready = 1;
}

/* --- range coder (LZMA-style byte-oriented) ------------------------------ */
typedef struct {
    uint8_t *buf;
    size_t cap, len;
    uint64_t low;
    uint32_t range;
    uint8_t cache;
    uint64_t cache_size;
    int err;
} cdf_rc_enc_t;

static void cdf_rc_put(cdf_rc_enc_t *e, uint8_t b)
{
    if (e->err)
        return;
    if (e->len >= e->cap) {
        e->err = 1;
        return;
    }
    e->buf[e->len++] = b;
}

static void cdf_rc_shift_low(cdf_rc_enc_t *e)
{
    uint64_t low = e->low;
    if ((uint32_t)low < 0xFF000000u || (int)(low >> 32) != 0) {
        uint8_t temp = e->cache;
        uint8_t carry = (uint8_t)(low >> 32);
        do {
            cdf_rc_put(e, (uint8_t)(temp + carry));
            temp = 0xFFu;
            e->cache_size--;
        } while (e->cache_size != 0);
        e->cache = (uint8_t)((uint32_t)low >> 24);
    }
    e->cache_size++;
    e->low = (uint64_t)((((uint32_t)low) << 8) & 0xFFFFFFFFu);
}

static void cdf_rc_encode(cdf_rc_enc_t *e, uint32_t cum, uint32_t freq,
                          int shift)
{
    if (e->err)
        return;
    uint32_t r = e->range >> shift;
    if (r == 0u || freq == 0u) {
        e->err = 1;
        return;
    }
    e->low += (uint64_t)cum * (uint64_t)r;
    e->range = r * freq;
    while (e->range < (1u << 24)) {
        e->range <<= 8;
        cdf_rc_shift_low(e);
        if (e->err)
            return;
    }
}

static size_t cdf_rc_finish(cdf_rc_enc_t *e)
{
    for (int i = 0; i < 5; ++i)
        cdf_rc_shift_low(e);
    return e->err ? 0 : e->len;
}

typedef struct {
    const uint8_t *buf;
    size_t len, pos;
    uint32_t range, code, r;
    int err;
} cdf_rc_dec_t;

static uint8_t cdf_rc_get(cdf_rc_dec_t *d)
{
    if (d->pos >= d->len) {
        d->err = 1;
        return 0;
    }
    return d->buf[d->pos++];
}

static void cdf_rc_dec_init(cdf_rc_dec_t *d, const uint8_t *buf, size_t len)
{
    d->buf = buf;
    d->len = len;
    d->pos = 0;
    d->range = 0xFFFFFFFFu;
    d->code = 0;
    d->r = 1;
    d->err = 0;
    for (int i = 0; i < 5; ++i)
        d->code = (d->code << 8) | (uint32_t)cdf_rc_get(d);
}

static uint32_t cdf_rc_target(cdf_rc_dec_t *d, int shift)
{
    if (d->err)
        return 0;
    d->r = d->range >> shift;
    if (d->r == 0) {
        d->err = 1;
        return 0;
    }
    return d->code / d->r;
}

static void cdf_rc_update(cdf_rc_dec_t *d, uint32_t cum, uint32_t freq)
{
    if (d->err)
        return;
    if (freq == 0) {
        d->err = 1;
        return;
    }
    d->code -= cum * d->r;
    d->range = d->r * freq;
    while (d->range < (1u << 24)) {
        d->code = (d->code << 8) | (uint32_t)cdf_rc_get(d);
        d->range <<= 8;
    }
}

/* --- helpers ------------------------------------------------------------- */
static int32_t cdf_round_even(float x)
{
    return (int32_t)nearbyintf(x);
}

static uint32_t cdf_crc32(const uint8_t *p, size_t n)
{
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
        c ^= p[i];
        for (int b = 0; b < 8; ++b)
            c = (c >> 1) ^ (0xEDB88320u & (uint32_t)(-(int32_t)(c & 1u)));
    }
    return ~c;
}

static void cdf_put32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}

static uint32_t cdf_get32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void cdf_put16(uint8_t *p, unsigned v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
}

static unsigned cdf_get16(const uint8_t *p)
{
    return (unsigned)p[0] | ((unsigned)p[1] << 8);
}

static int cdf_estimate_scale(const int32_t *q)
{
    uint64_t sum = 0;
    for (int j = 0; j < (int)CDF_CPP; ++j) {
        int32_t v = q[j];
        sum += (uint64_t)(v < 0 ? -v : v);
    }
    if (sum == 0)
        return 0;
    double m = (double)sum / (double)CDF_CPP;
    double r = (sqrt(1.0 + m * m) - 1.0) / m;
    double b = -1.0 / log(r);
    double x = (log(b) / log(2.0) + 3.0) / (10.0 / 14.0);
    int k = (int)floor(x + 0.5);
    if (k < 0)
        k = 0;
    if (k > 14)
        k = 14;
    return k + 1;
}

static void cdf_scale_cdf(const uint32_t *counts, uint32_t *cdf)
{
    uint32_t total = 0;
    for (int i = 0; i < CDF_NSCALE; ++i)
        total += counts[i];
    uint32_t cum = 0;
    cdf[0] = 0;
    for (int i = 0; i < CDF_NSCALE; ++i) {
        cum += counts[i];
        cdf[i + 1] = (i == CDF_NSCALE - 1)
                         ? CDF_TOT
                         : (uint32_t)(((uint64_t)cum * CDF_TOT) / total);
    }
}

/* --- public API ---------------------------------------------------------- */
void pack_latents_cdf(struct codec_in *in, struct codec_packet *out)
{
    static int32_t q[ENC_OUT_SIZE];
    uint8_t scales[CDF_CH];
    cdf_rc_enc_t rc;

    out->len = 0;
    cdf_build_tables();
    for (size_t i = 0; i < ENC_OUT_SIZE; ++i)
        q[i] = cdf_round_even(in->latents[i]);
    for (int c = 0; c < CDF_CH; ++c)
        scales[c] = (uint8_t)cdf_estimate_scale(q + c * CDF_CPP);

    rc.buf = out->data + CDF_HDR;
    rc.cap = PKT_MAX - CDF_HDR - 4;
    rc.len = 0;
    rc.low = 0;
    rc.range = 0xFFFFFFFFu;
    rc.cache = 0;
    rc.cache_size = 1;
    rc.err = 0;

    /* scale table: adaptive order-0 model over 16 scale indices */
    uint32_t counts[CDF_NSCALE];
    uint32_t scdf[CDF_NSCALE + 1];
    for (int i = 0; i < CDF_NSCALE; ++i)
        counts[i] = 1u;
    for (int c = 0; c < CDF_CH; ++c) {
        int s = scales[c];
        cdf_scale_cdf(counts, scdf);
        cdf_rc_encode(&rc, scdf[s], scdf[s + 1] - scdf[s], CDF_SHIFT);
        counts[s]++;
    }
    if (rc.err)
        return;

    /* latent values */
    for (int c = 0; c < CDF_CH; ++c) {
        int s = scales[c];
        if (s == 0)
            continue;
        const uint16_t *cdf = cdf_tables[s];
        for (int j = 0; j < (int)CDF_CPP; ++j) {
            int32_t v = q[c * CDF_CPP + j];
            uint32_t mag = (uint32_t)(v < 0 ? -v : v);
            int coded = 0;
            if (mag <= (uint32_t)CDF_KMAX) {
                uint32_t lo = cdf[mag], hi = cdf[mag + 1];
                if (hi > lo) {
                    cdf_rc_encode(&rc, lo, hi - lo, CDF_SHIFT);
                    coded = 1;
                }
            }
            if (!coded) {
                cdf_rc_encode(&rc, CDF_TOT - 1u, 1u, CDF_SHIFT);
                if (mag >= (1u << 24)) {
                    rc.err = 1;
                    break;
                }
                cdf_rc_encode(&rc, (mag >> 16) & 0xFFu, 1u, 8);
                cdf_rc_encode(&rc, (mag >> 8) & 0xFFu, 1u, 8);
                cdf_rc_encode(&rc, mag & 0xFFu, 1u, 8);
            }
            if (mag > 0u)
                cdf_rc_encode(&rc, v < 0 ? 1u : 0u, 1u, 1);
        }
        if (rc.err)
            return;
    }

    size_t plen = cdf_rc_finish(&rc);
    if (rc.err || plen == 0)
        return;

    uint8_t *h = out->data;
    memcpy(h, "LC02", 4);
    h[4] = 2;
    h[5] = 0;
    cdf_put16(h + 6, 128);
    cdf_put16(h + 8, 128);
    cdf_put16(h + 10, CDF_CH);
    cdf_put32(h + 12, (uint32_t)ENC_OUT_SIZE);
    cdf_put32(h + 16, (uint32_t)plen);
    cdf_put16(h + 20, 0);
    cdf_put32(out->data + CDF_HDR + plen,
              cdf_crc32(out->data + CDF_HDR, plen));
    out->len = CDF_HDR + plen + 4;
}

int unpack_latents_cdf(struct codec_packet *in, struct codec_out *out)
{
    const uint8_t *h = in->data;
    if (in->len < CDF_HDR + 4 || memcmp(h, "LC02", 4) || h[4] != 2)
        return -1;
    if (cdf_get16(h + 6) != 128 || cdf_get16(h + 8) != 128 ||
        cdf_get16(h + 10) != CDF_CH)
        return -1;
    if (cdf_get32(h + 12) != ENC_OUT_SIZE)
        return -1;
    uint32_t plen = cdf_get32(h + 16);
    if ((size_t)CDF_HDR + plen + 4 > in->len)
        return -1;
    const uint8_t *payload = in->data + CDF_HDR;
    if (cdf_get32(payload + plen) != cdf_crc32(payload, plen))
        return -2;

    cdf_build_tables();
    cdf_rc_dec_t rc;
    cdf_rc_dec_init(&rc, payload, plen);

    /* scale table */
    uint32_t counts[CDF_NSCALE];
    uint32_t scdf[CDF_NSCALE + 1];
    uint8_t scales[CDF_CH];
    for (int i = 0; i < CDF_NSCALE; ++i)
        counts[i] = 1u;
    for (int c = 0; c < CDF_CH; ++c) {
        cdf_scale_cdf(counts, scdf);
        uint32_t t = cdf_rc_target(&rc, CDF_SHIFT);
        if (rc.err)
            return -3;
        int s = 0;
        while (s < CDF_NSCALE - 1 && scdf[s + 1] <= t)
            s++;
        uint32_t freq = scdf[s + 1] - scdf[s];
        if (freq == 0)
            return -3;
        cdf_rc_update(&rc, scdf[s], freq);
        scales[c] = (uint8_t)s;
        counts[s]++;
    }

    for (int c = 0; c < CDF_CH; ++c) {
        int s = scales[c];
        if (s == 0) {
            for (int j = 0; j < (int)CDF_CPP; ++j)
                out->q[c * CDF_CPP + j] = 0;
            continue;
        }
        const uint16_t *cdf = cdf_tables[s];
        for (int j = 0; j < (int)CDF_CPP; ++j) {
            uint32_t t = cdf_rc_target(&rc, CDF_SHIFT);
            if (rc.err)
                return -4;
            int lo = 0, hi = CDF_NSYM;
            while (lo + 1 < hi) {
                int mid = (lo + hi) >> 1;
                if ((uint32_t)cdf[mid] <= t)
                    lo = mid;
                else
                    hi = mid;
            }
            int sym = lo;
            uint32_t freq = (uint32_t)cdf[sym + 1] - (uint32_t)cdf[sym];
            if (freq == 0)
                return -4;
            cdf_rc_update(&rc, cdf[sym], freq);
            uint32_t mag;
            if (sym == CDF_ESC) {
                uint32_t b2 = cdf_rc_target(&rc, 8);
                cdf_rc_update(&rc, b2, 1);
                uint32_t b1 = cdf_rc_target(&rc, 8);
                cdf_rc_update(&rc, b1, 1);
                uint32_t b0 = cdf_rc_target(&rc, 8);
                cdf_rc_update(&rc, b0, 1);
                mag = (b2 << 16) | (b1 << 8) | b0;
            } else {
                mag = (uint32_t)sym;
            }
            if (rc.err)
                return -4;
            if (mag > 0u) {
                uint32_t sign = cdf_rc_target(&rc, 1);
                cdf_rc_update(&rc, sign, 1);
                out->q[c * CDF_CPP + j] = sign ? -(int32_t)mag : (int32_t)mag;
            } else {
                out->q[c * CDF_CPP + j] = 0;
            }
            if (rc.err)
                return -4;
        }
    }
    return rc.err ? -5 : 0;
}

#endif /* LOCOD_FPGA */
