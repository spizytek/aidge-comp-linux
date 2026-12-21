/* LC03 learned-CDF range coder (C port, bit-compatible with lc03_codec.py).
 *
 * New file.  LC01/LC02 codecs are untouched.
 * Tables come from the auto-generated header lc03_tables_fp32_best.h (produced
 * by gen_lc03_tables_header.py from the exported .npz).
 */
#include "lc03_packet_codec.h"
#include "lc03_tables_fp32_best.h"

#include <math.h>
#include <string.h>

/* ------------------------------------------------------------------------- */
/* little-endian helpers                                                     */
/* ------------------------------------------------------------------------- */
static void put_u16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void put_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static uint16_t get_u16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t get_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint32_t lc03_crc32(const uint8_t *data, size_t len) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        c ^= data[i];
        for (int k = 0; k < 8; ++k) {
            c = (c >> 1) ^ (0xEDB88320u & (uint32_t)(-(int32_t)(c & 1u)));
        }
    }
    return c ^ 0xFFFFFFFFu;
}

/* ------------------------------------------------------------------------- */
/* range encoder (same algorithm as LC02 / lc03_codec.py _RcEnc)             */
/* ------------------------------------------------------------------------- */
typedef struct {
    uint64_t low;
    uint32_t range;
    uint8_t cache;
    uint64_t cache_size;
    uint8_t *out;
    size_t cap;
    size_t len;
    int err;
} lc03_rc_enc;

static void lc03_enc_init(lc03_rc_enc *e, uint8_t *out, size_t cap) {
    e->low = 0;
    e->range = 0xFFFFFFFFu;
    e->cache = 0;
    e->cache_size = 1;
    e->out = out;
    e->cap = cap;
    e->len = 0;
    e->err = LC03_OK;
}

static void lc03_enc_emit(lc03_rc_enc *e, uint8_t b) {
    if (e->err != LC03_OK) return;
    if (e->len < e->cap) {
        e->out[e->len++] = b;
    } else {
        e->err = LC03_ERR_SPACE;
    }
}

static void lc03_enc_shift_low(lc03_rc_enc *e) {
    uint32_t low32 = (uint32_t)(e->low & 0xFFFFFFFFu);
    if (low32 < 0xFF000000u || (e->low >> 32) != 0) {
        uint8_t carry = (uint8_t)((e->low >> 32) & 0xFFu);
        uint8_t temp = e->cache;
        for (;;) {
            lc03_enc_emit(e, (uint8_t)(temp + carry));
            temp = 0xFFu;
            e->cache_size--;
            if (e->cache_size == 0) break;
        }
        e->cache = (uint8_t)((e->low >> 24) & 0xFFu);
    }
    e->cache_size++;
    e->low = ((e->low & 0xFFFFFFFFu) << 8) & 0xFFFFFFFFu;
}

static void lc03_enc_encode(lc03_rc_enc *e, uint32_t cum, uint32_t freq, int shift) {
    if (e->err != LC03_OK) return;
    uint32_t r = e->range >> shift;
    if (r == 0) {
        e->err = LC03_ERR_RANGE;
        return;
    }
    e->low += (uint64_t)cum * (uint64_t)r;
    e->range = (uint32_t)((uint64_t)r * (uint64_t)freq);
    while (e->range < (1u << 24)) {
        e->range = (uint32_t)((uint64_t)e->range << 8);
        lc03_enc_shift_low(e);
        if (e->err != LC03_OK) return;
    }
}

static size_t lc03_enc_finish(lc03_rc_enc *e) {
    for (int i = 0; i < 5; ++i) lc03_enc_shift_low(e);
    return e->len;
}

/* ------------------------------------------------------------------------- */
/* range decoder (same algorithm as LC02 / lc03_codec.py _RcDec)             */
/* ------------------------------------------------------------------------- */
typedef struct {
    const uint8_t *data;
    size_t len;
    size_t pos;
    uint32_t range;
    uint32_t code;
    uint32_t r;
    int err;
} lc03_rc_dec;

static uint8_t lc03_dec_byte(lc03_rc_dec *d) {
    if (d->err != LC03_OK) return 0;
    if (d->pos >= d->len) {
        d->err = LC03_ERR_TRUNC;
        return 0;
    }
    return d->data[d->pos++];
}

static void lc03_dec_init(lc03_rc_dec *d, const uint8_t *data, size_t len) {
    d->data = data;
    d->len = len;
    d->pos = 0;
    d->range = 0xFFFFFFFFu;
    d->code = 0;
    d->r = 1;
    d->err = LC03_OK;
    for (int i = 0; i < 5; ++i) {
        d->code = (d->code << 8) | (uint32_t)lc03_dec_byte(d);
    }
}

static uint32_t lc03_dec_target(lc03_rc_dec *d, int shift) {
    if (d->err != LC03_OK) return 0;
    d->r = d->range >> shift;
    if (d->r == 0) {
        d->err = LC03_ERR_RANGE;
        return 0;
    }
    return d->code / d->r;
}

static void lc03_dec_update(lc03_rc_dec *d, uint32_t cum, uint32_t freq) {
    if (d->err != LC03_OK) return;
    d->code -= cum * d->r;
    d->range = d->r * freq;
    while (d->range < (1u << 24)) {
        d->code = (d->code << 8) | (uint32_t)lc03_dec_byte(d);
        d->range = (d->range << 8);
        if (d->err != LC03_OK) return;
    }
}

/* ------------------------------------------------------------------------- */
/* public API                                                                */
/* ------------------------------------------------------------------------- */
int lc03_pack_latents_f32(const float *latents, int latent_h, int latent_w,
                          int image_h, int image_w,
                          uint8_t *pkt, size_t pkt_cap, size_t *pkt_len) {
    if (!latents || !pkt || !pkt_len) return LC03_ERR_ARG;
    if (latent_h <= 0 || latent_w <= 0 || image_h <= 0 || image_w <= 0) return LC03_ERR_ARG;
    if (image_h > 65535 || image_w > 65535) return LC03_ERR_ARG;

    const int C = LC03_CHANNELS;
    const size_t pp = (size_t)latent_h * (size_t)latent_w;
    const size_t n = (size_t)C * pp;
    const size_t hdr_crc = LC03_PACKET_HDR_BYTES + LC03_PACKET_CRC_BYTES;
    if (pkt_cap < hdr_crc) return LC03_ERR_SPACE;
    size_t pay_cap = pkt_cap - hdr_crc;
    if (pay_cap > LC03_MAX_PAYLOAD) pay_cap = LC03_MAX_PAYLOAD;

    uint8_t *payload = pkt + LC03_PACKET_HDR_BYTES;
    lc03_rc_enc enc;
    lc03_enc_init(&enc, payload, pay_cap);

    for (int c = 0; c < C; ++c) {
        const size_t off = (size_t)lc03_cdf_offsets[c];
        const uint32_t lc = (uint32_t)lc03_pmf_length[c];
        const uint16_t *row = &lc03_cdf[off];
        const float med = lc03_medians[c];
        const int32_t smin = lc03_s_min[c];

        for (size_t k = 0; k < pp; ++k) {
            const float y = latents[(size_t)c * pp + k];
            /* round half to even, matching np.rint / torch.round */
            const float rounded = nearbyintf(y - med);
            const long long s = (long long)rounded;
            const long long jj = s - (long long)smin;

            if (jj >= 0 && jj < (long long)lc) {
                const uint32_t cum = (uint32_t)row[jj];
                const uint32_t freq = (uint32_t)row[jj + 1] - cum;
                lc03_enc_encode(&enc, cum, freq, LC03_SHIFT);
            } else {
                const uint32_t cum = (uint32_t)row[lc];
                const uint32_t freq = (uint32_t)row[lc + 1] - cum;
                lc03_enc_encode(&enc, cum, freq, LC03_SHIFT);
                const long long mag = (s < 0) ? -s : s;
                if (mag >= (long long)LC03_ESCAPE_MAG_LIMIT) return LC03_ERR_RANGE;
                lc03_enc_encode(&enc, (uint32_t)((mag >> 16) & 0xFFll), 1u, 8);
                lc03_enc_encode(&enc, (uint32_t)((mag >> 8) & 0xFFll), 1u, 8);
                lc03_enc_encode(&enc, (uint32_t)(mag & 0xFFll), 1u, 8);
                if (mag > 0) {
                    lc03_enc_encode(&enc, (s < 0) ? 1u : 0u, 1u, 1);
                }
            }
            if (enc.err != LC03_OK) return enc.err;
        }
    }

    const size_t plen = lc03_enc_finish(&enc);
    if (enc.err != LC03_OK) return enc.err;
    if (plen > LC03_MAX_PAYLOAD) return LC03_ERR_SPACE;

    pkt[0] = 'L'; pkt[1] = 'C'; pkt[2] = '0'; pkt[3] = '3';
    pkt[4] = (uint8_t)LC03_PACKET_VERSION;
    pkt[5] = 0;
    put_u16(pkt + 6, (uint16_t)image_h);
    put_u16(pkt + 8, (uint16_t)image_w);
    put_u16(pkt + 10, (uint16_t)C);
    put_u32(pkt + 12, (uint32_t)n);
    put_u32(pkt + 16, (uint32_t)plen);
    put_u16(pkt + 20, 0);
    put_u32(pkt + LC03_PACKET_HDR_BYTES + plen,
            lc03_crc32(payload, plen));
    *pkt_len = LC03_PACKET_HDR_BYTES + plen + LC03_PACKET_CRC_BYTES;
    return LC03_OK;
}

int lc03_unpack_latents_f32(const uint8_t *pkt, size_t pkt_len,
                            int latent_h, int latent_w,
                            float *latents_out, size_t out_count) {
    if (!pkt || !latents_out) return LC03_ERR_ARG;
    if (latent_h <= 0 || latent_w <= 0) return LC03_ERR_ARG;
    if (pkt_len < LC03_PACKET_MIN_BYTES) return LC03_ERR_TRUNC;
    if (memcmp(pkt, "LC03", 4) != 0) return LC03_ERR_FORMAT;
    if (pkt[4] != (uint8_t)LC03_PACKET_VERSION) return LC03_ERR_FORMAT;

    const int C = LC03_CHANNELS;
    const uint16_t pkt_c = get_u16(pkt + 10);
    const uint32_t n = get_u32(pkt + 12);
    const uint32_t plen = get_u32(pkt + 16);
    if (pkt_c != (uint16_t)C) return LC03_ERR_FORMAT;
    if (plen > LC03_MAX_PAYLOAD) return LC03_ERR_FORMAT;
    if (pkt_len < (size_t)LC03_PACKET_HDR_BYTES + (size_t)plen + LC03_PACKET_CRC_BYTES) {
        return LC03_ERR_TRUNC;
    }
    const size_t pp = (size_t)latent_h * (size_t)latent_w;
    if ((size_t)n != (size_t)C * pp) return LC03_ERR_FORMAT;
    if (out_count < (size_t)n) return LC03_ERR_SPACE;

    const uint8_t *payload = pkt + LC03_PACKET_HDR_BYTES;
    const uint32_t crc_stored = get_u32(payload + plen);
    if (lc03_crc32(payload, plen) != crc_stored) return LC03_ERR_CRC;

    lc03_rc_dec dec;
    lc03_dec_init(&dec, payload, plen);
    if (dec.err != LC03_OK) return dec.err;

    for (int c = 0; c < C; ++c) {
        const size_t off = (size_t)lc03_cdf_offsets[c];
        const uint32_t lc = (uint32_t)lc03_pmf_length[c];
        const uint16_t *row = &lc03_cdf[off];
        const uint32_t n_symbols = lc + 1u;   /* normal symbols + escape */
        const int32_t smin = lc03_s_min[c];
        const float med = lc03_medians[c];

        for (size_t k = 0; k < pp; ++k) {
            const uint32_t t = lc03_dec_target(&dec, LC03_SHIFT);
            uint32_t lo = 0, hi = n_symbols;
            while (hi - lo > 1) {
                uint32_t mid = (lo + hi) >> 1;
                if ((uint32_t)row[mid] <= t) lo = mid; else hi = mid;
            }
            const uint32_t jj = lo;
            const uint32_t cum = (uint32_t)row[jj];
            const uint32_t freq = (uint32_t)row[jj + 1] - cum;
            lc03_dec_update(&dec, cum, freq);
            if (dec.err != LC03_OK) return dec.err;

            long long s;
            if (jj == lc) {
                uint32_t b2 = lc03_dec_target(&dec, 8);
                lc03_dec_update(&dec, b2, 1u);
                uint32_t b1 = lc03_dec_target(&dec, 8);
                lc03_dec_update(&dec, b1, 1u);
                uint32_t b0 = lc03_dec_target(&dec, 8);
                lc03_dec_update(&dec, b0, 1u);
                if (dec.err != LC03_OK) return dec.err;
                const long long mag = ((long long)b2 << 16) |
                                      ((long long)b1 << 8) | (long long)b0;
                if (mag > 0) {
                    uint32_t sign = lc03_dec_target(&dec, 1);
                    lc03_dec_update(&dec, sign, 1u);
                    if (dec.err != LC03_OK) return dec.err;
                    s = sign ? -mag : mag;
                } else {
                    s = 0;
                }
            } else {
                s = (long long)jj + (long long)smin;
            }
            latents_out[(size_t)c * pp + k] = (float)s + med;
        }
    }
    return LC03_OK;
}

const char *lc03_strerror(int err) {
    switch (err) {
        case LC03_OK: return "ok";
        case LC03_ERR_ARG: return "invalid argument";
        case LC03_ERR_SPACE: return "output/input buffer too small";
        case LC03_ERR_RANGE: return "range coder error (underflow or magnitude too large)";
        case LC03_ERR_FORMAT: return "bad LC03 header/format";
        case LC03_ERR_CRC: return "LC03 CRC mismatch";
        case LC03_ERR_TRUNC: return "truncated LC03 packet/payload";
        default: return "unknown LC03 error";
    }
}
