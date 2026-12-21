/* ======================= packet codec (PS / CPU side) ====================
 *   q = round(y)  ->  22 B header | RLE k-table | Rice payload | CRC32
 *   ENC_OUT_SIZE comes from io.h (5120); needs <stdlib.h> and <math.h>.
 * ======================================================================= */


#include "packet_codec.h"




static void bw_bit(bw_t *w, unsigned v) {
    if (w->err) return;
    w->acc = (w->acc << 1) | (v & 1u); w->nb++;
    if (w->nb == 8) {
        if (w->len >= w->cap) { w->err = 1; return; }
        w->b[w->len++] = (uint8_t)w->acc; w->acc = 0; w->nb = 0;
    }
}
static void bw_bits(bw_t *w, unsigned v, int k) { for (int i = k - 1; i >= 0; --i) bw_bit(w, (v >> i) & 1u); }
static void bw_unary(bw_t *w, unsigned q) { while (q-- && !w->err) bw_bit(w, 1u); bw_bit(w, 0u); }
static void bw_flush(bw_t *w) {
    if (w->nb && !w->err) {
        if (w->len >= w->cap) { w->err = 1; return; }
        w->b[w->len++] = (uint8_t)(w->acc << (8 - w->nb)); w->acc = 0; w->nb = 0;
    }
}
static unsigned br_bit(br_t *r) {
    if (r->pos >= r->len) { r->err = 1; return 0; }
    unsigned v = (r->b[r->pos] >> (7 - r->bit)) & 1u;
    if (++r->bit == 8) { r->bit = 0; r->pos++; }
    return v;
}
static unsigned br_bits(br_t *r, int k) { unsigned v = 0; while (k--) v = (v << 1) | br_bit(r); return v; }
static unsigned br_unary(br_t *r) { unsigned n = 0; while (br_bit(r) && !r->err) n++; return n; }

static uint32_t crc32_of(const uint8_t *p, size_t n) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
        c ^= p[i];
        for (int b = 0; b < 8; ++b) c = (c >> 1) ^ (0xEDB88320u & (uint32_t)(-(int32_t)(c & 1u)));
    }
    return ~c;
}
static void put32(uint8_t *p, uint32_t v) { p[0]=v; p[1]=v>>8; p[2]=v>>16; p[3]=v>>24; }
static uint32_t get32(const uint8_t *p) { return p[0] | (p[1]<<8) | (p[2]<<16) | ((uint32_t)p[3]<<24); }
static void put16(uint8_t *p, unsigned v) { p[0]=v; p[1]=v>>8; }
static unsigned get16(const uint8_t *p) { return p[0] | (p[1]<<8); }

static int32_t round_even(float x) { return (int32_t)nearbyintf(x); }   /* == np.round */

static unsigned best_k_channel(const int32_t *q, size_t len)
{
    unsigned best = 0, best_bits = 0xFFFFFFFFu;
    for (unsigned k = 0; k < 14; ++k) {
        unsigned bits = 0;
        for (size_t i = 0; i < len; ++i) {
            unsigned m = (unsigned)labs((long)q[i]);
            bits += (m >> k) + 1u + k + (m ? 1u : 0u);
        }
        if (bits < best_bits) { best_bits = bits; best = k; }
    }
    return best;
}

void pack_latents(struct codec_in *in, struct codec_packet *out)
{
    static int32_t q[ENC_OUT_SIZE];
    unsigned k[PKT_CH];
    const size_t ch_len = ENC_OUT_SIZE / PKT_CH;
    uint8_t ktab[512];
    bw_t bw = {0}, kw = {0};

    out->len = 0;
    for (size_t i = 0; i < ENC_OUT_SIZE; ++i) q[i] = round_even(in->latents[i]);
    for (unsigned c = 0; c < PKT_CH; ++c) k[c] = best_k_channel(q + c*ch_len, ch_len);

    kw.b = ktab; kw.cap = sizeof ktab;                       /* RLE k-table */
    for (unsigned c = 0; c < PKT_CH; ) {
        unsigned run = 1;
        while (c + run < PKT_CH && k[c + run] == k[c] && run < 255) run++;
        bw_bits(&kw, k[c], 4); bw_bits(&kw, run, 8);
        c += run;
    }
    bw_flush(&kw);
    if (kw.err) return;

    bw.b = out->data + PKT_HDR + kw.len;                     /* Rice payload */
    bw.cap = PKT_MAX - PKT_HDR - kw.len - 4;
    for (unsigned c = 0; c < PKT_CH; ++c) {
        unsigned kk = k[c];
        for (size_t j = 0; j < ch_len; ++j) {
            int32_t v = q[c*ch_len + j];
            unsigned m = (unsigned)labs((long)v);
            bw_unary(&bw, m >> kk);
            bw_bits(&bw, m & ((1u << kk) - 1u), (int)kk);
            if (m) bw_bit(&bw, v < 0 ? 1u : 0u);
        }
    }
    bw_flush(&bw);
    if (bw.err) return;

    uint8_t *h = out->data;
    memcpy(h, "LC01", 4); h[4] = 1; h[5] = 0;
    put16(h + 6, 128); put16(h + 8, 128); put16(h + 10, PKT_CH);
    put32(h + 12, (uint32_t)ENC_OUT_SIZE);
    put32(h + 16, (uint32_t)bw.len);
    put16(h + 20, (unsigned)kw.len);
    memcpy(out->data + PKT_HDR, ktab, kw.len);
    put32(out->data + PKT_HDR + kw.len + bw.len, crc32_of(out->data + PKT_HDR + kw.len, bw.len));
    out->len = PKT_HDR + kw.len + bw.len + 4;
}

int unpack_latents(struct codec_packet *in, struct codec_out *out)
{
    const uint8_t *h = in->data;
    unsigned k[PKT_CH], c = 0;
    br_t kr, br;
    if (in->len < PKT_HDR || memcmp(h, "LC01", 4) || h[4] != 1) return -1;
    if (get16(h + 6) != 128 || get16(h + 8) != 128 || get16(h + 10) != PKT_CH) return -1;
    if (get32(h + 12) != ENC_OUT_SIZE) return -1;
    uint32_t plen = get32(h + 16); unsigned klen = get16(h + 20);
    if (PKT_HDR + klen + plen + 4 > in->len) return -1;
    const uint8_t *kt = in->data + PKT_HDR, *pl = kt + klen;
    if (get32(pl + plen) != crc32_of(pl, plen)) return -2;

    kr.b = kt; kr.len = klen; kr.pos = 0; kr.bit = 0; kr.err = 0;
    while (c < PKT_CH) {
        unsigned kk = br_bits(&kr, 4), run = br_bits(&kr, 8);
        if (kr.err || !run) return -3;
        while (run-- && c < PKT_CH) k[c++] = kk;
    }
    br.b = pl; br.len = plen; br.pos = 0; br.bit = 0; br.err = 0;
    const size_t ch_len = ENC_OUT_SIZE / PKT_CH;
    for (unsigned ch = 0; ch < PKT_CH; ++ch)
        for (size_t j = 0; j < ch_len; ++j) {
            unsigned m = (br_unary(&br) << k[ch]) | br_bits(&br, (int)k[ch]);
            int32_t v = (int32_t)m;
            if (m && br_bit(&br)) v = -v;
            out->q[ch*ch_len + j] = v;
        }
    return br.err ? -4 : 0;
}