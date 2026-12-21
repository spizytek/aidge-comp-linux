/* ======================= packet codec (PS / CPU side) ====================
 *   q = round(y)  ->  22 B header | RLE k-table | Rice payload | CRC32
 *   ENC_OUT_SIZE comes from io.h (12288); needs <stdlib.h> and <math.h>.
 * ======================================================================= */
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include "io.h"




#define PKT_CH    192                          /* 192 channels          */
#define PKT_MAX   4096
#define PKT_HDR   22

struct codec_in     { const float *latents; };
struct codec_packet { uint8_t data[PKT_MAX]; size_t len; };
struct codec_out    { int32_t q[ENC_OUT_SIZE]; };

typedef struct { uint8_t *b; size_t cap, len; uint32_t acc; int nb, err; } bw_t;
typedef struct { const uint8_t *b; size_t len, pos; int bit, err; } br_t;



static void bw_bit(bw_t *w, unsigned v) ;
static void bw_bits(bw_t *w, unsigned v, int k);
static void bw_unary(bw_t *w, unsigned q) ;
static void bw_flush(bw_t *w) ;
static unsigned br_bit(br_t *r);
static unsigned br_bits(br_t *r, int k) ;
static unsigned br_unary(br_t *r);
static uint32_t crc32_of(const uint8_t *p, size_t n) ;
static void put32(uint8_t *p, uint32_t v) ;
static uint32_t get32(const uint8_t *p) ;
static void put16(uint8_t *p, unsigned v) ;
static unsigned get16(const uint8_t *p) ;
static int32_t round_even(float x) ;
static unsigned best_k_channel(const int32_t *q, size_t len);


void pack_latents(struct codec_in *in, struct codec_packet *out);

int unpack_latents(struct codec_packet *in, struct codec_out *out);