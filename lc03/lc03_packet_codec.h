#ifndef LC03_PACKET_CODEC_H
#define LC03_PACKET_CODEC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Packet layout (same header style as LC02, magic "LC03", version 3):
 *   0..3   "LC03"
 *   4      version = 3
 *   5      reserved = 0
 *   6..7   image height u16 (little-endian, e.g. 128)
 *   8..9   image width  u16 (e.g. 128)
 *  10..11  latent channels u16 (192)
 *  12..15  number of latent values u32 (channels * latent_h * latent_w)
 *  16..19  payload length u32
 *  20..21  reserved u16 = 0
 *  22..    range-coded payload (no scale table; learned CDFs are model-side)
 *   last 4  CRC32(payload) u32
 */

#define LC03_PACKET_HDR_BYTES 22u
#define LC03_PACKET_CRC_BYTES 4u
#define LC03_PACKET_MIN_BYTES (LC03_PACKET_HDR_BYTES + LC03_PACKET_CRC_BYTES)
#define LC03_PACKET_VERSION 3u
#define LC03_ESCAPE_MAG_LIMIT (1u << 24)
#define LC03_MAX_PAYLOAD (1024u * 1024u)   /* sanity cap */

/* Return codes */
#define LC03_OK 0
#define LC03_ERR_ARG -1
#define LC03_ERR_SPACE -2
#define LC03_ERR_RANGE -3
#define LC03_ERR_FORMAT -4
#define LC03_ERR_CRC -5
#define LC03_ERR_TRUNC -6

/*
 * Pack one image's latents into an LC03 packet.
 *
 * latents     : float32 array of shape [LC03_CHANNELS][latent_h][latent_w]
 *               (channel-major, contiguous; values = g_a output y, NOT rounded)
 * image_h,w   : source image dimensions stored in the header (e.g. 128, 128)
 * pkt,pkt_cap : output buffer and its capacity in bytes
 * pkt_len     : receives the written packet size
 *
 * Returns LC03_OK (0) on success, negative error code otherwise.
 */
int lc03_pack_latents_f32(const float *latents, int latent_h, int latent_w,
                          int image_h, int image_w,
                          uint8_t *pkt, size_t pkt_cap, size_t *pkt_len);

/*
 * Unpack an LC03 packet into reconstructed latents y_hat = s + median[c].
 *
 * latents_out : float32 output buffer [LC03_CHANNELS][latent_h][latent_w]
 * out_count   : number of floats available in latents_out
 *
 * Returns LC03_OK (0) on success, negative error code otherwise.
 */
int lc03_unpack_latents_f32(const uint8_t *pkt, size_t pkt_len,
                            int latent_h, int latent_w,
                            float *latents_out, size_t out_count);

const char *lc03_strerror(int err);

#ifdef __cplusplus
}
#endif

#endif /* LC03_PACKET_CODEC_H */
