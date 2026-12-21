/* Per-channel discrete Laplace + range coder (packet format LC02).
 * Standalone alternative to packet_codec.{c,h} (LC01 Rice); does not replace
 * or modify the existing codec. Include after packet_codec.h (the structs
 * codec_in/codec_packet/codec_out are defined there). */
#ifndef PACKET_CODEC_CDF_H
#define PACKET_CODEC_CDF_H

#include <stddef.h>
#include <stdint.h>

struct codec_in;
struct codec_packet;
struct codec_out;

void pack_latents_cdf(struct codec_in *in, struct codec_packet *out);
int unpack_latents_cdf(struct codec_packet *in, struct codec_out *out);

#endif /* PACKET_CODEC_CDF_H */
