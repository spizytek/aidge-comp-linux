#ifndef IO_H
#define IO_H

#include <stdint.h>

#define ENC_IN_SIZE   49152   /* 1 * 3   * 128 * 128 */
#define ENC_OUT_SIZE  12288   /* 1 * 192 *   8 *   8 */

/* Model A latent dequantisation scale: y = (q_uint8 - 68) * ENC_LATENT_SCALE.
 * Packets store the integer grid index q = round(y / ENC_LATENT_SCALE); the
 * ground station multiplies back by this scale before g_s. */
#define ENC_LATENT_SCALE 0.48791617155075073f
#define ENC_LATENT_ZP    68

struct param_encoder {
    float in[ENC_IN_SIZE];
};

struct result_encoder {
    float out[ENC_OUT_SIZE];
};

void forward(struct param_encoder *param, struct result_encoder *result);

#endif /* IO_H */
