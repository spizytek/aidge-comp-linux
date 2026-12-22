#ifndef G_A_GDN64_INT8_H
#define G_A_GDN64_INT8_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* GDN64 g_a: float RGB image [1,3,64,64] in [0,1] -> float latent [1,192,4,4] */
void g_a_gdn64_forward(const float *image, float *latent_y);
void g_a_gdn64_forward_profiled(const float *image, float *latent_y, double *t_stage);
void gdn64_cpu_quant_in(const float *image, uint8_t *q0);
void gdn64_cpu_conv0(const uint8_t *q0, float *f0);
void gdn64_cpu_gdn(int stage, float *f);
void gdn64_cpu_quant(int stage, const float *f, uint8_t *q);
void gdn64_cpu_conv6(const uint8_t *q3, float *latent_y);
void gdn64_cpu_conv2(const uint8_t *q1, float *f1);
void gdn64_cpu_conv4(const uint8_t *q2, float *f2);
#ifdef __cplusplus
}
#endif
#endif
