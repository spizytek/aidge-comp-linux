#ifndef G_A_INT8_H
#define G_A_INT8_H
#ifdef __cplusplus
extern "C" {
#endif
/* Model A g_a: float RGB image [1,3,128,128] in [0,1] -> float latent [1,192,8,8] */
void g_a_forward(const float *image, float *latent_y);
#ifdef __cplusplus
}
#endif
#endif
