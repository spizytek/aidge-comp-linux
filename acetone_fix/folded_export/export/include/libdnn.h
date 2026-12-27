#ifndef LIBDNN_H
#define LIBDNN_H

#ifdef _WIN32
    #define EXPORT __declspec(dllexport)
#else
    #define EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

EXPORT void forward(const float* _0_Quantizer_0_input_0,float** _26_PaddedConv2D_3_output_0);

#ifdef __cplusplus
}
#endif

#endif // LIBDNN_H