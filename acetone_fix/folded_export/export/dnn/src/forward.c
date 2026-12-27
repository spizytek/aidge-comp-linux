
#include <stdint.h>

#include "include/forward.h"

// Layer & memory configurations

#include "include/parameters/_10_PaddedConv2D_1_biases.h"
#include "include/parameters/_19_Pow_2_prod_0.h"
#include "include/parameters/_18_PaddedConv2D_2_weights.h"
#include "include/parameters/_22_Div_2_prod_0.h"
#include "include/parameters/_4_Conv2D_0_biases.h"
#include "include/parameters/_3_Pow_0_prod_0.h"
#include "include/parameters/_12_Conv2D_1_weights.h"
#include "stddef.h"
#include "include/parameters/_2_PaddedConv2D_0_weights.h"
#include "include/parameters/_4_Conv2D_0_weights.h"
#include "stdint.h"
#include "include/parameters/_10_PaddedConv2D_1_weights.h"
#include "include/parameters/_26_PaddedConv2D_3_weights.h"
#include "include/parameters/_20_Conv2D_2_biases.h"
#include "include/parameters/_2_PaddedConv2D_0_biases.h"
#include "include/parameters/_18_PaddedConv2D_2_biases.h"
#include "include/parameters/_20_Conv2D_2_weights.h"
#include "include/parameters/_11_Pow_1_prod_0.h"
#include "include/parameters/_12_Conv2D_1_biases.h"
#include "math.h"
#include "include/parameters/_14_Div_1_prod_0.h"
#include "include/parameters/_6_Div_0_prod_0.h"
#include "include/parameters/_26_PaddedConv2D_3_biases.h"

// Memory block
static unsigned char mem[5615616];

void model_forward (const float* _0_Quantizer_0_input_0,float** _26_PaddedConv2D_3_output_0_ptr)
{
    
    /* _0_Quantizer_0 - Quantizer (float32 -> uint8_t) */
    uint8_t* _0_Quantizer_0_output_0 = (uint8_t*) ((uint8_t*)mem + 0);
    {
        const float scale = 254.99998474121094f;
        const float zero_point = 0.0f;
        const float clip_min = 0.0f;
        const float clip_max = 255.0f;
        for (size_t i = 0; i < 12288; ++i) {
            float q = nearbyintf(_0_Quantizer_0_input_0[i] * scale) + zero_point;
            if (q < clip_min) q = clip_min;
            if (q > clip_max) q = clip_max;
            _0_Quantizer_0_output_0[i] = (uint8_t)q;
        }
    }


    
    /* _1_Dequantizer_0 - Dequantizer (uint8_t -> float32) */
    float* _1_Dequantizer_0_output_0 = (float*) ((uint8_t*)mem + 49152);
    {
        const float scale = 0.003921568859368563f;
        const float zero_point = 0.0f;
        for (size_t i = 0; i < 12288; ++i) {
            _1_Dequantizer_0_output_0[i] = ((float)_0_Quantizer_0_output_0[i] - zero_point) * scale;
        }
    }


    
    // _2_PaddedConv2D_0
    float *_2_PaddedConv2D_0_output_0 = (float*) (mem + 98304);
    {
        

        float (*_2_PaddedConv2D_0_output_0_v)[1][128][32][32] = (float(*)[1][128][32][32]) (mem + 98304);
        float (*_1_Dequantizer_0_output_0_v)[1][3][64][64] = (float(*)[1][3][64][64]) (_1_Dequantizer_0_output_0);
        float (*_2_PaddedConv2D_0_weights_output_0_v)[128][3][5][5] = (float(*)[128][3][5][5]) (_2_PaddedConv2D_0_weights_output_0);
        float (*_2_PaddedConv2D_0_biases_output_0_v)[128] = (float(*)[128]) (_2_PaddedConv2D_0_biases_output_0);

        // Conv2D (inputs: 6, outputs 1) with
        // - Input _1_Dequantizer_0_output_0_v[1,3,64,64]
        // - Input (weights) _2_PaddedConv2D_0_weights_output_0_v[128,3,5,5]
        // - Input (bias) _2_PaddedConv2D_0_biases_output_0_v[128]
        // - Output _2_PaddedConv2D_0_output_0_v[1,128,32,32]
        // - Stride [2, 2]
        // - Dilation [1, 1]
        for (size_t b = 0; b < 1; ++b) {
            for (size_t c = 0; c < 128; ++c) {
                for (size_t m = 0; m < 32; ++m) {
                    for (size_t n = 0; n < 32; ++n) {
                        
                        float sum = (*_2_PaddedConv2D_0_biases_output_0_v)[c];
                        
                        for (size_t i = 0; i < 3; ++i) {
                            for (size_t h = 0; h < 5; ++h) {
                                for (size_t w = 0; w < 5; ++w) {
                                    size_t ii = m*2 + h*1; 
                                    size_t jj = n*2 + w*1; 
                                    if (ii < 2 || jj < 2) {
                                        // Check border on top/left of input
                                        const float input = 0;
                                        const float weight = (*_2_PaddedConv2D_0_weights_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    } else if (ii - 2 < 64 && jj - 2 < 64) {
                                        const float input = (*_1_Dequantizer_0_output_0_v)[b][i][ii - 2][jj - 2];
                                        const float weight = (*_2_PaddedConv2D_0_weights_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    } else if ((ii < 2 + 64 + 2) && (jj < 2 + 64 + 2)) {
                                        // Check border on bottom/right of input
                                        const float input = 0;
                                        const float weight = (*_2_PaddedConv2D_0_weights_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    }
                                }
                            }
                        }
                        (*_2_PaddedConv2D_0_output_0_v)[b][c][m][n] = sum;
                    }
                }
            }
        }
    }


    

    // _3_Pow_0

    //  Element-wise square
    float* _3_Pow_0_output_0 = (float*) (mem + 622592);
    {
        // Element-wise add with
        // - Input _2_PaddedConv2D_0_output_0[1,128,32,32] (broadcast from [1,128,32,32]) (var: _2_PaddedConv2D_0_output_0[131072])
        // - Input _3_Pow_0_prod_0_output_0[1] (broadcast from [1]) (var: _3_Pow_0_prod_0_output_0[1])
        // - Output _3_Pow_0_output_0[1,128,32,32] (var: _3_Pow_0_output_0[131072])
        for (size_t i = 0; i < 131072; ++i) {
            // Compute corresponding index in input 0 and input 1

            size_t ib = 0;
            
            ib = 0;
        


            _3_Pow_0_output_0[i] = pow(_2_PaddedConv2D_0_output_0[i], _3_Pow_0_prod_0_output_0[ib]);
        }
    }


    
    // _4_Conv2D_0
    float *_4_Conv2D_0_output_0 = (float*) (mem + 1146880);
    {
        

        float (*_4_Conv2D_0_output_0_v)[1][128][32][32] = (float(*)[1][128][32][32]) (mem + 1146880);
        float (*_3_Pow_0_output_0_v)[1][128][32][32] = (float(*)[1][128][32][32]) (_3_Pow_0_output_0);
        float (*_4_Conv2D_0_weights_output_0_v)[128][128][1][1] = (float(*)[128][128][1][1]) (_4_Conv2D_0_weights_output_0);
        float (*_4_Conv2D_0_biases_output_0_v)[128] = (float(*)[128]) (_4_Conv2D_0_biases_output_0);

        // Conv2D (inputs: 3, outputs 1) with
        // - Input _3_Pow_0_output_0_v[1,128,32,32]
        // - Input (weights) _4_Conv2D_0_weights_output_0_v[128,128,1,1]
        // - Input (bias) _4_Conv2D_0_biases_output_0_v[128]
        // - Output _4_Conv2D_0_output_0_v[1,128,32,32]
        // - Stride [1, 1]
        // - Dilation [1, 1]
        for (size_t b = 0; b < 1; ++b) {
            for (size_t c = 0; c < 128; ++c) {
                for (size_t m = 0; m < 32; ++m) {
                    for (size_t n = 0; n < 32; ++n) {
                        
                        float sum = (*_4_Conv2D_0_biases_output_0_v)[c];
                        
                        for (size_t i = 0; i < 128; ++i) {
                            for (size_t h = 0; h < 1; ++h) {
                                for (size_t w = 0; w < 1; ++w) {
                                    size_t ii = m*1 + h*1; 
                                    size_t jj = n*1 + w*1; 
                                    if (ii < 0 || jj < 0) {
                                        // Check border on top/left of input
                                        const float input = 0;
                                        const float weight = (*_4_Conv2D_0_weights_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    } else if (ii - 0 < 32 && jj - 0 < 32) {
                                        const float input = (*_3_Pow_0_output_0_v)[b][i][ii - 0][jj - 0];
                                        const float weight = (*_4_Conv2D_0_weights_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    } else if ((ii < 0 + 32 + 0) && (jj < 0 + 32 + 0)) {
                                        // Check border on bottom/right of input
                                        const float input = 0;
                                        const float weight = (*_4_Conv2D_0_weights_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    }
                                }
                            }
                        }
                        (*_4_Conv2D_0_output_0_v)[b][c][m][n] = sum;
                    }
                }
            }
        }
    }


    

    // _5_Sqrt_0

    //  Element-wise sqrt
    float* _5_Sqrt_0_output_0 = (float*) (mem + 1671168);
    {
        // Element-wise sqrt with
        // - Input _4_Conv2D_0_output_0[1,128,32,32] (broadcast from [1,128,32,32]) (var: _4_Conv2D_0_output_0[131072])
        // - Output _5_Sqrt_0_output_0[1,128,32,32] (var: _5_Sqrt_0_output_0[131072])
        for (size_t i = 0; i < 131072; ++i) {
            // Compute corresponding index in input 0 and input 1

            _5_Sqrt_0_output_0[i] = sqrt(_4_Conv2D_0_output_0[i]) ;
        }
    }


    

    // _6_Div_0

    //  Element-wise division between two input tensors, with broadcasting.
    float* _6_Div_0_output_0 = (float*) (mem + 2195456);
    {
        // Element-wise division with
        // - Input _6_Div_0_prod_0_output_0[1] (broadcast from [1]) (var: _6_Div_0_prod_0_output_0[1])
        // - Input _5_Sqrt_0_output_0[1,128,32,32] (broadcast from [1,128,32,32]) (var: _5_Sqrt_0_output_0[131072])
        // - Output _6_Div_0_output_0[1,128,32,32] (var: _6_Div_0_output_0[131072])
        for (size_t i = 0; i < 131072; ++i) {
            // Compute corresponding index in input 0 and input 1

            size_t ia = 0;
            
            ia = 0;
        

            size_t ib = 0;
            
            ib = i;
        


            _6_Div_0_output_0[i] = _6_Div_0_prod_0_output_0[ia] / _5_Sqrt_0_output_0[ib];
        }
    }


    

    // _7_Mul_0

    //  Element-wise multiplication between two input tensors, with broadcasting.
    float* _7_Mul_0_output_0 = (float*) (mem + 2719744);
    {
        // Element-wise multiplication with
        // - Input _2_PaddedConv2D_0_output_0[1,128,32,32] (broadcast from [1,128,32,32]) (var: _2_PaddedConv2D_0_output_0[131072])
        // - Input _6_Div_0_output_0[1,128,32,32] (broadcast from [1,128,32,32]) (var: _6_Div_0_output_0[131072])
        // - Output _7_Mul_0_output_0[1,128,32,32] (var: _7_Mul_0_output_0[131072])
        for (size_t i = 0; i < 131072; ++i) {
            // Compute corresponding index in input 0 and input 1

            size_t ia = 0;
            
            ia = i;
        

            size_t ib = 0;
            
            ib = i;
        


            _7_Mul_0_output_0[i] = _2_PaddedConv2D_0_output_0[ia] * _6_Div_0_output_0[ib];
        }
    }


    
    /* _8_Quantizer_1 - Quantizer (float32 -> uint8_t) */
    uint8_t* _8_Quantizer_1_output_0 = (uint8_t*) ((uint8_t*)mem + 3244032);
    {
        const float scale = 111.15547943115234f;
        const float zero_point = 141.0f;
        const float clip_min = 0.0f;
        const float clip_max = 255.0f;
        for (size_t i = 0; i < 131072; ++i) {
            float q = nearbyintf(_7_Mul_0_output_0[i] * scale) + zero_point;
            if (q < clip_min) q = clip_min;
            if (q > clip_max) q = clip_max;
            _8_Quantizer_1_output_0[i] = (uint8_t)q;
        }
    }


    
    /* _9_Dequantizer_1 - Dequantizer (uint8_t -> float32) */
    float* _9_Dequantizer_1_output_0 = (float*) ((uint8_t*)mem + 3768320);
    {
        const float scale = 0.008996407501399517f;
        const float zero_point = 141.0f;
        for (size_t i = 0; i < 131072; ++i) {
            _9_Dequantizer_1_output_0[i] = ((float)_8_Quantizer_1_output_0[i] - zero_point) * scale;
        }
    }


    
    // _10_PaddedConv2D_1
    float *_10_PaddedConv2D_1_output_0 = (float*) (mem + 4292608);
    {
        

        float (*_10_PaddedConv2D_1_output_0_v)[1][128][16][16] = (float(*)[1][128][16][16]) (mem + 4292608);
        float (*_9_Dequantizer_1_output_0_v)[1][128][32][32] = (float(*)[1][128][32][32]) (_9_Dequantizer_1_output_0);
        float (*_10_PaddedConv2D_1_weights_output_0_v)[128][128][5][5] = (float(*)[128][128][5][5]) (_10_PaddedConv2D_1_weights_output_0);
        float (*_10_PaddedConv2D_1_biases_output_0_v)[128] = (float(*)[128]) (_10_PaddedConv2D_1_biases_output_0);

        // Conv2D (inputs: 6, outputs 1) with
        // - Input _9_Dequantizer_1_output_0_v[1,128,32,32]
        // - Input (weights) _10_PaddedConv2D_1_weights_output_0_v[128,128,5,5]
        // - Input (bias) _10_PaddedConv2D_1_biases_output_0_v[128]
        // - Output _10_PaddedConv2D_1_output_0_v[1,128,16,16]
        // - Stride [2, 2]
        // - Dilation [1, 1]
        for (size_t b = 0; b < 1; ++b) {
            for (size_t c = 0; c < 128; ++c) {
                for (size_t m = 0; m < 16; ++m) {
                    for (size_t n = 0; n < 16; ++n) {
                        
                        float sum = (*_10_PaddedConv2D_1_biases_output_0_v)[c];
                        
                        for (size_t i = 0; i < 128; ++i) {
                            for (size_t h = 0; h < 5; ++h) {
                                for (size_t w = 0; w < 5; ++w) {
                                    size_t ii = m*2 + h*1; 
                                    size_t jj = n*2 + w*1; 
                                    if (ii < 2 || jj < 2) {
                                        // Check border on top/left of input
                                        const float input = 0;
                                        const float weight = (*_10_PaddedConv2D_1_weights_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    } else if (ii - 2 < 32 && jj - 2 < 32) {
                                        const float input = (*_9_Dequantizer_1_output_0_v)[b][i][ii - 2][jj - 2];
                                        const float weight = (*_10_PaddedConv2D_1_weights_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    } else if ((ii < 2 + 32 + 2) && (jj < 2 + 32 + 2)) {
                                        // Check border on bottom/right of input
                                        const float input = 0;
                                        const float weight = (*_10_PaddedConv2D_1_weights_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    }
                                }
                            }
                        }
                        (*_10_PaddedConv2D_1_output_0_v)[b][c][m][n] = sum;
                    }
                }
            }
        }
    }


    

    // _11_Pow_1

    //  Element-wise square
    float* _11_Pow_1_output_0 = (float*) (mem + 4423680);
    {
        // Element-wise add with
        // - Input _10_PaddedConv2D_1_output_0[1,128,16,16] (broadcast from [1,128,16,16]) (var: _10_PaddedConv2D_1_output_0[32768])
        // - Input _11_Pow_1_prod_0_output_0[1] (broadcast from [1]) (var: _11_Pow_1_prod_0_output_0[1])
        // - Output _11_Pow_1_output_0[1,128,16,16] (var: _11_Pow_1_output_0[32768])
        for (size_t i = 0; i < 32768; ++i) {
            // Compute corresponding index in input 0 and input 1

            size_t ib = 0;
            
            ib = 0;
        


            _11_Pow_1_output_0[i] = pow(_10_PaddedConv2D_1_output_0[i], _11_Pow_1_prod_0_output_0[ib]);
        }
    }


    
    // _12_Conv2D_1
    float *_12_Conv2D_1_output_0 = (float*) (mem + 4554752);
    {
        

        float (*_12_Conv2D_1_output_0_v)[1][128][16][16] = (float(*)[1][128][16][16]) (mem + 4554752);
        float (*_11_Pow_1_output_0_v)[1][128][16][16] = (float(*)[1][128][16][16]) (_11_Pow_1_output_0);
        float (*_12_Conv2D_1_weights_output_0_v)[128][128][1][1] = (float(*)[128][128][1][1]) (_12_Conv2D_1_weights_output_0);
        float (*_12_Conv2D_1_biases_output_0_v)[128] = (float(*)[128]) (_12_Conv2D_1_biases_output_0);

        // Conv2D (inputs: 3, outputs 1) with
        // - Input _11_Pow_1_output_0_v[1,128,16,16]
        // - Input (weights) _12_Conv2D_1_weights_output_0_v[128,128,1,1]
        // - Input (bias) _12_Conv2D_1_biases_output_0_v[128]
        // - Output _12_Conv2D_1_output_0_v[1,128,16,16]
        // - Stride [1, 1]
        // - Dilation [1, 1]
        for (size_t b = 0; b < 1; ++b) {
            for (size_t c = 0; c < 128; ++c) {
                for (size_t m = 0; m < 16; ++m) {
                    for (size_t n = 0; n < 16; ++n) {
                        
                        float sum = (*_12_Conv2D_1_biases_output_0_v)[c];
                        
                        for (size_t i = 0; i < 128; ++i) {
                            for (size_t h = 0; h < 1; ++h) {
                                for (size_t w = 0; w < 1; ++w) {
                                    size_t ii = m*1 + h*1; 
                                    size_t jj = n*1 + w*1; 
                                    if (ii < 0 || jj < 0) {
                                        // Check border on top/left of input
                                        const float input = 0;
                                        const float weight = (*_12_Conv2D_1_weights_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    } else if (ii - 0 < 16 && jj - 0 < 16) {
                                        const float input = (*_11_Pow_1_output_0_v)[b][i][ii - 0][jj - 0];
                                        const float weight = (*_12_Conv2D_1_weights_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    } else if ((ii < 0 + 16 + 0) && (jj < 0 + 16 + 0)) {
                                        // Check border on bottom/right of input
                                        const float input = 0;
                                        const float weight = (*_12_Conv2D_1_weights_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    }
                                }
                            }
                        }
                        (*_12_Conv2D_1_output_0_v)[b][c][m][n] = sum;
                    }
                }
            }
        }
    }


    

    // _13_Sqrt_1

    //  Element-wise sqrt
    float* _13_Sqrt_1_output_0 = (float*) (mem + 4685824);
    {
        // Element-wise sqrt with
        // - Input _12_Conv2D_1_output_0[1,128,16,16] (broadcast from [1,128,16,16]) (var: _12_Conv2D_1_output_0[32768])
        // - Output _13_Sqrt_1_output_0[1,128,16,16] (var: _13_Sqrt_1_output_0[32768])
        for (size_t i = 0; i < 32768; ++i) {
            // Compute corresponding index in input 0 and input 1

            _13_Sqrt_1_output_0[i] = sqrt(_12_Conv2D_1_output_0[i]) ;
        }
    }


    

    // _14_Div_1

    //  Element-wise division between two input tensors, with broadcasting.
    float* _14_Div_1_output_0 = (float*) (mem + 4816896);
    {
        // Element-wise division with
        // - Input _14_Div_1_prod_0_output_0[1] (broadcast from [1]) (var: _14_Div_1_prod_0_output_0[1])
        // - Input _13_Sqrt_1_output_0[1,128,16,16] (broadcast from [1,128,16,16]) (var: _13_Sqrt_1_output_0[32768])
        // - Output _14_Div_1_output_0[1,128,16,16] (var: _14_Div_1_output_0[32768])
        for (size_t i = 0; i < 32768; ++i) {
            // Compute corresponding index in input 0 and input 1

            size_t ia = 0;
            
            ia = 0;
        

            size_t ib = 0;
            
            ib = i;
        


            _14_Div_1_output_0[i] = _14_Div_1_prod_0_output_0[ia] / _13_Sqrt_1_output_0[ib];
        }
    }


    

    // _15_Mul_1

    //  Element-wise multiplication between two input tensors, with broadcasting.
    float* _15_Mul_1_output_0 = (float*) (mem + 4947968);
    {
        // Element-wise multiplication with
        // - Input _10_PaddedConv2D_1_output_0[1,128,16,16] (broadcast from [1,128,16,16]) (var: _10_PaddedConv2D_1_output_0[32768])
        // - Input _14_Div_1_output_0[1,128,16,16] (broadcast from [1,128,16,16]) (var: _14_Div_1_output_0[32768])
        // - Output _15_Mul_1_output_0[1,128,16,16] (var: _15_Mul_1_output_0[32768])
        for (size_t i = 0; i < 32768; ++i) {
            // Compute corresponding index in input 0 and input 1

            size_t ia = 0;
            
            ia = i;
        

            size_t ib = 0;
            
            ib = i;
        


            _15_Mul_1_output_0[i] = _10_PaddedConv2D_1_output_0[ia] * _14_Div_1_output_0[ib];
        }
    }


    
    /* _16_Quantizer_2 - Quantizer (float32 -> uint8_t) */
    uint8_t* _16_Quantizer_2_output_0 = (uint8_t*) ((uint8_t*)mem + 5079040);
    {
        const float scale = 34.94893264770508f;
        const float zero_point = 149.0f;
        const float clip_min = 0.0f;
        const float clip_max = 255.0f;
        for (size_t i = 0; i < 32768; ++i) {
            float q = nearbyintf(_15_Mul_1_output_0[i] * scale) + zero_point;
            if (q < clip_min) q = clip_min;
            if (q > clip_max) q = clip_max;
            _16_Quantizer_2_output_0[i] = (uint8_t)q;
        }
    }


    
    /* _17_Dequantizer_2 - Dequantizer (uint8_t -> float32) */
    float* _17_Dequantizer_2_output_0 = (float*) ((uint8_t*)mem + 5210112);
    {
        const float scale = 0.028613178059458733f;
        const float zero_point = 149.0f;
        for (size_t i = 0; i < 32768; ++i) {
            _17_Dequantizer_2_output_0[i] = ((float)_16_Quantizer_2_output_0[i] - zero_point) * scale;
        }
    }


    
    // _18_PaddedConv2D_2
    float *_18_PaddedConv2D_2_output_0 = (float*) (mem + 5341184);
    {
        

        float (*_18_PaddedConv2D_2_output_0_v)[1][128][8][8] = (float(*)[1][128][8][8]) (mem + 5341184);
        float (*_17_Dequantizer_2_output_0_v)[1][128][16][16] = (float(*)[1][128][16][16]) (_17_Dequantizer_2_output_0);
        float (*_18_PaddedConv2D_2_weights_output_0_v)[128][128][5][5] = (float(*)[128][128][5][5]) (_18_PaddedConv2D_2_weights_output_0);
        float (*_18_PaddedConv2D_2_biases_output_0_v)[128] = (float(*)[128]) (_18_PaddedConv2D_2_biases_output_0);

        // Conv2D (inputs: 6, outputs 1) with
        // - Input _17_Dequantizer_2_output_0_v[1,128,16,16]
        // - Input (weights) _18_PaddedConv2D_2_weights_output_0_v[128,128,5,5]
        // - Input (bias) _18_PaddedConv2D_2_biases_output_0_v[128]
        // - Output _18_PaddedConv2D_2_output_0_v[1,128,8,8]
        // - Stride [2, 2]
        // - Dilation [1, 1]
        for (size_t b = 0; b < 1; ++b) {
            for (size_t c = 0; c < 128; ++c) {
                for (size_t m = 0; m < 8; ++m) {
                    for (size_t n = 0; n < 8; ++n) {
                        
                        float sum = (*_18_PaddedConv2D_2_biases_output_0_v)[c];
                        
                        for (size_t i = 0; i < 128; ++i) {
                            for (size_t h = 0; h < 5; ++h) {
                                for (size_t w = 0; w < 5; ++w) {
                                    size_t ii = m*2 + h*1; 
                                    size_t jj = n*2 + w*1; 
                                    if (ii < 2 || jj < 2) {
                                        // Check border on top/left of input
                                        const float input = 0;
                                        const float weight = (*_18_PaddedConv2D_2_weights_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    } else if (ii - 2 < 16 && jj - 2 < 16) {
                                        const float input = (*_17_Dequantizer_2_output_0_v)[b][i][ii - 2][jj - 2];
                                        const float weight = (*_18_PaddedConv2D_2_weights_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    } else if ((ii < 2 + 16 + 2) && (jj < 2 + 16 + 2)) {
                                        // Check border on bottom/right of input
                                        const float input = 0;
                                        const float weight = (*_18_PaddedConv2D_2_weights_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    }
                                }
                            }
                        }
                        (*_18_PaddedConv2D_2_output_0_v)[b][c][m][n] = sum;
                    }
                }
            }
        }
    }


    

    // _19_Pow_2

    //  Element-wise square
    float* _19_Pow_2_output_0 = (float*) (mem + 5373952);
    {
        // Element-wise add with
        // - Input _18_PaddedConv2D_2_output_0[1,128,8,8] (broadcast from [1,128,8,8]) (var: _18_PaddedConv2D_2_output_0[8192])
        // - Input _19_Pow_2_prod_0_output_0[1] (broadcast from [1]) (var: _19_Pow_2_prod_0_output_0[1])
        // - Output _19_Pow_2_output_0[1,128,8,8] (var: _19_Pow_2_output_0[8192])
        for (size_t i = 0; i < 8192; ++i) {
            // Compute corresponding index in input 0 and input 1

            size_t ib = 0;
            
            ib = 0;
        


            _19_Pow_2_output_0[i] = pow(_18_PaddedConv2D_2_output_0[i], _19_Pow_2_prod_0_output_0[ib]);
        }
    }


    
    // _20_Conv2D_2
    float *_20_Conv2D_2_output_0 = (float*) (mem + 5406720);
    {
        

        float (*_20_Conv2D_2_output_0_v)[1][128][8][8] = (float(*)[1][128][8][8]) (mem + 5406720);
        float (*_19_Pow_2_output_0_v)[1][128][8][8] = (float(*)[1][128][8][8]) (_19_Pow_2_output_0);
        float (*_20_Conv2D_2_weights_output_0_v)[128][128][1][1] = (float(*)[128][128][1][1]) (_20_Conv2D_2_weights_output_0);
        float (*_20_Conv2D_2_biases_output_0_v)[128] = (float(*)[128]) (_20_Conv2D_2_biases_output_0);

        // Conv2D (inputs: 3, outputs 1) with
        // - Input _19_Pow_2_output_0_v[1,128,8,8]
        // - Input (weights) _20_Conv2D_2_weights_output_0_v[128,128,1,1]
        // - Input (bias) _20_Conv2D_2_biases_output_0_v[128]
        // - Output _20_Conv2D_2_output_0_v[1,128,8,8]
        // - Stride [1, 1]
        // - Dilation [1, 1]
        for (size_t b = 0; b < 1; ++b) {
            for (size_t c = 0; c < 128; ++c) {
                for (size_t m = 0; m < 8; ++m) {
                    for (size_t n = 0; n < 8; ++n) {
                        
                        float sum = (*_20_Conv2D_2_biases_output_0_v)[c];
                        
                        for (size_t i = 0; i < 128; ++i) {
                            for (size_t h = 0; h < 1; ++h) {
                                for (size_t w = 0; w < 1; ++w) {
                                    size_t ii = m*1 + h*1; 
                                    size_t jj = n*1 + w*1; 
                                    if (ii < 0 || jj < 0) {
                                        // Check border on top/left of input
                                        const float input = 0;
                                        const float weight = (*_20_Conv2D_2_weights_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    } else if (ii - 0 < 8 && jj - 0 < 8) {
                                        const float input = (*_19_Pow_2_output_0_v)[b][i][ii - 0][jj - 0];
                                        const float weight = (*_20_Conv2D_2_weights_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    } else if ((ii < 0 + 8 + 0) && (jj < 0 + 8 + 0)) {
                                        // Check border on bottom/right of input
                                        const float input = 0;
                                        const float weight = (*_20_Conv2D_2_weights_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    }
                                }
                            }
                        }
                        (*_20_Conv2D_2_output_0_v)[b][c][m][n] = sum;
                    }
                }
            }
        }
    }


    

    // _21_Sqrt_2

    //  Element-wise sqrt
    float* _21_Sqrt_2_output_0 = (float*) (mem + 5439488);
    {
        // Element-wise sqrt with
        // - Input _20_Conv2D_2_output_0[1,128,8,8] (broadcast from [1,128,8,8]) (var: _20_Conv2D_2_output_0[8192])
        // - Output _21_Sqrt_2_output_0[1,128,8,8] (var: _21_Sqrt_2_output_0[8192])
        for (size_t i = 0; i < 8192; ++i) {
            // Compute corresponding index in input 0 and input 1

            _21_Sqrt_2_output_0[i] = sqrt(_20_Conv2D_2_output_0[i]) ;
        }
    }


    

    // _22_Div_2

    //  Element-wise division between two input tensors, with broadcasting.
    float* _22_Div_2_output_0 = (float*) (mem + 5472256);
    {
        // Element-wise division with
        // - Input _22_Div_2_prod_0_output_0[1] (broadcast from [1]) (var: _22_Div_2_prod_0_output_0[1])
        // - Input _21_Sqrt_2_output_0[1,128,8,8] (broadcast from [1,128,8,8]) (var: _21_Sqrt_2_output_0[8192])
        // - Output _22_Div_2_output_0[1,128,8,8] (var: _22_Div_2_output_0[8192])
        for (size_t i = 0; i < 8192; ++i) {
            // Compute corresponding index in input 0 and input 1

            size_t ia = 0;
            
            ia = 0;
        

            size_t ib = 0;
            
            ib = i;
        


            _22_Div_2_output_0[i] = _22_Div_2_prod_0_output_0[ia] / _21_Sqrt_2_output_0[ib];
        }
    }


    

    // _23_Mul_2

    //  Element-wise multiplication between two input tensors, with broadcasting.
    float* _23_Mul_2_output_0 = (float*) (mem + 5505024);
    {
        // Element-wise multiplication with
        // - Input _18_PaddedConv2D_2_output_0[1,128,8,8] (broadcast from [1,128,8,8]) (var: _18_PaddedConv2D_2_output_0[8192])
        // - Input _22_Div_2_output_0[1,128,8,8] (broadcast from [1,128,8,8]) (var: _22_Div_2_output_0[8192])
        // - Output _23_Mul_2_output_0[1,128,8,8] (var: _23_Mul_2_output_0[8192])
        for (size_t i = 0; i < 8192; ++i) {
            // Compute corresponding index in input 0 and input 1

            size_t ia = 0;
            
            ia = i;
        

            size_t ib = 0;
            
            ib = i;
        


            _23_Mul_2_output_0[i] = _18_PaddedConv2D_2_output_0[ia] * _22_Div_2_output_0[ib];
        }
    }


    
    /* _24_Quantizer_3 - Quantizer (float32 -> uint8_t) */
    uint8_t* _24_Quantizer_3_output_0 = (uint8_t*) ((uint8_t*)mem + 5537792);
    {
        const float scale = 18.889760971069336f;
        const float zero_point = 136.0f;
        const float clip_min = 0.0f;
        const float clip_max = 255.0f;
        for (size_t i = 0; i < 8192; ++i) {
            float q = nearbyintf(_23_Mul_2_output_0[i] * scale) + zero_point;
            if (q < clip_min) q = clip_min;
            if (q > clip_max) q = clip_max;
            _24_Quantizer_3_output_0[i] = (uint8_t)q;
        }
    }


    
    /* _25_Dequantizer_3 - Dequantizer (uint8_t -> float32) */
    float* _25_Dequantizer_3_output_0 = (float*) ((uint8_t*)mem + 5570560);
    {
        const float scale = 0.052938733249902725f;
        const float zero_point = 136.0f;
        for (size_t i = 0; i < 8192; ++i) {
            _25_Dequantizer_3_output_0[i] = ((float)_24_Quantizer_3_output_0[i] - zero_point) * scale;
        }
    }


    
    // _26_PaddedConv2D_3
    float *_26_PaddedConv2D_3_output_0 = (float*) (mem + 5603328);
    {
        

        float (*_26_PaddedConv2D_3_output_0_v)[1][192][4][4] = (float(*)[1][192][4][4]) (mem + 5603328);
        float (*_25_Dequantizer_3_output_0_v)[1][128][8][8] = (float(*)[1][128][8][8]) (_25_Dequantizer_3_output_0);
        float (*_26_PaddedConv2D_3_weights_output_0_v)[192][128][5][5] = (float(*)[192][128][5][5]) (_26_PaddedConv2D_3_weights_output_0);
        float (*_26_PaddedConv2D_3_biases_output_0_v)[192] = (float(*)[192]) (_26_PaddedConv2D_3_biases_output_0);

        // Conv2D (inputs: 6, outputs 1) with
        // - Input _25_Dequantizer_3_output_0_v[1,128,8,8]
        // - Input (weights) _26_PaddedConv2D_3_weights_output_0_v[192,128,5,5]
        // - Input (bias) _26_PaddedConv2D_3_biases_output_0_v[192]
        // - Output _26_PaddedConv2D_3_output_0_v[1,192,4,4]
        // - Stride [2, 2]
        // - Dilation [1, 1]
        for (size_t b = 0; b < 1; ++b) {
            for (size_t c = 0; c < 192; ++c) {
                for (size_t m = 0; m < 4; ++m) {
                    for (size_t n = 0; n < 4; ++n) {
                        
                        float sum = (*_26_PaddedConv2D_3_biases_output_0_v)[c];
                        
                        for (size_t i = 0; i < 128; ++i) {
                            for (size_t h = 0; h < 5; ++h) {
                                for (size_t w = 0; w < 5; ++w) {
                                    size_t ii = m*2 + h*1; 
                                    size_t jj = n*2 + w*1; 
                                    if (ii < 2 || jj < 2) {
                                        // Check border on top/left of input
                                        const float input = 0;
                                        const float weight = (*_26_PaddedConv2D_3_weights_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    } else if (ii - 2 < 8 && jj - 2 < 8) {
                                        const float input = (*_25_Dequantizer_3_output_0_v)[b][i][ii - 2][jj - 2];
                                        const float weight = (*_26_PaddedConv2D_3_weights_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    } else if ((ii < 2 + 8 + 2) && (jj < 2 + 8 + 2)) {
                                        // Check border on bottom/right of input
                                        const float input = 0;
                                        const float weight = (*_26_PaddedConv2D_3_weights_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    }
                                }
                            }
                        }
                        (*_26_PaddedConv2D_3_output_0_v)[b][c][m][n] = sum;
                    }
                }
            }
        }
    }


    *_26_PaddedConv2D_3_output_0_ptr = _26_PaddedConv2D_3_output_0;
}
