#include "libdnn.h"
#include "forward.h"

void forward (const float* _0_Quantizer_0_input_0,float** _26_PaddedConv2D_3_output_0) {
    // Call the forward function
    model_forward(_0_Quantizer_0_input_0,   _26_PaddedConv2D_3_output_0);
}