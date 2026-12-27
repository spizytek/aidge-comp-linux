#include "libdnn.h"
#include "forward.h"

void forward (const float* image_QuantizeLinear_input_0,float** data_6_Conv_output_0) {
    // Call the forward function
    model_forward(image_QuantizeLinear_input_0,   data_6_Conv_output_0);
}