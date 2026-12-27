#include <stddef.h>
#include <stdio.h>

#include "forward.h"

#include "data/image_QuantizeLinear_input_0.h"




int main(void)
{
    // Initialize the output arrays
    float* data_6_Conv_output_0 = NULL;
    // float* results_0 = new float[3072];
    

    // Call the forward function
    model_forward(image_QuantizeLinear_input_0, &data_6_Conv_output_0);

    // Print the results of each output
    for (size_t i = 0; i < 3072; ++i) {
        printf("%.10f ", data_6_Conv_output_0[i]);
    }
    printf("\n");
    
    return 0;
}
