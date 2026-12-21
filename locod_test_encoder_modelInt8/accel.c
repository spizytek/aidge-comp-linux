#include "io.h"
#include "g_a_int8.h"

void forward(struct param_encoder *param, struct result_encoder *result)
{
    g_a_forward(param->in, result->out);
}
