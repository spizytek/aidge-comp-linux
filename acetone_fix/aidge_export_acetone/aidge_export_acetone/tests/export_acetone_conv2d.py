import pathlib
from functools import reduce
from operator import mul
from tempfile import TemporaryDirectory

import aidge_backend_cpu  # noqa: F401
import aidge_core
import aidge_export_cpp
import numpy as np
from aidge_core import Operator

from aidge_export_acetone.tests.utils import run_exporter_comparison


def volume(shape: list[int]) -> int:
    """Count elements in shape."""
    return reduce(mul, shape, 1)


def declare_conv_input(shape: list[int]) -> aidge_core.Tensor:
    """Declare tensor of specified shape, ignoring batch dimensions if null."""
    return np.arange(volume(shape), dtype=np.float32).reshape(shape)


if __name__ == "__main__":
    # Convolution dimensions
    # Batch
    B = 1
    # Channels
    C = 1
    D = 2
    # Input height/width
    H, W = 1, 3
    # Kernel size
    F, G = 5, 4

    # FIXME There are many version of the convolution
    # - Conv{1,2}D
    # - Padded variants
    # - Depthwise variants
    conv_layer = aidge_core.Conv2D(
        in_channels=C,
        out_channels=D,  # TODO Related to depthwise? Should be a divisor of C?
        kernel_dims=[F, G],
        stride_dims=[1, 1],  # TODO Identify where those are used/available for template
        dilation_dims=[
            1,
            1,
        ],  # TODO Identify where those are used/available for template
        name="InputNode",
        no_bias=False,
    )

    model = aidge_core.sequential([conv_layer])

    # Set backend and datatype
    model.set_backend("cpu")
    model.set_datatype(aidge_core.dtype.float32)

    ### REFERENCE INFERENCE
    data = declare_conv_input([B, C, H, W])
    # Initialise Conv2D data
    for node in model.get_nodes():
        if node.type() == "Producer":
            assert node.get_nb_outputs() == 1
            node_operator: Operator = node.get_operator()
            assert node_operator.nb_outputs() == 1
            node_target, node_target_id = node.output(0)[0]
            if node_target.type() == "Conv2D":
                if node_target_id == 1:
                    # weights: Tensor = node_operator.get_output(0)
                    # print(weights.dims())
                    # node_operator.set_output(0, declare_conv_input(weights.dims()))
                    aidge_core.constant_filler(node_operator.get_output(0), 1)
                elif node_target_id == 2:
                    aidge_core.constant_filler(node_operator.get_output(0), 0)
            node_value = node_operator.get_output(0)

    run_exporter_comparison(model, (data, ))