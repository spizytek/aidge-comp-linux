from functools import reduce
from operator import mul

import aidge_backend_cpu  # noqa: F401
import aidge_core
import numpy as np

import aidge_export_acetone
from aidge_export_acetone.tests.utils import run_exporter_comparison


def volume(shape: list[int]) -> int:
    """Count elements in shape."""
    return reduce(mul, shape, 1)


# TODO Add generation strategy for ReLU nodes
if __name__ == "__main__":
    model = aidge_core.sequential(
        [
            aidge_core.ReLU(name="InputNode"),
        ],
    )

    # Set backend and datatype
    model.set_backend("cpu")
    model.set_datatype(aidge_core.dtype.float32)

    ### REFERENCE INFERENCE
    shape = [4, 5, 10]
    n = np.arange(-volume(shape)/2, volume(shape)/2, dtype=np.float32).reshape(shape)

    run_exporter_comparison(model, (n, ), output_directory="tmp")