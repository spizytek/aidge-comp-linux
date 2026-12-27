"""Test export on Reshape nodes."""

import aidge_core as ai
import numpy as np
from hypothesis import given

import aidge_benchmark as ab
import aidge_export_acetone.tests.operators.settings  # noqa: F401
from aidge_export_acetone.tests.strategies.nodes import reshape_node
from aidge_export_acetone.tests.utils import run_exporter_comparison


@given(reshape_node())
def test_reshape_export(node: tuple[ai.GraphView, tuple[np.ndarray, ...]]) -> None:
    """Test Reshape export against CPU backend reference."""
    model, tensors = node
    run_exporter_comparison(model, tensors)


@given(reshape_node())
def test_reshape_export_cpp(node: tuple[ai.GraphView, tuple[np.ndarray, ...]]) -> None:
    """Test Reshape against C++ export reference."""
    model, tensors = node
    run_exporter_comparison(model, tensors, exporter="aidge_export_cpp")


if __name__ == "__main__":
    from contextlib import chdir

    model, tensors = reshape_node().example()
    model.forward_dims([t.shape for t in tensors])
    with chdir("test"):
        output = ab.compute_output("aidge_export_acetone", model, tensors)
        for t in tensors:
            print("Input:", t.shape)
        for node in model.get_nodes():
            op = node.get_operator()
            print("Operator:", op)
            for out in op.get_outputs():
                print("\tOutput:", out.dims)
