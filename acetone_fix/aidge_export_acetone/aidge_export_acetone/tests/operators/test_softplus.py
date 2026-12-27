"""Test export on Softplus nodes."""

import aidge_core as ai
import numpy as np
from hypothesis import given

import aidge_export_acetone.tests.operators.settings  # noqa: F401
from aidge_export_acetone.tests.strategies.nodes import softplus_node
from aidge_export_acetone.tests.utils import run_exporter_comparison


@given(softplus_node())
def test_softplus_export(node: tuple[ai.GraphView, tuple[np.ndarray, ...]]) -> None:
    """Test Softplus export against CPU backend reference."""
    model, tensors = node
    run_exporter_comparison(model, tensors)


@given(softplus_node())
def test_softplus_export_cpp(node: tuple[ai.GraphView, tuple[np.ndarray, ...]]) -> None:
    """Test Softplus against C++ export reference."""
    model, tensors = node
    run_exporter_comparison(model, tensors, exporter="aidge_export_cpp")


if __name__ == "__main__":
    model, tensors = softplus_node().example()
    run_exporter_comparison(model, tensors, output_directory="test_softplus")
