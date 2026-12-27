"""Test export on Resize nodes."""

import aidge_core as ai
import numpy as np
from hypothesis import given

import aidge_export_acetone.tests.operators.settings  # noqa: F401
from aidge_export_acetone.tests.strategies.nodes import resize_node
from aidge_export_acetone.tests.utils import run_exporter_comparison


@given(resize_node())
def test_resize_export(node: tuple[ai.GraphView, tuple[np.ndarray, ...]]) -> None:
    """Test Resize export against CPU backend reference."""
    model, tensors = node
    run_exporter_comparison(model, tensors)


@given(resize_node())
def test_resize_export_cpp(
    node: tuple[ai.GraphView, tuple[np.ndarray, ...]],
) -> None:
    """Test Resize against C++ export reference."""
    model, tensors = node
    run_exporter_comparison(model, tensors, exporter="aidge_export_cpp")


if __name__ == "__main__":
    model, tensors = resize_node().example()
    run_exporter_comparison(model, tensors, output_directory="test")
