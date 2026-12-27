"""Test export on Conv2D nodes."""

import aidge_core as ai
import numpy as np
from hypothesis import given

import aidge_export_acetone.tests.operators.settings  # noqa: F401
from aidge_export_acetone.tests.strategies.nodes import conv2d_node
from aidge_export_acetone.tests.utils import run_exporter_comparison
from pathlib import Path


@given(conv2d_node())
def test_conv2d_export(node: tuple[ai.GraphView, tuple[np.ndarray, ...]]) -> None:
    """Test Conv2D export against CPU backend reference."""
    model, tensors = node
    run_exporter_comparison(model, tensors)


@given(conv2d_node())
def test_conv2d_export_cpp(node: tuple[ai.Scheduler, tuple[np.ndarray, ...]]) -> None:
    """Test Conv2D export against C++ export reference."""
    model, tensors = node
    run_exporter_comparison(model, tensors, exporter="aidge_export_cpp")


if __name__ == "__main__":
    model, tensors = conv2d_node().example()
    run_exporter_comparison(
        model, tensors, output_directory=Path("export_acetone") / "conv2d"
    )
