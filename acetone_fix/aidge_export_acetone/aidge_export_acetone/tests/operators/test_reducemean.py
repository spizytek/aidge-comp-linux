"""Test export on ReduceMean nodes."""

import aidge_core as ai
import numpy as np
from hypothesis import given

import aidge_export_acetone.tests.operators.settings  # noqa: F401
from aidge_export_acetone.tests.strategies.nodes import reducemean_node
from aidge_export_acetone.tests.utils import run_exporter_comparison


@given(reducemean_node())
def test_reducemean_export(node: tuple[ai.GraphView, tuple[np.ndarray, ...]]) -> None:
    """Test ReduceMean export against CPU backend reference."""
    model, tensors = node
    run_exporter_comparison(model, tensors)


@given(reducemean_node())
def test_reducemean_export_cpp(node: tuple[ai.GraphView, tuple[np.ndarray, ...]]) -> None:
    """Test ReduceMean against C++ export reference."""
    model, tensors = node
    run_exporter_comparison(model, tensors, exporter="aidge_export_cpp")


if __name__ == "__main__":
    model, tensors = reducemean_node().example()
    run_exporter_comparison(model, tensors, output_directory="test_reducemean")
