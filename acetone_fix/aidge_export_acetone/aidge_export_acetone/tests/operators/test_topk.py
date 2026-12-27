"""Test export on TopK nodes."""

import aidge_core as ai
import numpy as np
from hypothesis import given

import aidge_export_acetone.tests.operators.settings  # noqa: F401
from aidge_export_acetone.tests.strategies.nodes import topk_node
from aidge_export_acetone.tests.utils import run_exporter_comparison


@given(topk_node())
def test_topk_export(node: tuple[ai.GraphView, tuple[np.ndarray, ...]]) -> None:
    """Test TopK export against CPU backend reference."""
    model, tensors = node
    run_exporter_comparison(model, tensors)


@given(topk_node())
def test_topk_export_cpp(node: tuple[ai.GraphView, tuple[np.ndarray, ...]]) -> None:
    """Test TopK against C++ export reference."""
    model, tensors = node
    run_exporter_comparison(model, tensors, exporter="aidge_export_cpp")


if __name__ == "__main__":
    # Permet de générer un cas de test unique pour le debug manuel
    model, tensors = topk_node().example()
    run_exporter_comparison(model, tensors, output_directory="test_topk")
