"""Test export on ReduceSum nodes."""

import aidge_core as ai
import numpy as np
from hypothesis import given

import aidge_export_acetone.tests.operators.settings  # noqa: F401
# Import de la stratégie spécifique au ReduceSum
from aidge_export_acetone.tests.strategies.nodes import reducesum_node
from aidge_export_acetone.tests.utils import run_exporter_comparison


@given(reducesum_node())
def test_reducesum_export(node: tuple[ai.GraphView, tuple[np.ndarray, ...]]) -> None:
    """Test ReduceSum export against CPU backend reference."""
    model, tensors = node
    run_exporter_comparison(model, tensors)


@given(reducesum_node())
def test_reducesum_export_cpp(node: tuple[ai.GraphView, tuple[np.ndarray, ...]]) -> None:
    """Test ReduceSum against C++ export reference."""
    model, tensors = node
    run_exporter_comparison(model, tensors, exporter="aidge_export_cpp")


if __name__ == "__main__":
    # Génération d'un exemple pour débogage local
    model, tensors = reduce_sum_node().example()
    run_exporter_comparison(model, tensors, output_directory="test_reduce_sum")
