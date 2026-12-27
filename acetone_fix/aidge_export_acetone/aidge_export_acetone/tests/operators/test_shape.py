"""Test export on Shape nodes."""

import aidge_core as ai
import numpy as np
from hypothesis import given

import aidge_export_acetone.tests.operators.settings  # noqa: F401
from aidge_export_acetone.tests.strategies.nodes import shape_node
from aidge_export_acetone.tests.utils import run_exporter_comparison


@given(shape_node())
def test_shape_export(node: tuple[ai.GraphView, tuple[np.ndarray, ...]]) -> None:
    """Test Shape export against CPU backend reference."""
    model, tensors = node
    run_exporter_comparison(model, tensors)


@given(shape_node())
def test_shape_export_cpp(node: tuple[ai.GraphView, tuple[np.ndarray, ...]]) -> None:
    """Test Shape against C++ export reference."""
    model, tensors = node
    run_exporter_comparison(model, tensors, exporter="aidge_export_cpp")


if __name__ == "__main__":
    # Permet de lancer un test unique manuellement pour le debug
    model, tensors = shape_node().example()
    run_exporter_comparison(model, tensors, output_directory="test_shape")
