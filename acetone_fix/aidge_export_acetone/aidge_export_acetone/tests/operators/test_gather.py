"""Test export on Gather nodes."""

import aidge_core as ai
import numpy as np
from hypothesis import given

import aidge_export_acetone.tests.operators.settings  # noqa: F401
from aidge_export_acetone.tests.strategies.nodes import gather_node
from aidge_export_acetone.tests.utils import run_exporter_comparison


@given(gather_node())
def test_gather_export(node: tuple[ai.GraphView, tuple[np.ndarray, ...]]) -> None:
    """Test Gather export against CPU backend reference."""
    model, tensors = node
    run_exporter_comparison(model, tensors)


@given(gather_node())
def test_gather_export_cpp(node: tuple[ai.GraphView, tuple[np.ndarray, ...]]) -> None:
    """Test Gather against C++ export reference."""
    model, tensors = node
    run_exporter_comparison(model, tensors, exporter="aidge_export_cpp")


if __name__ == "__main__":
    # Permet de lancer un test unitaire manuellement et de générer les fichiers dans /test
    model, tensors = gather_node().example()
    run_exporter_comparison(model, tensors, output_directory="test")
