"""Test export on MaxPooling2D nodes."""

import aidge_core as ai
import numpy as np
from hypothesis import given

import aidge_export_acetone.tests.operators.settings  # noqa: F401
from aidge_export_acetone.tests.strategies.nodes import maxpooling2d_node
from aidge_export_acetone.tests.utils import run_exporter_comparison


@given(maxpooling2d_node())
def test_maxpooling2d_export(node: tuple[ai.GraphView, tuple[np.ndarray, ...]]) -> None:
    """Test standard Acetone export for MaxPooling2D."""
    model, tensors = node
    run_exporter_comparison(model, tensors)


@given(maxpooling2d_node())
def test_maxpooling2d_export_cpp(node: tuple[ai.GraphView, tuple[np.ndarray, ...]]) -> None:
    """Test C++ export for MaxPooling2D to ensure cross-backend compatibility."""
    model, tensors = node
    run_exporter_comparison(model, tensors, exporter="aidge_export_cpp")


if __name__ == "__main__":
    # Permet de générer un exemple concret dans le dossier 'test_maxpool' 
    # pour inspecter le code C généré manuellement.
    model, tensors = maxpooling2d_node().example()
    run_exporter_comparison(model, tensors, output_directory="test_maxpool")
