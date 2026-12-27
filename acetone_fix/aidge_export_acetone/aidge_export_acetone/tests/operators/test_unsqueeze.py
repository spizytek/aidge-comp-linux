"""Test export on Unsqueeze nodes."""

import aidge_core as ai
import numpy as np
from hypothesis import given

import aidge_export_acetone.tests.operators.settings  # noqa: F401
from aidge_export_acetone.tests.strategies.nodes import unsqueeze_node
from aidge_export_acetone.tests.utils import run_exporter_comparison


@given(unsqueeze_node())
def test_unsqueeze_export(node: tuple[ai.GraphView, tuple[np.ndarray, ...]]) -> None:
    """Test Unsqueeze export against CPU backend reference."""
    model, tensors = node
    run_exporter_comparison(model, tensors)


@given(unsqueeze_node())
def test_unsqueeze_export_cpp(node: tuple[ai.GraphView, tuple[np.ndarray, ...]]) -> None:
    """Test Unsqueeze against C++ export reference."""
    model, tensors = node
    run_exporter_comparison(model, tensors, exporter="aidge_export_cpp")


if __name__ == "__main__":
    # Permet de générer un dossier de test local pour inspecter le code C généré
    model, tensors = unsqueeze_node().example()
    run_exporter_comparison(model, tensors, output_directory="test_unsqueeze")
