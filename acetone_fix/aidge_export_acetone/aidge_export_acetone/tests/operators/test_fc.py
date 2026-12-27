"""Test export on FC nodes."""

from tempfile import TemporaryDirectory

import aidge_core as ai
import numpy as np
from hypothesis import given

import aidge_export_acetone.tests.operators.settings  # noqa: F401
from aidge_export_acetone.tests.strategies.nodes import fc_node
from aidge_export_acetone.tests.utils import run_exporter_comparison


@given(fc_node())
def test_fc_export(node: tuple[ai.GraphView, tuple[np.ndarray, ...]]) -> None:
    """Test FC export against CPU backend reference."""
    model, tensors = node
    run_exporter_comparison(model, tensors)


@given(fc_node())
def test_fc_export_cpp(node: tuple[ai.GraphView, tuple[np.ndarray, ...]]) -> None:
    """Test FC export against C++ export reference."""
    model, tensors = node
    run_exporter_comparison(
        model, tensors, exporter=aidge_export_cpp.benchmark.compute_output
    )
