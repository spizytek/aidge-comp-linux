"""Test export on Cast nodes."""

import aidge_benchmark as ab
import aidge_core as ai
import numpy as np
import pytest
from hypothesis import given

import aidge_export_acetone.tests.operators.settings  # noqa: F401
from aidge_export_acetone.tests.strategies.nodes import (
    _prepare_model_with_configuration,
    cast_node,
)
from aidge_export_acetone.tests.utils import run_exporter_comparison


@given(cast_node())
def test_cast_export(node: tuple[ai.GraphView, tuple[np.ndarray, ...]]) -> None:
    """Test cast export against CPU backend reference."""
    model, tensors = node
    run_exporter_comparison(model, tensors)


@given(cast_node())
def test_cast_export_cpp(node: tuple[ai.GraphView, tuple[np.ndarray, ...]]) -> None:
    """Test cast against C++ export reference."""
    model, tensors = node
    run_exporter_comparison(model, tensors, exporter="aidge_export_cpp")


@pytest.mark.parametrize(
    ("src_dtype", "dst_dtype", "array"),
    [
        (
            np.uint8,
            ai.dtype.float32,
            np.array([[0, 1, 127, 255]], dtype=np.uint8),
        ),
        (
            np.float32,
            ai.dtype.uint8,
            np.array([[0.0, 1.0, 127.0, 255.0]], dtype=np.float32),
        ),
        (
            np.int8,
            ai.dtype.float32,
            np.array([[-128, -1, 0, 127]], dtype=np.int8),
        ),
        (
            np.float32,
            ai.dtype.int8,
            np.array([[-128.0, -1.0, 0.0, 127.0]], dtype=np.float32),
        ),
    ],
)
def test_cast_mixed_dtype_export(
    src_dtype: type[np.number],
    dst_dtype: ai.dtype,
    array: np.ndarray,
) -> None:
    """Test float32 <-> uint8/int8 casts through ACETONE export."""
    named = ab.NamedTensor("A", array)
    model = _prepare_model_with_configuration(
        "CastOp",
        "cpu",
        [named],
        target_type=dst_dtype,
    )
    run_exporter_comparison(model, (named,))


if __name__ == "__main__":
    # Génère un exemple pour inspection manuelle dans le dossier 'test_cast'
    model, tensors = cast_node().example()
    run_exporter_comparison(model, tensors, output_directory="test_cast")
