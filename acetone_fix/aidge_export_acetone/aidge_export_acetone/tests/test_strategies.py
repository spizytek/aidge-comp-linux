"""Test strategies for generating AIDGE elements."""

import aidge_backend_cpu  # noqa: F401
import aidge_core as ai
import hypothesis.strategies as st
import numpy as np
from hypothesis import given

from .strategies import tensor
from .strategies.core import np_to_aidge_dtype
from .strategies.nodes import add_node, conv2d_node, div_node, fc_node, matmul_node


@given(tensor())
def test_tensor_default(t: np.ndarray) -> None:
    """Test tensor generation strategy with all default parameters."""
    assert np.all(np.isfinite(t))


@given(st.data(), st.sampled_from([np.float32, np.float64]))
def test_tensor_dtype(data, dtype: type[np.number]) -> None:
    """Test tensor generation strategy with all default parameters."""
    t = data.draw(tensor(dtype=dtype))
    assert t.dtype == dtype


@given(matmul_node())
def test_matmult_node(node: tuple) -> None:
    """Test matmult node generation strategy."""


@given(fc_node())
def test_fc_node(node: tuple) -> None:
    """Test FC node generation strategy."""

@given(add_node())
def test_add_node(node: tuple) -> None:
    """Test Add node generation strategy."""

@given(div_node())
def test_div_node(node: tuple) -> None:
    """Test Add node generation strategy."""

@given(conv2d_node())
def test_conv2d_node(node: tuple) -> None:
    """Test Conv2D node generation strategy."""
