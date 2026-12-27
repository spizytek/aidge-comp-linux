"""Strategies for AIDGE-based input generation."""

from functools import reduce
from operator import mul
from typing import Callable, TypeVar

import aidge_core as ai
import numpy as np
import numpy.typing as nt
from hypothesis import strategies as st
from hypothesis.extra.numpy import array_shapes, arrays

D = TypeVar("D", bound="DTypeLike")


def _volume(shape: tuple[int, ...]) -> int:
    """Count elements in shape."""
    return reduce(mul, shape, 1)


def np_to_aidge_dtype(dtype: type[np.number]) -> type[ai.dtype]:
    """Convert numpy dtype to aidge dtype."""
    return ai.numpy_to_aidge_dtype(np.dtype(dtype))


@st.composite
def tensor(
    draw: Callable,
    shape: tuple[int, ...] | st.SearchStrategy = array_shapes(
        min_dims=1, max_dims=4, min_side=1, max_side=8
    ),
    *,
    dtype: D = np.float32,
    elements: st.SearchStrategy = st.integers(min_value=-1024, max_value=1024),
) -> np.ndarray:
    """Generate a tensor with the specified properties."""
    # FIX Strategy or numpy still manages to get inf and nan values in the array
    # d[~np.isfinite(d)] = 0
    return draw(arrays(dtype, shape, elements=elements, fill=None, unique=True))
