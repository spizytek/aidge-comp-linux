"""Code generation related definitions."""

from __future__ import annotations

import dataclasses
from functools import reduce
from typing import Any

import aidge_core as ai


@dataclasses.dataclass
class TensorCodeFragment:
    """Tensor declaration for code generation."""

    name: str
    var: str
    shape: tuple[int, ...]
    dtype: ai.dtype
    values: None | ai.Tensor = None

    @property
    def cformat(self) -> str:
        match self.dtype:
            case ai.dtype.float32:
                return "%f"
            case ai.dtype.int64:
                return "%ld"
            case ai.dtype.int32:
                return "%d"
            case ai.dtype.uint8:
                return "%hhu"
            case ai.dtype.int8:
                return "%hhd"
            case ai.dtype.uint16:
                return "%hu"
            case ai.dtype.int16:
                return "%hd"
            case _:
                m = f"Unsupported data type '{ai.dtype}' for conversion to C type"
                raise ValueError(m)

    @property
    def ctype(self) -> str:
        match self.dtype:
            case ai.dtype.float32:
                return "float"
            case ai.dtype.int64:
                return "int64_t"
            case ai.dtype.int32:
                return "int32_t"
            case ai.dtype.uint8:
                return "uint8_t"
            case ai.dtype.int8:
                return "int8_t"
            case ai.dtype.uint16:
                return "uint16_t"
            case ai.dtype.int16:
                return "int16_t"

            case _:
                m = f"Unsupported data type '{ai.dtype}' for conversion to C type"
                raise ValueError(m)

    @property
    def dimensions(self) -> int:
        """Return the number of dimensions in tensor."""
        return len(self.shape)

    @property
    def volume(self) -> int:
        """Count the number of elements in tensor."""
        if self.dimensions > 0:
            return reduce(lambda x, y: x * y, self.shape)
        return 0

    def __str__(self):
        return self.var

    def replace(self, **kwargs: Any):
        return dataclasses.replace(self, **kwargs)

    def extend_rank(self, dimensions: int, *, left: bool) -> TensorCodeFragment:
        """Pad tensor to at least `dimensions` dimensions."""
        pad = tuple(1 for _ in range(dimensions - self.dimensions))
        shape = pad + self.shape if left else self.shape + pad
        return self.replace(shape=shape)
