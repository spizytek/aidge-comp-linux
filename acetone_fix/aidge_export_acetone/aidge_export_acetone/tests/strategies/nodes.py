"""Strategies to generate single-node graphs for testing."""

from collections.abc import Callable
from functools import reduce
from operator import mul
from typing import Any

import aidge_core as ai
import aidge_benchmark as ab
import numpy as np
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnpt

from aidge_export_acetone.tests.strategies import tensor
from aidge_export_acetone.tests.strategies.core import np_to_aidge_dtype

ai_to_np = {
    ai.dtype.float32: np.float32,
}
# Mapping NumPy dtype -> AIDGE dtype
np_to_ai_dtype = {
    np.float32: ai.dtype.float32,
    np.int32: ai.dtype.int32,
    np.int64: ai.dtype.int64,
    np.uint8: ai.dtype.uint8,
    # ajouter d'autres types si nécessaire
}


def _fill_node_parameters(
    draw: Callable,
    model: ai.GraphView,
    target: str,
) -> None:
    """Initialize parameters (weights and biases)."""
    node: ai.Node
    for node in model.get_nodes():
        if node.type() == "Producer":
            prod_op = node.get_operator()
            t: ai.Tensor = prod_op.get_output(0)
            n, i = node.output(0)[0]
            # FIX Iterator over parameter type in fixed order to ensure consistent value generation
            for _, p in [("weight", 1), ("bias", 2)]:
                if n.type() == target and i == p:
                    ai.constant_filler(
                        t,
                        draw(st.integers(min_value=-1024, max_value=1024)),
                    )


def _prepare_model_with_node(
    ntype: str,
    # TODO Check if useful or to be removed (managed by Configuration)
    dtype: type[np.number],
    backend: str,
    # inputs: list[ab.NamedTensor],
    *args: Any,
    **kwargs: Any,
) -> ai.GraphView:
    model = ai.sequential(
        [
            ntype(*args, **kwargs),
        ]
    )

    #    op = ab.SingleOperationConfig(
    #        operation=ntype,
    #        format=ab.FormatDescriptor(name="aidge"),
    #        attributes=kwargs,
    #        input_specs=[
    #            ab.TensorSpecs(name=i.name, data=i.array, dtype=i.dtype) for i in inputs
    #        ],
    #    )
    # model = op.as_model(input_arrays=inputs)
    # Set backend and datatype
    model.set_backend(backend)
    model.set_datatype(np_to_aidge_dtype(dtype))
    return model


def _prepare_model_with_configuration(
    ntype: str,
    backend: str,
    inputs: list[ab.NamedTensor],
    **kwargs: Any,
) -> ai.GraphView:
    """Prepare an AIDGE model from a generated configuration."""
    op = ab.SingleOperationConfig(
        operation=ntype,
        format=ab.FormatDescriptor(name="aidge"),
        attributes=kwargs,
        input_specs=[
            ab.TensorSpecs(name=i.name, data=i.array, dtype=i.dtype) for i in inputs
        ],
    )
    model = op.as_model(input_arrays=inputs)
    # Set backend and datatype
    model.set_backend(backend)
    return model


@st.composite
def matmul_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Generate a schedule with a single MatMult node."""
    # Generate shape for Input #1
    s1 = draw(hnpt.array_shapes(min_dims=1, max_dims=4, min_side=1, max_side=8))
    b1 = s1[-4] if len(s1) >= 4 else 0
    c1 = s1[-3] if len(s1) >= 3 else 0
    n1 = s1[-2] if len(s1) >= 2 else 0
    k1 = s1[-1] if len(s1) >= 1 else 0
    # Infer compatible shape for Input #0
    # Batch dim must match, or be unbound (0 (unset) or 1 (reuse other input))
    if b1 <= 1:
        # Batch is unbound (0 or 1), generate a new one
        b0 = draw(st.integers(min_value=0, max_value=8))
    else:
        # Batch bound by Input #1, unbound batch for Input #0 or reuse
        b0 = draw(st.one_of(st.just(0), st.just(1), st.just(b1)))
    # Channel dim must match, or be unbound (0 (unset) or 1 (reuse other input))
    if c1 <= 1:
        c0 = draw(st.integers(min_value=0 if b0 == 0 else 1, max_value=8))
    else:
        c0 = draw(st.one_of(st.just(0 if b0 == 0 else 1), st.just(1), st.just(c1)))
    # Draw m, must be explicit if k defined
    if k1 > 0:
        m0 = draw(st.integers(min_value=0 if c0 == 0 else 1, max_value=8))
    else:
        m0 = draw(st.integers(min_value=0, max_value=8))
    # k dim must match, cannot be empty
    k0 = draw(st.just(k1)) if k1 >= 1 else draw(st.just(1))
    # Compute shapes
    s0 = tuple(d for d in (b0, c0, m0, k0) if d != 0)
    s1 = tuple(d for d in (b1, c1, k1, n1) if d != 0)
    # Generate tensors
    t0 = draw(
        tensor(
            shape=s0,
            dtype=dtype,
        ),
    )
    t1 = draw(
        tensor(
            shape=s1,
            dtype=dtype,
        ),
    )
    # Schedule generated node
    model = _prepare_model_with_node(ai.MatMul, dtype, backend, name="Inputnode")
    return model, (ab.NamedTensor("A", t0), ab.NamedTensor("B", t1))


@st.composite
def fc_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Generate a schedule with a single FC node."""
    # Generate Input #0 tensor
    s = draw(hnpt.array_shapes(min_dims=1, max_dims=4, min_side=1, max_side=8))
    t = draw(
        tensor(
            shape=s,
            dtype=dtype,
        ),
    )
    # Compute input/output channels dims
    u = draw(st.integers(min_value=1, max_value=8))
    i = s[0] if len(s) == 1 else reduce(mul, s[1:], 1)
    # Schedule generated node
    model = _prepare_model_with_node(
        ai.FC,
        dtype,
        backend,
        name="Inputnode",
        in_channels=i,
        out_channels=u,
    )
    # Generate weights and bias data
    _fill_node_parameters(draw, model, "FC")
    return model, (ab.NamedTensor("t", t),)


@st.composite
def add_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Generate a schedule with a single Add node."""
    # Generate output shape
    output_shape = draw(
        hnpt.array_shapes(
            min_dims=1,
            max_dims=4,
            min_side=1,
            max_side=8,
        ),
    )
    # Match Input #0 and Input #1 shape without output
    s0: list[int] = []
    s1: list[int] = []
    for d in output_shape:
        # Pick unset (if unset so far), broadcast, or output for current dimension
        if len(s0) > 0 and s0[-1] == 0:
            i0 = draw(st.one_of(st.just(0), st.just(1), st.just(d)))
        else:
            i0 = draw(st.one_of(st.just(1), st.just(d)))
        # Pick output dimension if unset or unbound in Input #0
        if i0 in (0, 1):
            i1 = draw(st.just(d))
        elif len(s1) > 0 and s1[-1] == 0:
            i1 = draw(st.one_of(st.just(0), st.just(1), st.just(d)))
        else:
            i1 = draw(st.one_of(st.just(1), st.just(d)))
        s0.append(i0)
        s1.append(i1)
    #  Generate tensors
    t0 = draw(
        tensor(
            shape=tuple(d for d in s0 if d > 0),
            dtype=dtype,
        ),
    )
    t1 = draw(
        tensor(
            shape=tuple(d for d in s1 if d > 0),
            dtype=dtype,
        ),
    )
    # Schedule generated node
    t0 = ab.NamedTensor("A", t0)
    t1 = ab.NamedTensor("B", t1)
    model = _prepare_model_with_configuration(
        "AddOp",
        backend,
        [t0, t1],
    )
    return model, (t0, t1)


@st.composite
def sub_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Generate a schedule with a single Add node."""
    # Generate output shape
    output_shape = draw(
        hnpt.array_shapes(
            min_dims=1,
            max_dims=4,
            min_side=1,
            max_side=8,
        ),
    )
    # Match Input #0 and Input #1 shape without output
    s0: list[int] = []
    s1: list[int] = []
    for d in output_shape:
        # Pick unset (if unset so far), broadcast, or output for current dimension
        if len(s0) > 0 and s0[-1] == 0:
            i0 = draw(st.one_of(st.just(0), st.just(1), st.just(d)))
        else:
            i0 = draw(st.one_of(st.just(1), st.just(d)))
        # Pick output dimension if unset or unbound in Input #0
        if i0 in (0, 1):
            i1 = draw(st.just(d))
        elif len(s1) > 0 and s1[-1] == 0:
            i1 = draw(st.one_of(st.just(0), st.just(1), st.just(d)))
        else:
            i1 = draw(st.one_of(st.just(1), st.just(d)))
        s0.append(i0)
        s1.append(i1)
    #  Generate tensors
    t0 = draw(
        tensor(
            shape=tuple(d for d in s0 if d > 0),
            dtype=dtype,
        ),
    )
    t1 = draw(
        tensor(
            shape=tuple(d for d in s1 if d > 0),
            dtype=dtype,
        ),
    )
    # Schedule generated node
    t0 = ab.NamedTensor("A", t0)
    t1 = ab.NamedTensor("B", t1)
    model = _prepare_model_with_configuration(
        "SubOp",
        backend,
        [t0, t1],
    )
    return model, (t0, t1)


@st.composite
def div_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Generate a schedule with a single Div node."""
    # Generate output shape
    output_shape = draw(
        hnpt.array_shapes(
            min_dims=1,
            max_dims=4,
            min_side=1,
            max_side=8,
        ),
    )
    # Match Input #0 and Input #1 shape without output
    s0: list[int] = []
    s1: list[int] = []
    for d in output_shape:
        # Pick unset (if unset so far), broadcast, or output for current dimension
        if len(s0) > 0 and s0[-1] == 0:
            i0 = draw(st.one_of(st.just(0), st.just(1), st.just(d)))
        else:
            i0 = draw(st.one_of(st.just(1), st.just(d)))
        # Pick output dimension if unset or unbound in Input #0
        if i0 in (0, 1):
            i1 = draw(st.just(d))
        elif len(s1) > 0 and s1[-1] == 0:
            i1 = draw(st.one_of(st.just(0), st.just(1), st.just(d)))
        else:
            i1 = draw(st.one_of(st.just(1), st.just(d)))
        s0.append(i0)
        s1.append(i1)
    #  Generate tensors
    t0 = draw(
        tensor(
            shape=tuple(d for d in s0 if d > 0),
            dtype=dtype,
        ),
    )
    t1 = draw(
        tensor(
            shape=tuple(d for d in s1 if d > 0),
            dtype=dtype,
        ),
    )
    # Schedule generated node
    model = _prepare_model_with_node(ai.Div, dtype, backend, name="Inputnode")
    t0 = ab.NamedTensor("A", t0)
    t1 = ab.NamedTensor("B", t1)
    return model, (t0, t1)


@st.composite
def mul_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Generate a schedule with a single Div node."""
    # Generate output shape
    output_shape = draw(
        hnpt.array_shapes(
            min_dims=1,
            max_dims=4,
            min_side=1,
            max_side=8,
        ),
    )
    # Match Input #0 and Input #1 shape without output
    s0: list[int] = []
    s1: list[int] = []
    for d in output_shape:
        # Pick unset (if unset so far), broadcast, or output for current dimension
        if len(s0) > 0 and s0[-1] == 0:
            i0 = draw(st.one_of(st.just(0), st.just(1), st.just(d)))
        else:
            i0 = draw(st.one_of(st.just(1), st.just(d)))
        # Pick output dimension if unset or unbound in Input #0
        if i0 in (0, 1):
            i1 = draw(st.just(d))
        elif len(s1) > 0 and s1[-1] == 0:
            i1 = draw(st.one_of(st.just(0), st.just(1), st.just(d)))
        else:
            i1 = draw(st.one_of(st.just(1), st.just(d)))
        s0.append(i0)
        s1.append(i1)
    #  Generate tensors
    t0 = draw(
        tensor(
            shape=tuple(d for d in s0 if d > 0),
            dtype=dtype,
        ),
    )
    t1 = draw(
        tensor(
            shape=tuple(d for d in s1 if d > 0),
            dtype=dtype,
        ),
    )
    # Schedule generated node
    t0 = ab.NamedTensor("A", t0)
    t1 = ab.NamedTensor("B", t1)
    model = _prepare_model_with_configuration(
        "MulOp",
        backend,
        [t0, t1],
    )
    return model, (t0, t1)


@st.composite
def conv2d_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Generate a schedule with a single Conv2D node."""
    # Generate shape for Input #0
    input_shape = draw(
        hnpt.array_shapes(
            min_dims=1,
            max_dims=4,
            min_side=1,
            max_side=8,
        ),
    )
    # Input dimensions
    b = input_shape[-4] if len(input_shape) >= 4 else 1
    c = input_shape[-3] if len(input_shape) >= 3 else 1
    h = input_shape[-2] if len(input_shape) >= 2 else 1
    w = input_shape[-1]
    # Kernel dimensions
    d = draw(st.integers(min_value=1, max_value=4))
    f = draw(st.integers(min_value=1, max_value=h))
    g = draw(st.integers(min_value=1, max_value=w))
    # Stride parameter
    sh = draw(st.integers(min_value=1, max_value=h))
    sw = draw(st.integers(min_value=1, max_value=w))
    # Generate tensors
    data = draw(
        tensor(
            shape=(b, c, h, w),
            dtype=dtype,
        ),
    )
    # Schedule generated node
    model = _prepare_model_with_node(
        ai.Conv2D,
        dtype,
        backend,
        name="Inputnode",
        in_channels=c,
        out_channels=d,
        kernel_dims=[f, g],
        stride_dims=[sh, sw],
        dilation_dims=[1, 1],
        no_bias=False,
    )
    # Randomly draw Weight and Bias tensors
    conv_node: ai.Node = next(n for n in model.get_nodes() if n.type() == "Conv2D")
    weight_node, _ = conv_node.input(1)
    if weight_node.type() == "Producer":
        t: ai.Tensor = weight_node.get_operator().get_output(0)
        s: np.ndarray = draw(tensor(shape=t.dims, dtype=dtype))
        weight_node.get_operator().set_output(0, ai.Tensor(s))
    bias_node, _ = conv_node.input(2)
    if bias_node.type() == "Producer":
        t: ai.Tensor = bias_node.get_operator().get_output(0)
        s = draw(tensor(shape=t.dims, dtype=dtype))
        bias_node.get_operator().set_output(0, ai.Tensor(s))
    #
    return model, (ab.NamedTensor("data", data),)


@st.composite
def softmax_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Generate a schedule with a single Add node."""
    # Generate output shape
    output_shape = draw(
        hnpt.array_shapes(
            min_dims=1,
            max_dims=4,
            min_side=1,
            max_side=8,
        ),
    )
    a = draw(st.integers(min_value=-len(output_shape), max_value=len(output_shape) - 1))
    #  Generate tensors
    t0 = draw(
        tensor(
            shape=tuple(output_shape),
            dtype=dtype,
        ),
    )
    # Schedule generated node
    t0 = ab.NamedTensor("A", t0)
    model = _prepare_model_with_configuration(
        "SoftmaxOp",
        backend,
        [t0],
        axis=a,
    )
    return model, (t0,)


@st.composite
def split_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Generate a schedule with a single Add node."""
    # Generate output shape
    output_shape = draw(
        hnpt.array_shapes(
            min_dims=1,
            max_dims=4,
            min_side=1,
            max_side=8,
        ),
    )
    # Generate axis in range [-Rank, Rank - 1]
    a = draw(st.integers(min_value=-len(output_shape), max_value=len(output_shape) - 1))
    # Generate number and allocate size of splits (evenly, remainder in last chunk)
    n = draw(st.integers(min_value=1, max_value=output_shape[a]))
    s = [output_shape[a] // n for i in range(n - 1)]
    s.append(output_shape[a] - sum(s))
    assert len(s) == n
    assert sum(s) == output_shape[a]
    assert all(i > 0 for i in s)
    print(f"split_node: shape {output_shape}, axis {a}, num {n}, split {s}")
    #  Generate tensors
    t0 = draw(
        tensor(
            shape=tuple(output_shape),
            dtype=dtype,
        ),
    )
    # Schedule generated node
    t0 = ab.NamedTensor("A", t0)
    # t1 = ab.NamedTensor("S", np.ndarray(s, dtype=np.int64))
    model = _prepare_model_with_node(
        ai.Split,
        dtype,
        backend,
        name="Inputnode",
        axis=a,
        split=s,
        nb_outputs=n,
    )
    # print(model.get_node(0))
    return model, (t0,)


@st.composite
def concat_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Generate a schedule with a single Add node."""
    # Generate output shape
    output_shape = draw(
        hnpt.array_shapes(
            min_dims=1,
            max_dims=4,
            min_side=1,
            max_side=8,
        ),
    )
    # Generate axis in range [-Rank, Rank - 1]
    a = draw(st.integers(min_value=-len(output_shape), max_value=len(output_shape) - 1))
    pa = a if a >= 0 else len(output_shape) + a
    # Generate number and allocate size of inputs (evenly, remainder in last chunk)
    n = draw(st.integers(min_value=1, max_value=output_shape[a]))
    s = [output_shape[a] // n for i in range(n - 1)]
    s.append(output_shape[a] - sum(s))
    assert len(s) == n
    assert sum(s) == output_shape[a]
    assert all(i > 0 for i in s)
    print(f"concat_node: shape {output_shape}, axis {a} ({pa}), num {n}, split {s}")
    #  Generate tensors
    tensors = []
    for i, d in enumerate(s):
        input_shape = (*output_shape[0:pa], d, *output_shape[pa + 1 :])
        print("\tinput:", input_shape)
        t = draw(
            tensor(
                shape=tuple(input_shape),
                dtype=dtype,
            ),
        )
        tensors.append(ab.NamedTensor(f"A{i}", t))
    # Schedule generated node
    model = _prepare_model_with_node(
        ai.Concat,
        dtype,
        backend,
        name="Inputnode",
        axis=a,
        nb_inputs=n,
    )
    return model, tuple(tensors)


@st.composite
def global_average_pooling_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Generate a schedule with a single Add node."""
    # Generate output shape
    output_shape = draw(
        hnpt.array_shapes(
            min_dims=3,
            max_dims=6,
            min_side=1,
            max_side=8,
        ),
    )
    #  Generate tensors
    t0 = draw(
        tensor(
            shape=tuple(output_shape),
            dtype=dtype,
        ),
    )
    # Schedule generated node
    t0 = ab.NamedTensor("A", t0)
    model = _prepare_model_with_configuration(
        "GlobalAveragePoolingOp",
        backend,
        [t0],
    )
    return model, (t0,)


@st.composite
def relu_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Generate a schedule with a single Add node."""
    # Generate output shape
    output_shape = draw(
        hnpt.array_shapes(
            min_dims=1,
            max_dims=4,
            min_side=1,
            max_side=8,
        ),
    )
    #  Generate tensors
    t0 = draw(
        tensor(
            shape=tuple(output_shape),
            dtype=dtype,
        ),
    )
    # Schedule generated node
    t0 = ab.NamedTensor("A", t0)
    model = _prepare_model_with_configuration(
        "ReLUOp",
        backend,
        [t0],
    )
    return model, (t0,)


@st.composite
def sigmoid_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Generate a schedule with a single Add node."""
    # Generate output shape
    output_shape = draw(
        hnpt.array_shapes(
            min_dims=1,
            max_dims=4,
            min_side=1,
            max_side=8,
        ),
    )
    #  Generate tensors
    t0 = draw(
        tensor(
            shape=tuple(output_shape),
            dtype=dtype,
        ),
    )
    # Schedule generated node
    t0 = ab.NamedTensor("A", t0)
    model = _prepare_model_with_configuration(
        "SigmoidOp",
        backend,
        [t0],
    )
    return model, (t0,)


@st.composite
def sqrt_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Generate a schedule with a single Add node."""
    # Generate output shape
    output_shape = draw(
        hnpt.array_shapes(
            min_dims=1,
            max_dims=4,
            min_side=1,
            max_side=8,
        ),
    )
    #  Generate tensors
    t0 = draw(
        tensor(
            shape=tuple(output_shape),
            dtype=dtype,
        ),
    )
    # Schedule generated node
    t0 = ab.NamedTensor("A", t0)
    model = _prepare_model_with_configuration(
        "SqrtOp",
        backend,
        [t0],
    )
    return model, (t0,)


@st.composite
def pow_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Generate a schedule with a single Add node."""
    # Generate output shape
    output_shape = draw(
        hnpt.array_shapes(
            min_dims=1,
            max_dims=4,
            min_side=1,
            max_side=8,
        ),
    )
    #  Generate tensors
    t0 = draw(
        tensor(
            shape=tuple(output_shape),
            dtype=dtype,
        ),
    )
    t1 = draw(
        st.one_of(
            tensor(shape=(1,), dtype=dtype),
            tensor(
                shape=tuple(output_shape),
                dtype=dtype,
            ),
        )
    )
    # Schedule generated node
    t0 = ab.NamedTensor("A", t0)
    t1 = ab.NamedTensor("B", t1)
    model = _prepare_model_with_configuration(
        "PowOp",
        backend,
        [t0, t1],
    )
    return model, (t0, t1)


@st.composite
def flatten_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Generate a schedule with a single Flatten node."""
    # Generate output shape
    output_shape = draw(
        hnpt.array_shapes(
            min_dims=1,
            max_dims=4,
            min_side=1,
            max_side=8,
        ),
    )
    # Generate axis in range [-Rank, Rank - 1]
    a = draw(st.integers(min_value=-len(output_shape), max_value=len(output_shape) - 1))
    pa = a if a >= 0 else len(output_shape) + a
    #  Generate tensors
    t0 = draw(
        tensor(
            shape=tuple(output_shape),
            dtype=dtype,
        ),
    )
    # Schedule generated node
    t0 = ab.NamedTensor("A", t0)
    model = _prepare_model_with_node(
        ai.Flatten,
        dtype,
        backend,
        name="Inputnode",
        axis=a,
    )
    return model, (t0,)


@st.composite
def transpose_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Generate a schedule with a single Transpose node."""
    # Generate input shape
    input_shape = draw(
        hnpt.array_shapes(
            min_dims=1,
            max_dims=4,
            min_side=1,
            max_side=8,
        ),
    )
    # Randomise order of dimensions
    output_dims = draw(st.permutations(range(len(input_shape))))
    #  Generate tensors
    t0 = draw(
        tensor(
            shape=tuple(input_shape),
            dtype=dtype,
        ),
    )
    # Schedule generated node
    t0 = ab.NamedTensor("A", t0)
    model = _prepare_model_with_node(
        ai.Transpose,
        dtype,
        backend,
        name="Inputnode",
        output_dims_order=output_dims,
    )
    return model, (t0,)


@st.composite
def reshape_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Generate a schedule with a single Reshape node."""
    # Generate input shape
    input_shape = draw(
        hnpt.array_shapes(
            min_dims=1,
            max_dims=8,
            min_side=1,
            max_side=8,
        ),
    )
    # Generate output shape by slicing the input shape, each slice becomes a single output dimension
    s = draw(st.slices(len(input_shape)))
    merge_indices = sorted(list(range(len(input_shape)))[s])
    if len(merge_indices) == 0:
        merge_indices = [0]
    output_shape = [input_shape[0]]
    i, j = 1, 0
    while i < len(input_shape):
        if j < len(merge_indices) and i >= merge_indices[j]:
            j += 1
            output_shape.append(input_shape[i])
        else:
            output_shape[-1] *= input_shape[i]
        i += 1
    #  Generate tensors
    t0 = draw(
        tensor(
            shape=tuple(input_shape),
            dtype=dtype,
        ),
    )
    # Schedule generated node
    t0 = ab.NamedTensor("A", t0)
    t1 = ab.NamedTensor("S", ai.Tensor(np.array(output_shape, dtype=np.int64)))
    model = _prepare_model_with_node(
        ai.Reshape,
        dtype,
        backend,
        name="Inputnode",
        shape=output_shape,
    )
    return model, (t0,)


# -------------------- Merged Additional Operators --------------------


@st.composite
def where_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Single Where node."""
    output_shape = draw(
        hnpt.array_shapes(min_dims=1, max_dims=4, min_side=1, max_side=8),
    )

    def gen_broadcast_shapes():
        sC: list[int] = []
        sA: list[int] = []
        sB: list[int] = []
        for d in output_shape:
            # condition can be 1 or d
            iC = draw(st.one_of(st.just(1), st.just(d)))
            # A and B follow same broadcasting logic as AddOp
            if len(sA) > 0 and sA[-1] == 0:
                iA = draw(st.one_of(st.just(0), st.just(1), st.just(d)))
            else:
                iA = draw(st.one_of(st.just(1), st.just(d)))
            if iA in (0, 1):
                iB = draw(st.just(d))
            elif len(sB) > 0 and sB[-1] == 0:
                iB = draw(st.one_of(st.just(0), st.just(1), st.just(d)))
            else:
                iB = draw(st.one_of(st.just(1), st.just(d)))
            sC.append(iC)
            sA.append(iA)
            sB.append(iB)
        return (
            tuple(d for d in sC if d > 0),
            tuple(d for d in sA if d > 0),
            tuple(d for d in sB if d > 0),
        )

    shapeC, shapeA, shapeB = gen_broadcast_shapes()
    C = draw(tensor(shape=shapeC, dtype=np.bool))
    A = draw(tensor(shape=shapeA, dtype=dtype))
    B = draw(tensor(shape=shapeB, dtype=dtype))

    nC = ab.NamedTensor("C", C)
    nA = ab.NamedTensor("A", A)
    nB = ab.NamedTensor("B", B)

    model = _prepare_model_with_configuration(
        "WhereOp",
        backend,
        [nC, nA, nB],
    )
    return model, (nC, nA, nB)


@st.composite
def abs_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Single Abs node."""
    output_shape = draw(
        hnpt.array_shapes(min_dims=1, max_dims=4, min_side=1, max_side=8),
    )
    t0 = draw(tensor(shape=tuple(output_shape), dtype=dtype))
    t0 = ab.NamedTensor("A", t0)
    model = _prepare_model_with_configuration(
        "AbsOp",
        backend,
        [t0],
    )
    return model, (t0,)


@st.composite
def exp_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Single Exp node."""
    output_shape = draw(
        hnpt.array_shapes(min_dims=1, max_dims=4, min_side=1, max_side=8),
    )
    t0 = draw(tensor(shape=tuple(output_shape), dtype=dtype))
    t0 = ab.NamedTensor("A", t0)
    model = _prepare_model_with_configuration(
        "ExpOp",
        backend,
        [t0],
    )
    return model, (t0,)


@st.composite
def leakyrelu_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    # 1. Shape aléatoire
    output_shape = draw(
        hnpt.array_shapes(min_dims=1, max_dims=4, min_side=1, max_side=8)
    )

    # 2. Alpha aléatoire
    alpha = draw(st.floats(min_value=0.0, max_value=1.0))

    # 3. Tenseur d'entrée
    t0 = draw(tensor(shape=tuple(output_shape), dtype=dtype))
    t0 = ab.NamedTensor("A", t0)

    # 4. Préparation du modèle (vérifie bien que le nom correspond à l'opérateur enregistré)
    model = _prepare_model_with_configuration(
        "LeakyReLUOp",
        backend,
        [t0],
        negative_slope=alpha,
    )
    return model, (t0,)


@st.composite
def max_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Single Max node (element-wise)."""
    output_shape = draw(
        hnpt.array_shapes(min_dims=1, max_dims=4, min_side=1, max_side=8),
    )
    s0: list[int] = []
    s1: list[int] = []
    for d in output_shape:
        if len(s0) > 0 and s0[-1] == 0:
            i0 = draw(st.one_of(st.just(0), st.just(1), st.just(d)))
        else:
            i0 = draw(st.one_of(st.just(1), st.just(d)))
        if i0 in (0, 1):
            i1 = draw(st.just(d))
        elif len(s1) > 0 and s1[-1] == 0:
            i1 = draw(st.one_of(st.just(0), st.just(1), st.just(d)))
        else:
            i1 = draw(st.one_of(st.just(1), st.just(d)))
        s0.append(i0)
        s1.append(i1)
    t0 = draw(tensor(shape=tuple(d for d in s0 if d > 0), dtype=dtype))
    t1 = draw(tensor(shape=tuple(d for d in s1 if d > 0), dtype=dtype))
    t0 = ab.NamedTensor("A", t0)
    t1 = ab.NamedTensor("B", t1)
    model = _prepare_model_with_configuration(
        "MaxOp",
        backend,
        [t0, t1],
        nb_inputs=2,
    )
    return model, (t0, t1)


@st.composite
def neg_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Single Neg node."""
    output_shape = draw(
        hnpt.array_shapes(min_dims=1, max_dims=4, min_side=1, max_side=8),
    )
    t0 = draw(tensor(shape=tuple(output_shape), dtype=dtype))
    t0 = ab.NamedTensor("A", t0)
    model = _prepare_model_with_configuration(
        "NegOp",
        backend,
        [t0],
    )
    return model, (t0,)


@st.composite
def tanh_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Single Tanh node."""
    output_shape = draw(
        hnpt.array_shapes(min_dims=1, max_dims=4, min_side=1, max_side=8),
    )
    t0 = draw(tensor(shape=tuple(output_shape), dtype=dtype))
    t0 = ab.NamedTensor("A", t0)
    model = _prepare_model_with_configuration(
        "TanhOp",
        backend,
        [t0],
    )
    return model, (t0,)


@st.composite
def ln_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Single Ln node."""
    output_shape = draw(
        hnpt.array_shapes(min_dims=1, max_dims=4, min_side=1, max_side=8),
    )
    t0 = draw(tensor(shape=tuple(output_shape), dtype=dtype))
    t0 = ab.NamedTensor("A", t0)
    model = _prepare_model_with_configuration(
        "LnOp",
        backend,
        [t0],
    )
    return model, (t0,)


@st.composite
def pad_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Generate a schedule with a single Pad node."""
    # Generate input shape
    input_shape = draw(
        hnpt.array_shapes(
            min_dims=1,
            max_dims=4,
            min_side=1,
            max_side=8,
        ),
    )

    rank = len(input_shape)

    # Generate pads for each dimension
    pads_begin = [draw(st.integers(min_value=0, max_value=3)) for _ in range(rank)]
    pads_end = [draw(st.integers(min_value=0, max_value=3)) for _ in range(rank)]

    pads = pads_begin + pads_end

    # Generate tensor
    t0 = draw(
        tensor(
            shape=tuple(input_shape),
            dtype=dtype,
        ),
    )

    # Schedule generated node
    t0 = ab.NamedTensor("A", t0)

    model = _prepare_model_with_node(
        ai.Pad,
        dtype,
        backend,
        name="Inputnode",
        pads=pads,
    )

    return model, (t0,)


@st.composite
def min_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Single Min node (element-wise)."""
    output_shape = draw(
        hnpt.array_shapes(min_dims=1, max_dims=4, min_side=1, max_side=8),
    )
    s0: list[int] = []
    s1: list[int] = []
    for d in output_shape:
        if len(s0) > 0 and s0[-1] == 0:
            i0 = draw(st.one_of(st.just(0), st.just(1), st.just(d)))
        else:
            i0 = draw(st.one_of(st.just(1), st.just(d)))
        if i0 in (0, 1):
            i1 = draw(st.just(d))
        elif len(s1) > 0 and s1[-1] == 0:
            i1 = draw(st.one_of(st.just(0), st.just(1), st.just(d)))
        else:
            i1 = draw(st.one_of(st.just(1), st.just(d)))
        s0.append(i0)
        s1.append(i1)
    t0 = draw(tensor(shape=tuple(d for d in s0 if d > 0), dtype=dtype))
    t1 = draw(tensor(shape=tuple(d for d in s1 if d > 0), dtype=dtype))
    t0 = ab.NamedTensor("A", t0)
    t1 = ab.NamedTensor("B", t1)
    model = _prepare_model_with_configuration(
        "MinOp",
        backend,
        [t0, t1],
        nb_inputs=2,
    )
    return model, (t0, t1)


@st.composite
def clip_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Single Clip node with scalar Min/Max as strictly required by Aidge."""
    # 1. L'entrée principale A (les données) peut avoir n'importe quelle forme
    output_shape = draw(
        hnpt.array_shapes(min_dims=1, max_dims=4, min_side=1, max_side=8),
    )
    A = draw(tensor(shape=tuple(output_shape), dtype=dtype))

    # 2. Générer deux valeurs flottantes distinctes pour les bornes
    val1 = draw(st.floats(min_value=-10.0, max_value=10.0))
    val2 = draw(st.floats(min_value=-10.0, max_value=10.0))

    # On trie pour garantir Min <= Max (évite les comportements indéfinis)
    min_val, max_val = sorted([val1, val2])

    # 3. Création des NamedTensors
    # Aidge impose que Min et Max soient des scalaires (taille 1)
    nA = ab.NamedTensor("A", A)
    nMin = ab.NamedTensor("B_min", np.array([min_val], dtype=dtype))
    nMax = ab.NamedTensor("B_max", np.array([max_val], dtype=dtype))

    # 4. Configuration du modèle
    # On injecte les valeurs en tant qu'attributs (pour le constructeur ClipOp)
    # et en tant qu'entrées du graphe (via la liste [nA, nMin, nMax])
    model = _prepare_model_with_configuration(
        "ClipOp", backend, [nA, nMin, nMax], min=min_val, max=max_val
    )

    return model, (nA, nMin, nMax)


@st.composite
def shape_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Generate a schedule with a single Shape node."""
    # 1. Générer une forme d'entrée aléatoire pour le tenseur dont on veut extraire la "shape"
    input_shape = draw(
        hnpt.array_shapes(
            min_dims=1,
            max_dims=4,
            min_side=1,
            max_side=8,
        ),
    )

    # 2. Générer le tenseur d'entrée effectif
    t0 = draw(
        tensor(
            shape=tuple(input_shape),
            dtype=dtype,
        ),
    )

    # 3. Nommer le tenseur pour l'exportateur
    t0 = ab.NamedTensor("A", t0)

    # 4. Préparer le modèle avec le noeud Shape.
    model = _prepare_model_with_node(
        ai.Shape,
        dtype,
        backend,
        name="Inputnode",
    )

    return model, (t0,)


@st.composite
def squeeze_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Generate a schedule with a single Squeeze node."""
    # 1. Créer une forme avec au moins quelques dimensions à 1
    # Exemple: [1, 5, 1, 10]
    base_shape = draw(
        hnpt.array_shapes(min_dims=2, max_dims=5, min_side=1, max_side=10)
    )

    # S'assurer qu'il y a au moins un '1' pour que le Squeeze soit utile
    input_shape = list(base_shape)
    input_shape[draw(st.integers(0, len(input_shape) - 1))] = 1
    input_shape = tuple(input_shape)

    # 2. Déterminer les axes à squeezer (Optionnel dans ONNX)
    # Si on ne fournit pas d'axes, AIDGE squeeze toutes les dimensions de taille 1
    axes = [i for i, dim in enumerate(input_shape) if dim == 1]

    # 3. Créer le tenseur
    t0 = draw(tensor(shape=input_shape, dtype=dtype))
    t0 = ab.NamedTensor("A", t0)

    # 4. Préparer le modèle
    model = _prepare_model_with_node(
        ai.Squeeze,
        dtype,
        backend,
        name="Inputnode",
        axes=axes,  # On passe les axes identifiés
    )

    return model, (t0,)


@st.composite
def unsqueeze_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Generate a schedule with a single Unsqueeze node."""

    # 1. Forme de base (ex: [3, 224])
    base_shape = draw(
        hnpt.array_shapes(min_dims=1, max_dims=3, min_side=2, max_side=10)
    )

    t0 = draw(tensor(shape=base_shape, dtype=dtype))
    t0 = ab.NamedTensor("A", t0)

    # 2. Choisir un axe où insérer la dimension 1 (ex: axe 0 -> [1, 3, 224])
    axes = [draw(st.integers(0, len(base_shape)))]

    # 3. Préparer le modèle
    model = _prepare_model_with_node(
        ai.Unsqueeze, dtype, backend, name="Inputnode", axes=axes
    )

    return model, (t0,)


@st.composite
def reducesum_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Generate a schedule with a single ReduceSum node."""

    shape = draw(hnpt.array_shapes(min_dims=1, max_dims=4, min_side=1, max_side=10))
    t0 = draw(tensor(shape=shape, dtype=dtype))
    t0 = ab.NamedTensor("A", t0)

    # Force GLOBAL reduction pour valider l'exportateur
    axes = list(range(len(shape)))

    model = _prepare_model_with_node(
        ai.ReduceSum, dtype, backend, name="Inputnode", axes=axes, keep_dims=False
    )

    return model, (t0,)


@st.composite
def reducemean_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Generate a schedule with a single ReduceMean node."""

    shape = draw(hnpt.array_shapes(min_dims=1, max_dims=4, min_side=1, max_side=10))
    t0 = draw(tensor(shape=shape, dtype=dtype))
    t0 = ab.NamedTensor("A", t0)

    # Global reduction
    axes = list(range(len(shape)))

    model = _prepare_model_with_node(
        ai.ReduceMean, dtype, backend, name="Inputnode", axes=axes, keep_dims=False
    )

    return model, (t0,)


@st.composite
def slice_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    # 1. Shape d'entrée (au moins 1 dimension de taille min 4 pour pouvoir slicer)
    input_shape = draw(
        hnpt.array_shapes(min_dims=1, max_dims=1, min_side=4, max_side=16)
    )

    # 2. Paramètres du slice (simplifié en 1D)
    start = draw(st.integers(min_value=0, max_value=1))
    step = draw(st.integers(min_value=1, max_value=2))
    end = draw(st.integers(min_value=start + 2, max_value=input_shape[0]))

    # 3. Tenseur d'entrée
    t0 = draw(tensor(shape=tuple(input_shape), dtype=dtype))
    t0 = ab.NamedTensor("A", t0)

    # 4. Modèle
    model = _prepare_model_with_configuration(
        "SliceOp",
        backend,
        [t0],
        starts=[start],
        ends=[end],
        axes=[0],
        steps=[step],
    )
    return model, (t0,)


@st.composite
def softplus_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Generate a Softplus node."""
    shape = draw(hnpt.array_shapes(min_dims=1, max_dims=4, min_side=1, max_side=8))

    t0 = draw(tensor(shape=tuple(shape), dtype=dtype))
    t0 = ab.NamedTensor("A", t0)

    model = _prepare_model_with_configuration(
        "SoftplusOp",
        backend,
        [t0],
    )
    return model, (t0,)


@st.composite
def topk_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Generate a TopK node."""
    shape = draw(hnpt.array_shapes(min_dims=1, max_dims=3, min_side=5, max_side=10))
    axis = draw(st.integers(min_value=-len(shape), max_value=len(shape) - 1))
    actual_axis = axis if axis >= 0 else len(shape) + axis
    k = draw(st.integers(min_value=1, max_value=min(5, shape[actual_axis])))

    t0 = draw(tensor(shape=tuple(shape), dtype=dtype))
    t0_named = ab.NamedTensor("A", t0)

    model = _prepare_model_with_configuration(
        "TopKOp",
        backend,
        [t0_named],
        axis=axis,
        k=k,
    )
    return model, (t0_named,)


@st.composite
def maxpooling2d_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
):
    """Generate a valid MaxPooling2D node configuration (ONNX-safe, high coverage)."""

    # 1. Dimensions d'entrée
    batch_size = draw(st.integers(min_value=1, max_value=8))
    channels = draw(st.integers(min_value=1, max_value=8))
    height = draw(st.integers(min_value=4, max_value=10))
    width = draw(st.integers(min_value=4, max_value=10))
    input_shape = (batch_size, channels, height, width)

    # 2. Kernel until kernel==input
    kh = draw(st.integers(min_value=1, max_value=height))
    kw = draw(st.integers(min_value=1, max_value=width))

    # 3. Dilations with computation of max
    max_dh = max(1, (height - 1) // (kh - 1)) if kh > 1 else 1
    max_dw = max(1, (width - 1) // (kw - 1)) if kw > 1 else 1

    dh = draw(st.integers(min_value=1, max_value=max_dh))
    dw = draw(st.integers(min_value=1, max_value=max_dw))

    # 4. Strides max
    sh = draw(st.integers(min_value=1, max_value=height))
    sw = draw(st.integers(min_value=1, max_value=width))

    # 5. Input tensor
    t0 = draw(tensor(shape=input_shape, dtype=dtype))
    t0_named = ab.NamedTensor("A", t0)

    # 6. Modèle
    model = _prepare_model_with_configuration(
        "MaxPooling2DOp",
        backend,
        [t0_named],
        kernel_dims=[kh, kw],
        stride_dims=[sh, sw],
        dilations=[dh, dw],
        storage_order=False,
        ceil_mode=False,
    )

    return model, (t0_named,)


@st.composite
def round_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Generate a schedule with a single Round node."""
    output_shape = draw(
        hnpt.array_shapes(min_dims=1, max_dims=4, min_side=1, max_side=8),
    )
    t0 = draw(
        tensor(
            shape=tuple(output_shape),
            dtype=dtype,
            elements=st.floats(
                min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False
            ),
        )
    )
    t0 = ab.NamedTensor("A", t0)
    model = _prepare_model_with_configuration(
        "RoundOp",
        backend,
        [t0],
    )
    return model, (t0,)


@st.composite
def cast_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Generate a schedule with a single Cast node."""
    # Création d'une forme aléatoire
    shape = draw(hnpt.array_shapes(min_dims=1, max_dims=4, min_side=1, max_side=10))

    # Tenseur d'entrée
    t0 = draw(tensor(shape=tuple(shape), dtype=dtype))
    t0_named = ab.NamedTensor("A", t0)

    # Type de destination : on choisit un type différent de l'entrée pour que le test soit utile
    # On évite de caster vers le même type pour forcer un vrai travail du Cast
    possible_types = [ai.dtype.float32, ai.dtype.int32, ai.dtype.int64]
    # Conversion du type numpy en type aidge pour la comparaison
    current_aidge_type = ai.dtype.float32 if dtype == np.float32 else ai.dtype.int32

    target = draw(
        st.sampled_from([t for t in possible_types if t != current_aidge_type])
    )

    model = _prepare_model_with_configuration(
        "CastOp",
        backend,
        [t0_named],
        target_type=target,
    )
    return model, (t0_named,)


from hypothesis.extra.numpy import arrays  # <-- important


@st.composite
def resize_node(draw, *, backend: str = "cpu", dtype: type[np.number] = np.float32):
    """Generate a valid Resize node configuration using only `size` (ONNX-safe)."""

    # 1. Input dimensions (batch, channels, H, W)
    batch_size = draw(st.integers(min_value=1, max_value=4))
    channels = draw(st.integers(min_value=1, max_value=4))
    height = draw(st.integers(min_value=1, max_value=10))
    width = draw(st.integers(min_value=1, max_value=10))
    input_shape = (batch_size, channels, height, width)

    # 2. Output dimensions
    out_height = draw(st.integers(min_value=1, max_value=10))
    out_width = draw(st.integers(min_value=1, max_value=10))
    output_shape = [batch_size, channels, out_height, out_width]

    # 3. Input tensors via ndarray
    t0_array = draw(
        arrays(dtype=dtype, shape=input_shape, elements=st.floats(-1e3, 1e3))
    )

    t0_named = ab.NamedTensor("A", t0_array)
    t_roi = ab.NamedTensor("ROI", None)
    t_scales = ab.NamedTensor("scales", None)
    t_sizes = ab.NamedTensor("sizes", np.array(output_shape))

    # 4. Créer le modèle avec uniquement `size`
    kwargs = {
        "name": "Inputnode",
        "interpolation_mode": "round_prefer_floor",
    }

    model = ai.sequential([ai.Resize(**kwargs)])
    model.set_backend(backend)
    model.set_datatype(np_to_ai_dtype[dtype])

    return model, (t0_named, t_roi, t_scales, t_sizes)


@st.composite
def reducemax_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Generate a schedule with a single ReduceMax node."""
    # Generate input shape
    input_shape = draw(
        hnpt.array_shapes(
            min_dims=1,
            max_dims=4,
            min_side=1,
            max_side=8,
        ),
    )
    # Generate axes to reduce
    rank = len(input_shape)
    axes = [draw(st.integers(min_value=0, max_value=rank - 1))]

    # ATTENTION : On utilise keep_dims (avec _) pour matcher la signature AIDGE
    keep_dims_val = draw(st.booleans())

    # Generate input tensor
    t0_np = draw(tensor(shape=tuple(input_shape), dtype=dtype))
    t0 = ab.NamedTensor("A", t0_np)

    # Prepare model
    model = _prepare_model_with_node(
        ai.ReduceMax,
        dtype,
        backend,
        name="ReduceMaxNode",
        axes=axes,
        keep_dims=keep_dims_val,
    )

    return model, (t0,)


@st.composite
def gather_node(
    draw: st.DrawFn,
    *,
    backend: str = "cpu",
    dtype: type[np.number] = np.float32,
) -> tuple[ai.GraphView, tuple[ai.Tensor, ...]]:
    """Generate a schedule with a single Gather node."""

    # 1. Génération de la forme du tenseur de données (A)
    data_shape = draw(
        hnpt.array_shapes(
            min_dims=1,
            max_dims=4,
            min_side=1,
            max_side=8,
        ),
    )

    # 2. Génération de l'axe (axis)
    axis = draw(st.integers(min_value=-len(data_shape), max_value=len(data_shape) - 1))
    p_axis = axis if axis >= 0 else len(data_shape) + axis

    # 3. Génération de la forme du tenseur d'indices (I)
    indices_shape = draw(
        hnpt.array_shapes(
            min_dims=1,
            max_dims=3,
            min_side=1,
            max_side=4,
        ),
    )

    # 4. Génération du tenseur de données A
    t_data = draw(
        tensor(
            shape=tuple(data_shape),
            dtype=dtype,
        ),
    )

    # 5. Génération du tenseur d'indices I (CORRECTION ICI)
    # Au lieu de passer 'elements' à tensor(), on utilise hypothesis pour générer l'array
    dim_at_axis = data_shape[p_axis]
    indices_array = draw(
        hnpt.arrays(
            dtype=np.int64,
            shape=tuple(indices_shape),
            elements=st.integers(min_value=0, max_value=dim_at_axis - 1),
        )
    )
    # Conversion de l'array numpy en tenseur AIDGE (compatible avec ce que tensor() renvoie)
    t_indices = ai.Tensor(indices_array)

    # 6. Nommage des tenseurs
    nA = ab.NamedTensor("A", t_data)
    nI = ab.NamedTensor(
        "I", nI_tensor := t_indices
    )  # On s'assure que c'est bien un NamedTensor

    # 7. Création du modèle
    model = _prepare_model_with_node(
        ai.Gather,
        dtype,
        backend,
        name="Inputnode",
        axis=axis,
    )

    return model, (nA, ab.NamedTensor("I", t_indices))
