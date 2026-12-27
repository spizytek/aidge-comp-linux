#!/usr/bin/env python3
"""Fold static per-channel weight/bias DequantizeLinear nodes into float32 initializers.

Aidge's ONNX importer does not support per-channel DequantizeLinear (axis=0/1,
vector scales), so it leaves these nodes as GenericOperators that ACETONE
cannot export. This script folds only DequantizeLinear nodes whose inputs are
all constants/initializers (our Conv/ConvTranspose weights and biases), leaving
dynamic activation Q/DQ nodes untouched.

Usage:
    source venv/bin/activate
    python acetone_fix/fold_weight_dequant.py \
        Model/int8/gdn64_qdq_noout/g_a_analysis.onnx \
        acetone_fix/folded/g_a_analysis_folded.onnx

    python acetone_fix/fold_weight_dequant.py \
        Model/int8/gdn64_qdq_noout/g_s_synthesis.onnx \
        acetone_fix/folded/g_s_synthesis_folded.onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS = [
    (
        ROOT / "Model" / "int8" / "gdn64_qdq_noout" / "g_a_analysis.onnx",
        Path(__file__).resolve().parent / "folded" / "g_a_analysis_folded.onnx",
    ),
    (
        ROOT / "Model" / "int8" / "gdn64_qdq_noout" / "g_s_synthesis.onnx",
        Path(__file__).resolve().parent / "folded" / "g_s_synthesis_folded.onnx",
    ),
]


def _constant_value(node: onnx.NodeProto) -> np.ndarray | None:
    if node.op_type != "Constant":
        return None
    for attr in node.attribute:
        if attr.name == "value":
            return numpy_helper.to_array(attr.t)
    return None


def _reshape_for_axis(arr: np.ndarray, axis: int, ndim: int) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 0 or arr.size == 1:
        return arr.reshape((1,) * ndim)
    if arr.ndim == 1 and arr.shape[0] == ndim:
        return arr.reshape((1,) * ndim)
    if arr.ndim != 1:
        raise ValueError(f"Unsupported per-channel dequant tensor shape {arr.shape}")
    shape = [1] * ndim
    shape[axis % ndim] = arr.shape[0]
    return arr.reshape(shape)


def fold_static_dequant(model: onnx.ModelProto) -> onnx.ModelProto:
    graph = model.graph

    # Resolve initializers and Constant nodes to numpy arrays.
    constants: dict[str, np.ndarray] = {
        init.name: numpy_helper.to_array(init) for init in graph.initializer
    }
    for node in graph.node:
        if node.op_type == "Constant":
            value = _constant_value(node)
            if value is not None and len(node.output) == 1:
                constants[node.output[0]] = value

    new_inits: list[onnx.TensorProto] = []
    new_nodes: list[onnx.NodeProto] = []
    rewire: dict[str, str] = {}
    folded = 0

    for node in graph.node:
        if node.op_type != "DequantizeLinear":
            new_nodes.append(node)
            continue

        inputs = list(node.input)
        if not inputs or any(name == "" for name in inputs[:2]):
            new_nodes.append(node)
            continue
        if not all(name in constants for name in inputs if name):
            # Dynamic activation Q/DQ — leave for Aidge Quantizer/Dequantizer.
            new_nodes.append(node)
            continue

        q = constants[inputs[0]]
        scale = constants[inputs[1]]
        zero_point = (
            constants[inputs[2]]
            if len(inputs) > 2 and inputs[2] and inputs[2] in constants
            else np.array(0, dtype=np.float32)
        )
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        axis = int(attrs.get("axis", 1))

        scale_b = _reshape_for_axis(scale.astype(np.float32), axis, q.ndim)
        zp_b = _reshape_for_axis(np.asarray(zero_point).astype(np.float32), axis, q.ndim)
        dequant = (q.astype(np.float32) - zp_b) * scale_b
        dequant = dequant.astype(np.float32)

        out_name = node.output[0]
        folded_name = f"{out_name}_folded_f32"
        new_inits.append(
            numpy_helper.from_array(dequant, name=folded_name)
        )
        rewire[out_name] = folded_name
        folded += 1
        print(
            f"  fold {node.name or out_name}: {list(q.shape)} {q.dtype} "
            f"axis={axis} -> float32 {list(dequant.shape)}"
        )

    if folded == 0:
        print("  no static DequantizeLinear nodes found")
        return model

    # Rewire consumers of folded DQ outputs.
    final_nodes: list[onnx.NodeProto] = []
    for node in new_nodes:
        for i, name in enumerate(node.input):
            if name in rewire:
                node.input[i] = rewire[name]
        final_nodes.append(node)
    for out in graph.output:
        if out.name in rewire:
            out.name = rewire[out.name]

    del graph.node[:]
    graph.node.extend(final_nodes)
    graph.initializer.extend(new_inits)

    # Remove unused initializers left behind by removed DQ nodes.
    used = {name for node in graph.node for name in node.input if name}
    used |= {out.name for out in graph.output}
    # Keep initializers used by graph inputs? none expected, but be safe.
    kept = [init for init in graph.initializer if init.name in used]
    del graph.initializer[:]
    graph.initializer.extend(kept)

    onnx.checker.check_model(model)
    print(f"  folded {folded} static DequantizeLinear node(s)")
    return model


def freeze_reshape_shapes(model: onnx.ModelProto) -> int:
    """Replace data-dependent Reshape shape inputs with static int64 initializers."""
    graph = model.graph
    initializer_names = {init.name for init in graph.initializer}
    reshape_nodes = [
        node
        for node in graph.node
        if node.op_type == "Reshape" and node.input[1] not in initializer_names
    ]
    if not reshape_nodes:
        return 0

    shape_inputs = list(dict.fromkeys(node.input[1] for node in reshape_nodes))
    inp = graph.input[0]
    dims = [
        (d.dim_value if d.dim_value > 0 else 1)
        for d in inp.type.tensor_type.shape.dim
    ]
    elem_type = inp.type.tensor_type.elem_type
    np_dtype = onnx.helper.tensor_dtype_to_np_dtype(elem_type)

    augmented = onnx.ModelProto()
    augmented.CopyFrom(model)
    existing_outputs = {out.name for out in augmented.graph.output}
    for name in shape_inputs:
        if name not in existing_outputs:
            augmented.graph.output.append(helper.make_empty_tensor_value_info(name))
    sess = ort.InferenceSession(
        augmented.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    input_name = sess.get_inputs()[0].name
    values = sess.run(
        shape_inputs,
        {input_name: np.zeros(dims, dtype=np_dtype)},
    )
    shape_map = dict(zip(shape_inputs, values, strict=True))

    for index, node in enumerate(reshape_nodes):
        shape_value = np.asarray(shape_map[node.input[1]], dtype=np.int64).reshape(-1)
        constant_name = f"static_reshape_shape_{index}"
        node.input[1] = constant_name
        graph.initializer.append(
            numpy_helper.from_array(shape_value, name=constant_name)
        )
    print(f"  froze {len(reshape_nodes)} dynamic Reshape shape(s)")
    return len(reshape_nodes)


def prune_unused_nodes(graph: onnx.GraphProto) -> None:
    """Remove nodes and initializers that no longer contribute to graph outputs."""
    nodes = list(graph.node)
    producers = {
        output: index for index, node in enumerate(nodes) for output in node.output
    }
    needed: set[int] = set()
    stack = [out.name for out in graph.output]
    while stack:
        name = stack.pop()
        index = producers.get(name)
        if index is None or index in needed:
            continue
        needed.add(index)
        stack.extend(nodes[index].input)

    kept_nodes = [node for index, node in enumerate(nodes) if index in needed]
    del graph.node[:]
    graph.node.extend(kept_nodes)

    used = {name for node in graph.node for name in node.input if name}
    used |= {out.name for out in graph.output}
    kept_initializers = [init for init in graph.initializer if init.name in used]
    del graph.initializer[:]
    graph.initializer.extend(kept_initializers)


def fold_file(src: Path, dst: Path) -> None:
    print(f"[fold] {src} -> {dst}")
    model = onnx.load(str(src))
    fold_static_dequant(model)
    freeze_reshape_shapes(model)
    prune_unused_nodes(model.graph)
    onnx.checker.check_model(model)
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path, nargs="?")
    parser.add_argument("dst", type=Path, nargs="?")
    args = parser.parse_args()

    if args.src is None:
        for src, dst in DEFAULT_MODELS:
            if src.exists():
                fold_file(src, dst)
    else:
        if args.dst is None:
            raise SystemExit("destination path required when source path is given")
        fold_file(args.src, args.dst)


if __name__ == "__main__":
    main()
