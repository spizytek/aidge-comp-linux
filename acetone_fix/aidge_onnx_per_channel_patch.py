"""Patch Aidge's ONNX importer for per-channel DequantizeLinear.

Import this module before calling ``aidge_onnx.load_onnx`` to replace the
scalar-only ``dequantizelinear`` converter. Static per-channel weight/bias
dequantizers become a ``PerChannelDequantizeLinear`` meta-op (Cast -> Sub ->
Mul with broadcast constants) instead of an opaque GenericOperator.

This is a pure-Python extension of the existing importer; it does not require
rebuilding Aidge C++ binaries.
"""

from __future__ import annotations

import numpy as np
import onnx

import aidge_core
from aidge_core import Log
from aidge_onnx.node_import import ONNX_NODE_CONVERTER_
from aidge_onnx.node_import.onnx_converters.dequantizelinear import (
    import_dequantizelinear as _original_import_dequantizelinear,
)
from aidge_onnx.utils import get_node_attributes, warn_unsupported_attr

__all__ = ["import_dequantizelinear_per_channel", "install"]


def _tensor_array(node_with_ref) -> np.ndarray:
    node, out_idx = node_with_ref
    if node is None:
        raise ValueError("missing parent node")
    tensor = node.get_operator().get_output(out_idx)
    return np.asarray(tensor)


def import_dequantizelinear_per_channel(
    onnx_node: onnx.NodeProto,
    input_nodes: list[tuple[aidge_core.Node, int] | None],
    opset: int,
    inputs_tensor_info: list[onnx.ValueInfoProto | None],
) -> aidge_core.Node | None:
    """DequantizeLinear converter with per-channel static weight support."""
    node_name = onnx_node.name if onnx_node.name else onnx_node.output[0]
    attrs = get_node_attributes(onnx_node, opset)
    axis = int(attrs.get("axis", 1))

    if opset >= 21 and attrs.get("block_size", 0) not in (0, None):
        warn_unsupported_attr("block_size", "DequantizeLinear", opset, attrs["block_size"])
        return None
    if opset >= 23 and attrs.get("output_dtype", 0) not in (0, None):
        warn_unsupported_attr(
            "output_dtype", "DequantizeLinear", opset, attrs["output_dtype"]
        )
        return None

    # Leave scalar/layerwise DQ to the original converter.
    try:
        if input_nodes[1] is None or input_nodes[1][0] is None:
            return _original_import_dequantizelinear(
                onnx_node, input_nodes, opset, inputs_tensor_info
            )
        q_node, q_out = input_nodes[0]
        q_tensor = q_node.get_operator().get_output(q_out)
        q_dtype = q_tensor.dtype
        q_dims = list(q_tensor.dims)
        scale = _tensor_array(input_nodes[1]).astype(np.float32)
        zp = (
            _tensor_array(input_nodes[2]).astype(np.float32)
            if len(input_nodes) > 2
            and input_nodes[2] is not None
            and input_nodes[2][0] is not None
            else np.array([0.0], dtype=np.float32)
        )
    except Exception:
        return _original_import_dequantizelinear(
            onnx_node, input_nodes, opset, inputs_tensor_info
        )

    is_per_channel = scale.size > 1 and not np.all(scale == scale.reshape(-1)[0])
    if not is_per_channel and axis in (1,) and scale.size <= 1:
        return _original_import_dequantizelinear(
            onnx_node, input_nodes, opset, inputs_tensor_info
        )
    if not is_per_channel and np.all(scale == scale.reshape(-1)[0]):
        # Uniform scales but possibly non-standard axis: still fall back to the
        # scalar representation supported by the original converter.
        if abs(axis) == 1 or scale.size == 1:
            return _original_import_dequantizelinear(
                onnx_node, input_nodes, opset, inputs_tensor_info
            )

    if not q_dims:
        # Try ONNX value_info if Producer dims have not been populated yet.
        info = inputs_tensor_info[0] if inputs_tensor_info else None
        if info is not None and info.type.tensor_type.HasField("shape"):
            q_dims = [
                dim.dim_value if dim.dim_value > 0 else 1
                for dim in info.type.tensor_type.shape.dim
            ]
    if not q_dims:
        Log.warn(f"Cannot determine per-channel DequantizeLinear rank for {node_name}")
        return None

    ndim = len(q_dims)
    norm_axis = axis % ndim
    if scale.size != q_dims[norm_axis]:
        Log.warn(
            f"Invalid per-channel scale size {scale.size} for {node_name} "
            f"axis={norm_axis} shape={q_dims}; falling back to GenericOperator."
        )
        return None

    bshape = [1] * ndim
    bshape[norm_axis] = scale.size
    scale_b = scale.reshape(bshape)
    zp_b = zp.reshape(bshape) if zp.size == scale.size else zp.reshape([1] * ndim)

    # Build meta-graph: Cast(q) -> Sub(zp?) -> Mul(scale).
    meta_graph = aidge_core.GraphView()
    cast_node = aidge_core.Cast(target_type=aidge_core.dtype.float32, name=f"{node_name}_Cast")
    out_node = cast_node
    nodes_to_add = [cast_node]

    if not np.all(zp_b == 0):
        zp_prod = aidge_core.Producer(
            aidge_core.Tensor(zp_b.astype(np.float32)),
            f"{node_name}_zero_point",
            True,
        )
        sub_node = aidge_core.Sub(name=f"{node_name}_Sub")
        cast_node.add_child(sub_node, 0, 0)
        zp_prod.add_child(sub_node, 0, 1)
        nodes_to_add.extend([zp_prod, sub_node])
        out_node = sub_node

    scale_prod = aidge_core.Producer(
        aidge_core.Tensor(scale_b.astype(np.float32)),
        f"{node_name}_scale",
        True,
    )
    mul_node = aidge_core.Mul(name=f"{node_name}_Mul")
    out_node.add_child(mul_node, 0, 0)
    scale_prod.add_child(mul_node, 0, 1)
    nodes_to_add.extend([scale_prod, mul_node])

    for node in nodes_to_add:
        meta_graph.add(node)
    meta_graph.set_ordered_outputs([(mul_node, 0)])
    meta_graph.forward_dtype([q_dtype])

    metaop_node = aidge_core.meta_operator(
        "PerChannelDequantizeLinear", meta_graph, name=node_name
    )

    # Only the quantized data tensor is an external input; scale/zp are internal
    # constants in the meta-op micro-graph.
    input_nodes[:] = [input_nodes[0]]

    Log.info(
        f"Loaded per-channel DequantizeLinear node [{node_name}] "
        f"axis={norm_axis} channels={scale.size}"
    )
    return metaop_node


def install() -> None:
    """Register the per-channel converter in Aidge's ONNX importer."""
    ONNX_NODE_CONVERTER_["dequantizelinear"] = import_dequantizelinear_per_channel
