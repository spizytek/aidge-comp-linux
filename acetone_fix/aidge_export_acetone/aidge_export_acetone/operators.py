"""Code generation for operators."""

from aidge_export_acetone.acetone.generator import TensorCodeFragment

from pathlib import Path
from typing import ClassVar

import aidge_core as ai
import numpy as np
from aidge_core.export_utils import ExportNode, generate_file

from aidge_export_acetone.export import export_literal
from aidge_export_acetone.export_registry import ExportLibAcetone, ExportNodeAcetone
from aidge_export_acetone.utils import ROOT
from aidge_export_acetone.utils.converter import numpy_dtype2ctype


def export_params(name: str, array: np.ndarray, filepath: str) -> None:
    """Export parameter values to C++ array."""
    # Get directory name of the file
    dirname = Path(filepath).parent

    # If directory doesn't exist, create it
    if not dirname.exists():
        dirname.mkdir(parents=True)

    values = [export_literal(v, array.dtype) for v in array.tolist()]

    generate_file(
        filepath,
        str(ROOT / "templates" / "data" / "parameters.jinja"),
        name=name,
        data_t=numpy_dtype2ctype(array.dtype),
        values=values,
        raw_values=array.tolist(),
    )


@ExportLibAcetone.register(
    "Producer",
    ai.ImplSpec(ai.IOSpec(ai.dtype.any)),
)
class ProducerCPP(ExportNode):
    """Producer node exporter."""

    def __init__(
        self,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.values = np.array(self.operator.get_output(0))

        # ?? if len(self.values.shape) == 4:  # Note: export in HWC
        # ??    self.values = np.transpose(self.values, (0, 2, 3, 1))

    def export(self, export_folder: Path) -> list[str]:
        """Export producer node tensor to data header."""
        header_path = f"include/parameters/{self.attributes['name']}.h"
        export_params(
            self.attributes["out_name"][0],
            self.values.reshape(-1),
            str(export_folder / header_path),
        )
        return [header_path]

    def forward(self) -> list[str]:
        """Forward pass for producer node."""
        # A Producer does nothing during forward
        return []


# NOTE: FC <=> Dense
@ExportLibAcetone.register(
    "FC",
    ai.ImplSpec(ai.IOSpec(ai.dtype.float32)),
)
class FcCPP(ExportNodeAcetone):
    """FC node exporter."""

    forward_template = (
        ROOT / "templates" / "kernel_forward" / "fullyconnected_forward.jinja"
    )
    include_list: ClassVar[list[str]] = ["stddef.h"]

    def __init__(self, *args, **kwargs) -> None:
        """Initialise Conv2d ACETONE exporter."""
        super().__init__(*args, **kwargs)
        #  Map tensors onto Tensor Code Fragment
        tensors = {
            "X": self.get_tensor_fragment(0, is_input=True),
            "W": self.get_tensor_fragment(1, is_input=True),
            "B": self.get_tensor_fragment(2, is_input=True),
            "Y": self.get_tensor_fragment(0, is_input=False),
        }
        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "Add",
    ai.ImplSpec(ai.IOSpec(ai.dtype.any)),
)
class AddCPP(ExportNodeAcetone):
    """Add node exporter."""

    forward_template = ROOT / "templates" / "kernel_forward" / "add_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Map tensors onto Tensor Code Fragment
        tensors = {
            "A": self.get_tensor_fragment(0, is_input=True),
            "B": self.get_tensor_fragment(1, is_input=True),
            "Y": self.get_tensor_fragment(0, is_input=False),
        }
        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "Sub",
    ai.ImplSpec(ai.IOSpec(ai.dtype.any)),
)
class SubCPP(ExportNodeAcetone):
    """Sub node exporter."""

    forward_template = ROOT / "templates" / "kernel_forward" / "sub_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Map tensors onto Tensor Code Fragment
        tensors = {
            "A": self.get_tensor_fragment(0, is_input=True),
            "B": self.get_tensor_fragment(1, is_input=True),
            "Y": self.get_tensor_fragment(0, is_input=False),
        }
        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "Pow",
    ai.ImplSpec(ai.IOSpec(ai.dtype.float32)),
)
class PowCPP(ExportNodeAcetone):
    """Pow node exporter."""

    forward_template = ROOT / "templates" / "kernel_forward" / "pow_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h", "math.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Map tensors onto Tensor Code Fragment
        tensors = {
            "A": self.get_tensor_fragment(0, is_input=True),
            "B": self.get_tensor_fragment(1, is_input=True),
            "Y": self.get_tensor_fragment(0, is_input=False),
        }
        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "Sqrt",
    ai.ImplSpec(ai.IOSpec(ai.dtype.float32)),
)
class SqrtCPP(ExportNodeAcetone):
    """Sqrt node exporter."""

    forward_template = ROOT / "templates" / "kernel_forward" / "sqrt_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h", "math.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Map tensors onto Tensor Code Fragment
        tensors = {
            "A": self.get_tensor_fragment(0, is_input=True),
            "Y": self.get_tensor_fragment(0, is_input=False),
        }
        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "Div",
    ai.ImplSpec(ai.IOSpec(ai.dtype.float32)),
)
class DivCPP(ExportNodeAcetone):
    """Div node exporter."""

    forward_template = ROOT / "templates" / "kernel_forward" / "div_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Map tensors onto Tensor Code Fragment
        tensors = {
            "A": self.get_tensor_fragment(0, is_input=True),
            "B": self.get_tensor_fragment(1, is_input=True),
            "Y": self.get_tensor_fragment(0, is_input=False),
        }
        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "Mul",
    ai.ImplSpec(ai.IOSpec(ai.dtype.any)),
)
class MulCPP(ExportNodeAcetone):
    """Mul node exporter."""

    forward_template = ROOT / "templates" / "kernel_forward" / "mul_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Map tensors onto Tensor Code Fragment
        tensors = {
            "A": self.get_tensor_fragment(0, is_input=True),
            "B": self.get_tensor_fragment(1, is_input=True),
            "Y": self.get_tensor_fragment(0, is_input=False),
        }
        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "MatMul",
    ai.ImplSpec(ai.IOSpec(ai.dtype.float32)),
)
class MatMulCPP(ExportNodeAcetone):
    """MatMul node exporter."""

    forward_template = ROOT / "templates" / "kernel_forward" / "matmul_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h"]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        out = self.get_tensor_fragment(0, is_input=False)
        lhs = self.get_tensor_fragment(0, is_input=True)
        rhs = self.get_tensor_fragment(1, is_input=True)
        # FIX 1-D tensors on both sides gives a 0-D output tensor
        if out.dimensions == 0:
            out = out.replace(shape=(1,))
        # FIX Issue with 1-D tensors not being padded as output size lacks dimensions
        lrank, rrank = (
            False,
            False,
        )
        if lhs.dimensions == 1:
            lhs = lhs.replace(shape=(1, *lhs.shape))
            lrank = True
        if rhs.dimensions == 1:
            rhs = rhs.replace(shape=(*rhs.shape, 1))
            rrank = True
        if out.dimensions == 1:
            out = out.replace(shape=(lhs.shape[0], rhs.shape[1]))
        else:
            # FIX Shape inference will remove dimensions on multiplications with scalars
            # e.g. [1, 2, 1] * [1] will yield [1, 2]
            # e.g. [5] * [1, 1, 3, 2] will yield [1, 1, 2]
            # e.g. [1] * [1, 2, 1, 2] will yield [1, 2, 2]
            if lrank:
                out = out.replace(shape=(*out.shape[:-1], 1, out.shape[-1]))
            if rrank:
                out = out.replace(shape=(*out.shape, 1))
        # Broadcast all tensors to at least 3-D
        t = max(out.dimensions, lhs.dimensions, rhs.dimensions, 3)
        lhs = lhs.extend_rank(t, left=True)
        rhs = rhs.extend_rank(t, left=True)
        out = out.extend_rank(t, left=True)
        #  Map tensors onto Tensor Code Fragment
        self.register_tensors(
            {
                "A": lhs,
                "B": rhs,
                "Y": out,
            },
        )


@ExportLibAcetone.register(
    "GlobalAveragePooling",
    ai.ImplSpec(ai.IOSpec(ai.dtype.float32)),
)
class GlobalAveragePoolingCPP(ExportNodeAcetone):
    """GlobalAveragePooling node exporter."""

    forward_template = (
        ROOT / "templates" / "kernel_forward" / "global_average_pooling_forward.jinja"
    )
    include_list: ClassVar[list[str]] = ["stddef.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Enforce 3+D (B,C,N+) input and output tensors
        input_tensor = self.get_tensor_fragment(0, is_input=True)
        input_tensor = input_tensor.extend_rank(3, left=True)
        output_tensor = self.get_tensor_fragment(0, is_input=False)
        output_tensor = output_tensor.extend_rank(3, left=True)
        # Map tensors onto Tensor Code Fragment
        tensors = {
            "A": input_tensor,
            "Y": output_tensor,
        }
        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "ReLU",
    ai.ImplSpec(ai.IOSpec(ai.dtype.float32)),
)
class ReluCPP(ExportNodeAcetone):
    """ReLU node exporter."""

    forward_template = ROOT / "templates" / "kernel_forward" / "relu_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Map tensors onto Tensor Code Fragment
        tensors = {
            "A": self.get_tensor_fragment(0, is_input=True),
            "Y": self.get_tensor_fragment(0, is_input=False),
        }
        assert tensors["A"].volume == tensors["Y"].volume
        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "Softmax",
    ai.ImplSpec(ai.IOSpec(ai.dtype.float32)),
)
class SoftmaxCPP(ExportNodeAcetone):
    """Softmax node exporter."""

    forward_template = ROOT / "templates" / "kernel_forward" / "softmax_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h", "math.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        input_tensor = self.get_tensor_fragment(0, is_input=True)
        output_tensor = self.get_tensor_fragment(0, is_input=False)
        axis = self.attributes["axis"]
        if axis < 0:
            axis = input_tensor.dimensions + axis
        assert input_tensor.shape == output_tensor.shape
        # Convert to 3D tensor [a_0 * ... * a_k-1, a_k, a_k+1 * ... a_n-1 ]
        p, q = 1, 1
        for i in input_tensor.shape[:axis]:
            p *= i
        for i in input_tensor.shape[axis + 1 :]:
            q *= i
        v = input_tensor.shape[axis] if len(input_tensor.shape) > 0 else 0
        input_tensor = input_tensor.replace(shape=(p, v, q))
        output_tensor = output_tensor.replace(shape=input_tensor.shape)
        # Map tensors onto Tensor Code Fragment
        tensors = {
            "A": input_tensor,
            "Y": output_tensor,
        }
        assert tensors["A"].volume == tensors["Y"].volume
        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "Sigmoid",
    ai.ImplSpec(ai.IOSpec(ai.dtype.float32)),
)
class ReluCPP(ExportNodeAcetone):
    """Sigmoid node exporter."""

    forward_template = ROOT / "templates" / "kernel_forward" / "sigmoid_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h", "math.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Map tensors onto Tensor Code Fragment
        tensors = {
            "A": self.get_tensor_fragment(0, is_input=True),
            "Y": self.get_tensor_fragment(0, is_input=False),
        }
        assert tensors["A"].volume == tensors["Y"].volume
        self.register_tensors(tensors)


@ExportLibAcetone.register_metaop(
    ["PaddedConv2D",],
    "Pad->Conv2D",
    ai.ImplSpec(ai.IOSpec(ai.dtype.float32)),
)
class PaddedConv2d(ExportNodeAcetone):
    """PaddedConv2d node exporter."""

    forward_template = ROOT / "templates" / "kernel_forward" / "conv2d.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h"]

    def __init__(self, *args, **kwargs) -> None:
        """Initialise Conv2d ACETONE exporter."""
        super().__init__(*args, **kwargs)
        operator = self.node.get_operator()
        # Get Conv2D and Pad nodes
        # FIXME Find cleaner way to get the operators and their info from meta-operator
        graph: ai.GraphView = operator.get_micro_graph()
        operators = [n.get_operator() for n in graph.get_nodes()]
        conv = next(i for i in operators if i.Type == "Conv2D")
        pad = next(i for i in operators if i.Type == "Pad")
        assert conv.Type == "Conv2D"
        assert pad.Type == "Pad"
        # Collect parameters for template, from operator or default if unset
        # - in_channels: int
        # - out_channels: int # Not on depthwise
        # - kernel_dims: List[int]
        # - stride_dims: List[int] = [1, 1]
        # - dilation_dims: List[int] = [1, 1]
        # - padding_dims: List[int] = [0, 0, 0, 0] # format [x1_begin, x2_begin,..., x1_end, ...xn_end]
        # - padding_mode: Enum[CONSTANT, CONSTANT_LOWEST, EDGE, REFLECT, WRAP] = CONSTANT
        # - padding_value: ?
        # - padding_axes: List[in] = [-2, -1]
        self.attributes.setdefault("in_channels", conv.in_channels())
        self.attributes.setdefault("out_channels", conv.out_channels())
        self.attributes.setdefault("kernel_dims", conv.attr.kernel_dims)
        self.attributes.setdefault(
            "stride_dims",
            getattr(conv.attr, "stride_dims", [1, 1]),
        )
        self.attributes.setdefault(
            "dilation_dims",
            getattr(conv.attr, "dilation_dims", [1, 1]),
        )
        self.attributes.setdefault(
            "padding_dims",
            getattr(pad.attr, "pads", [0, 0, 0, 0]),
        )
        if pad.attr.mode == ai.PaddingMode.CONSTANT:
            self.attributes.setdefault(
                "padding_value",
                getattr(pad.attr, "padding_value", 0),
            )
        else:
            raise ValueError(f"Unsupported padding mode {pad.attr.mode}")
        self.attributes.setdefault(
            "no_bias",
            getattr(conv.attr, "no_bias", False),
        )
        assert pad.attr.axes == [-2, -1]
        assert self.attributes["no_bias"] == False

        #  Map tensors onto Tensor Code Fragment
        tensors = {
            "X": self.get_tensor_fragment(0, is_input=True),  # Input
            "W": self.get_tensor_fragment(1, is_input=True),  # Weight
            "B": self.get_tensor_fragment(2, is_input=True),  # Bias
            "Y": self.get_tensor_fragment(0, is_input=False),  # Output
        }
        self.register_tensors(tensors)


# @ExportLibAcetone.register_metaop(
#     "ConvDepthWise2D",
#     ai.ImplSpec(ai.IOSpec(ai.dtype.float32)),
# )
# @ExportLibAcetone.register_metaop(
#     "PaddedConvDepthWise2D",
#     ai.ImplSpec(ai.IOSpec(ai.dtype.float32)),
# )
@ExportLibAcetone.register(
    "Conv2D",
    ai.ImplSpec(ai.IOSpec(ai.dtype.float32)),
)
class Conv2d(ExportNodeAcetone):
    """Conv2d node exporter."""

    forward_template = ROOT / "templates" / "kernel_forward" / "conv2d.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h"]

    def __init__(self, *args, **kwargs) -> None:
        """Initialise Conv2d ACETONE exporter."""
        super().__init__(*args, **kwargs)
        #
        self.attributes["padding_dims"] = [0, 0, 0, 0]
        self.attributes["padding_value"] = 0
        #  Map tensors onto Tensor Code Fragment
        tensors = {
            "X": self.get_tensor_fragment(0, is_input=True),  # Input
            "W": self.get_tensor_fragment(1, is_input=True),  # Weight
            "B": self.get_tensor_fragment(2, is_input=True),  # Bias
            "Y": self.get_tensor_fragment(0, is_input=False),  # Output
        }
        self.register_tensors(tensors)


def _operator_attrs(operator) -> dict:
    """Return an operator's attributes as a plain dict, safely."""
    try:
        attrs = operator.attr
        return attrs.dict() if attrs is not None else {}
    except Exception:
        return {}


def _micro_nodes(operator) -> list:
    """Recursively collect nodes from a meta-operator's micro-graph."""
    try:
        micro = operator.get_micro_graph()
    except Exception:
        return []
    nodes = []
    for node in micro.get_nodes():
        nodes.append(node)
        nodes.extend(_micro_nodes(node.get_operator()))
    return nodes


def _extract_conv_params(operator, conv_type: str) -> dict:
    """Extract convolution geometry from a direct op or its micro-graph."""
    attrs = _operator_attrs(operator)
    params = {
        "kernel_dims": attrs.get("kernel_dims", [5, 5]),
        "stride_dims": attrs.get("stride_dims", [1, 1]),
        "dilation_dims": attrs.get("dilation_dims", [1, 1]),
        "padding_dims": attrs.get("padding_dims", [0, 0, 0, 0]),
        "padding_value": attrs.get("padding_value", 0),
    }
    for node in _micro_nodes(operator):
        if node.type() == conv_type:
            ma = _operator_attrs(node.get_operator())
            for key in ("kernel_dims", "stride_dims", "dilation_dims"):
                if key in ma:
                    params[key] = ma[key]
        elif node.type() == "Pad":
            pa = _operator_attrs(node.get_operator())
            if "pads" in pa:
                params["padding_dims"] = pa["pads"]
    return params


def _extract_dequant_params(operator) -> tuple[float, float]:
    """Find the scalar activation dequantization scale/zero-point in a fused QDQ op."""
    scale, zero_point = 1.0, 0.0
    for node in _micro_nodes(operator):
        if node.type() != "Dequantizer":
            continue
        for sub in _micro_nodes(node.get_operator()):
            if sub.type() != "Producer":
                continue
            name = sub.name().lower()
            if "scalingfactor" not in name and "zeropoint" not in name:
                continue
            try:
                values = np.asarray(
                    sub.get_operator().get_output(0)
                ).reshape(-1)
            except Exception:
                continue
            if values.size == 0:
                continue
            if "scalingfactor" in name:
                scale = float(values[0])
            elif "zeropoint" in name:
                zero_point = float(values[0])
    return scale, zero_point


class _QConvBase(ExportNodeAcetone):
    """Shared setup for fused uint8 x int8 -> int32 -> float32 convolution ops."""

    conv_op_type: ClassVar[str]
    include_list: ClassVar[list[str]] = ["stddef.h", "stdint.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.attributes.update(_extract_conv_params(self.operator, self.conv_op_type))
        in_scale, in_zero_point = _extract_dequant_params(self.operator)
        self.attributes["in_scale"] = float(
            self.attributes.get("in_scale", in_scale)
        )
        self.attributes["in_zero_point"] = float(
            self.attributes.get("in_zero_point", in_zero_point)
        )
        self.attributes["weight_scale"] = float(
            self.attributes.get("weight_scale", 1.0)
        )

        nb_inputs = self.node.get_nb_inputs()
        tensors = {
            "X": self.get_tensor_fragment(0, is_input=True),
            "W": self.get_tensor_fragment(1, is_input=True),
            "B": (
                self.get_tensor_fragment(2, is_input=True)
                if nb_inputs > 2
                else None
            ),
            "WS": (
                self.get_tensor_fragment(3, is_input=True)
                if nb_inputs > 3
                else None
            ),
            "Y": self.get_tensor_fragment(0, is_input=False),
        }
        self.register_tensors(tensors)


_QCONV_SPEC = ai.ImplSpec(
    [
        ai.IOSpec(ai.dtype.uint8),
        ai.IOSpec(ai.dtype.int8),
        ai.IOSpec(ai.dtype.float32),
    ],
    [ai.IOSpec(ai.dtype.float32)],
)


@ExportLibAcetone.register_metaop(
    ["QConv2D"],
    "Quantizer->Dequantizer->Conv2D",
    _QCONV_SPEC,
)
class QConv2d(_QConvBase):
    """Fused quantized Conv2D: uint8 input, int8 per-channel weights, float32 output."""

    conv_op_type = "Conv2D"
    forward_template = ROOT / "templates" / "kernel_forward" / "qconv2d_forward.jinja"


@ExportLibAcetone.register_metaop(
    ["PaddedQConv2D"],
    "Quantizer->Dequantizer->Pad->Conv2D",
    _QCONV_SPEC,
)
class PaddedQConv2d(QConv2d):
    """Padded fused quantized Conv2D."""


@ExportLibAcetone.register(
    "ConvTranspose2D",
    ai.ImplSpec(ai.IOSpec(ai.dtype.float32)),
)
class ConvTranspose2d(ExportNodeAcetone):
    """Float32 ConvTranspose2D exporter (NCHW)."""

    forward_template = (
        ROOT / "templates" / "kernel_forward" / "conv_transpose2d_forward.jinja"
    )
    include_list: ClassVar[list[str]] = ["stddef.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.attributes.update(
            _extract_conv_params(self.operator, "ConvTranspose2D")
        )
        nb_inputs = self.node.get_nb_inputs()
        tensors = {
            "X": self.get_tensor_fragment(0, is_input=True),
            "W": self.get_tensor_fragment(1, is_input=True),
            "B": (
                self.get_tensor_fragment(2, is_input=True)
                if nb_inputs > 2
                else None
            ),
            "Y": self.get_tensor_fragment(0, is_input=False),
        }
        self.register_tensors(tensors)


@ExportLibAcetone.register_metaop(
    ["PaddedConvTranspose2D", "PadConvTranspose2D"],
    "ConvTranspose2D->Pad",
    ai.ImplSpec(ai.IOSpec(ai.dtype.float32)),
)
class PaddedConvTranspose2d(ConvTranspose2d):
    """Padded float32 ConvTranspose2D exporter."""


_QCONV_TRANSPOSE_SPEC = ai.ImplSpec(
    [
        ai.IOSpec(ai.dtype.uint8),
        ai.IOSpec(ai.dtype.int8),
        ai.IOSpec(ai.dtype.float32),
    ],
    [ai.IOSpec(ai.dtype.float32)],
)


@ExportLibAcetone.register_metaop(
    ["QConvTranspose2D"],
    "Quantizer->Dequantizer->ConvTranspose2D",
    _QCONV_TRANSPOSE_SPEC,
)
class QConvTranspose2d(_QConvBase):
    """Fused quantized ConvTranspose2D: uint8 input, int8 weights, float32 output."""

    conv_op_type = "ConvTranspose2D"
    forward_template = (
        ROOT
        / "templates"
        / "kernel_forward"
        / "qconv_transpose2d_forward.jinja"
    )


@ExportLibAcetone.register_metaop(
    ["PaddedQConvTranspose2D"],
    "Quantizer->Dequantizer->ConvTranspose2D->Pad",
    _QCONV_TRANSPOSE_SPEC,
)
class PaddedQConvTranspose2d(QConvTranspose2d):
    """Padded fused quantized ConvTranspose2D."""


@ExportLibAcetone.register(
    "Split",
    ai.ImplSpec(ai.IOSpec(ai.dtype.any)),
)
class SplitCPP(ExportNodeAcetone):
    """Split node exporter."""

    forward_template = ROOT / "templates" / "kernel_forward" / "split_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        input_tensor = self.get_tensor_fragment(0, is_input=True)
        # Get axis for split
        axis = self.attributes["axis"]
        if axis < 0:
            axis = input_tensor.dimensions + axis
        # Get list of split sizes
        assert "split" in self.attributes
        split = self.attributes.get("split", [])
        # Collect output tensors
        output_tensors: list[TensorCodeFragment] = []
        split_ranges: list[tuple[int, int, int]] = []
        split_acc: int = 0
        for i in range(len(split)):
            output_tensors.append(self.get_tensor_fragment(i, is_input=False))
            assert output_tensors[i].shape[axis] == split[i]
            split_ranges.append((split_acc, split_acc + split[i]))
            split_acc += split[i]
        self.attributes["split_ranges"] = split_ranges
        # Convert 3D tensors [a_0 * ... * a_k-1, a_k, a_k+1 * ... a_n-1 ]
        p, q = 1, 1
        for i in input_tensor.shape[:axis]:
            p *= i
        for i in input_tensor.shape[axis + 1 :]:
            q *= i
        v = input_tensor.shape[axis] if len(input_tensor.shape) > 0 else 0
        input_tensor = input_tensor.replace(shape=(p, v, q))
        output_tensors = [
            t.replace(shape=(p, s, q))
            for t, s in zip(output_tensors, split, strict=True)
        ]
        # Map tensors onto Tensor Code Fragment
        tensors = {
            "A": input_tensor,
            "Y": output_tensors,
        }
        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "Concat",
    ai.ImplSpec(ai.IOSpec(ai.dtype.float32)),
)
class ConcatCPP(ExportNodeAcetone):
    """Concat node exporter."""

    forward_template = ROOT / "templates" / "kernel_forward" / "concat_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        output_tensor = self.get_tensor_fragment(0, is_input=False)
        # Get axis for concat
        axis = self.attributes["axis"]
        if axis < 0:
            axis = output_tensor.dimensions + axis
        # Collect input tensors
        input_tensors: list[TensorCodeFragment] = []
        nb_inputs = self.attributes.get("nb_inputs", len(self.operator.get_inputs()))
        concat_ranges: list[tuple[int, int, int]] = []
        concat_offset: int = 0
        for i in range(nb_inputs):
            input_tensors.append(self.get_tensor_fragment(i, is_input=True))
            a = input_tensors[-1].shape[axis]
            concat_ranges.append((concat_offset, concat_offset + a))
            concat_offset += a
        self.attributes["concat_ranges"] = concat_ranges
        # Convert 3D tensors [a_0 * ... * a_k-1, a_k, a_k+1 * ... a_n-1 ]
        p, q = 1, 1
        for i in output_tensor.shape[:axis]:
            p *= i
        for i in output_tensor.shape[axis + 1 :]:
            q *= i
        v = output_tensor.shape[axis] if len(output_tensor.shape) > 0 else 0
        output_tensor = output_tensor.replace(shape=(p, v, q))
        input_tensors = [t.replace(shape=(p, t.shape[axis], q)) for t in input_tensors]
        # Map tensors onto Tensor Code Fragment
        tensors = {
            "A": input_tensors,
            "Y": output_tensor,
        }
        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "Flatten",
    ai.ImplSpec(ai.IOSpec(ai.dtype.float32)),
)
class FlattenCPP(ExportNodeAcetone):
    """Flatten node exporter."""

    forward_template = ROOT / "templates" / "kernel_forward" / "flatten_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        axis = self.attributes["axis"]
        input_tensor = self.get_tensor_fragment(0, is_input=True)
        output_tensor = self.get_tensor_fragment(0, is_input=False)
        # Convert input/output to 2D tensors [a_0 * ... * a_k-1, a_k * a_k+1 * ... a_n-1 ]
        p, q = 1, 1
        for i in output_tensor.shape[:axis]:
            p *= i
        for i in output_tensor.shape[axis:]:
            q *= i
        # Map tensors onto Tensor Code Fragment
        tensors = {
            "A": input_tensor.replace(shape=(p, q)),
            "Y": output_tensor.replace(shape=(p, q)),
        }
        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "Transpose",
    ai.ImplSpec(ai.IOSpec(ai.dtype.float32)),
)
class TransposeCPP(ExportNodeAcetone):
    """Transpose node exporter."""

    forward_template = ROOT / "templates" / "kernel_forward" / "transpose_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        transpose_dims = self.attributes["output_dims_order"]
        input_tensor = self.get_tensor_fragment(0, is_input=True)
        output_tensor = self.get_tensor_fragment(0, is_input=False)
        assert list(sorted(transpose_dims)) == list(range(input_tensor.dimensions))
        # Map tensors onto Tensor Code Fragment
        tensors = {
            "A": input_tensor,
            "Y": output_tensor,
        }
        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "Reshape",
    ai.ImplSpec(ai.IOSpec(ai.dtype.any)),
)
class ReshapeCPP(ExportNodeAcetone):
    """Reshape node exporter."""

    forward_template = ROOT / "templates" / "kernel_forward" / "reshape_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        input_tensor = self.get_tensor_fragment(0, is_input=True)
        output_tensor = self.get_tensor_fragment(0, is_input=False)
        # Map tensors onto Tensor Code Fragment
        tensors = {
            "A": input_tensor,
            "Y": output_tensor,
        }
        self.register_tensors(tensors)


# -------------------- Merge Additional Operators --------------------


@ExportLibAcetone.register(
    "Where",
    ai.ImplSpec(
        [
            ai.IOSpec(ai.dtype.boolean),
            ai.IOSpec(ai.dtype.any),
            ai.IOSpec(ai.dtype.any),
        ],  # i: Liste des entrées
        [ai.IOSpec(ai.dtype.any)],  # o: Liste des sorties
    ),
)
class WhereCPP(ExportNodeAcetone):
    """Element-wise selection based on condition."""

    forward_template = ROOT / "templates" / "kernel_forward" / "where_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h", "stdbool.h"]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        tensors = {
            "C": self.get_tensor_fragment(0, is_input=True),
            "A": self.get_tensor_fragment(1, is_input=True),
            "B": self.get_tensor_fragment(2, is_input=True),
            "Y": self.get_tensor_fragment(0, is_input=False),
        }
        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "Abs",
    ai.ImplSpec(ai.IOSpec(ai.dtype.float32)),
)
class AbsCPP(ExportNodeAcetone):
    """Element-wise absolute value."""

    forward_template = ROOT / "templates" / "kernel_forward" / "abs_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        tensors = {
            "A": self.get_tensor_fragment(0, is_input=True),
            "Y": self.get_tensor_fragment(0, is_input=False),
        }
        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "Exp",
    ai.ImplSpec(ai.IOSpec(ai.dtype.float32)),
)
class ExpCPP(ExportNodeAcetone):
    """Element-wise exponential."""

    forward_template = ROOT / "templates" / "kernel_forward" / "exp_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h", "math.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        tensors = {
            "A": self.get_tensor_fragment(0, is_input=True),
            "Y": self.get_tensor_fragment(0, is_input=False),
        }
        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "LeakyReLU",
    ai.ImplSpec(ai.IOSpec(ai.dtype.float32)),
)
class LeakyReLUCPP(ExportNodeAcetone):
    """Element-wise Leaky ReLU."""

    forward_template = ROOT / "templates" / "kernel_forward" / "leakyrelu_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        node = args[0]
        op = node.get_operator()
        self.attributes["alpha"] = op.attr.negative_slope

        tensors = {
            "A": self.get_tensor_fragment(0, is_input=True),
            "Y": self.get_tensor_fragment(0, is_input=False),
        }
        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "Max",
    ai.ImplSpec(ai.IOSpec(ai.dtype.float32)),
)
class MaxCPP(ExportNodeAcetone):
    """Element-wise maximum between two tensors."""

    forward_template = ROOT / "templates" / "kernel_forward" / "max_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h"]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        tensors = {
            "A": self.get_tensor_fragment(0, is_input=True),
            "B": self.get_tensor_fragment(1, is_input=True),
            "Y": self.get_tensor_fragment(0, is_input=False),
        }
        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "Neg",
    ai.ImplSpec(ai.IOSpec(ai.dtype.float32)),
)
class NegCPP(ExportNodeAcetone):
    """Element-wise negation."""

    forward_template = ROOT / "templates" / "kernel_forward" / "neg_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h"]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        tensors = {
            "A": self.get_tensor_fragment(0, is_input=True),
            "Y": self.get_tensor_fragment(0, is_input=False),
        }
        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "Tanh",
    ai.ImplSpec(ai.IOSpec(ai.dtype.float32)),
)
class TanhCPP(ExportNodeAcetone):
    """Element-wise Tanh activation."""

    forward_template = ROOT / "templates" / "kernel_forward" / "tanh_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h", "math.h"]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        tensors = {
            "A": self.get_tensor_fragment(0, is_input=True),
            "Y": self.get_tensor_fragment(0, is_input=False),
        }
        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "Ln",
    ai.ImplSpec(ai.IOSpec(ai.dtype.float32)),
)
class LnCPP(ExportNodeAcetone):
    """Element-wise natural logarithm."""

    forward_template = ROOT / "templates" / "kernel_forward" / "ln_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h", "math.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        tensors = {
            "A": self.get_tensor_fragment(0, is_input=True),
            "Y": self.get_tensor_fragment(0, is_input=False),
        }
        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "Pad",
    ai.ImplSpec(ai.IOSpec(ai.dtype.float32)),
)
class PadCPP(ExportNodeAcetone):
    """Pad node exporter."""

    forward_template = ROOT / "templates" / "kernel_forward" / "pad_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h", "stdbool.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        input_tensor = self.get_tensor_fragment(0, is_input=True)
        output_tensor = self.get_tensor_fragment(0, is_input=False)

        # Pads attribute format (Aidge style):
        # [x1_begin, x2_begin,... x1_end, x2_end,...]
        pads = self.attributes.get("pads", [])

        ndim = input_tensor.dimensions
        if len(pads) == 2 * ndim:
            pads_begin = pads[:ndim]
            pads_end = pads[ndim:]
        else:
            pads_begin = [0] * ndim
            pads_end = [0] * ndim

        self.attributes["pads_begin"] = pads_begin
        self.attributes["pads_end"] = pads_end

        tensors = {
            "A": input_tensor,
            "Y": output_tensor,
        }

        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "Min",
    ai.ImplSpec(ai.IOSpec(ai.dtype.float32)),
)
class MinCPP(ExportNodeAcetone):
    """Element-wise minimum between two tensors."""

    forward_template = ROOT / "templates" / "kernel_forward" / "min_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h"]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        tensors = {
            "A": self.get_tensor_fragment(0, is_input=True),
            "B": self.get_tensor_fragment(1, is_input=True),
            "Y": self.get_tensor_fragment(0, is_input=False),
        }
        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "Clip",
    ai.ImplSpec(ai.IOSpec(ai.dtype.any)),
)
class ClipCPP(ExportNodeAcetone):
    """Element-wise clip of input A between B_min and B_max."""

    forward_template = ROOT / "templates" / "kernel_forward" / "clip_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        # L'opérateur Clip dans Aidge/ONNX a généralement 3 entrées :
        # 0: Input (A)
        # 1: Min (B_min) - optionnel dans certains cas, mais requis ici par la structure du template
        # 2: Max (B_max) - optionnel dans certains cas
        tensors = {
            "A": self.get_tensor_fragment(0, is_input=True),
            "B_min": self.get_tensor_fragment(1, is_input=True),
            "B_max": self.get_tensor_fragment(2, is_input=True),
            "Y": self.get_tensor_fragment(0, is_input=False),
        }

        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "Shape",
    ai.ImplSpec(ai.IOSpec(ai.dtype.any)),
)
class ShapeCPP(ExportNodeAcetone):
    """Shape node exporter.
    Returns the shape of the input tensor as a new tensor."""

    forward_template = ROOT / "templates" / "kernel_forward" / "shape_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        input_tensor = self.get_tensor_fragment(0, is_input=True)
        output_tensor = self.get_tensor_fragment(0, is_input=False)

        # FORCE le type de données du fragment de sortie en int64
        # AIDGE SEMBLE PAS GENERER LE int32 ou le float32 en sortie donc forcage temporaire
        output_tensor.dtype = ai.dtype.int64

        # Vérification optionnelle : la taille de la sortie doit correspondre
        # au nombre de dimensions de l'entrée.
        assert output_tensor.volume == len(input_tensor.shape)

        # Map tensors onto Tensor Code Fragment
        tensors = {
            "A": input_tensor,
            "Y": output_tensor,
        }
        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "Squeeze",
    ai.ImplSpec(ai.IOSpec(ai.dtype.any)),
)
class SqueezeCPP(ExportNodeAcetone):
    """Squeeze node exporter."""

    forward_template = ROOT / "templates" / "kernel_forward" / "squeeze_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        # Récupération standard des fragments
        input_tensor = self.get_tensor_fragment(0, is_input=True)
        output_tensor = self.get_tensor_fragment(0, is_input=False)

        # On enregistre simplement les tenseurs
        tensors = {
            "A": input_tensor,
            "Y": output_tensor,
        }
        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "Unsqueeze",
    ai.ImplSpec(ai.IOSpec(ai.dtype.any)),
)
class UnsqueezeCPP(ExportNodeAcetone):
    """Unsqueeze node exporter.
    Adds dimensions of size 1 to the input tensor shape."""

    forward_template = ROOT / "templates" / "kernel_forward" / "unsqueeze_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        input_tensor = self.get_tensor_fragment(0, is_input=True)
        output_tensor = self.get_tensor_fragment(0, is_input=False)

        # On enregistre les tenseurs pour le template
        tensors = {
            "A": input_tensor,
            "Y": output_tensor,
        }
        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "ReduceSum",
    ai.ImplSpec(ai.IOSpec(ai.dtype.any)),
)
class ReduceSumCPP(ExportNodeAcetone):
    """ReduceSum node exporter.
    Computes the sum of the input tensor's elements along provided axes."""

    forward_template = ROOT / "templates" / "kernel_forward" / "reducesum_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        input_tensor = self.get_tensor_fragment(0, is_input=True)
        output_tensor = self.get_tensor_fragment(0, is_input=False)

        tensors = {
            "A": input_tensor,
            "Y": output_tensor,
        }
        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "ReduceMean",
    ai.ImplSpec(ai.IOSpec(ai.dtype.any)),
)
class ReduceMeanCPP(ExportNodeAcetone):
    """ReduceMean node exporter."""

    forward_template = (
        ROOT / "templates" / "kernel_forward" / "reducemean_forward.jinja"
    )
    include_list: ClassVar[list[str]] = ["stddef.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        input_tensor = self.get_tensor_fragment(0, is_input=True)
        output_tensor = self.get_tensor_fragment(0, is_input=False)

        tensors = {
            "A": input_tensor,
            "Y": output_tensor,
        }
        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "Slice",
    ai.ImplSpec(ai.IOSpec(ai.dtype.any)),
)
class SliceCPP(ExportNodeAcetone):
    """Slice operator for extracting a sub-tensor."""

    forward_template = ROOT / "templates" / "kernel_forward" / "slice_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h", "stdint.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Collect operator information
        node = args[0]
        op = node.get_operator()
        a = self.get_tensor_fragment(0, is_input=True)
        y = self.get_tensor_fragment(0, is_input=False)
        assert a is not None
        # Extract axes, or set to default value (all axes)
        axes: list[int] = op.attr.axes
        axes = [i if i >= 0 else i + a.shape[i] for i in axes]
        if not axes:
            axes = list(range(a.dimensions))
        assert sorted(axes) == axes
        # Extract range parameters as to positive integers
        ranges = []
        for i, (s, e) in enumerate(zip(op.attr.starts, op.attr.ends)):
            r = a.shape[axes[i]]
            ranges.append((s if s >= 0 else s + r, e if e >= 0 else e + r))
        # Extract steps, or set to default value (all 1s)
        # TODO Steps may be negative
        steps = op.attr.steps
        if not steps:
            steps = [1 for _ in ranges]
        assert all(i >= 0 for i in steps)
        # Expand parameters to all input axes
        full_axes, full_ranges, full_steps = [], [], []
        for i in range(a.dimensions):
            full_axes.append(i)
            if i in axes:
                full_ranges.append(ranges[axes.index(i)])
                full_steps.append(steps[axes.index(i)])
            else:
                full_ranges.append((0, a.shape[i]))
                full_steps.append(1)
        # On extrait les listes de paramètres du Slice
        # On les injecte dans self.attributes pour Jinja
        self.attributes["starts"] = [s for s, _ in full_ranges]
        self.attributes["ends"] = [e for _, e in full_ranges]
        self.attributes["axes"] = full_axes
        self.attributes["steps"] = full_steps

        tensors = {"A": a, "Y": y}
        self.register_tensors(tensors)


@ExportLibAcetone.register_metaop(
    ["Softplus",], 
    "Softplus", 
    ai.ImplSpec(ai.IOSpec(ai.dtype.float32)),
)
class SoftplusCPP(ExportNodeAcetone):
    """Softplus activation operator: ln(1 + exp(x))."""

    forward_template = ROOT / "templates" / "kernel_forward" / "softplus_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h", "math.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        tensors = {
            "A": self.get_tensor_fragment(0, is_input=True),
            "Y": self.get_tensor_fragment(0, is_input=False),
        }
        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "TopK",
    ai.ImplSpec(ai.IOSpec(ai.dtype.any)),
)
class TopKCPP(ExportNodeAcetone):
    """TopK node exporter."""

    forward_template = ROOT / "templates" / "kernel_forward" / "topk_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h", "stdbool.h", "stdint.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        node = args[0]
        op = node.get_operator()

        # Récupération des attributs
        self.attributes["axis"] = op.attr.axis
        self.attributes["k"] = op.attr.k

        # Récupération des fragments
        input_tensor = self.get_tensor_fragment(0, is_input=True)
        out_values = self.get_tensor_fragment(0, is_input=False)  # Sortie 0: Valeurs
        out_indices = self.get_tensor_fragment(1, is_input=False)  # Sortie 1: Indices

        # FORCE le type de données du fragment des indices en int64 (comme ton exemple Shape)
        # Cela corrigera le type du pointeur en C et l'interprétation par Python
        out_indices.dtype = ai.dtype.int64

        tensors = {
            "A": input_tensor,
            "Y": [out_values, out_indices],
        }

        self.register_tensors(tensors)


@ExportLibAcetone.register_metaop(
    ["PaddedMaxPooling2D",], 
    "Pad->MaxPooling2D",
    ai.ImplSpec(
        [ai.IOSpec(ai.dtype.float32)],
        [
            ai.IOSpec(ai.dtype.float32),
            ai.IOSpec(ai.dtype.int64),
        ],
    ),
)
@ExportLibAcetone.register(
    "MaxPooling2D",
    ai.ImplSpec(
        [ai.IOSpec(ai.dtype.float32)],
        [
            ai.IOSpec(ai.dtype.float32),
            ai.IOSpec(ai.dtype.int64),
        ],
    ),
)
class MaxPooling2DCPP(ExportNodeAcetone):
    """MaxPooling2D node exporter for YOLO2026."""

    forward_template = (
        ROOT / "templates" / "kernel_forward" / "maxpooling2d_forward.jinja"
    )
    # Ajout de float.h pour FLT_MAX
    include_list: ClassVar[list[str]] = ["stddef.h", "stdint.h", "float.h", "math.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        node = args[0]
        op = node.get_operator()
        pool, pad = None, None

        match op.type():
            case "PaddedMaxPooling2D":
                graph: ai.GraphView = op.get_micro_graph()
                operators = [n.get_operator() for n in graph.get_nodes()]
                pool = next(i for i in operators if i.Type == "MaxPooling2D")
                pad = next(i for i in operators if i.Type == "Pad")
            case "MaxPooling2D":
                pool = op
                pad = op
            case _:
                raise ValueError(f"Unsupported operator {op.type()}")

        # Attributs standards Aidge
        self.attributes["kernel_size"] = pool.attr.kernel_dims
        self.attributes["strides"] = pool.attr.stride_dims
        self.attributes["dilations"] = getattr(pool.attr, "dilations", [1, 1])

        # 'pads' [top, left, bottom, right]
        # On extrait [top, left]
        pads = getattr(pad.attr, "pads", [0, 0, 0, 0])
        self.attributes["paddings"] = [pads[0], pads[1]]

        # Récupération des fragments de tenseurs
        input_tensor = self.get_tensor_fragment(0, is_input=True)

        out_values = self.get_tensor_fragment(0, is_input=False)  # Sortie 0: Valeurs

        match op.nb_outputs():
            case 2:
                out_values = self.get_tensor_fragment(
                    0, is_input=False
                )  # Sortie 0: Valeurs
                out_values.dtype = ai.dtype.float32
                out_indices = self.get_tensor_fragment(
                    1, is_input=False
                )  # Sortie 1: indices
                out_indices.dtype = ai.dtype.int64
            case 1:
                out_values = self.get_tensor_fragment(
                    0, is_input=False
                )  # Sortie 0: Valeurs
                out_values.dtype = ai.dtype.float32
                out_indices = False
            case _:
                raise ValueError(f"Unsupported operation count {op.nb_outputs()}")

        tensors = {
            "A": input_tensor,
            "Y": [out_values, out_indices],
        }

        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "Cast",
    ai.ImplSpec(ai.IOSpec(ai.dtype.any)),
)
class CastCPP(ExportNodeAcetone):
    """Cast node exporter.
    Copies input to output, potentially with type conversion."""

    # Utilise un template simple de copie ou un template spécifique si tu en as un
    forward_template = ROOT / "templates" / "kernel_forward" / "cast_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h", "stdint.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        node = args[0]
        op = node.get_operator()
        target_dtype = op.attr.target_type
        input_tensor = self.get_tensor_fragment(0, is_input=True)
        output_tensor = self.get_tensor_fragment(0, is_input=False)

        output_tensor.dtype = target_dtype

        # Le Cast a 1 entrée et 1 sortie
        output_tensor.dtype = target_dtype

        tensors = {
            "A": input_tensor,
            "Y": output_tensor,
        }

        self.register_tensors(tensors)

@ExportLibAcetone.register(
    "Round",
    ai.ImplSpec(ai.IOSpec(ai.dtype.float32)),
)
class RoundCPP(ExportNodeAcetone):
    """Round node exporter."""

    forward_template = ROOT / "templates" / "kernel_forward" / "round_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h", "math.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        tensors = {
            "A": self.get_tensor_fragment(0, is_input=True),
            "Y": self.get_tensor_fragment(0, is_input=False),
        }
        assert tensors["A"].volume == tensors["Y"].volume
        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "Resize",
    ai.ImplSpec(
        [  # Input specifications
            ai.IOSpec(ai.dtype.any_1, ai.dformat.nchw),
            ai.IOSpec(ai.dtype.any, ai.dformat.any),
            ai.IOSpec(ai.dtype.float32, ai.dformat.nchw),
            ai.IOSpec(ai.dtype.any_2, ai.dformat.any_2),
        ],
        [ai.IOSpec(ai.dtype.any_1, ai.dformat.nchw)],  # Output specifications
        [
            # ai.mandatory_attrs(
            #     ai.DynamicAttributes(
            #         {"interpolation_mode": ai.Interpolation.Mode.ROUND_PREFER_FLOOR}
            #     )
            # )
        ],
    ),
)
@ExportLibAcetone.register(
    "Resize",
    ai.ImplSpec(
        [  # Input specifications
            ai.IOSpec(ai.dtype.any_1, ai.dformat.nchw),
            ai.IOSpec(ai.dtype.int32, ai.dformat.any),
            ai.IOSpec(ai.dtype.any, ai.dformat.any),
        ],
        [ai.IOSpec(ai.dtype.any_1, ai.dformat.nchw)],  # Output specifications
        [
            # FIXME Once this is documented for multiple possible values
            # ai.mandatory_attrs(
            #     ai.DynamicAttributes(
            #         {"interpolation_mode": ai.Interpolation.Mode.ROUND_PREFER_FLOOR}
            #     )
            # )
        ],
    ),
)
class ResizeCPP(ExportNodeAcetone):
    """Resize node exporter."""

    forward_template = ROOT / "templates" / "kernel_forward" / "resize_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        input_tensor = self.get_tensor_fragment(0, is_input=True)
        output_tensor = self.get_tensor_fragment(0, is_input=False)

        # Optional attributes (depending on ONNX / AIDGE config)
        # Anything to do with: roi = self.get_tensor_fragment(1, is_input=True)
        scales = self.get_tensor_fragment(2, is_input=True)
        sizes = self.get_tensor_fragment(3, is_input=True)

        # Store attributes for Jinja
        if scales is not None:
            self.attributes["scales"] = scales
        else:
            self.attributes["scales"] = [None, None]
        if sizes is not None:
            self.attributes["sizes"] = sizes

        # Basic sanity checks (optional but recommended)
        assert (
            input_tensor.dimensions == output_tensor.dimensions
        ), "Resize expects same number of dimensions (e.g. NCHW)"

        # Map tensors onto Tensor Code Fragment
        tensors = {
            "A": input_tensor,
            "Y": output_tensor,
        }

        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "ReduceMax",
    ai.ImplSpec(ai.IOSpec(ai.dtype.float32)),
)
class ReduceMaxCPP(ExportNodeAcetone):
    """ReduceMax node exporter."""

    forward_template = ROOT / "templates" / "kernel_forward" / "reducemax_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h", "float.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Map tensors onto Tensor Code Fragment
        tensors = {
            "A": self.get_tensor_fragment(0, is_input=True),
            "Y": self.get_tensor_fragment(0, is_input=False),
        }
        self.register_tensors(tensors)


def _producer_scalar(operator, name_substring: str, default: float = 0.0) -> float:
    """Read a scalar Producer value from a meta-operator micro-graph."""
    wanted = name_substring.lower()
    for node in _micro_nodes(operator):
        if node.type() != "Producer":
            continue
        if wanted not in node.name().lower():
            continue
        try:
            values = np.asarray(
                node.get_operator().get_output(0)
            ).reshape(-1)
        except Exception:
            continue
        if values.size:
            return float(values[0])
    return default


@ExportLibAcetone.register_metaop(
    "Quantizer",
    "Producer-1>Add#<-(Mul|BitShift#)<1-Producer; Add#->Clip#->Cast; (Clip#<*-Producer)*; BitShift#<-(Mul<1-Producer)?",
    ai.ImplSpec(
        [ai.IOSpec(ai.dtype.float32)],
        [ai.IOSpec(ai.dtype.any)],
    ),
)
class QuantizerCPP(ExportNodeAcetone):
    """Quantizer exporter (float32 -> uint8/int8)."""

    forward_template = ROOT / "templates" / "kernel_forward" / "quantizer_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h", "stdint.h", "math.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.attributes["quant_scale"] = _producer_scalar(
            self.operator, "ScalingFactor", 1.0
        )
        self.attributes["zero_point"] = _producer_scalar(self.operator, "ZeroPoint", 0.0)
        self.attributes["clip_min"] = _producer_scalar(
            self.operator, "ClipQuantMin", 0.0
        )
        self.attributes["clip_max"] = _producer_scalar(
            self.operator, "ClipQuantMax", 255.0
        )
        tensors = {
            "A": self.get_tensor_fragment(0, is_input=True),
            "Y": self.get_tensor_fragment(0, is_input=False),
        }
        self.register_tensors(tensors)


@ExportLibAcetone.register_metaop(
    "Dequantizer",
    "Cast->Sub#->Mul#; Sub#<1-Producer; Mul#<1-Producer",
    ai.ImplSpec(
        [ai.IOSpec(ai.dtype.any)],
        [ai.IOSpec(ai.dtype.float32)],
    ),
)
class DequantizerCPP(ExportNodeAcetone):
    """Dequantizer exporter (uint8/int8 -> float32)."""

    forward_template = (
        ROOT / "templates" / "kernel_forward" / "dequantizer_forward.jinja"
    )
    include_list: ClassVar[list[str]] = ["stddef.h", "stdint.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.attributes["dequant_scale"] = _producer_scalar(
            self.operator, "ScalingFactor", 1.0
        )
        self.attributes["zero_point"] = _producer_scalar(self.operator, "ZeroPoint", 0.0)
        tensors = {
            "A": self.get_tensor_fragment(0, is_input=True),
            "Y": self.get_tensor_fragment(0, is_input=False),
        }
        self.register_tensors(tensors)


@ExportLibAcetone.register(
    "Gather",
    ai.ImplSpec(ai.IOSpec(ai.dtype.any)),
)
class GatherCPP(ExportNodeAcetone):
    """Gather node exporter."""

    forward_template = ROOT / "templates" / "kernel_forward" / "gather_forward.jinja"
    include_list: ClassVar[list[str]] = ["stddef.h", "stdint.h"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        # Récupération des fragments de tenseurs
        # Input 0: Data (A), Input 1: Indices (I)
        input_data = self.get_tensor_fragment(0, is_input=True)
        indices = self.get_tensor_fragment(1, is_input=True)
        output_tensor = self.get_tensor_fragment(0, is_input=False)

        # Gestion de l'attribut axis (défaut à 0 selon ONNX)
        axis = self.attributes.get("axis", 0)
        if axis < 0:
            axis = input_data.dimensions + axis

        # Mise à jour de l'attribut pour qu'il soit disponible dans le Jinja
        self.attributes["axis"] = axis

        # Map tensors onto Tensor Code Fragment
        tensors = {
            "A": input_data,
            "I": indices,
            "Y": output_tensor,
        }

        self.register_tensors(tensors)
