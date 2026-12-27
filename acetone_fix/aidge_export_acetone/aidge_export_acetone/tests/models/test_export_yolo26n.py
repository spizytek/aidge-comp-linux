from aidge_export_acetone.export_registry import ExportLibAcetone
from pathlib import Path
from contextlib import chdir

import aidge_core
import aidge_onnx
import numpy as np

import aidge_core as ai
import aidge_benchmark as ab


def _has_node_implementation(node: ai.Node) -> bool:
    has_implementation: bool = True
    export_lib = ExportLibAcetone(node.get_operator())

    try:
        node.get_operator().set_backend(export_lib._name)
    except RuntimeError:
        has_implementation = False
    return has_implementation


# TODO Implement as strategy with random inputs (fix shape, and input range)
def test_export_yolo26n() -> None:
    """Test YOLO26n export to C."""
    # Load and configure YOLO26n model from ONNX file
    model = aidge_onnx.load_onnx(
        # "models/yolo26n/yolo26n.onnx",
        str(Path(__file__).parents[3] / "models" / "yolo26n" / "yolo26n-cls.onnx"),
    )
    model.set_backend("cpu")
    model.set_datatype(aidge_core.dtype.float32)
    forwarded = model.forward_dims(
        #        [
        #            [1, 3, 640, 640],
        #        ],
        allow_data_dependency=True,
    )
    # assert forwarded

    operator_implemented: dict[str, bool] = {}
    operator_backends: dict[str, str] = {}
    for node in model.get_nodes():
        op = node.get_operator().type()
        i = _has_node_implementation(node)
        operator_backends[op] = node.get_operator().backend()
        operator_implemented[op] = operator_implemented.get(op, True) and i

    for op, is_implemented in sorted(operator_implemented.items()):
        print("*" if is_implemented else " ", op, f"(backend: {operator_backends[op]})")

    # Generate random input
    shape = (1, 3, 640, 640)
    n = np.random.default_rng(0).random(shape, dtype=np.float32)
    t = ab.NamedTensor(name="images", array=n)
    # Generate and run model code to collect output
    output = Path("yolo26n_test")
    output.mkdir(parents=True, exist_ok=True)
    # run_exporter_comparison(model, (t,), output_directory=output)

    with chdir(output):
        reference_output = ab.compute_output(
            # "aidge_backend_cpu",
            "aidge_export_acetone",
            model,
            [
                t,
            ],
        )
        # exporter_output = ab.compute_output(exporter, model, tensors)


if __name__ == "__main__":
    test_export_yolo26n()
