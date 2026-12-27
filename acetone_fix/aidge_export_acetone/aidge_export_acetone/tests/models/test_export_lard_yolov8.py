import contextlib
import cv2
import pytest
import shutil
import urllib.request

from aidge_export_acetone import ExportLibAcetone
from pathlib import Path
from ultralytics import YOLO

import aidge_benchmark as ab
import aidge_core
import aidge_backend_cpu
import aidge_onnx
import aidge_export_acetone
import numpy as np

# Get the fixture cache path
import aidge_export_acetone.tests.fixtures as fx
from aidge_export_acetone.tests.utils import run_exporter_comparison

if fx.__file__ is None:
    raise FileNotFoundError()
LARD_ROOT: Path = Path(fx.__file__).parent / "lard"

LARD_FIXTURES = {
    # DATA
    "runway": "https://raw.githubusercontent.com/deel-ai/LARD/refs/heads/LARD_V2/docs/assets/Mosaic_lard_V1.png",
    # MODELS
    "yolov8": "https://github.com/deel-ai-papers/Yolo_models_LARD_V2/raw/refs/heads/main/yolo_v8_models/yolov8detect_IN_ODD_best.pt",
}


def _get_or_fetch_fixture(name: str, filename: str) -> Path:
    """Retrieve to the fixture identified by `name` from the cache, or online."""
    if name not in LARD_FIXTURES:
        raise FileNotFoundError(name)
    LARD_ROOT.mkdir(parents=True, exist_ok=True)
    # Download the model if missing
    fixture = LARD_ROOT / filename
    if not fixture.exists():
        with urllib.request.urlopen(LARD_FIXTURES[name]) as response:
            with fixture.open("wb") as f:
                shutil.copyfileobj(response, f)
    return fixture


def _compare_aidge_acetone_per_layer(
    aidge_output_log: Path,
    acetone_output_log: Path,
    *,
    fail_early: bool = True,
    skip: int = 0,
):
    """Compare the AIDGE and ACETONE outputs layer per layer.

    - aidge_output_log: Path to model AIDGE output logs (see GraphView.log_outputs())
    - acetone_output_log: Path to model ACETONE output logs (see dev_mode)
    """
    import json

    # Collect reference tensor values per node
    reference_tensors: dict[str, dict[int, np.ndarray]] = {}
    for f in aidge_output_log.rglob("*/output_*.log"):
        i = int(f.stem.rsplit("_", 1)[-1])
        node = f.parent.name.split("[")[0]
        reference_tensors.setdefault(node, {})
        with f.open() as tf:
            reference_tensors[node][i] = np.array(json.load(tf)).flatten("C")
    # Collect output tensor values per node
    output_tensors: dict[str, dict[int, np.ndarray]] = {}
    output_indices: dict[int, str] = {}
    for tensor_path in acetone_output_log.iterdir():
        if tensor_path.suffix == ".txt":
            i = int(tensor_path.stem.rsplit("_", 1)[-1])
            n, node, _ = tensor_path.stem.split("-", 2)
            output_tensors.setdefault(node, {})
            with tensor_path.open() as tfile:
                values = [float(t.rsplit("=", 1)[-1].strip()) for t in tfile]
                output_tensors[node][i] = np.array(values)
                output_indices[int(n)] = node
    # Compare output and reference values
    for n in sorted(output_indices):
        if n < skip:
            continue
        node = output_indices[n]
        assert node in reference_tensors
        for i in output_tensors[node]:
            reference_values = reference_tensors[node][i]
            output_values = output_tensors[node][i]
            try:
                np.testing.assert_allclose(
                    output_values,
                    reference_values,
                    err_msg=f"[Node #{n}] Not all close in {node}'s output {i}",
                    verbose=True,
                    rtol=1e-2,
                )
            except AssertionError as a:
                if fail_early:
                    raise a
                else:
                    print(a)
                # TODO Make me more verbose ?


def _plot_lard_yolov8_output(
    output: np.ndarray,
    img_path: Path,
    res_path: Path,
):
    boxes, scores = output[:, :4], output[:, 4]
    print("Scores:", scores)
    print(f"\t[{min(scores)}, {max(scores)}]")
    # filter by confidence threshold
    mask = scores > 0.80
    boxes, scores = boxes[mask], scores[mask]
    # convert coordinates to [x_center, y_center, width, height]
    xyxy = np.zeros_like(boxes)
    xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2  # x1
    xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2  # y1
    xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2  # x2
    xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2  # y2
    # open image
    img = cv2.imread(img_path)
    img_rgb = cv2.resize(img, (640, 640))
    # plot
    for box, score in zip(xyxy, scores):
        x1, y1, x2, y2 = box.astype(int)
        # print("Box corners:", xyxyn, "%", xyxy, "pixels")
        print(
            f"Corners (({x1}, {y1}), ({x2}, {y2}))",
            f"Confidence={str(round(score, 2))}",
        )
        cv2.rectangle(img_rgb, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            img_rgb,
            f"runway {score:.2f}",
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
        )
    cv2.imwrite(res_path, img_rgb)


@pytest.fixture
def yolov8_model() -> Path:
    """Retrieve the LARD YOLOv8 model."""
    LARD_ROOT.mkdir(parents=True, exist_ok=True)
    model_pt = _get_or_fetch_fixture("yolov8", "yolov8.pt")
    model_onnx = model_pt.with_suffix(".onnx")
    if not model_onnx.exists():
        # Convert model to ONNX
        yolo_model = YOLO(model_pt)
        yolo_model.eval()
        yolo_model.export(
            format="onnx",
            opset=20,  # ONNX opset
            imgsz=640,  # image size
            device="cpu",  # target device
            dynamic=False,  # dynamic dimensions
            simplify=True,  # simplify the graph using onnxslim
        )
    return model_onnx


@pytest.fixture
def lard_runway() -> tuple[Path, np.ndarray]:
    """Retrieve the LARD runway input image."""
    img_path = _get_or_fetch_fixture("runway", "runway.png")
    img = cv2.imread(img_path)
    img_resized = cv2.resize(img, (640, 640))
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_norm = img_rgb.astype(np.float32) / 255.0
    img_input = np.transpose(img_norm, (2, 0, 1))[None]
    return img_path, img_input


def test_lard_yolov8_aidge(
    yolov8_model: Path,
    lard_runway: tuple[Path, np.ndarray],
) -> None:
    """Test AIDGE inference on CPU backend for the LARD yolov8 runway detection."""
    # Get input tensor
    img_path, img_input = lard_runway
    assert img_input.shape == (1, 3, 640, 640)
    img_tensor = aidge_core.Tensor(img_input)
    # Load and check model compatibility
    aidge_model = aidge_onnx.load_onnx(str(yolov8_model))
    aidge_model.set_backend("cpu")
    aidge_model.set_datatype(aidge_core.dtype.float32)
    aidge_model.forward_dims(dims=[(1, 3, 640, 640)], allow_data_dependency=True)
    scheduler = aidge_core.SequentialScheduler(aidge_model)
    scheduler.generate_scheduling()
    scheduler.forward(forward_dims=True, data=[img_tensor])
    # Collect inference output
    aidge_model.log_outputs("export_aidge")
    outs = list(aidge_model.get_output_nodes())
    output_node = outs[0]
    output_aidge = output_node.get_operator().get_output(0)
    output_np = np.array(output_aidge)
    output_np = output_np.squeeze(0)  # (5, 8400)
    output_np = output_np.transpose(1, 0)  # (8400, 5)
    print(output_np.shape)
    _plot_lard_yolov8_output(
        output_np,
        img_path,
        Path("runway_aidge.png"),
    )


def test_lard_yolov8_ort(
    yolov8_model: Path,
    lard_runway: tuple[Path, np.ndarray],
) -> None:
    """Test AIDGE inference on CPU backend for the LARD yolov8 runway detection."""
    import onnx
    import onnxruntime as ort
    from onnx import helper

    # Get input tensor
    img_path, img_input = lard_runway
    assert img_input.shape == (1, 3, 640, 640)
    img_tensor = aidge_core.Tensor(img_input)
    # load model in onnxrt with an additional output
    conv_output = helper.make_tensor_value_info(
        name="/model.0/conv/Conv_output_0",  # This should be exactly equal to your intermediate tensor name in the ONNX graph
        elem_type=onnx.TensorProto.FLOAT,
        shape=[1, 16, 320, 320],
    )
    model = onnx.load(str(yolov8_model))
    print([n.name for n in model.graph.node])
    model.graph.output.append(conv_output)
    onnx.save(model, "/tmp/myyolo-model.onnx")
    session = ort.InferenceSession("/tmp/myyolo-model.onnx")
    # inference
    outputs = session.run(None, {"images": img_input})
    # get results
    output = outputs[0]
    output = output.squeeze(0)  # (5, 8400)
    output = output.transpose(1, 0)  # (8400, 5)
    _plot_lard_yolov8_output(
        output,
        img_path,
        Path("runway_ort.png"),
    )


def test_lard_yolov8_acetone(
    yolov8_model: Path,
    lard_runway: tuple[Path, np.ndarray],
) -> None:
    """Test ACETONE export for the LARD yolov8 runway detection."""
    img_path, img_input = lard_runway
    img_named_tensor = ab.NamedTensor(name="t", array=img_input)
    assert img_input.shape == (1, 3, 640, 640)
    # Load and configure model
    model = aidge_onnx.load_onnx(str(yolov8_model))
    model.compile(
        backend="cpu",
        datatype=aidge_core.dtype.float32,
        dims=(img_input.shape,),
    )
    # Prepare the model for the backend
    model.set_backend(ExportLibAcetone._name)
    ExportLibAcetone.check_coverage(model)
    ExportLibAcetone.check_implementation_coverage(model)
    # aidge_core.adapt_to_backend(model)
    # aidge_core.adapt_fc_params_format(model)
    model.forward_dims(
        allow_data_dependency=True,
        dims=[
            img_input.shape,
        ],
    )
    # Export model
    output_path = Path() / "export_acetone" / "lard_yolov8_test"
    output_path.mkdir(parents=True, exist_ok=True)
    with contextlib.chdir(output_path):
        reference_output = ab.compute_output(
            "aidge_export_acetone",
            model,
            [
                img_named_tensor,
            ],
        )
        output_np = np.array(reference_output[0])
        output_np = output_np.squeeze(0)  # (5, 8400)
        output_np = output_np.transpose(1, 0)  # (8400, 5)
        print(output_np.shape)
        _plot_lard_yolov8_output(
            output_np,
            img_path,
            Path("runway_acetone.png"),
        )


def _lard_yolov8_compare_per_layer():
    _compare_aidge_acetone_per_layer(
        Path("export_aidge"),
        Path("export_acetone") / "lard_yolov8_test",
        fail_early=False,
    )
