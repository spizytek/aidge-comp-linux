"""End-to-end fp16 ACETONE export validation on the factorized-prior encoder.

Unlike ``test_acetone.py`` (which exports the model in float32), this script
prepares a genuine float16 ONNX graph (float16 weights, constants, inputs and
outputs, no weight Casts), constant-folds it with the CPU backend in float16,
exports it through ACETONE, compiles and runs the generated C, and compares
against ONNX Runtime's fp16 execution. Optional ``--all-tiles`` evaluates all
1248 test tiles and reports decoded PSNR/SSIM.

Set ``AIDGE_FP16_OPS_LIB=/path/to/lib_aidge_fp16_ops.so`` if the installed CPU
backend has not been rebuilt with the float16 kernel registrations.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

import aidge_backend_cpu  # noqa: F401
import aidge_core
import aidge_export_acetone
import aidge_onnx

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "Model"
DATA_DIR = ROOT / "DataSet"
DEFAULT_OUTPUT_DIR = ROOT / "output_acetone_fp16"
MODEL_PATH = MODEL_DIR / "fp16" / "enc_fp16w.onnx"
DECODER_PATH = MODEL_DIR / "bmshj2018_q8_decoder.onnx"
INPUT_SHAPE = (1, 3, 64, 64)


def _load_fp16_plugin() -> None:
    lib = os.environ.get("AIDGE_FP16_OPS_LIB")
    if lib and Path(lib).is_file():
        ctypes.CDLL(lib)
        return
    # Fall back to the validation workspace copy if the installed backend wheel
    # has not been rebuilt with the float16 registrations.
    candidates = [
        Path.home() / "AIDGEHP" / "lib_aidge_fp16_ops.so",
        ROOT.parent / "AIDGEHP" / "lib_aidge_fp16_ops.so",
    ]
    for candidate in candidates:
        if candidate.is_file():
            ctypes.CDLL(str(candidate))
            return


def prepare_full_fp16_model(model_path: Path, output_path: Path) -> Path:
    """Remove weight Cast(fp16->fp32) nodes and make the graph fully float16."""
    model = onnx.load(str(model_path))
    graph = model.graph
    init_names = {init.name for init in graph.initializer}
    rename: dict[str, str] = {}

    kept_nodes = []
    for node in graph.node:
        if (
            node.op_type == "Cast"
            and len(node.input) == 1
            and node.input[0] in init_names
        ):
            rename[node.output[0]] = node.input[0]
            continue
        kept_nodes.append(node)
    del graph.node[:]
    graph.node.extend(kept_nodes)

    for node in graph.node:
        for index, name in enumerate(node.input):
            if name in rename:
                node.input[index] = rename[name]
        if node.op_type == "Constant":
            for attribute in node.attribute:
                if attribute.name == "value":
                    value = numpy_helper.to_array(attribute.t).astype(np.float16)
                    attribute.t.CopyFrom(
                        numpy_helper.from_array(value, name=attribute.t.name)
                    )

    for value_info in list(graph.input) + list(graph.output):
        value_info.type.tensor_type.elem_type = TensorProto.FLOAT16
    del graph.value_info[:]

    used = {name for node in graph.node for name in node.input}
    initializers = [init for init in graph.initializer if init.name in used]
    del graph.initializer[:]
    graph.initializer.extend(initializers)

    onnx.checker.check_model(model)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(output_path))
    return output_path


def export_fp16_model(
    static_model_path: Path,
    input_tensor: aidge_core.Tensor,
    export_dir: Path,
    input_shape: tuple[int, ...],
) -> aidge_core.GraphView:
    model = aidge_onnx.load_onnx(str(static_model_path))
    aidge_core.remove_identity(model)
    model.set_backend("cpu")
    model.set_datatype(aidge_core.dtype.float16)
    model.forward_dims(dims=[list(input_shape)], allow_data_dependency=True)
    aidge_core.constant_folding(model, constant_shape=True)
    model.compile(
        backend=aidge_export_acetone.ExportLibAcetone._name,
        datatype=aidge_core.dtype.float16,
        dims=[list(input_shape)],
    )
    scheduler = aidge_core.SequentialScheduler(model)
    scheduler.generate_scheduling()

    if export_dir.is_dir():
        shutil.rmtree(export_dir)
    export_dir.mkdir(parents=True)
    aidge_export_acetone.export.scheduler_export(
        scheduler,
        str(export_dir),
        aidge_export_acetone.ExportLibAcetone,
        memory_manager=aidge_core.mem_info.compute_default_mem_info,
    )
    aidge_export_acetone.export.generate_main_display_output(
        str(export_dir), model, [input_tensor]
    )
    return model


def make_tensor(array: np.ndarray) -> aidge_core.Tensor:
    tensor = aidge_core.Tensor(array)
    tensor.to_backend("cpu")
    tensor.set_data_format(aidge_core.dformat.nchw)
    tensor.to_dtype(aidge_core.dtype.float16)
    return tensor


def build_and_run(export_dir: Path, jobs: int) -> np.ndarray:
    build = subprocess.run(
        ["make", f"-j{jobs}", "build"],
        cwd=export_dir,
        capture_output=True,
        text=True,
    )
    if build.returncode != 0:
        sys.stderr.write(build.stdout + build.stderr)
        raise RuntimeError("Compilation of generated C failed")
    run = subprocess.run(
        [str(export_dir / "bin" / "run_export")],
        cwd=export_dir,
        capture_output=True,
        text=True,
        check=True,
    )
    return np.array(run.stdout.split(), dtype=np.float32)


def load_image(path: Path) -> tuple[np.ndarray, np.ndarray]:
    image = Image.open(path).convert("RGB").resize((INPUT_SHAPE[3], INPUT_SHAPE[2]))
    x32 = np.asarray(image, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    return x32, x32.astype(np.float16)


def decode_metrics(x32: np.ndarray, latents: np.ndarray, session=None) -> dict:
    from skimage.metrics import structural_similarity as ssim

    if session is None:
        session = ort.InferenceSession(
            str(DECODER_PATH), providers=["CPUExecutionProvider"]
        )
    q = np.round(latents.astype(np.float32)).reshape(1, 320, 4, 4)
    y = session.run(None, {session.get_inputs()[0].name: q})[0][0]
    y = np.clip(y, 0.0, 1.0)
    mse = float(np.mean((x32[0] - y) ** 2))
    return {
        "psnr": float(10.0 * np.log10(1.0 / mse)) if mse > 0 else float("inf"),
        "ssim": float(
            ssim(
                x32[0].transpose(1, 2, 0),
                y.transpose(1, 2, 0),
                channel_axis=2,
                data_range=1.0,
            )
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--all-tiles", action="store_true")
    args = parser.parse_args()

    _load_fp16_plugin()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = out_dir / "model"
    export_dir = out_dir / "export"

    ort.set_default_logger_severity(3)

    full_fp16 = prepare_full_fp16_model(
        MODEL_PATH, model_dir / "enc_fp16full.onnx"
    )
    image_path = sorted((DATA_DIR / "test").glob("*.png"))[0]
    x32, x16 = load_image(image_path)
    export_fp16_model(full_fp16, make_tensor(x16), export_dir, INPUT_SHAPE)

    c_output = build_and_run(export_dir, args.jobs)
    enc = ort.InferenceSession(
        str(full_fp16), providers=["CPUExecutionProvider"]
    )
    ref = enc.run(None, {enc.get_inputs()[0].name: x16})[0].reshape(-1)
    c32 = c_output.astype(np.float32)
    r32 = ref.astype(np.float32)
    err = np.abs(c32 - r32)
    scale = max(float(np.abs(r32).max()), 1e-12)
    max_abs = float(err.max())
    max_rel = max_abs / scale
    assert np.allclose(c32, r32, rtol=1e-2, atol=1e-2), (
        max_abs,
        max_rel,
    )

    # Verify generated parameter payload size and types.
    param_files = sorted((export_dir / "dnn/include/parameters").glob("*.h"))
    total_elements = 0
    for header in param_files:
        text = header.read_text()
        assert "static const fp16_t" in text
        assert "half_float" not in text
        start = text.index("[") + 1
        end = text.index("]", start)
        total_elements += int(text[start:end])
    weight_bytes = total_elements * 2
    forward_c = (export_dir / "dnn/src/forward.c").read_text()
    assert "half_float" not in forward_c

    single = decode_metrics(x32, c32)
    summary = {
        "model": str(MODEL_PATH),
        "image": str(image_path),
        "outputs": int(c_output.size),
        "max_abs_error": max_abs,
        "max_error_over_max_ref": max_rel,
        "allclose_rtol_atol_1e-2": True,
        "parameter_elements": total_elements,
        "parameter_bytes": weight_bytes,
        "parameter_mb": weight_bytes / 1e6,
        "single_tile": {
            "c_psnr": single["psnr"],
            "c_ssim": single["ssim"],
            "ort_fp16_psnr": decode_metrics(x32, r32)["psnr"],
            "ort_fp16_ssim": decode_metrics(x32, r32)["ssim"],
        },
    }

    if args.all_tiles:
        dec = ort.InferenceSession(
            str(DECODER_PATH), providers=["CPUExecutionProvider"]
        )
        lib_path = out_dir / "libfp16_model.so"
        subprocess.run(
            [
                "gcc",
                "-O2",
                "-shared",
                "-fPIC",
                "-I",
                str(export_dir / "dnn"),
                "-I",
                str(export_dir / "dnn/include"),
                str(export_dir / "dnn/src/forward.c"),
                "-o",
                str(lib_path),
                "-lm",
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(lib_path))
        model_forward = lib.model_forward
        model_forward.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        psnr_c, ssim_c, psnr_o, ssim_o = [], [], [], []
        lat_errs, lat_rels = [], []
        for path in sorted((DATA_DIR / "test").glob("*.png")):
            x32_i, x16_i = load_image(path)
            x16_i = np.ascontiguousarray(x16_i)
            out_ptr = ctypes.c_void_p()
            model_forward(
                x16_i.ctypes.data_as(ctypes.c_void_p), ctypes.byref(out_ptr)
            )
            c_i = (
                np.ctypeslib.as_array(
                    (ctypes.c_uint16 * 5120).from_address(out_ptr.value)
                )
                .copy()
                .view(np.float16)
                .astype(np.float32)
            )
            o_i = enc.run(None, {enc.get_inputs()[0].name: x16_i})[0].reshape(-1).astype(np.float32)
            d = np.abs(c_i - o_i)
            lat_errs.append(float(d.max()))
            lat_rels.append(float(d.max() / max(float(np.abs(o_i).max()), 1e-12)))
            mc = decode_metrics(x32_i, c_i, dec)
            mo = decode_metrics(x32_i, o_i, dec)
            psnr_c.append(mc["psnr"]); ssim_c.append(mc["ssim"])
            psnr_o.append(mo["psnr"]); ssim_o.append(mo["ssim"])
        summary["all_tiles"] = {
            "n_tiles": len(psnr_c),
            "c_psnr_mean": float(np.mean(psnr_c)),
            "c_ssim_mean": float(np.mean(ssim_c)),
            "ort_fp16_psnr_mean": float(np.mean(psnr_o)),
            "ort_fp16_ssim_mean": float(np.mean(ssim_o)),
            "latent_max_abs_max": float(np.max(lat_errs)),
            "latent_max_rel_max": float(np.max(lat_rels)),
        }

    (out_dir / "results.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("Success: fp16 ACETONE export matches ONNX Runtime.")


if __name__ == "__main__":
    main()
