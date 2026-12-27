#!/usr/bin/env python3
"""Export folded GDN64 ONNX with ACETONE, build C, and compare with ONNX Runtime."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

FIX_DIR = Path(__file__).resolve().parent
ACETONE_SRC = FIX_DIR / "aidge_export_acetone"
if ACETONE_SRC.is_dir():
    sys.path.insert(0, str(ACETONE_SRC))

import aidge_backend_cpu  # noqa: F401
import aidge_core as ai
import aidge_export_acetone
import aidge_onnx

ROOT = FIX_DIR.parent
DEFAULT_MODEL = FIX_DIR / "folded" / "g_a_analysis_folded.onnx"
DEFAULT_IMAGE = ROOT / "DataSet" / "test" / "0300724_000.png"
DEFAULT_OUT = FIX_DIR / "folded_export"
INPUT_SHAPE = (1, 3, 64, 64)


def load_image(path: Path) -> tuple[np.ndarray, ai.Tensor]:
    image = Image.open(path).convert("RGB").resize((64, 64))
    arr = (np.asarray(image, dtype=np.float32).transpose(2, 0, 1)[None]) / 255.0
    t = ai.Tensor(arr)
    t.to_backend("cpu")
    t.set_data_format(ai.dformat.nchw)
    t.to_dtype(ai.dtype.float32)
    return arr, t


def export_and_build(model_path: Path, image_path: Path, out_dir: Path, jobs: int) -> tuple[np.ndarray, np.ndarray]:
    out_dir.mkdir(parents=True, exist_ok=True)
    arr, input_tensor = load_image(image_path)

    model = aidge_onnx.load_onnx(str(model_path))
    ai.remove_identity(model)
    model.set_backend("cpu")
    model.set_datatype(ai.dtype.float32)
    model.forward_dims(dims=[list(INPUT_SHAPE)], allow_data_dependency=True)
    ai.constant_folding(model, constant_shape=True)
    # Quantizer/Dequantizer and PaddedConv2D are exported directly as meta-ops.
    model.compile(
        backend=aidge_export_acetone.ExportLibAcetone._name,
        datatype=ai.dtype.float32,
        dims=[list(INPUT_SHAPE)],
    )

    scheduler = ai.SequentialScheduler(model)
    scheduler.generate_scheduling()
    # Quantizer/Dequantizer expansion produces multiple Producer nodes with the
    # same local names (ScalingFactor/ZeroPoint). Give every node a unique name
    # before parameter headers are emitted.
    from aidge_core.export_utils import set_nodes_names

    set_nodes_names(scheduler)

    export_dir = out_dir / "export"
    if export_dir.is_dir():
        shutil.rmtree(export_dir)
    export_dir.mkdir(parents=True)
    aidge_export_acetone.export.scheduler_export(
        scheduler,
        str(export_dir),
        aidge_export_acetone.ExportLibAcetone,
        memory_manager=ai.mem_info.compute_default_mem_info,
    )
    aidge_export_acetone.export.generate_main_display_output(
        str(export_dir), model, [input_tensor]
    )

    print("[build] compiling generated C...")
    t0 = time.time()
    build = subprocess.run(
        ["make", f"-j{jobs}", "build"],
        cwd=export_dir,
        capture_output=True,
        text=True,
    )
    if build.returncode != 0:
        print(build.stdout[-4000:])
        print(build.stderr[-4000:])
        raise RuntimeError("make failed")
    print(f"[build] done in {time.time() - t0:.1f}s")

    print("[run] running generated binary...")
    t0 = time.time()
    run = subprocess.run(
        [str(export_dir / "bin" / "run_export")],
        capture_output=True,
        text=True,
    )
    if run.returncode != 0:
        raise RuntimeError(f"run_export failed: {run.stderr[-2000:]}")
    print(f"[run] done in {time.time() - t0:.1f}s")
    fields = run.stdout.strip().split()
    c_out = np.array([float(x) for x in fields], dtype=np.float32)

    print("[ref] ONNX Runtime...")
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    ref_out = sess.run(None, {in_name: arr})[0].astype(np.float32).reshape(-1)
    return c_out, ref_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()

    c_out, ref = export_and_build(args.model, args.image, args.out_dir, args.jobs)
    print("c_out size", c_out.size, "ref size", ref.size)
    if c_out.size != ref.size:
        raise SystemExit(f"size mismatch {c_out.size} != {ref.size}")
    err = np.abs(c_out - ref)
    print(f"max_abs_error={err.max():.6g} mean_abs_error={err.mean():.6g}")
    print(f"max_ref={np.abs(ref).max():.6g} relative={err.max() / (np.abs(ref).max() or 1.0):.6g}")
    print("c_out[:8]", c_out[:8])
    print("ref[:8]  ", ref[:8])
    ok = np.allclose(c_out, ref, rtol=1e-4, atol=1e-3)
    print("MATCH" if ok else "MISMATCH")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
