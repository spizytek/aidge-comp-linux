#!/usr/bin/env python3
"""Compile and validate the generated model A INT8 C encoder against ONNX Runtime."""
from __future__ import annotations

import ctypes
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CDIR = ROOT / "lc03" / "modelA_int8_c"
SRC = CDIR / "g_a_int8.c"
LIB = CDIR / "libg_a_int8.so"
ONNX = ROOT / "Model" / "int8" / "A" / "g_a_analysis.onnx"


def build():
    cmd = ["gcc", "-O2", "-fPIC", "-shared", "-o", str(LIB), str(SRC), "-lm"]
    subprocess.run(cmd, check=True)


def load_lib():
    lib = ctypes.CDLL(str(LIB))
    lib.g_a_forward.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
    lib.g_a_forward.restype = None
    return lib


def run_c(lib, x):
    x = np.ascontiguousarray(x, dtype=np.float32)
    y = np.empty((1, 192, 8, 8), dtype=np.float32)
    lib.g_a_forward(x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    return y


def load_image(path):
    im = Image.open(path).convert("RGB").resize((128, 128))
    return np.asarray(im, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0


def main():
    build()
    lib = load_lib()
    sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    paths = [Path(p) for p in sys.argv[1:]] or sorted((ROOT / "DataSet" / "test").glob("*.png"))[:5]
    max_diffs, psnrs = [], []
    for p in paths:
        x = load_image(p)
        y_ref = sess.run(None, {in_name: x})[0]
        y_c = run_c(lib, x)
        n = y_ref.size
        mse = float(np.mean((y_c[0] - y_ref[0]) ** 2))
        psnr = float("inf") if mse == 0 else -10.0 * np.log10(mse)
        d = float(np.max(np.abs(y_c - y_ref)))
        max_diffs.append(d); psnrs.append(psnr)
        print(f"{p.name}: max|C-ORT|={d:.6g}  MSE={mse:.6g}  PSNR(C vs ORT)={psnr:.2f} dB")
    print(f"overall: max diff={max(max_diffs):.6g}, min PSNR={min(psnrs):.2f} dB")


if __name__ == "__main__":
    main()
