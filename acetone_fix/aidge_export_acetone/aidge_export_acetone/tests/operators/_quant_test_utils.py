"""Small GCC/ctypes harness for testing generated ACETONE kernel templates."""

from __future__ import annotations

import ctypes
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from aidge_core.export_utils import code_generation

PKG_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_DIR = PKG_ROOT / "templates" / "kernel_forward"


class Fragment:
    """Minimal stand-in for TensorCodeFragment used by Jinja templates."""

    def __init__(self, name: str, shape, ctype: str):
        self.name = name
        self.var = name + "_v"
        self.shape = tuple(int(d) for d in shape)
        self.ctype = ctype
        self.volume = math.prod(self.shape)

    def __str__(self) -> str:
        return self.var


def run_kernel_template(
    template_name: str,
    attributes: dict,
    inputs: list[tuple[str, np.ndarray]],
    output_shape: tuple[int, ...],
    output_dtype: type[np.generic],
) -> np.ndarray:
    """Render a kernel template, compile it with GCC, execute it, return output."""
    if shutil.which("gcc") is None:
        try:
            import pytest

            pytest.skip("gcc is required to compile generated kernel templates")
        except ImportError:
            raise RuntimeError("gcc is required to compile generated kernel templates")

    snippet = code_generation.generate_str(
        TEMPLATE_DIR / template_name, **attributes
    )
    y_frag: Fragment = attributes["Y"]

    args_decl = []
    call_args = []
    for name, array in inputs:
        frag: Fragment = attributes[name]
        args_decl.append(f"const {frag.ctype} *{frag.name}")
        call_args.append(ctypes.c_void_p(array.ctypes.data))
    args_decl.append(f"{y_frag.ctype} *out")

    source = f"""
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <string.h>

static unsigned char mem[1 << 16];

void run_kernel({", ".join(args_decl)}) {{
{snippet}
    for (size_t i = 0; i < {y_frag.volume}; ++i) {{
        out[i] = {y_frag.name}[i];
    }}
}}
"""
    with tempfile.TemporaryDirectory() as tmp:
        c_path = Path(tmp) / "kernel.c"
        so_path = Path(tmp) / "kernel.so"
        c_path.write_text(source)
        proc = subprocess.run(
            [
                "gcc",
                "-shared",
                "-fPIC",
                "-O2",
                "-std=c11",
                str(c_path),
                "-lm",
                "-o",
                str(so_path),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"gcc failed for {template_name}:\n{proc.stderr}\n--- source ---\n{source}"
            )
        lib = ctypes.CDLL(str(so_path))
        func = lib.run_kernel
        func.argtypes = [ctypes.c_void_p] * (len(inputs) + 1)
        func.restype = None
        out = np.empty(tuple(int(d) for d in output_shape), dtype=output_dtype)
        func(*call_args, ctypes.c_void_p(out.ctypes.data))
    return out
