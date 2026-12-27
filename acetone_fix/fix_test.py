#!/usr/bin/env python3
"""Baseline ACETONE export diagnostic for the GDN64 INT8 ONNX models.

Run with the workspace venv:

    source venv/bin/activate
    python acetone_fix/fix_test.py
    python acetone_fix/fix_test.py --model Model/int8/gdn64_qdq_noout/g_s_synthesis.onnx

Prints:
  * Aidge node types after ONNX import
  * ACETONE supported/unsupported operator types
  * unsupported node names / micro-graph breakdown
  * optionally attempts the ACETONE export and reports the failing step
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

_FIX_DIR = Path(__file__).resolve().parent
_LOCAL_ACETONE = _FIX_DIR / "aidge_export_acetone"
if _LOCAL_ACETONE.is_dir():
    sys.path.insert(0, str(_LOCAL_ACETONE))
if str(_FIX_DIR) not in sys.path:
    sys.path.insert(0, str(_FIX_DIR))

import aidge_core as ai
import aidge_export_acetone
import aidge_onnx
from aidge_export_acetone import ExportLibAcetone

import aidge_onnx_per_channel_patch as _onnx_patch

_onnx_patch.install()

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "Model" / "int8" / "gdn64_qdq_noout" / "g_a_analysis.onnx"


def load_graph(path: Path) -> ai.GraphView:
    print(f"[load] {path}")
    graph = aidge_onnx.load_onnx(str(path))
    ai.remove_identity(graph)
    return graph


def print_coverage(graph: ai.GraphView) -> Counter:
    registry = ExportLibAcetone._export_node_registry
    supported = Counter()
    unsupported = Counter()
    for node in graph.get_nodes():
        (supported if node.type() in registry else unsupported)[node.type()] += 1

    print("\n[graph node types]")
    for op, count in sorted(Counter(n.type() for n in graph.get_nodes()).items()):
        print(f"  {op:22s} {count}")

    print(f"\n[supported] {sum(supported.values())} nodes, {len(supported)} types")
    print(f"  {dict(sorted(supported.items()))}")
    print(f"[unsupported] {sum(unsupported.values())} nodes, {len(unsupported)} types")
    for op, count in sorted(unsupported.items()):
        print(f"  {op:22s} {count}")
    return unsupported


def print_unsupported_details(graph: ai.GraphView, unsupported: Counter) -> None:
    if not unsupported:
        return
    print("\n[unsupported node details]")
    for node in graph.get_nodes():
        if node.type() not in unsupported:
            continue
        op = node.get_operator()
        try:
            out = op.get_output(0)
            dtype = str(out.dtype)
            dims = list(out.dims)
        except Exception as exc:  # pragma: no cover - diagnostic only
            dtype, dims = f"<{exc}>", []
        print(f"  {node.name()} [{node.type()}] dtype={dtype} dims={dims}")

        try:
            micro = op.get_micro_graph()
        except Exception:
            micro = None
        if micro is not None:
            micro_types = Counter(n.type() for n in micro.get_nodes())
            print(f"    micro-graph: {dict(sorted(micro_types.items()))}")


def attempt_export(graph: ai.GraphView, export_dir: Path) -> None:
    """Try the plain Aidge -> ACETONE path used by test_acetone.py."""
    import shutil

    from aidge_core.mem_info import compute_default_mem_info

    print("\n[export] attempting plain ACETONE scheduler export")
    try:
        graph.set_backend("cpu")
        graph.forward_dims(dims=[[1, 3, 64, 64]], allow_data_dependency=True)
        graph.compile(
            backend=ExportLibAcetone._name,
            datatype=ai.dtype.float32,
            dims=[[1, 3, 64, 64]],
        )
        scheduler = ai.SequentialScheduler(graph)
        scheduler.generate_scheduling()
        if export_dir.is_dir():
            shutil.rmtree(export_dir)
        export_dir.mkdir(parents=True)
        aidge_export_acetone.export.scheduler_export(
            scheduler,
            str(export_dir),
            ExportLibAcetone,
            memory_manager=compute_default_mem_info,
        )
        print(f"[export] succeeded -> {export_dir}")
    except Exception as exc:
        print(f"[export] failed: {type(exc).__name__}: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "export_test",
    )
    parser.add_argument("--try-export", action="store_true")
    args = parser.parse_args()

    graph = load_graph(args.model)
    unsupported = print_coverage(graph)
    print_unsupported_details(graph, unsupported)
    if args.try_export:
        attempt_export(graph, args.export_dir)

def default_code():
    print("..............................................................")
    import shutil

    import aidge_backend_cpu  # noqa: F401
    import numpy as np
    from PIL import Image

    my_input_shape = [1, 3, 64, 64]
    my_model = aidge_onnx.load_onnx(str(DEFAULT_MODEL))
    ai.remove_identity(my_model)
    my_model.set_backend("cpu")
    my_model.set_datatype(ai.dtype.float32)
    my_model.forward_dims(dims=[my_input_shape], allow_data_dependency=True)
    ai.constant_folding(my_model, constant_shape=True)
    my_model.compile(
        backend=aidge_export_acetone.ExportLibAcetone._name,
        datatype=ai.dtype.float32,
        dims=[my_input_shape],
    )
    my_scheduler = ai.SequentialScheduler(my_model)
    my_scheduler.generate_scheduling()

    image_path = sorted((ROOT / "DataSet" / "test").glob("*.png"))[0]
    arr = (
        np.asarray(
            Image.open(image_path).convert("RGB").resize((64, 64)),
            dtype=np.float32,
        ).transpose(2, 0, 1)[None]
        / 255.0
    )
    my_input_tensor = ai.Tensor(arr)
    my_input_tensor.to_backend("cpu")
    my_input_tensor.set_data_format(ai.dformat.nchw)
    my_input_tensor.to_dtype(ai.dtype.float32)

    export_dir = _FIX_DIR / "my_export_folder_name"
    if export_dir.is_dir():
        shutil.rmtree(export_dir)

    aidge_export_acetone.export.scheduler_export(
        my_scheduler,
        str(export_dir),
        aidge_export_acetone.ExportLibAcetone,
        memory_manager=ai.mem_info.compute_default_mem_info,
    )

    aidge_export_acetone.export.generate_main_display_output(
        str(export_dir),
        my_model,
        [my_input_tensor],
    )
    print(f"[export] succeeded -> {export_dir}")


if __name__ == "__main__":
    # main()
    default_code()
    
