
Importing our model and excuting its code using aidge/acetone yields the error:

```python
    import aidge_core
    import aidge_backend_cpu
    import aidge_onnx
    import aidge_export_acetone
    from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "Model" / "int8" / "gdn64_qdq_noout" / "g_a_analysis.onnx"


    my_input_shape = [1, 3, 64, 64]
    my_model = aidge_onnx.load_onnx(DEFAULT_MODEL)
    my_model.compile(
        backend=aidge_export_acetone.ExportLibAcetone._name,
        datatype=aidge_core.dtype.float32,
        dims=[my_input_shape],
    )
    my_scheduler = aidge_core.SequentialScheduler(my_model)
    my_scheduler.generate_scheduling()

    aidge_export_acetone.export.scheduler_export(
        my_scheduler,
        "my_export_folder_name",
        aidge_export_acetone.ExportLibAcetone,
        memory_manager=aidge_core.mem_info.generate_optimized_memory_info,
        memory_manager_args={"wrapping": False},
    )

    aidge_export_acetone.export.generate_main_display_output(
        "my_export_folder_name",
        my_model,
        [my_input_tensor],
    )

```

error
```bash

[WARNING] - Warning: Unsupported attribute 'axis' with value 0 for operator 'DequantizeLinear' with
[WARNING]   opset 13. This node will be filled by a GenericOperator.
[NOTICE] - Loaded node [layer_data_0_bias_DequantizeLinear] of type [DequantizeLinear] as a
[NOTICE]   GenericOperator.
[NOTICE]        * axis : 0
[WARNING] - Warning: Unsupported attribute 'axis' with value 0 for operator 'DequantizeLinear' with
[WARNING]   opset 13. This node will be filled by a GenericOperator.
[NOTICE] - Loaded node [layer_data_0_weight_DequantizeLinear] of type [DequantizeLinear] as a
[NOTICE]   GenericOperator.
[NOTICE]        * axis : 0
[WARNING] - Warning: Unsupported attribute 'axis' with value 0 for operator 'DequantizeLinear' with
[WARNING]   opset 13. This node will be filled by a GenericOperator.
[NOTICE] - Loaded node [layer_data_2_bias_DequantizeLinear] of type [DequantizeLinear] as a
[NOTICE]   GenericOperator.
[NOTICE]        * axis : 0
[WARNING] - Warning: Unsupported attribute 'axis' with value 0 for operator 'DequantizeLinear' with
[WARNING]   opset 13. This node will be filled by a GenericOperator.
[NOTICE] - Loaded node [layer_data_2_weight_DequantizeLinear] of type [DequantizeLinear] as a
[NOTICE]   GenericOperator.
[NOTICE]        * axis : 0
[WARNING] - Warning: Unsupported attribute 'axis' with value 0 for operator 'DequantizeLinear' with
[WARNING]   opset 13. This node will be filled by a GenericOperator.
[NOTICE] - Loaded node [layer_data_4_bias_DequantizeLinear] of type [DequantizeLinear] as a
[NOTICE]   GenericOperator.
[NOTICE]        * axis : 0
[WARNING] - Warning: Unsupported attribute 'axis' with value 0 for operator 'DequantizeLinear' with
[WARNING]   opset 13. This node will be filled by a GenericOperator.
[NOTICE] - Loaded node [layer_data_4_weight_DequantizeLinear] of type [DequantizeLinear] as a
[NOTICE]   GenericOperator.
[NOTICE]        * axis : 0
[WARNING] - Warning: Unsupported attribute 'axis' with value 0 for operator 'DequantizeLinear' with
[WARNING]   opset 13. This node will be filled by a GenericOperator.
[NOTICE] - Loaded node [layer_data_6_bias_DequantizeLinear] of type [DequantizeLinear] as a
[NOTICE]   GenericOperator.
[NOTICE]        * axis : 0
[WARNING] - Warning: Unsupported attribute 'axis' with value 0 for operator 'DequantizeLinear' with
[WARNING]   opset 13. This node will be filled by a GenericOperator.
[NOTICE] - Loaded node [layer_data_6_weight_DequantizeLinear] of type [DequantizeLinear] as a
[NOTICE]   GenericOperator.
[NOTICE]        * axis : 0
[WARNING] - GenericOperator::setBackend(): cannot set backend for a generic operator, as no
[WARNING]   implementation has been provided!
[ERROR] - Assertion failed: it != C::registry().cend() in /project/aidge/aidge_core/include/aidge/utils/Registrar.hpp:114
Traceback (most recent call last):
  File "/home/techist/AidgeComp/acetone_fix/fix_test.py", line 142, in <module>
    my_model.compile(
RuntimeError: missing or invalid registrar key: "export_acetone" for registrable object N5Aidge8Round_OpE
Did you include/import the corresponding module?
If so, it is possible that the object is not yet supported.

Available registrar keys are:
    cpu
    export_cpp


```
#### Reason for the error:
The imported model is an ONNX QDQ INT8 graph: Aidge imports activation Q/DQ as `Quantizer`/`Dequantizer` meta-ops, while the per-channel weight/bias `DequantizeLinear` nodes (`axis=0`) are rejected and left as unsupported `GenericOperator`s. When the `my_model.compile(backend="export_acetone", ...)` function runs, it expands the `Quantizer` micro-graph, which contains a `Round` node, and tries to assign every node an `export_acetone` backend. That fails because `RoundOp` has no `export_acetone` registrar (only `cpu` and `export_cpp` exist), and the `GenericOperator` `DequantizeLinear` nodes cannot have a backend set either.

#### Justification:
The diagnostic code below provides the evidence for our changes by showing that ACETONE supports the 115 non-quantization nodes from our model but has 16 unsupported quantization nodes across 3 types, and the compile failure confirms the first concrete blocker: RoundOp has no export_acetone registrar. Therefore, to make Aidge->ACETONE->C generation work, we must extend ACETONE with the missing QDQ/quantized operator support, Round and mixed uint8/int8/float32 tensor handling, and resolve per-channel DequantizeLinear import for the spatial convs.

```python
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
from collections import Counter
from pathlib import Path

import aidge_core as ai
import aidge_export_acetone
import aidge_onnx
from aidge_export_acetone import ExportLibAcetone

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

if __name__ == "__main__":
    main()
```
result
```bash
[WARNING] - Warning: Unsupported attribute 'axis' with value 0 for operator 'DequantizeLinear' with
[WARNING]   opset 13. This node will be filled by a GenericOperator.
[NOTICE] - Loaded node [layer_data_0_bias_DequantizeLinear] of type [DequantizeLinear] as a
[NOTICE]   GenericOperator.
[NOTICE]        * axis : 0
[WARNING] - Warning: Unsupported attribute 'axis' with value 0 for operator 'DequantizeLinear' with
[WARNING]   opset 13. This node will be filled by a GenericOperator.
[NOTICE] - Loaded node [layer_data_0_weight_DequantizeLinear] of type [DequantizeLinear] as a
[NOTICE]   GenericOperator.
[NOTICE]        * axis : 0
[WARNING] - Warning: Unsupported attribute 'axis' with value 0 for operator 'DequantizeLinear' with
[WARNING]   opset 13. This node will be filled by a GenericOperator.
[NOTICE] - Loaded node [layer_data_2_bias_DequantizeLinear] of type [DequantizeLinear] as a
[NOTICE]   GenericOperator.
[NOTICE]        * axis : 0
[WARNING] - Warning: Unsupported attribute 'axis' with value 0 for operator 'DequantizeLinear' with
[WARNING]   opset 13. This node will be filled by a GenericOperator.
[NOTICE] - Loaded node [layer_data_2_weight_DequantizeLinear] of type [DequantizeLinear] as a
[NOTICE]   GenericOperator.
[NOTICE]        * axis : 0
[WARNING] - Warning: Unsupported attribute 'axis' with value 0 for operator 'DequantizeLinear' with
[WARNING]   opset 13. This node will be filled by a GenericOperator.
[NOTICE] - Loaded node [layer_data_4_bias_DequantizeLinear] of type [DequantizeLinear] as a
[NOTICE]   GenericOperator.
[NOTICE]        * axis : 0
[WARNING] - Warning: Unsupported attribute 'axis' with value 0 for operator 'DequantizeLinear' with
[WARNING]   opset 13. This node will be filled by a GenericOperator.
[NOTICE] - Loaded node [layer_data_4_weight_DequantizeLinear] of type [DequantizeLinear] as a
[NOTICE]   GenericOperator.
[NOTICE]        * axis : 0
[WARNING] - Warning: Unsupported attribute 'axis' with value 0 for operator 'DequantizeLinear' with
[WARNING]   opset 13. This node will be filled by a GenericOperator.
[NOTICE] - Loaded node [layer_data_6_bias_DequantizeLinear] of type [DequantizeLinear] as a
[NOTICE]   GenericOperator.
[NOTICE]        * axis : 0
[WARNING] - Warning: Unsupported attribute 'axis' with value 0 for operator 'DequantizeLinear' with
[WARNING]   opset 13. This node will be filled by a GenericOperator.
[NOTICE] - Loaded node [layer_data_6_weight_DequantizeLinear] of type [DequantizeLinear] as a
[NOTICE]   GenericOperator.
[NOTICE]        * axis : 0

[graph node types]
  Concat                 3
  Conv2D                 3
  DequantizeLinear       8
  Dequantizer            4
  Div                    3
  Gather                 3
  Max                    6
  Mul                    3
  PaddedConv2D           4
  Pow                    9
  Producer               60
  Quantizer              4
  Reshape                3
  Shape                  3
  Sqrt                   3
  Sub                    6
  Unsqueeze              6

[supported] 115 nodes, 14 types
  {'Concat': 3, 'Conv2D': 3, 'Div': 3, 'Gather': 3, 'Max': 6, 'Mul': 3, 'PaddedConv2D': 4, 'Pow': 9, 'Producer': 60, 'Reshape': 3, 'Shape': 3, 'Sqrt': 3, 'Sub': 6, 'Unsqueeze': 6}
[unsupported] 16 nodes, 3 types
  DequantizeLinear       8
  Dequantizer            4
  Quantizer              4

[unsupported node details]
  image_QuantizeLinear [Quantizer] dtype=dtype.uint8 dims=[]
    micro-graph: {'Add': 1, 'Cast': 2, 'Clip': 1, 'Mul': 1, 'Producer': 4, 'Round': 1}
  layer_data_6_bias_DequantizeLinear [DequantizeLinear] dtype=dtype.float32 dims=[]
  layer_data_4_weight_DequantizeLinear [DequantizeLinear] dtype=dtype.float32 dims=[]
  layer_data_4_bias_DequantizeLinear [DequantizeLinear] dtype=dtype.float32 dims=[]
  layer_data_2_weight_DequantizeLinear [DequantizeLinear] dtype=dtype.float32 dims=[]
  layer_data_2_bias_DequantizeLinear [DequantizeLinear] dtype=dtype.float32 dims=[]
  layer_data_0_weight_DequantizeLinear [DequantizeLinear] dtype=dtype.float32 dims=[]
  layer_data_0_bias_DequantizeLinear [DequantizeLinear] dtype=dtype.float32 dims=[]
  layer_data_6_weight_DequantizeLinear [DequantizeLinear] dtype=dtype.float32 dims=[]
  data_5_Mul_output_0_DequantizeLinear [Dequantizer] dtype=dtype.float32 dims=[]
    micro-graph: {'Cast': 1, 'Mul': 1, 'Producer': 2, 'Sub': 1}
  data_5_Mul_output_0_QuantizeLinear [Quantizer] dtype=dtype.uint8 dims=[]
    micro-graph: {'Add': 1, 'Cast': 2, 'Clip': 1, 'Mul': 1, 'Producer': 4, 'Round': 1}
  data_3_Mul_output_0_DequantizeLinear [Dequantizer] dtype=dtype.float32 dims=[]
    micro-graph: {'Cast': 1, 'Mul': 1, 'Producer': 2, 'Sub': 1}
  data_3_Mul_output_0_QuantizeLinear [Quantizer] dtype=dtype.uint8 dims=[]
    micro-graph: {'Add': 1, 'Cast': 2, 'Clip': 1, 'Mul': 1, 'Producer': 4, 'Round': 1}
  data_1_Mul_output_0_DequantizeLinear [Dequantizer] dtype=dtype.float32 dims=[]
    micro-graph: {'Cast': 1, 'Mul': 1, 'Producer': 2, 'Sub': 1}
  data_1_Mul_output_0_QuantizeLinear [Quantizer] dtype=dtype.uint8 dims=[]
    micro-graph: {'Add': 1, 'Cast': 2, 'Clip': 1, 'Mul': 1, 'Producer': 4, 'Round': 1}
  image_DequantizeLinear [Dequantizer] dtype=dtype.float32 dims=[]
    micro-graph: {'Cast': 1, 'Mul': 1, 'Producer': 2, 'Sub': 1}
```
