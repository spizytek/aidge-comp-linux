# ACETONE export support for ONNX QDQ INT8 / mixed int8-float graphs

## Required prerequisites

- [x] I have read the documentation.
- [x] I searched the issue tracker and discussions to verify this has not already been reported.
- [ ] If already reported, +1 or comment there (not applicable / linked if found).

## What commit version of aidge do you use?

| Component | Version / commit |
|---|---|
| `aidge_core` | `0.10.1` |
| `aidge_onnx` | `0.10.1` |
| `aidge_quantization` | `0.10.1` |
| `aidge_backend_cpu` | `0.10.1` |
| `aidge_export_cpp` | `0.10.1` |
| `aidge_export_acetone` | `0.4.0a0` (`d3a6edb53c35cb063256d50197404827a8b4daf8`) |

Python 3.12, Linux x86_64, ONNX opset 13.

## Problem description

ACETONE cannot export an ONNX Runtime static-PTQ QDQ INT8 graph containing quantized Conv layers and float32 GDN blocks.

The imported encoder graph (`g_a_analysis.onnx`, `[batch,3,64,64]` → `[batch,192,4,4]`) uses:

- int8 per-channel weights for the four 5×5 stride-2 spatial convolutions
- uint8 per-tensor activations with scale and zero point
- float32 spatial conv outputs (`spatial_noout`)
- float32 GDN blocks and 1×1 GDN convolutions

Specific ACETONE gaps hit during export:

1. `RoundOp` has no `export_acetone` registrar, so `Quantizer` micro-graphs containing `Round` abort during `compile()`.
2. `Quantizer` and `Dequantizer` meta-ops have no ACETONE exporters.
3. `uint8` and `int8` tensor dtypes are missing from ACETONE code-generation fragments/literals/dtype mappings.
4. `ExportNodeAcetone.get_tensor_fragment()` hardcodes `ai.dtype.float32` instead of using actual input/output tensor types.
5. `cast_forward.jinja` does not handle mixed `float32`/`uint8`/`int8` casts correctly.
6. The decoder graph (`g_s_synthesis.onnx`) additionally requires `ConvTranspose2D` / `PaddedConvTranspose2D` support.
7. Quantized `QConv2D` / `QConvTranspose2D` lowering/templates are missing.

Per-channel weight/bias `DequantizeLinear` import support in `aidge_onnx` is outside the scope of this ACETONE issue and will be tracked separately.

## Define the expected behavior

ACETONE should be able to export QDQ / quantized graphs with:

- `Round`
- mixed `uint8` / `int8` / `float32` tensors
- `Quantizer` and `Dequantizer`
- float32 `Conv2D`, `ConvTranspose2D`, and padded variants
- quantized `QConv2D` / `QConvTranspose2D` with uint8 inputs, int8 per-channel weights + scales, int32 accumulation, and float32 outputs
- generated C matching ONNX Runtime semantics on test inputs

## Is this a regression?

No. These operators/data types appear to have never been supported by ACETONE.

## Logs

```text
$ python fix_test.py
[WARNING] - Warning: Unsupported attribute 'axis' with value 0 for operator 'DequantizeLinear' with
[WARNING]   opset 13. This node will be filled by a GenericOperator.
... (8 per-channel weight/bias DequantizeLinear nodes; handled separately) ...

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
  {'Concat': 3, 'Conv2D': 3, 'Div': 3, 'Gather': 3, 'Max': 6, 'Mul': 3,
   'PaddedConv2D': 4, 'Pow': 9, 'Producer': 60, 'Reshape': 3, 'Shape': 3,
   'Sqrt': 3, 'Sub': 6, 'Unsqueeze': 6}
[unsupported] 16 nodes, 3 types
  DequantizeLinear       8
  Dequantizer            4
  Quantizer              4

[unsupported node details]
  image_QuantizeLinear [Quantizer] dtype=dtype.uint8 dims=[]
    micro-graph: {'Add': 1, 'Cast': 2, 'Clip': 1, 'Mul': 1, 'Producer': 4, 'Round': 1}
  ...
```

```text
[ERROR] - Assertion failed: it != C::registry().cend() in /project/aidge/aidge_core/include/aidge/utils/Registrar.hpp:114
Traceback (most recent call last):
  File ".../fix_test.py", line 142, in <module>
    my_model.compile(
RuntimeError: missing or invalid registrar key: "export_acetone" for registrable object N5Aidge8Round_OpE
Did you include/import the corresponding module?
If so, it is possible that the object is not yet supported.

Available registrar keys are:
    cpu
    export_cpp
```

## Reproducible example code

```python
import aidge_core
import aidge_backend_cpu  # noqa: F401
import aidge_onnx
import aidge_export_acetone

# Quantized encoder graph; per-channel weight/bias DequantizeLinear handling
# is tracked separately in aidge_onnx.
my_input_shape = [1, 3, 64, 64]
my_model = aidge_onnx.load_onnx(
    "Model/int8/gdn64_qdq_noout/g_a_analysis.onnx"
)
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

## Additional context / local validation

Locally, I prototyped ACETONE support for:

- `uint8`/`int8` tensor code generation
- `Round`
- mixed-dtype `Cast`
- `Quantizer`/`Dequantizer` exporters
- `ConvTranspose2D`/`PaddedConvTranspose2D`
- quantized `QConv2D`/`QConvTranspose2D` templates

After statically folding per-channel weight/bias dequantization for testing, generated C compiled and matched ONNX Runtime on `DataSet/test/0300724_000.png`:

```text
c_out size 3072 ref size 3072
max_abs_error=0.000114441 mean_abs_error=4.60615e-07
max_ref=89.1749 relative=1.28333e-06
MATCH
```

Suggested ACETONE tests:

- `tests/operators/test_round.py` — `Round` export vs CPU
- `tests/operators/test_cast.py` — `uint8`/`int8` ↔ `float32` cases
- `tests/operators/test_qconv.py` — uint8 × int8 5×5 Conv2D vs CPU/ORT
- `tests/operators/test_conv_transpose2d.py` — float/quantized decoder support
