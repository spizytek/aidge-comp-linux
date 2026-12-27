# ACETONE export support for ONNX QDQ INT8 / mixed int8-float graphs

## Context

Closes #1 — https://gitlab.eclipse.org/eclipse/aidge/aidge_export_acetone/-/work_items/1

ACETONE could not export an ONNX Runtime static-PTQ QDQ INT8 graph containing quantized Conv layers and float32 GDN blocks.

Imported QDQ graphs contain:

- `Quantizer` / `Dequantizer` meta-ops around activations
- `Round` inside the expanded `Quantizer` micro-graph
- `uint8` activations, `int8` per-channel weights, and `float32` GDN islands
- `ConvTranspose2D` / `PaddedConvTranspose2D` in the decoder

Export failed first with:

```text
RuntimeError: missing or invalid registrar key: "export_acetone" for registrable object N5Aidge8Round_OpE
Available registrar keys are:
    cpu
    export_cpp
```

ACETONE was also missing `Quantizer` / `Dequantizer` exporters, mixed `uint8`/`int8`/`float32` code-generation support, `ConvTranspose2D` support, and quantized Conv lowering.

This MR adds the ACETONE-side support needed for mixed-dtype quantized export and quantized spatial conv/transposed-conv kernels. Per-channel `DequantizeLinear` import support in `aidge_onnx` is out of scope and will be tracked separately.

### Validation

With static per-channel weight/bias dequantization folded for testing, the generated C for the GDN64 encoder compiled and matched ONNX Runtime on `DataSet/test/0300724_000.png`:

```text
c_out size 3072 ref size 3072
max_abs_error=0.000114441 mean_abs_error=4.60615e-07
max_ref=89.1749 relative=1.28333e-06
MATCH
```

## Modified files

- `aidge_export_acetone/acetone/generator.py` — added `uint8`, `int8`, `uint16`, `int16` C type and debug format mappings to `TensorCodeFragment`.
- `aidge_export_acetone/utils/converter.py` — added `uint8`, `int16`, `uint16` mappings to `numpy_dtype2ctype()`.
- `aidge_export_acetone/export.py` — extended `export_literal()` for `uint8`/`uint16`/`uint32`/`uint64` values.
- `aidge_export_acetone/export_registry.py` — `get_tensor_fragment()` now uses actual input/output tensor dtypes from `in_dtype`/`out_dtype` instead of hardcoding `ai.dtype.float32`.
- `aidge_export_acetone/operators.py` — relaxed `Mul` to `any`; added `Round`, `Quantizer`, `Dequantizer`, `QConv2D`/`PaddedQConv2D`, `ConvTranspose2D`/`PaddedConvTranspose2D`, and `QConvTranspose2D`/`PaddedQConvTranspose2D` exporters and micro-graph/parameter helpers.
- `aidge_export_acetone/templates/kernel_forward/cast_forward.jinja` — fixed mixed-dtype cast to use source pointer directly, correct output memory offset, and explicit casts.
- `aidge_export_acetone/templates/kernel_forward/round_forward.jinja` — new `Round` template.
- `aidge_export_acetone/templates/kernel_forward/quantizer_forward.jinja` — new float32 → integer quantizer template.
- `aidge_export_acetone/templates/kernel_forward/dequantizer_forward.jinja` — new integer → float32 dequantizer template.
- `aidge_export_acetone/templates/kernel_forward/qconv2d_forward.jinja` — new quantized Conv2D kernel.
- `aidge_export_acetone/templates/kernel_forward/qconv_transpose2d_forward.jinja` — new quantized ConvTranspose2D kernel.
- `aidge_export_acetone/templates/kernel_forward/conv_transpose2d_forward.jinja` — new float32 ConvTranspose2D kernel.
- `aidge_export_acetone/tests/operators/test_cast.py` — added `uint8`/`int8` ↔ `float32` cases.
- `aidge_export_acetone/tests/strategies/nodes.py` — added `round_node` Hypothesis strategy.
- `aidge_export_acetone/tests/operators/test_round.py` — new Round export comparison test.
- `aidge_export_acetone/tests/operators/test_qconv.py` — new quantized Conv2D template tests vs NumPy reference.
- `aidge_export_acetone/tests/operators/test_conv_transpose2d.py` — new float and quantized ConvTranspose2D tests vs NumPy reference.
- `aidge_export_acetone/tests/operators/_quant_test_utils.py` — new GCC/ctypes harness for compiling and running kernel templates in tests.

## Detailed major modifications

### 1. Mixed-dtype tensor code generation

ACETONE previously assumed `float32` in several places regardless of the actual tensor type:

- `TensorCodeFragment.ctype`/`cformat` only knew float32/int32/int64.
- `ExportNodeAcetone.get_tensor_fragment()` passed a hardcoded `ai.dtype.float32` placeholder.
- `export_literal()` and `numpy_dtype2ctype()` lacked unsigned integer types.

These are now dtype-aware so mixed `uint8`/`int8`/`float32` graphs generate the correct C declarations, casts, parameter arrays, and memory layouts.

### 2. Direct `Quantizer` / `Dequantizer` / `Round` exporters

The `Quantizer` micro-graph contains `Mul → Round → Add → Clip → Cast`. Rather than requiring expansion of these meta-ops into the top-level graph, this MR registers direct ACETONE exporters:

- `QuantizerCPP` extracts scaling factor, zero point, and clip bounds from the quantizer micro-graph Producers and emits the scalar quantization loop.
- `DequantizerCPP` emits the inverse `(cast - zp) * scale` loop.
- `RoundCPP` implements `nearbyintf` rounding for the `Round` operator.

Direct meta-op export was chosen over expanding the meta-ops because expansion produces duplicate `ScalingFactor` / `ZeroPoint` Producer names, causing parameter headers to collide and export wrong constants. The direct exporters also avoid extra intermediate memory buffers.

### 3. Quantized Conv2D / ConvTranspose2D templates

Added fused quantized kernel templates implementing:

- `uint8` input activations
- `int8` per-channel weights
- per-channel weight scales via optional `WS` input (or scalar `weight_scale`)
- `int32` accumulation
- float32 bias and float32 dequantized output (`spatial_noout`)
- stride, dilation, padding support

The float32 `ConvTranspose2D` exporter/template supports padded/cropped transposed convs, including Aidge `PaddedConvTranspose2D` pads such as `[-2, -2, -1, -1]`.

### 4. Test coverage

Added unit/template tests for:

- mixed-dtype cast export
- Round export
- quantized 5×5 Conv2D (per-channel and scalar weight scale)
- float and quantized ConvTranspose2D

The new quantized template tests use `gcc` + `ctypes` when available (skipped otherwise) and compare against explicit NumPy references.

### Documentation / wiki note

Important technical decision worth documenting: for ACETONE, quantized graphs should export `Quantizer`/`Dequantizer` meta-ops directly rather than expanding them when the micro-graph contains duplicate Producer names (`ScalingFactor`, `ZeroPoint`). Otherwise generated parameter headers collide.

## TODO

### DONE

- [x] Add `uint8`/`int8` dtype support to ACETONE code-generation fragments, literals, and dtype converters.
- [x] Fix `ExportNodeAcetone.get_tensor_fragment()` to preserve actual tensor dtype.
- [x] Add `Round` exporter and template.
- [x] Add `Quantizer` / `Dequantizer` exporters and templates.
- [x] Add `ConvTranspose2D` / `PaddedConvTranspose2D` support.
- [x] Add `QConv2D` / `QConvTranspose2D` exporters and templates.
- [x] Fix mixed-dtype `cast_forward.jinja`.
- [x] Add operator/template tests.

### NOT DONE

- [ ] Hook up full end-to-end fused INT8 QDQ graph import/fusion for per-channel `DequantizeLinear` in `aidge_onnx` (separate follow-up issue/MR).
- [ ] Validate full decoder generated C against ONNX Runtime on a real tile (encoder path validated so far).
- [ ] Run the complete upstream test suite/CI (local workspace lacks some test extras).
- [ ] Add a wiki/docs note about direct `Quantizer`/`Dequantizer` meta-op export and duplicate Producer naming.
