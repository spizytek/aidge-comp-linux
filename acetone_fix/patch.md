# ACETONE Patch Summary

Patch location: `~/AidgeComp/acetone_fix/`

## Modified files

Inside `aidge_export_acetone/aidge_export_acetone/`:

- `acetone/generator.py` — added `uint8_t`/`int8_t` C type and format support.
- `utils/converter.py` — added NumPy `uint8`/`int16`/`uint16` C-type mappings.
- `export.py` — added unsigned/signed integer literal export support.
- `export_registry.py` — `get_tensor_fragment()` now uses actual tensor dtype instead of hardcoded `float32`.
- `operators.py` — updated `Mul` spec; added `Round`, direct `Quantizer`/`Dequantizer` exporters, `QConv2D`/`PaddedQConv2D`, `ConvTranspose2D`/`PaddedConvTranspose2D`, `QConvTranspose2D`/`PaddedQConvTranspose2D` exporters and helpers.
- `templates/kernel_forward/cast_forward.jinja` — fixed mixed-dtype cast pointer and memory-offset handling.
- `tests/operators/test_cast.py` — added uint8/int8 ↔ float32 cases.
- `tests/strategies/nodes.py` — added `round_node` test strategy.

## Newly added files

Inside `aidge_export_acetone/aidge_export_acetone/`:

- `templates/kernel_forward/round_forward.jinja`
- `templates/kernel_forward/qconv2d_forward.jinja`
- `templates/kernel_forward/conv_transpose2d_forward.jinja`
- `templates/kernel_forward/qconv_transpose2d_forward.jinja`
- `templates/kernel_forward/quantizer_forward.jinja`
- `templates/kernel_forward/dequantizer_forward.jinja`
- `tests/operators/test_round.py`
- `tests/operators/test_qconv.py`
- `tests/operators/test_conv_transpose2d.py`
- `tests/operators/_quant_test_utils.py`

## Acetone workspace/docs files

- `acetone_fix/fix_test.py` — baseline diagnostic/export reproduction script.
- `acetone_fix/issues_note.md` — issue justification and diagnostic evidence.
- `acetone_fix/patch.md` — this patch summary.
- `acetone_fix/fold_weight_dequant.py` — folds static per-channel weight/bias DQ into float32 constants and freezes Reshape shapes (quick path).
- `acetone_fix/validate_folded.py` — exports folded encoder via ACETONE, compiles C, and compares against ONNX Runtime.
- `acetone_fix/aidge_onnx_per_channel_patch.py` — monkeypatch/extension importing per-channel `DequantizeLinear` as a `PerChannelDequantizeLinear` meta-op instead of `GenericOperator`.
- `acetone_fix/folded/` — generated folded ONNX models (not patch source).

## Reference only

- `acetone_fix/aidge_export_acetone-main.zip` — original upstream snapshot used for diffing, not a patch change.
