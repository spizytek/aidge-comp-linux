# locod_test_encoder_model_gdn64_int8

Split execution for the GDN64 INT8 encoder (`Model/int8/gdn64_qdq_noout`):

- **PL (FPGA):** `conv2` (128→128, 32→16, 5×5s2 int8→float) and
  `conv4` (128→128, 16→8, 5×5s2 int8→float).
- **PS (ARM CPU):** quant input, conv0, GDN0, quant1, GDN1, quant2, GDN2,
  quant3, conv6, and LC01/LC02 packet codecs.

Model reproduction (training → export → final ONNX): see
`../Model/int8/gdn64_qdq_noout/reproduce/README.md`.

## Files
- `main.c` — split driver + per-stage profiler, self-check against full CPU.
- `accel.c` — PL conv2/conv4 accelerator (shared code site; 16 ch × 4 px ×
  int8 = 64 MAC lanes). Output channels streamed in 16-channel blocks from
  DDR; spatial tiling uses 4×4 output tiles with an 11×11×128 uint8 patch
  (~15.5 KB local BRAM tile). Only ~821 KB PL weight/meta blob is streamed
  from DDR; no full weight set is placed in BRAM.
- `g_a_gdn64_int8.c/.h` — CPU reference kernels (tiled) with exported PS stage
  functions.
- `gen_params_gdn64_pl.py` — builds `params_gdn64_pl.h`, `io.h`,
  `layout_gdn64.json`.
- `kernel_cpu_gdn64.c` — `aidge_load_weights()` for the DDR weight blob.
- `io.h` — workspace layout:
  - `WS_F1_OFF = 0` (conv2 out float, 131072 B)
  - `WS_Q1_OFF = 131072` (conv2 in uint8, 131072 B)
  - `WS_Q2_OFF = 262144` (conv4 in uint8, 32768 B)
  - `WS_F2_OFF = 294912` (conv4 out float, 32768 B)
  - `WS_SIZE = 327680 B`

## Desktop run / profile
```bash
cd ~/Aidge/aidge-comp-linux/locod_test_encoder_model_gdn64_int8
make -j2
./bin/run_encoder ../DataSet/test/0300724_000.png 5
./bin/run_encoder ../DataSet/test/0300724_000.png 5 cpu   # full CPU comparison
./bin/run_encoder ../DataSet/test/0300724_012.png 1
```
Desktop split matches the full CPU reference bit-for-bit (`max|diff| = 0`).

## Rebuild PL parameters
```bash
~/Aidge/venv/bin/python gen_params_gdn64_pl.py
```

## LoCod board build (requires Docker/Panda-Bambu)
```bash
cd ~/Aidge/LoCod
bash ./locod.sh -t pynqz2 -f \
  ~/Aidge/aidge-comp-linux/locod_test_encoder_model_gdn64_int8/main.c \
  ~/Aidge/aidge-comp-linux/locod_test_encoder_model_gdn64_int8/accel.c \
  ~/Aidge/aidge-comp-linux/locod_test_encoder_model_gdn64_int8/kernel_cpu_gdn64.c \
  ~/Aidge/aidge-comp-linux/locod_test_encoder_model_gdn64_int8/g_a_gdn64_int8.c \
  ~/Aidge/aidge-comp-linux/locod_test_encoder_model_gdn64_int8/io.h \
  ~/Aidge/aidge-comp-linux/locod_test_encoder_model_gdn64_int8/g_a_gdn64_int8.h \
  ~/Aidge/aidge-comp-linux/locod_test_encoder_model_gdn64_int8/params_gdn64_pl.h \
  ~/Aidge/aidge-comp-linux/locod_test_encoder_model_gdn64_int8/params_gdn64_cpu.h \
  ~/Aidge/aidge-comp-linux/locod_test_encoder_model_gdn64_int8/packet_codec.c \
  ~/Aidge/aidge-comp-linux/locod_test_encoder_model_gdn64_int8/packet_codec.h \
  ~/Aidge/aidge-comp-linux/locod_test_encoder_model_gdn64_int8/packet_codec_cdf.c \
  ~/Aidge/aidge-comp-linux/locod_test_encoder_model_gdn64_int8/packet_codec_cdf.h \
  ~/Aidge/aidge-comp-linux/locod_test_encoder_model_gdn64_int8/stb_image.h
```
