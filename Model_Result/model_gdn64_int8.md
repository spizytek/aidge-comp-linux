# Model GDN64 INT8 — distilled 64×64 factorized prior + PL conv2/conv4 split

Status: 2026-12-23

## 1. Model and dataset

- **Dataset:** `DataSet/train` (9,632 PNG) / `DataSet/test` (1,248 PNG), 64×64 RGB
  (Aidge satellite dataset, replacing CIFAR-10).
- **Teacher:** `bmshj2018_factorized(quality=8, pretrained=True)` → N=192, M=320,
  5×5 Conv/GDN, 35.15 dB global / 2.1096 bpp on test (per-batch avg 36.71 dB).
- **Student:** `FactorizedPrior(N=128, M=192)` with **GDN kept in float32**,
  warm-started from CompressAI `quality=5` pretrained weights (exact N=128/M=192
  GDN architecture).
- **Distillation:** `lmbda=0.18`, `kd_weight=0.1`, FP32 LR `2e-4`, 120 FP32 epochs
  on 64×64 inputs.
  - FP32 student test: **33.05 dB @ 1.3455 bpp** (MSE 0.000805).
- **INT8 quantisation:** ONNX Runtime QDQ static PTQ on the **spatial 5×5
  Conv/ConvTranspose layers only** (`spatial_noout`: the 4 encoder Convs in
  `g_a` and the 4 decoder ConvTransposes in `g_s`; int8 per-channel weights +
  uint8 per-tensor activations, float32 Conv/ConvTranspose outputs; the 1×1
  GDN Convs and GDN itself stay float32). Calibration: 100 train images,
  MinMax.

## 2. Quality / rate results (full test)

| Variant | PSNR | BPP | Notes |
|---|---:|---:|---|
| FP32 GDN student | 33.05 dB | 1.3455 | test |
| QDQ with Conv output quant | 30.60 dB | 1.3626 | test |
| **QDQ spatial_noout (final)** | **30.74 dB** | **1.3623** | test; val 30.51 dB / 1.3761 bpp |
| Teacher quality=8 | 35.15 dB global | 2.1096 | reference |

Earlier baseline (ReLU student, lambda=0.013): 27.84 dB @ 0.5086 bpp test.
The warm-started GDN + spatial_noout QDQ pipeline gives **+2.9 dB** at that
earlier comparison and ~31 dB at ~1.36 bpp.

## 3. Exported artifacts

- `Model/int8/gdn64_qdq_noout/g_a_analysis.onnx` — input `[batch,3,64,64]`,
  output `[batch,192,4,4]` (1,667,974 B on disk)
- `Model/int8/gdn64_qdq_noout/g_s_synthesis.onnx` — input `[batch,192,4,4]`,
  output `[batch,3,64,64]` (1,664,522 B on disk)
- `Model/int8/gdn64_qdq_noout/manifest.json`
- Root copies: `Model/g_a_analysis_noout.onnx`, `Model/g_s_synthesis_noout.onnx`
- C reference generator: `test_acetone_gdn64_int8.py` → `output_acetone_gdn64_int8/export/g_a_gdn64_int8.{c,h}`.
  Note — why ACETONE cannot generate the C here: Aidge loads the QDQ graph but
  turns `QuantizeLinear`/`DequantizeLinear` (and per-channel `axis`) into
  `GenericOperator` with no compute-dims/forward/backend implementation.
  Constant folding fails with
  `RuntimeError: forward() not implemented yet for operator of type DequantizeLinear`,
  and ACETONE compile fails with
  `missing or invalid registrar key: "export_acetone" for registrable object
  N5Aidge8Round_OpE` (available registrar keys are only `cpu` and `export_cpp`).
  QDQ/Cast/Round and the mixed float-GDN graph have no ACETONE lowering, and the
  exporter targets fp32/fp16 graphs. Therefore the script keeps Aidge only for
  model load/check and emits exact mixed int8-spatial / float-GDN C directly
  from the QDQ parameters (same approach as `lc03/gen_modelA_int8_c.py`), then
  compiles with gcc and validates against ONNX Runtime.

### AIDGE/ACETONE challenge and possible fixes

**Challenge experienced:** ACETONE could not lower or export the INT8 QDQ graph
for this mixed int8/float model. Aidge loads `QuantizeLinear`/`DequantizeLinear`
as `GenericOperator` without compute-dims/forward/backend implementations, so
constant folding aborts with `forward() not implemented yet for operator of
type DequantizeLinear`; ACETONE compilation then aborts on the `Round` node
with `missing or invalid registrar key: "export_acetone" for registrable
object N5Aidge8Round_OpE` (only `cpu` and `export_cpp` registrars exist for that
op). QDQ/Cast/Round, per-channel `axis` handling, and the mixed float32-GDN
islands have no ACETONE lowering, and the exporter targets fp32/fp16 graphs.

**Workaround used (works today):** keep Aidge only for model load/check and
emit the exact mixed int8-spatial / float32-GDN C directly from the ORT QDQ
parameters with `test_acetone_gdn64_int8.py` (same strategy as
`lc03/gen_modelA_int8_c.py`), then compile with gcc and validate against ONNX
Runtime.

**Possible fix to make AIDGE/ACETONE generate C for this model (planned
contribution later):** the goal is to extend AIDGE/ACETONE so it can emit C
natively for this hybrid INT8 QDQ + float32-GDN graph, replacing
`test_acetone_gdn64_int8.py` as the generation path. Proposed contribution:
1. Add frontend handling for the ONNX QDQ pattern — fold `Q`/`DQ` pairs into
   quantized `Conv`/`ConvTranspose` nodes, or expose explicit quantized
   operators with compute-dims/forward/backend support, including per-channel
   weight `axis`, activation scale/zero-point, and float (spatial_noout) output.
2. Add ACETONE lowering/export templates for `QuantizeLinear`,
   `DequantizeLinear`, `Round`/`Cast` and int8 QDQ convs, or pass scales,
   zero-points and axis as static metadata consumed by the generated C instead
   of executable float ops.
3. Register an `export_acetone` registrar for `Round` (or avoid introducing
   `Round` during graph simplification/folding) so ACETONE compile does not
   abort on `N5Aidge8Round_OpE`.
4. Support hybrid graphs: keep float32 GDN/Sqrt/Div islands as float C calls
   (or foreign ops) while exporting the int8 spatial layers, so one generated C
   file covers the full mixed model and LoCod can lower conv2/conv4 directly
   from it.
5. Validate the ACETONE-generated C against ONNX Runtime on test images
   (bit-exact or within tolerance) before switching the LoCod flow from the
   custom generator to the native ACETONE path.

The lowest-effort immediate path remains the direct QDQ-to-C generator already
implemented here; the contribution above is the long-term replacement.

## 4. LoCod PS/PL split (`locod_test_encoder_model_gdn64_int8/`)

Architecture:

- **PL (one LoCod accelerator, layer-selectable 2/4):**
  - `conv2`: q1 uint8 `[128,32,32]` → f1 float `[128,16,16]`
  - `conv4`: q2 uint8 `[128,16,16]` → f2 float `[128,8,8]`
  - 16 output channels × 4 pixels = 64 int8 MAC lanes (`MAC16`).
  - Input workspace q1/q2 cached in local BRAM (131 KB max) and one 16-channel
    weight block (51.2 KB) cached per output-channel block; full 819,200 B weight
    blob stays in DDR and is streamed. Total PL blob 821,264 B.
  - **Critical implementation note:** Bambu byte loads from the AXI workspace
    return lane 0 of the 32-bit word for all four byte addresses. The input copy
    therefore reads `uint32_t` words and shifts out the four bytes. Constant
    input tests mask this bug; real latents do not.
- **PS (ARM Cortex-A9):** quant input, conv0, GDN0, quant1, GDN1, quant2, GDN2,
  quant3, conv6.
  - GDN uses NEON `vmlaq_f32` + `vrsqrteq_f32` with 2 Newton steps.
  - conv0/conv6 use NEON int8 kernels (`vmlal_s16`), weights in `params_gdn64_cpu.h`.
- **DMA mapping note:** LoCod's `FPGA()` macro re-runs `init_accelerator_memory()`
  and advances the DMA address; call it **once**, then use
  `cp_param_and_result_to_accel_memory()` + `start_accelerator()` for subsequent
  layer calls so `param + w_off/ws_off` continues pointing to the mapped weight
  and workspace DDR windows.
- **CPU/PL coherence:** `__sync_synchronize()` around PL starts/waits.

### Files

| File | Purpose |
|---|---|
| `main.c` | split driver, timing summary, CPU reference check, saves latents + LC01/LC02 packets |
| `accel.c` | PL weight-cached conv2/conv4 accelerator |
| `kernel_cpu_gdn64.c` | `aidge_load_weights()`, NEON conv0/conv6, scalar fallback on desktop |
| `g_a_gdn64_int8.c/.h` | tiled CPU reference + exported PS stage functions + NEON GDN |
| `gen_params_gdn64_pl.py` | generates `params_gdn64_pl.h`, `params_gdn64_cpu.h`, `io.h`, `layout_gdn64.json` |
| `io.h` | workspace layout: F1 @0 (131072 B), Q1 @131072 (131072 B), Q2 @262144 (32768 B), F2 @294912 (32768 B); WS_SIZE=327680 |
| `packet_codec*.{c,h}` | LC01 Rice / LC02 Laplace+range coders |
| `README.md` | desktop / LoCod build commands |

### Board results (PYNQ-Z2, 100 MHz PL)

Latest loaded bitstream (18:38 build, after word-load fix):

- **Correctness:** `split vs CPU reference max|diff| = 0.000e+00`; debug
  `conv2 f1 max|diff|=0`, `conv4 f2 max|diff|=0`.
- **Single run (`runs: 1`):**
  - PL time (conv2+conv4): **548.390 ms**
  - PS time (rest stages): **438.309 ms**
  - Total execution time: **986.715 ms**
- Earlier split before optimisation: PL 3296 ms + PS 1356 ms = 4652 ms.
- Local desktop split (x86) matched CPU bit-exact throughout.

### Bitstream resources / timing (latest build)

- LUT 20,204 / 53,200 (37.98%)
- FF 25,297 / 106,400 (23.78%)
- BRAM 48 / 140 RAMB36 (34.29%)
- DSP 66 / 220 (30.00%)
- Power 1.933 W, junction 47.3 °C
- **Timing: WNS −0.127 ns, 13 failing setup endpoints (TNS −0.584 ns); hold clean.**
  Functionally verified exact; needs pipelining/shortening of the float
  `bias + acc*osc` store path for timing-clean signoff.

## 5. Ground-station scoring

Script: `Ground_station/compute_score_gdn64.py` (adapted from `compute_score_int8.py`).

```bash
cd ~/Aidge/aidge-comp-linux/Ground_station
~/Aidge/venv/bin/python compute_score_gdn64.py
```

Defaults:

- decoder `Model/int8/gdn64_qdq_noout/g_s_synthesis.onnx`
- latents `FPGA_latents/model_gdn64_int8/{latents.bin,compressed_latents.bin,compressed_latents_cdf.bin}`
- image `DataSet/test/0300724_000.png`
- output directly in `Ground_station/`:
  `comparison_gdn64_int8.png`, `recon_gdn64_raw.png`, `recon_gdn64_lc01.png`,
  `recon_gdn64_lc02.png`

Golden tile `0300724_000.png` result:

```text
LC01 657 B  identical q vs raw: True
LC02 487 B  identical q vs raw: True
raw / LC01 / LC02  PSNR 37.96 dB  SSIM 0.8604
LC01 Rice packet: 657 B (1.28 bpp, 18.7:1 vs raw)
LC02 Laplace+range packet: 487 B (0.95 bpp, 25.2:1 vs raw)
```

Note: 37.96 dB is this single golden tile; full test-set QDQ average is 30.74 dB.
LC01/LC02 packet roundtrip latents are identical (`mismatches = 0/3072`).

Dense tile `0300724_012.png` verified on board and ground station:
- PL 548.425 ms + PS 417.804 ms = **Total 966.246 ms**, split `max|diff| = 0`
- LC01 **1159 B** (2.26 bpp, 10.6:1), LC02 **876 B** (1.71 bpp, 14.0:1),
  unpack mismatches 0/3072
- ground-station decode: **PSNR 29.72 dB, SSIM 0.8498**
  (`Ground_station/comparison_gdn64_int8_0300724_012.png`)

## 6. LoCod build command (latest)

```bash
cd /home/user/Aidge/LoCod
bash ./locod.sh -t pynqz2 -f \
  /home/user/Aidge/aidge-comp-linux/locod_test_encoder_model_gdn64_int8/main.c \
  /home/user/Aidge/aidge-comp-linux/locod_test_encoder_model_gdn64_int8/accel.c \
  /home/user/Aidge/aidge-comp-linux/locod_test_encoder_model_gdn64_int8/kernel_cpu_gdn64.c \
  /home/user/Aidge/aidge-comp-linux/locod_test_encoder_model_gdn64_int8/g_a_gdn64_int8.c \
  /home/user/Aidge/aidge-comp-linux/locod_test_encoder_model_gdn64_int8/io.h \
  /home/user/Aidge/aidge-comp-linux/locod_test_encoder_model_gdn64_int8/g_a_gdn64_int8.h \
  /home/user/Aidge/aidge-comp-linux/locod_test_encoder_model_gdn64_int8/params_gdn64_pl.h \
  /home/user/Aidge/aidge-comp-linux/locod_test_encoder_model_gdn64_int8/params_gdn64_cpu.h \
  /home/user/Aidge/aidge-comp-linux/locod_test_encoder_model_gdn64_int8/packet_codec.c \
  /home/user/Aidge/aidge-comp-linux/locod_test_encoder_model_gdn64_int8/packet_codec.h \
  /home/user/Aidge/aidge-comp-linux/locod_test_encoder_model_gdn64_int8/packet_codec_cdf.c \
  /home/user/Aidge/aidge-comp-linux/locod_test_encoder_model_gdn64_int8/packet_codec_cdf.h \
  /home/user/Aidge/aidge-comp-linux/locod_test_encoder_model_gdn64_int8/stb_image.h
```

Load bitstream on board: byte-swap `fpga.bin` to `/lib/firmware/fpga_swapped.bin`
and write `fpga_swapped.bin` to `/sys/class/fpga_manager/fpga0/firmware`
(see `load_fpga_pynqz2.sh` / `script_load_fpga_bin_tool.txt`).

## 7. Board batch analysis — top 20 images

351 valid images were fetched from the PYNQ-Z2 batch
(`FPGA_latents/model_gdn64_int8_batch/`) and scored on the ground station:
mean **PSNR 32.323 dB**, mean SSIM 0.8588, mean total time **976.3 ms**
(PL ≈ 547.6 ms nearly constant, PS 411.8–471.6 ms), mean LC01 **944.1 B**,
mean LC02 **713.0 B**.

Ranking tool: `Ground_station/rank_gdn64_batch.py`. Each image is min-max
normalised over the 351-image batch on the four requested metrics — PSNR
(higher better), total execution time (lower better, parsed from
`logs/<stem>.log`), LC01 bytes (lower better), LC02 bytes (lower better) —
and averaged with equal 25% weights into a 0–100 composite score.
Outputs: `FPGA_latents/model_gdn64_int8_batch/best20.csv`, `best20.json`,
`best40.csv`, `best40.json`, contact sheets `best20_contact_sheet.png` and
`best40_contact_sheet.png` under `batch_image/`. Top-40 comparison images are
also embedded in `Model_Result/models_report.md` and stored under
`Model_Result/best40/`.

| # | stem | score | PSNR (dB) | SSIM | total (ms) | LC01 (B) | LC02 (B) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 0301839_018 | 95.50 | 41.58 | 0.7978 | 970.3 | 502 | 230 |
| 2 | 0301839_013 | 95.46 | 41.08 | 0.8120 | 967.0 | 520 | 243 |
| 3 | 0301839_017 | 92.85 | 40.66 | 0.8322 | 968.9 | 535 | 275 |
| 4 | 0300729_022 | 90.02 | 39.44 | 0.8159 | 963.5 | 576 | 363 |
| 5 | ARC-2010-ACD10-0054-011_011 | 89.67 | 38.45 | 0.8929 | 968.7 | 540 | 296 |
| 6 | 0301839_023 | 87.05 | 40.30 | 0.8548 | 980.8 | 537 | 289 |
| 7 | 0300724_020 | 86.13 | 38.60 | 0.8671 | 961.8 | 625 | 443 |
| 8 | GSFC_20171208_Archive_e000362_003 | 85.78 | 37.81 | 0.8803 | 963.3 | 603 | 424 |
| 9 | ARC-2010-ACD10-0054-011_000 | 84.94 | 37.20 | 0.8864 | 963.1 | 617 | 418 |
| 10 | ARC-2010-ACD10-0054-011_013 | 84.65 | 38.09 | 0.8974 | 973.0 | 589 | 348 |
| 11 | GSFC_20171208_Archive_e000278_004 | 83.00 | 36.45 | 0.8152 | 963.3 | 626 | 444 |
| 12 | GSFC_20171208_Archive_e000362_021 | 82.89 | 37.79 | 0.8647 | 972.4 | 592 | 403 |
| 13 | 0300724_013 | 82.76 | 38.66 | 0.8641 | 973.0 | 612 | 415 |
| 14 | 0300724_023 | 81.52 | 38.14 | 0.8701 | 970.0 | 638 | 456 |
| 15 | 0301839_014 | 81.43 | 37.38 | 0.8886 | 967.5 | 662 | 442 |
| 16 | ARC-2010-ACD10-0054-011_018 | 81.13 | 36.83 | 0.8856 | 964.5 | 665 | 471 |
| 17 | GSFC_20171208_Archive_e000439_017 | 80.74 | 36.75 | 0.8322 | 966.6 | 647 | 468 |
| 18 | GSFC_20171208_Archive_e000278_003 | 80.53 | 36.03 | 0.8047 | 968.6 | 625 | 438 |
| 19 | GSFC_20171208_Archive_e000278_008 | 80.48 | 36.45 | 0.8163 | 966.4 | 649 | 465 |
| 20 | GSFC_20171208_Archive_e000362_020 | 80.18 | 37.13 | 0.8556 | 971.7 | 626 | 448 |
