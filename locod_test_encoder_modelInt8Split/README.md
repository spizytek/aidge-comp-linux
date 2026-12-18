# locod_test_encoder_modelInt8Split

New isolated implementation of the int8 spatial + CPU/FPGA split architecture
(leave `locod_test_encoder_modelFp16/` and `locod_test_encoder_modelInt16/`
untouched).

## Architecture

- **Spatial convs (conv0/2/4/6, 5x5 stride 2, ~334 M MACs = 87 %):**
  int8 operands, int32 integer accumulation, float dequant output
  `bias + (float)acc * (act_scale * weight_scale[c])`.
  Source model: `~/Aidge/int8_work/model/encoder_spatial_noout.onnx`
  (software full-test 37.543 dB / 0.9482, LC02 1049 B mean).
- **GDN 1x1 convs (conv1/3/5) + Pow/Sqrt/Div/Mul:** float32 on the ARM CPU.
- **Weight layout:** spatial weights reordered ONNX `[Cout,Cin,5,5]` ->
  `[Cin,5,5,Cout]`, packed 4 int8 per 32-bit word in the PL DDR blob. This
  makes 16 consecutive output-channel weights contiguous for 16-lane MACs.
  GDN float weights reordered `[Cin,Cout]`. `params_int8.h` stores the same
  integer values for CPU and PL (single source of truth).

## Files

| file | role |
|---|---|
| `gen_params_int8.py` | extract model/QDQ params -> `params_int8.h`, `io.h`, `layout.json` |
| `params_int8.h` | generated int8 spatial weights (packed), float scales/biases, GDN float weights |
| `io.h` | workspace layout (same float workspace as int16), PL blob offsets, golden vector, split fields in `param_encoder` (`layer`, `c_start`, `c_end`) |
| `kernel_cpu.c` | CPU kernel: scalar reference + ARM NEON spatial/GDN paths (`#ifdef __ARM_NEON`); exposes `forward_cpu_spatial(ws,layer,c0,c1)`, `forward_cpu_gdn(ws,stage)`, `forward_cpu_finish` |
| `accel.c` | PL spatial-conv engine for Bambu/LoCod: one shared code path for all 4 spatial layers, **16 output channels x 4 output pixels = 64 int8 multiply lanes** (64 DSP48E1), 4 weight word loads shared across 4 pixels |
| `main.c` | split driver: per spatial layer starts PL on `[0,pl_ch)` then computes CPU `[pl_ch,cout)` concurrently (async `FPGA` + `wait_accelerator` on board; synchronous simulation on desktop), then CPU GDN; args `[image] [cpu|percent]` |
| `validate_latents.py` | compare C latents vs ORT `encoder_spatial_noout.onnx`, PSNR/SSIM, LC02 bytes |
| `packet_codec*.{c,h}`, `stb_image.h`, `locod_host.h` | copied from int16 directory |

Regenerate params (from repo root or anywhere):

```bash
cd ~/Aidge/aidge-comp-linux/locod_test_encoder_modelInt8Split
~/Aidge/venv/bin/python gen_params_int8.py
make -j2
./bin/run_encoder
~/Aidge/venv/bin/python validate_latents.py
```

## Current state

- `kernel_cpu.c` **scalar/desktop** validated:
  - golden tile `0300724_000.png`: C latents vs ORT `max diff 6.1e-5`,
    **rounded latents identical**, both PSNR **42.8396 dB / 0.9516**,
    Rice 888 B / LC02 514 B; desktop x86 forward **0.288 s**.
  - dense tile `0300724_012.png`: C 34.17 dB / 0.9448 vs ORT 34.14 /
    0.9447; 15/5120 rounded latents differ (ORT uses float dequantized Conv
    accumulation while the port uses exact int32 integer accumulation; the
    C exact-integer result is the reference for CPU/PL bit-exactness).
- **ARM NEON path** in `kernel_cpu.c`:
  - `spatial_tile_neon`: 16 output channels x 2 output pixels per pass,
    `vld1q_s8` 16 weights, widen int8->int16, `vmlal_s16` into 8 int32x4
    accumulators, exact int32 accumulation identical to scalar.
  - `gdn_conv1x1_neon`: 16 output channels x 2 pixels per pass using
    `vmlaq_n_f32`.
  - **Board measurement (dense `0300724_012.png`, PYNQ-Z2 CPU):**
    `CPU forward time 1.228601 s` (vs 7.961 s old fp16 scalar CPU = 6.5x),
    Rice 1636 B / LC02 1425 B, PSNR **34.17 dB / 0.9448**, latents identical
    after unpack.
- **PL split engine + driver implemented:**
  - `accel.c`: shared 64-lane (16 ch x 4 pixels) int8 spatial kernel; output
    `ws` channels `[c_start,c_end)` selected at run time; all 4 spatial layers
    reuse the same code site (only ~64 16x16 multipliers total).
  - `main.c`: split flow per layer: PL `[0,pl_ch)` async, CPU `[pl_ch,cout)`
    concurrent, wait PL, CPU GDN; args `./run_encoder [img|-] [cpu|pct]`
    (default 67%).
  - Desktop split simulation (sequential) is **bit-identical to full CPU**
    on golden and dense tiles (`maxdiff 0.0`), packets 888/514 B and
    1636/1425 B unchanged.
  - **Board PL build/run:** timing clean (**WNS +0.073 ns**), 96 DSP
    (43.6 %), LUT 20,837 (39.2 %), BRAM 8, bit-exact (1636/1425 B,
    34.17 dB/0.9448). But PL is **~38 cycles per external AXI word read**
    → layer2 PL wait 3.78 s, total split 6.56 s. PL is memory-latency bound;
    pct=0 currently best on board.
  - **Dual-core CPU + O3/unrolled NEON:** `cpu`/`pct=0` uses cached arena and
    two pthreads (tiles for layers 2/4, channel blocks for 0/6, pixel halves
    for GDN). Desktop x86 0.288 → 0.135 s (2.1x). Needs CPU rebuild; see
    `~/Aidge/LoCod/locod-core/Makefile` `-lpthread` patch.
