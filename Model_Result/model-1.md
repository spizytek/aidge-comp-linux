# Model 1 — J. Ballé factorized prior, encoder on PL

**Benchmark sheet — status 2026-12-17 (fp16 storage variant added, §10)**

- Model: J. Ballé **factorized prior** (`bmshj2018-factorized`), encoder `g_a` only
- Deployment: encoder on the PYNQ-Z2 PL (LoCod), decoder `g_s` on the ground station (ONNX Runtime)
- Target: PYNQ-Z2, Xilinx XC7Z020, PL @ 100 MHz, PS dual Cortex-A9 @ 650 MHz, 512 MB DDR3
- Toolchain: Aidge 0.11.0 → ACETONE export → C → LoCod (Panda-Bambu 0.9.8) → Vivado 2026.1
- Build flags: `NO_BRAM`, `MEM_ACC_11`, `D21`, 32-bit data bus, `sqrt_fp32` (5 divisions), `pow → x*x`
- Board memory: `mem=256M`, PL window `0x10000000–0x1FFFFFFF` (S_AXI_HP0)

---

## 1. Model

| field | value |
|---|---|
| Model | J. Ballé factorized prior (`bmshj2018-factorized`) |
| Hyperprior `h_a / h_s` | none |
| Encoder | `g_a` on PL (`forward()`) |
| Decoder | `g_s` on ground station (`Model/bmshj2018_q8_decoder.onnx`) |
| Input | 3 × 64 × 64 RGB, /255 → `[0, 1]` |
| Latent | 320 × 4 × 4 = **5,120** float32 |
| Parameters | **3,505,670** (20 tensors: 4 conv 5×5, 3 depthwise 1×1, biases) |
| Weight size | **14.02 MB** (fp32) |
| Quantisation | `round` (nearest-even), step 1 |
| Entropy coder | per-channel Rice (k ∈ 0..13, 4-bit RLE k-table) + CRC32 |
| Bitstream | `.bin` packet: 22 B header \| RLE k-table \| Rice payload \| CRC32 |

## 2. Reconstruction quality

Reference image: `DataSet/test/0300724_000.png` (64 × 64 RGB)

| metric | value |
|---|---|
| PSNR (compressed packet → `g_s`) | **42.90 dB** |
| SSIM | **0.9574** |
| PSNR (raw latents → `g_s`) | 42.90 dB (identical) |
| max abs difference raw vs compressed reconstruction | 0.0 |

> ⚠️ Measured on a **single image**. The report should average PSNR / SSIM over
> 100–200 tiles of `DataSet/test` using the same decoder.

## 3. Sizes and compression

| item | bytes | bpp | vs raw RGB |
|---|---:|---:|---:|
| raw RGB (64×64×3, 8-bit) | 12,288 | 24.00 | 1.0 : 1 |
| original PNG file | 4,855 | 9.48 | 2.5 : 1 |
| raw latents dump (float32) | 20,480 | 40.00 | 0.60 : 1 (1.67× expansion) |
| **compressed packet (this tile)** | **864** | **1.69** | **14.2 : 1** (5.6 : 1 vs PNG) |
| compressed packet (median, 100 tiles) | 1,238 | 2.42 | 9.9 : 1 (5.8 : 1 vs PNG) |
| ideal entropy bound (reference) | ≈ 1,078 | 2.11 | 11.4 : 1 |
| packet overhead | 40 | — | 22 B header + ~14 B k-table + 4 B CRC |

## 4. Latency and throughput

| metric | value |
|---|---|
| **FPGA inference per 64 × 64 tile** | **327.26 s** |
| PL clock | 100 MHz |
| throughput | 0.0031 tiles/s → 12.5 pixels/s |
| 512 × 512 image (64 tiles) | ≈ 5.8 h |
| CPU `pack_latents` (PS, Rice + CRC) | **[TO MEASURE]** (timer bug fixed; expect 20–200 µs) |
| PS share of total | ≈ 0.0001 % |
| PS polling overhead (`usleep(1)` loop, 327 M iterations) | **[TO MEASURE]** via `time` user/sys |
| Ground station decode + metrics | **[TO MEASURE]** (per tile) |
| airtime @ 9.6 kbps (864 B) | 0.72 s / tile |
| airtime @ 1 Mbps | 6.9 ms / tile |

## 5. Memory

| domain | metric | value |
|---|---|---|
| FPGA on-chip | Block RAM / DSP / FF / LUT | **[TO MEASURE]** — Vivado utilization report |
| FPGA on-chip | arrays allocated in BRAM | **0** (`Internally allocated memory: 0`) |
| DDR (PL window) | weights 14.02 MB + workspace 6.21 MB + param/result 69 KB | **≈ 20.4 MB** |
| DDR (mapped window) | reserved for PL | 256 MB (`mem=256M`) |
| CPU (PS) | `locod-cpu` binary | 14 MB (weights also in `.rodata`) |
| CPU (PS) | RSS / peak | **[TO MEASURE]** (`/usr/bin/time -v`) |
| Ground station | decoder ONNX | 14 MB |
| Ground station | runtime RSS | **[TO MEASURE]** |

## 6. Latent statistics (200-image sample)

| metric | median | p10 – p90 |
|---|---|---|
| zeros after `round` | 71.1 % | 44 – 88 % |
| nonzero values | 1,452 | — |
| distinct rounded values | 51 | max 93 |
| max \|q\| | 137 | up to 261 |
| channels entirely zero | 73 / 320 | 44 – 251 |
| sparsity of the dumped tile | 88.8 % | — |

## 7. Open measurements

- [ ] **FPGA resources + timing + power.** `locod.sh` line 418 deletes the Vivado
      project (`rm -rf locod-vivado_*`). Comment that line, re-run, then:

      ```bash
      cd ~/Aidge/LoCod/submodules/locod-fpga/xilinx/locod-vivado_pynqz2/locod-vivado_pynqz2.runs/impl_1
      grep -A4 -E 'Slice LUTs|Slice Registers|Block RAM Tile|DSPs' top_pynqz2_utilization_placed.rpt
      grep -E 'WNS|WHS' top_pynqz2_timing_summary_routed.rpt | head -4
      grep -E 'Total On-Chip Power|Dynamic|Device Static' top_pynqz2_power_routed.rpt | head -5
      ```

- [ ] **CPU pack time.** Use `end_cpu - begin_cpu` (not `begin_cpu - begin_cpu`),
      integer nanoseconds, averaged over 1,000 iterations.
- [ ] **PS CPU load + RSS.** `sudo /usr/bin/time -v ./locod-cpu 2> time.txt`.
- [ ] **Ground decode time.** Time the `dec.run(...)` call in `compute_score.py`.
- [ ] **Average quality over the test set.** PSNR / SSIM for 100–200 tiles.

## 8. Extra parameters for comparison with an optimised model

- **Rate–distortion point**: 1.69 bpp @ 42.90 dB (this tile); 2.42 bpp @ — (test-set average, to fill).
- **Energy per tile / per bit**: needs the power report — `P × 327 s`, divided by 6,912 bits.
- **Algorithmic work**: 4 conv 5×5 (192/192/192/320 ch) + 3 depthwise 1×1;
  ≈ 0.86 G MACs per tile → ≈ 2.6 MAC/s effective at 327 s.
- **Build artefacts**: `fpga.bin` 3.9 MB, `locod-cpu` 14 MB, `forward.v` 2.0 MB.
- **Design-space knobs**: `data-bus-bitsize` 32 ↔ 64, `channels-type`
  `MEM_ACC_11` ↔ `NN/2`, `memory-ctrl-type` `D21` ↔ `D11`, pipelining `-p`,
  `sqrt_fp32` replacement, `pow → x*x`.
- **Determinism**: FPGA result bit-identical to the C model; ground `unpack`
  reproduces the quantised latents exactly (CRC-verified).

## 9. Summary

> Ballé factorized-prior encoder (3.51 M params, 14.0 MB weights) on a 100 MHz
> Zynq-7020 PL: 64 × 64 RGB tile encoded in **327 s** using **0 on-chip arrays**
> (all data streamed via AXI-HP0 from DDR, 20.4 MB); latents (5,120 fp32)
> compressed on the PS to **864 B (1.69 bpp, 14.2 : 1 vs raw, 5.6 : 1 vs PNG)**
> with a Rice coder (~40 B overhead); ground decoder reconstruction
> **PSNR 42.90 dB / SSIM 0.957**.

**Current best (see §11–§15):** fp16 tiled + LSS **53.76 s**/tile (LC02 packet
−35.4 % mean vs Rice); **int16** port **26.45 s**/tile on board (2.03× faster,
PSNR unchanged within 0.01 dB, 18 DSP, **timing currently violated WNS
−0.489 ns**); ARM CPU-only baseline **7.96 s**/tile (6.75× faster than fp16 PL).

## 10. FP16 storage variant (fp16 weights/activations, fp32 accumulation)

Implemented in `locod_test_encoder_modelFp16/` from the ACETONE fp16 export
(`test_acetone_fp16.py`, model `Model/fp16/enc_fp16w.onnx`). This is **fp16
storage with fp32 arithmetic and one fp16 round-to-nearest-even per store** —
not the earlier Bambu all-fp16 arithmetic experiment (see note below).

### Implementation

- `io.h`: `typedef uint16_t fp16_t` (raw IEEE-754 binary16 bits); the LoCod
  host structs keep `float in[12288]` / `float out[5120]`, converted at the
  start/end of `forward()`.
- `accel.c`: software `f16_to_f32` / `f32_to_f16` helpers (bit-exact against
  GCC `_Float16` for all 65,536 half patterns and 5M random finite floats;
  RNE, subnormals, overflow/NaN). Required because the Petalinux
  Cortex-A9 `arm-xilinx-linux-gnueabi-gcc` invocation does not enable
  `_Float16`.
- **32-bit packed DDR access**: the LoCod external memory port is 32-bit and
  raw 16-bit (`uint16_t`) array accesses aliased adjacent halves on the board
  (first run: paired duplicate latents, 0 B packet). `accel.c` therefore packs
  two fp16 values per aligned `uint32_t` word and accesses all weights and
  workspace through 32-bit loads/stores (`rd16` / `wr16`). Elementwise GDN
  loops process one full word (2 values) per iteration.
- `params.h`: 20 parameter arrays as raw `uint16_t` bit patterns (28 MB text).
- Weights: **3,505,670 fp16 = 7,011,340 B (7.01 MB)** instead of 14.02 MB.
- Workspace: **3,106,816 B** fp16 activation layout + **24,576 B** fp16 input
  copy = **3,131,392 B** instead of 6.21 MB.
- `pow(x, 2)` → `x*x`; `sqrt` → `sqrt_fp32` (same as fp32 port).

### Hardware result — golden tile `0300724_000.png`

Board output stored in `FPGA_latents/model3_encoder/`; ground-station score
with `Ground_station/compute_score.py`.

| metric | fp32 baseline | fp16 storage (this run) |
|---|---:|---:|
| FPGA inference / 64×64 tile | 327.26 s | **337.56 s (+3.1 %)** |
| CPU `pack_latents` (PS) | not measured | **1.875 ms** |
| PSNR (packet → `g_s`) | 42.90 dB | **42.89 dB (42.8926)** |
| SSIM | 0.9574 | **0.9575 (0.95754)** |
| compressed packet | 864 B (1.69 bpp, 14.2 : 1) | **864 B (1.69 bpp, 14.2 : 1)** |
| identical latents after unpack | yes | **yes** |
| max \|raw − compressed\| reconstruction | 0.0 | **0.0** |
| weights | 14.02 MB | **7.01 MB** |
| workspace | 6.21 MB | **3.13 MB** |

- Hardware latents match the fp16 C reference (`output_acetone_fp16` export):
  max abs diff 0.00390625, mean 8.7e-5, **rounded latents identical (0 changed)**.
- Reconstruction PSNR/SSIM equal to fp32 baseline; latency penalty is the
  software binary16↔float conversion logic (DDR transaction count unchanged).
- **Measured host memory on the board** (`locod-cpu` on `0300724_012.png`,
  read from `/proc/<pid>/status`): `VmHWM / VmRSS = 8,064 kB` (~7.9 MiB,
  including the compiled-in 7.01 MB fp16 weight arrays in `.rodata`),
  `VmSize = 19,072 kB`. Linux sees `MemTotal 243,832 kB` (~238 MiB) with
  `mem=256M`; `free -m` showed 191 MiB available. PL-window placement from the
  LoCod log: param at `0x10000000`, result at `0x1000c008` (param struct
  49,160 B), plus weights 7,011,340 B and workspace 3,131,392 B →
  **~10.21 MB PL-side data**. Total project DDR touched ≈ **18.3 MB** (~3.6 %
  of the 512 MB board).

### Software validation over all 1,248 test tiles (`test_acetone_fp16.py --all-tiles`)

| encoder | mean PSNR | mean SSIM |
|---|---:|---:|
| fp32 ONNX Runtime | 37.81 dB | 0.9499 |
| ORT fp16 (reference) | 37.8091 dB | 0.94989 |
| ACETONE fp16 C export | **37.8129 dB** | **0.94997** |

Latent error C vs ORT fp16: max abs 0.25, mean per-tile max 0.094, max
relative 0.11 %; rounded latents identical on 43 / 1,248 tiles. Full test-set
mean is unchanged from fp32 within 0.01 dB.

### Note — earlier Bambu fp16-arithmetic experiment (`FPGA_latents/model2_encoder/`)

Separate negative result: forcing all `float` ops to TrueFloat fp16 with
`--fp-format=@*e5m10b-15nih --fp-format-propagate` on the fp32 kernel gave
340.17 s (+3.9 %), PSNR 42.10 dB / SSIM 0.9357 (−0.80 dB / −0.022), packet
859 B, weights still fp32 in DDR; LUT −0.3 %, FF −2.8 %, DSP 2→1, BRAM 0,
WNS +0.197→+0.008 ns, power 1.513→1.507 W. The loss comes from TrueFloat
rounding / disabled subnormals, not fp16 precision itself. Do not confuse this
with the fp16-storage variant above.

## 11. Tiled FP16 variant — BRAM local tiles (`LSS`), measured on board

Implemented in `locod_test_encoder_modelFp16/accel.c` (same fp16 packed-DDR
storage and numerics as §10). The tiled golden-tile board run produced latents
bit-identical to untiled `model3_encoder/` (42.8926 dB / 0.95754, packet
864 B). `FPGA_latents/model3_encoder_tile/` currently stores a later dense-tile
test (`0300724_012.png`: PSNR 34.44 dB / SSIM 0.9478, Rice 1615 B / LC02
1405 B).

### Changes vs §10

- `accel.c`: added local `float tile[27648]` and `float acc[1024]` inside
  `forward()` → **BRAM** under `--memory-allocation-policy=LSS`
  (`~/Aidge/LoCod/locod.sh` line 47; Vivado report deletion line 418
  commented out to keep reports).
- Input tiles are decoded from packed fp16 DDR to float **once on tile load**;
  inner MAC loops read local `tile[]` and stream weights once per
  `(c,i,h,w)` (reused over the spatial tile). `pow`, `sqrt`/GDN elementwise
  ops still use packed DDR workspace; summation order `(i,h,w)` preserved.
- Tiling sizes (kept below 32,768 words per array after `REQP-1962`
  cascaded-BRAM `ADDR15` DRC failure on `tile[76800]`):
  - conv0: whole padded input `3×68×68` (13,872)
  - GDN1 (32×32): spatial 8×8 tiles, patch `192×8×8` (12,288)
  - conv2: spatial 4×4 output tiles, padded patch `192×11×11` (23,232)
  - GDN3 (16×16): spatial 8×8 tiles, patch `192×8×8` (12,288)
  - conv4: spatial 4×4 output tiles, padded patch `192×11×11` (23,232)
  - GDN5 (8×8): whole input `192×8×8` (12,288)
  - conv6: whole padded input `192×12×12` (27,648 = max)
- DDR footprint unchanged (weights 7.01 MB + workspace 3.13 MB); **on-chip
  BRAM = 20 tiles (14.29 % of 140)** from Vivado report.

### Hardware result (same golden tile)

| metric | fp32 baseline (untiled) | fp16 untiled (§10) | fp16 tiled + LSS |
|---|---:|---:|---:|
| FPGA inference / tile | 327.26 s | 337.56 s | **53.76 s** |
| speedup vs fp32 | 1× | 0.97× | **6.1×** |
| throughput | 0.0031 tiles/s (12.5 px/s) | 0.0030 tiles/s | **0.0186 tiles/s (76.2 px/s)** |
| 512×512 image (64 tiles) | ~5.8 h | ~6.0 h | **~0.96 h** |
| CPU `pack_latents` | not measured | 1.875 ms | **1.863 ms** |
| PSNR / SSIM | 42.90 dB / 0.9574 | 42.8926 dB / 0.95754 | **42.8926 dB / 0.95754** |
| packet | 864 B | 864 B | **864 B** |
| latents vs untiled fp16 | — | ref | **bit-identical (max diff 0.0)** |
| weights / workspace (DDR) | 14.02 / 6.21 MB | 7.01 / 3.13 MB | **7.01 / 3.13 MB** |
| BRAM tiles | 0 | 0 | **20 (14.29 %)** |

Vivado 2026.1 implementation (tiled build):
- Slice LUTs **25,407 (47.76 %)**; Slice Registers **21,740 (20.43 %)**;
  F7/F8 muxes 57/15; Block RAM Tile **20 (14.29 %)**; DSPs **4 (1.82 %)**
- Timing @ 100 MHz met: **WNS +0.243 ns**, WHS +0.012 ns
- Power **1.633 W** total (dynamic 1.492 W, static 0.142 W), junction 43.8 °C
- Energy / tile ≈ 1.633 W × 53.76 s ≈ **87.8 J** (vs ≈495 J fp32 baseline,
  ~5.6× less)

## 12. Lossless entropy coding upgrade: LC02 Laplace + range coder

The existing Rice codec (`packet_codec.c/.h/.py`, LC01) is untouched. An
independent per-channel discrete Laplace + range coder was added:

| file | role |
|---|---|
| `locod_test_encoder_modelFp16/packet_codec_cdf.c/.h` | C LC02 encoder/decoder (`pack_latents_cdf`, `unpack_latents_cdf`); guarded `#ifndef LOCOD_FPGA` so Bambu ignores it |
| `Ground_station/packet_codec_cdf.py` | byte-identical Python LC02 pack/unpack |
| `Ground_station/compare_codecs.py` | side-by-side LC01 vs LC02 verification |
| `Ground_station/compute_score.py` | evaluates both packets + 4-panel comparison figure |
| `locod_test_encoder_modelFp16/main.c` | packs both LC01 and LC02 (`/tmp/compressed_latents.bin`, `/tmp/compressed_latents_cdf.bin`) |

### Model / packet

- `q = round_even(latents)` unchanged (5,120 values = 320×4×4).
- Per channel, zero-centred discrete Laplace `P(q) ∝ r^|q|`; scale index 0 =
  dead channel (all 16 values zero, no payload bits); 15 active log-spaced
  scales `b = -1/ln r ∈ [2^-3, 2^7]`.
- 320 scale indices are coded first with an adaptive order-0 range model;
  magnitudes use per-channel CDF tables (normalised total 16384), with escape
  + 24-bit raw for `|q| > 512` or zero-width CDF bins; sign bit if `|q| > 0`.
- Packet: same 22-byte header (magic `LC02`, version 2), range-coded stream,
  CRC32. Range coder is LZMA-style byte-oriented with power-of-two total 16384.
- C and Python packs are **byte-identical** on test vectors (including
  all-zero, sparse, dense, and `|q| > 512` escape cases); Python unpack of C
  packets and C unpack of Python packets match exactly.

### Results (same quantised latents → identical PSNR/SSIM/reconstruction)

| tile | Rice LC01 | Laplace LC02 | saving |
|---|---:|---:|---:|
| `0300724_000` (golden, sparse) | 864 B (1.69 bpp, 14.2:1) | **468 B (0.91 bpp, 26.3:1)** | **45.8 %** |
| `0301839_007` | 1005 B (1.96 bpp, 12.2:1) | **591 B (1.15 bpp, 20.8:1)** | **41.2 %** |
| `0300724_012` (dense) | 1615 B (3.15 bpp, 7.6:1) | **1405 B (2.74 bpp, 8.7:1)** | **13.0 %** |
| full 1,248-tile `DataSet/test` (software encoder) | mean **1324 B**, median **1258 B** (p10 903, p90 1818); 2.59 bpp, 9.3:1 | mean **1026 B**, median **985 B** (p10 489, p90 1581); 2.00 bpp, 12.0:1 | **22.5 % mean / 21.3 % median** |
| first-100-tile subset | mean 1068 B | mean 690 B | mean 35.4 % / median 37.2 % |

- Board `0300724_012.png`: Rice 1615 B → LC02 1405 B, both unpack identically;
  PSNR 34.44 dB / SSIM 0.9478 for both; reconstruction diff 0.0.
- PS packing time on board: Rice **1.995 ms**, LC02 **5.921 ms** — negligible
  versus **53.76 s** FPGA time; FPGA bitstream unaffected.
- `compute_score.py` now prints both codec rows and saves 4-panel
  `comparison_model3_tile_cdf.png` (Original | Raw | Rice | Laplace CDF),
  `recon.png` and `recon_cdf.png`.

## 13. Boot memory / DMA window update

To reclaim most of the unused upper DDR while keeping the PL/DMA window
outside Linux:

- `/boot/uEnv.txt`: `mem=256M` → **`mem=480M`** (Linux `MemTotal` measured
  470,984 kB ≈ 460 MiB; top 32 MiB `0x1E000000–0x1FFFFFFF` reserved for PL).
- `~/Aidge/LoCod/locod-core/src/pynqz2_defs.h`: `DMA_BASE_ADDR` changed to
  `0x1E000000`; identical fallback in new
  `locod_test_encoder_modelFp16/main2.c` (`0x1E000000u`).
- Layout from base `0x1E000000` (32 MiB window): param `0x1E000000–0x1E00C008`,
  result `0x1E00C008–0x1E011008`, weights `0x1E100000–0x1E7AFC0C`, workspace
  `0x1F000000–0x1F2FC800`; top of DDR `0x20000000` → ~13 MiB headroom.
- Host-only rebuild required (`locod.sh --no-hard` with `main2.c` first; the
  bitstream does not change; runtime log must show param at `0x1e000000`).
- Project memory measured on board (previous `mem=256M` build): `locod-cpu`
  peak RSS 8,064 kB (7.9 MiB), VmSize 19,072 kB; PL-side data ~10.21 MB;
  total ~18.3 MB (~3.6 % of 512 MB physical DDR).

## 14. INT8 / INT16 quantization studies + INT16 board run

### INT8 spatial-conv study (software only, `~/Aidge/int8_work/README.md`)

- Naive full int8 QDQ is unusable: **29.27 dB** (−11 dB; minmax 14.3 dB);
  quantizing GDN 1×1 conv outputs creates exact zeros → `sqrt(0)`/`1/0`/NaN.
- Winning int8 scheme: int8 operands only on the four 5×5 spatial convs,
  float outputs + float GDN → **37.543 dB / 0.9482** over 1,248 tiles
  (−0.27 dB, −0.002 SSIM), LC02 mean **1049 B** vs 1026 B (+2.2 % packet,
  a rate/quality regression); weights ~3.84 MB. Not deployed on board.
- Files: `test_acetone_int16.py` sibling workflow is int16; int8 sweep scripts
  live in `~/Aidge/int8_work/` (fold_constants.py, sweep.py, extract_params.py,
  model/encoder_spatial_noout.onnx, scales/spatial_noout_params.json).

## 14b. INT16 variant — software validation + first board run

Software workflow: `test_acetone_int16.py` (repo root) reproduces static fp32
preparation → constant folding → Aidge load check → int16 QDQ (all 7 Convs,
calibration 100 train tiles, percentile; Conv outputs and GDN `Pow/Sqrt/Div/Mul`
stay float32), then generates the hardware headers. Aidge `PTQ` itself has no
strategy for `Sqrt`/`Div` (and `Pow`), so int16 calibration uses ORT QDQ
(`~/Aidge/int16_work/` holds the sweep/scripts; Aidge/ACETONE remain the
fp32/fp16 export path).

### Software results (`encoder_allconv16_noout.onnx`)

| variant | 20 tiles PSNR | 100 tiles PSNR / SSIM | full 1,248 PSNR / SSIM | full LC02 mean/median |
|---|---:|---:|---:|---:|
| fp32 | 40.266 | 40.796 / 0.9630 | 37.812 / 0.9499 | 1026 / 985 B |
| int8 spatial (previous) | 40.145 | 40.573 / 0.9608 | 37.543 / 0.9482 | 1049 / 1010 B |
| **int16 all convs, float outputs** | **40.238** | **40.788 / 0.9630** | **37.770 / 0.9499** | **1026 / 985 B** |

- ΔPSNR **−0.042 dB**, SSIM unchanged, LC02 packet unchanged.
- Int16 weights ≈ **7.01 MB** (same as fp16; no halving), plus metadata blob
  total **7,020,216 B**; float32 workspace **6,262,784 B** (+48 KiB input copy).
- Hardware design (`locod_test_encoder_modelInt16/`): all 7 Convs int16×int16,
  int32 accumulators with per-product right-shift `ACC_SHIFT=8` (rounding) and
  out-scale ×256 (int64 accumulators were replaced because Bambu generated a
  64-bit external memory bus and Vivado failed with width mismatch);
  `qtile[27648]` int16 + `acc[1024]` int32 in BRAM under LSS; GDN float32.
- Desktop golden tile: PSNR 42.8949 dB / SSIM 0.95735, rounded latents equal
  to ORT int16, Rice 863 B / LC02 468 B.

### Board result — `0300724_012.png`

| metric | fp16 tiled | int16 |
|---|---:|---:|
| FPGA time / tile | 53.76 s | **26.45 s (2.03× faster)** |
| PSNR / SSIM | 34.44 dB / 0.9478 | **34.43 dB / 0.9477** |
| Rice / LC02 packet | 1615 / 1405 B | **1615 / 1405 B** |
| PS pack Rice / LC02 | 2.0 / 6.1 ms | **2.08 / 6.12 ms** |

Vivado 2026.1 implementation: LUT **26,991 (50.73 %)**; FF **28,099 (26.41 %)**;
BRAM **17 (12.14 %)**; DSP **18 (8.18 %)**; power **1.798 W** (dynamic 1.652 W,
static 0.146 W), junction 45.7 °C. **Timing NOT met: WNS −0.489 ns, TNS
−68.071 ns, 475 failing endpoints** — the board produced correct latents on
this tile, but this build must be pipelined/timed before being reported as
timing-clean.

## 15. CPU-only ARM baseline and optimization findings

`locod_test_encoder_modelFp16/main.c` (CPU-only benchmark, written as
`main_optimization1.c` and renamed on the board; host-only, includes
`locod_host.h`, no `locod.h`/`FPGA()` call, direct `forward(p,&r)`; the fp16
hardware driver was preserved as `main_holdon.c`) compiled with `locod.sh`
(PetaLinux `arm-xilinx-linux-gnueabi-gcc -O2 -mcpu=cortex-a9 -mfpu=neon
-mfloat-abi=hard`) on the PYNQ-Z2:

| path | time / 64×64 tile | notes |
|---|---:|---|
| fp32 untiled PL | 327.26 s | baseline |
| fp16 untiled PL | 337.56 s | half memory |
| fp16 tiled + BRAM PL | 53.76 s | 6.1× vs fp32, 20 BRAM, 4 DSP |
| **ARM CPU-only, same tiled fp16 kernel** | **7.96 s** | same packets/quality; 6.75× faster than fp16 PL |
| int16 PL | 26.45 s | 2.03× vs fp16 PL; 18 DSP; **WNS −0.489 ns** |
| competitor (reference) | 0.25 s | int8 + CPU/FPGA split, 101 B / 31.4 dB |

- CPU and PL are both ~13.5–14 cycles/MAC; the CPU wins mainly on **650 MHz vs
  100 MHz** + VFP/NEON, so PL soft-float parallelism (Priority 2) or DSP/fixed
  point is needed for the PL to beat the CPU.
- Further non-int8 levers: accumulator splitting/unrolling, GDN fusion +
  inverse-sqrt, paired fp16 loads/wider bus, weight-stationary tiling, PL clock
  after pipelining. Current int16 blocker: negative setup slack.

## 16. INT8 spatial + CPU/FPGA split architecture (new folder)

`locod_test_encoder_modelInt8Split/` (isolated, fp16/int16 dirs untouched)
implements the chosen route to competitor latency: int8 spatial convs on the
big MAC budget + CPU/NEON GDN, bit-exact integer accumulation shared by CPU
and PL.

- Model: `~/Aidge/int8_work/model/encoder_spatial_noout.onnx`
  (full-set 37.543 dB / 0.9482, LC02 1049 B mean).
- `gen_params_int8.py` extracts:
  - spatial conv0/2/4/6 int8 weights reordered `[Cin,5,5,Cout]`, packed
    4/word (3,393,600 B + 7,200 B metadata = **3,400,800 B** PL blob);
  - per-channel combined scale `act_scale*weight_scale`, float biases,
    act scale/zp;
  - GDN conv1/3/5 float weights reordered `[Cin,Cout]` + float biases.
- `kernel_cpu.c`: scalar reference + ARM NEON paths:
  - `spatial_tile_neon`: 16 output channels x 2 pixels, int8 load, widen,
    `vmlal_s16` -> 8 int32x4 accumulators, exact int32 accumulation;
  - `gdn_conv1x1_neon`: 16 channels x 2 pixels `vmlaq_n_f32`;
  - elementwise float32 GDN on CPU.
- Desktop validation (`bin/run_encoder` x86, 0.288 s forward):
  - golden `0300724_000`: **rounded latents identical to ORT** (max diff
    6.1e-5), 42.8396 dB / 0.9516, Rice 888 B / **LC02 514 B**;
  - dense `0300724_012`: C 34.17 dB / 0.9448 vs ORT 34.14 / 0.9447 (15/5120
    rounded latents differ; exact-integer accumulation is the CPU/PL
    bit-exact reference).
- **Board CPU/NEON result — `0300724_012.png`:**
  - CPU forward **1.228601 s** (vs 7.961 s old fp16 scalar CPU = 6.5x faster),
    PS pack Rice 2.121 ms / LC02 6.090 ms;
  - Rice 1636 B / LC02 1425 B, identical latents after unpack,
    **34.17 dB / 0.9448** (matches desktop C).
- **Split implementation added in the same folder:**
  - `accel.c` shared 64-lane PL spatial-conv engine (16 output channels x 4
    output pixels; one code site for all 4 spatial layers selected by
    `param->layer`, output channel range `[c_start,c_end)`); 4 packed weight
    word loads shared across 4 pixels per 64 MACs; ~64 16x16 multipliers total.
  - `main.c` split driver: each spatial layer starts PL `[0,pl_ch)` async,
    CPU computes `[pl_ch,cout)` concurrently, waits, then runs CPU GDN;
    runtime split percentage argument (`./locod-cpu img [cpu|pct]`, default 67).
  - Desktop split simulation is bit-identical to full CPU on golden and dense
    tiles (`maxdiff 0.0`).

## 17. Split PL build + board run — timing clean, bit-exact, but AXI-read bound

Vivado 2026.1 implementation (shared 64-lane engine, 16ch x 4px):

| metric | previous int16 | this int8 split |
|---|---:|---:|
| LUT | 26,991 (50.7 %) | **20,837 (39.17 %)** |
| FF | 28,099 (26.4 %) | **26,919 (25.30 %)** |
| BRAM | 17 (12.1 %) | **8 (5.71 %)** |
| DSP48E1 | 18 | **96 (43.64 %)** |
| WNS / TNS | −0.489 ns / −68.07 ns | **+0.073 ns / 0.000 (MET)** |
| WHS / THS | — | +0.027 ns / 0.000 (MET) |
| power | 1.798 W | **1.724 W** |

Board PYNQ-Z2 (`./locod-cpu 0300724_012.png 67`):

- **Correct/bit-exact:** Rice 1636 B / LC02 1425 B, identical latents after
  unpack, **34.17 dB / 0.9448** — same as full CPU and previous split result.
- Latency per layer (PL 67 %, CPU 33 % concurrent):
  - layer 0: total 293 ms (PL wait 279 ms, CPU 13 ms)
  - layer 2: total **4022 ms** (PL wait 3777 ms, CPU 244 ms)
  - layer 4: total 1002 ms (PL wait 940 ms, CPU 61 ms)
  - layer 6: total 400 ms (PL wait 375 ms, CPU 24 ms)
  - total **6.56 s**, CPU spatial sum **0.342 s**.
- **Bottleneck:** the PL is not compute-bound — 64 lanes wait on external
  weight reads. LoCod's `master_memory_ctrl` is AXI4-Lite single-beat, about
  **~38 cycles per 32-bit external read**; 4 packed weight-word reads per
  64 MAC group gives `4*38/64 ≈ 2.4 cycles/MAC` (≈ 8.1 s full spatial),
  matching the measurement. Also the memory controller/LSS local reads add
  overhead. To make PL beat CPU, weights must be cached/streamed into local
  BRAM once per channel block (or otherwise reduce external reads by >10x);
  current PL is kept for correctness/timing and can be disabled with pct=0.

## 18. Dual-core CPU + NEON inner-loop tuning (prepared)

`main.c` / `kernel_cpu.c` in `locod_test_encoder_modelInt8Split/`:

- two ARM threads split CPU work:
  - layers 2/4 split spatial tiles (16/4 tiles -> 8/4 + 8/4), layers 0/6 split
    output-channel blocks of 16 (thread count safe, disjoint outputs);
  - GDN stages split pixels in half (all elementwise ops are per-pixel disjoint).
- hot NEON functions marked `optimize("O3")`; `ww=0..4` tap loop manually
  unrolled in `spatial_tile_neon`; `load_patch_q` also O3.
- `cpu` or `pct=0` mode uses a cached local arena (no `/dev/mem` uncached
  workspace, no PL startup), same as the original 1.2286 s CPU benchmark;
  `pct>0` keeps the shared `/dev/mem` workspace + PL split path.
- `~/Aidge/LoCod/locod-core/Makefile` `LDLIBS` changed to `-lm -lpthread`.
- Desktop dual-core x86 forward: **0.288 s -> 0.135 s** (2.1x), split
  simulation still bit-identical (`maxdiff 0.0`) on golden/dense.
- Board dual-core benchmark pending (`locod.sh --no-hard` CPU rebuild; back up
  `locod-output/fpga.bin` first because locod.sh clears locod-output).

### Files

| file | role |
|---|---|
| `locod_test_encoder_model/main.c` | fp32 PS driver (latents, packet, timing) |
| `locod_test_encoder_model/accel.c` | fp32 `forward()` — HLS kernel |
| `locod_test_encoder_model/io.h` | fp32 structs, weight layout, offsets |
| `locod_test_encoder_modelFp16/main.c` | currently the CPU-only ARM benchmark (was `main_optimization1.c`); host-only, no `FPGA()` call |
| `locod_test_encoder_modelFp16/main_holdon.c` | fp16 hardware PS driver (7.01 MB weights, 3.13 MB workspace), packs LC01 + LC02 |
| `locod_test_encoder_modelFp16/main2.c` | same driver with `DMA_BASE_ADDR 0x1E000000u` for `mem=480M` |
| `locod_test_encoder_modelFp16/accel.c` | fp16-storage `forward()` with packed 32-bit DDR access + BRAM tiling |
| `locod_test_encoder_modelFp16/io.h` | fp16 layout and sizes |
| `locod_test_encoder_modelFp16/params.h` | fp16 constants as `uint16_t` bit patterns |
| `locod_test_encoder_modelFp16/packet_codec.{c,h}` | Rice packet codec (LC01, untouched) |
| `locod_test_encoder_modelFp16/packet_codec_cdf.{c,h}` | Laplace + range coder (LC02) |
| `locod_test_encoder_modelFp16/main_orig.c` | original fp16 driver before CPU-benchmark split |
| `locod_test_encoder_modelInt16/` | int16 hardware port: `accel.c`, `io.h`, `params_int16.h`, `main.c`, license, codecs (board result: 26.45 s/tile, 18 DSP, WNS −0.489 ns) |
| `locod_test_encoder_modelInt8Split/` | new int8 spatial + CPU/NEON split port: `gen_params_int8.py`, `kernel_cpu.c`, `main.c`, `params_int8.h`, `io.h`, `validate_latents.py` |
| `test_acetone_int16.py` | reproducible int16 workflow (prepare → fold → QDQ → eval → headers) |
| `Ground_station/packet_codec_cdf.py` | Python LC02 pack/unpack (matches C byte-for-byte) |
| `Ground_station/compare_codecs.py` | LC01 vs LC02 comparison on saved files |
| `test_acetone_fp16.py` | fp16 ACETONE export validation |
| `FPGA_latents/model1_encoder/` | fp32 board latents / packet (golden tile) |
| `FPGA_latents/model2_encoder/` | earlier Bambu all-fp16 experiment (negative result) |
| `FPGA_latents/model3_encoder/` | fp16-storage board latents / packet (864 B), untiled golden tile |
| `FPGA_latents/model3_encoder_tile/` | current dense tile `0300724_012` board latents + Rice 1615 B + LC02 1405 B (golden tiled was 864 B/42.89 dB) |
| `Ground_station/compute_score.py` | ground decoder + PSNR/SSIM for raw/Rice/LC02, 4-panel figure |
| `Ground_station/packet_codec.py` | Python LC01 unpacker (unchanged) |