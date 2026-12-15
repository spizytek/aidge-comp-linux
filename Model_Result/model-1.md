# Model 1 — J. Ballé factorized prior, encoder on PL

**Benchmark sheet — status 2026-12-15**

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

### Files

| file | role |
|---|---|
| `locod_test_encoder_model/main.c` | PS driver (latents, packet, timing) |
| `locod_test_encoder_model/accel.c` | `forward()` — the HLS kernel |
| `locod_test_encoder_model/io.h` | structs, weight layout, offsets |
| `locod_test_encoder_model/packet_codec.{c,h}` | Rice packet codec |
| `Ground_station/compute_score.py` | ground decoder + PSNR/SSIM |
| `Ground_station/packet_codec.py` | Python unpacker (same format) |