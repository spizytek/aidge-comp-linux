# GDN64 INT8 ground-station scoring

Use **`compute_score_gdn64.py`** (the older `compute_score.py`,
`compute_score_int8.py`, `decode_compare_latent.py`, and `compare_codecs.py`
hardcode older models/shapes).

```bash
cd ~/Aidge/aidge-comp-linux/Ground_station
~/Aidge/venv/bin/python compute_score_gdn64.py
```

Defaults:
- decoder: `../Model/int8/gdn64_qdq_noout/g_s_synthesis.onnx`
- latents: `../FPGA_latents/model_gdn64_int8/latents.bin`,
  `compressed_latents.bin` (LC01), `compressed_latents_cdf.bin` (LC02)
- image: `../DataSet/test/0300724_000.png`
- outputs saved directly in `Ground_station/`:
  `comparison_gdn64_int8.png`, `recon_gdn64_raw.png`,
  `recon_gdn64_lc01.png`, `recon_gdn64_lc02.png`

Optional overrides:

```bash
~/Aidge/venv/bin/python compute_score_gdn64.py \
  --image ../DataSet/test/0300724_012.png \
  --latents ../FPGA_latents/model_gdn64_int8/latents.bin \
  --lc01 ../FPGA_latents/model_gdn64_int8/compressed_latents.bin \
  --lc02 ../FPGA_latents/model_gdn64_int8/compressed_latents_cdf.bin \
  --outdir .
```

Golden tile `0300724_000.png` result:
- LC01 Rice: **657 B** (1.28 bpp, 18.7:1), identical unpack q: True
- LC02 Laplace+range: **487 B** (0.95 bpp, 25.2:1), identical unpack q: True
- PSNR **37.96 dB**, SSIM **0.8604** (single tile; full 1000-image test average 30.74 dB)

Dense tile `0300724_012.png`:
- LC01 **1159 B** (2.26 bpp), LC02 **876 B** (1.71 bpp), identical unpack q: True
- PSNR **29.72 dB**, SSIM **0.8498**
- board split: PL 548.425 ms, PS 417.804 ms, **Total 966.246 ms**, `max|diff| = 0`

Full model / split / board documentation:
`../Model_Result/model_gdn64_int8.md`
