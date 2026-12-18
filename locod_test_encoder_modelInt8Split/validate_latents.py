#!/usr/bin/env python3
"""Compare /tmp/latents.bin from bin/run_encoder with ORT spatial_noout + decoder.

Usage:
    ./bin/run_encoder DataSet/test/0300724_000.png
    ~/Aidge/venv/bin/python validate_latents.py DataSet/test/0300724_000.png
"""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from skimage.metrics import structural_similarity as ssim

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Ground_station"))
import packet_codec_cdf  # noqa: E402

img_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "DataSet/test/0300724_000.png"
model_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path.home() / "Aidge/int8_work/model/encoder_spatial_noout.onnx"

ort.set_default_logger_severity(3)
x = np.asarray(Image.open(img_path).convert("RGB").resize((64, 64)), np.float32)
x = x.transpose(2, 0, 1)[None] / 255.0
sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
y_ort = sess.run(None, {sess.get_inputs()[0].name: x})[0].reshape(-1)
y_c = np.fromfile("/tmp/latents.bin", dtype="<f4")

d = np.abs(y_ort - y_c)
print(f"image: {img_path}")
print(f"max |ORT - C| : {d.max():.6g}   mean: {d.mean():.6g}")
print(f"rounded latents equal: {np.array_equal(np.round(y_ort), np.round(y_c))} "
      f"(diff count {int(np.sum(np.round(y_ort) != np.round(y_c)))})")
pkt_ort = len(packet_codec_cdf.pack_latents_cdf(np.round(y_ort)))
pkt_c = len(packet_codec_cdf.pack_latents_cdf(np.round(y_c)))
print(f"LC02 bytes: ORT {pkt_ort}  C {pkt_c}")

dec = ort.InferenceSession(str(ROOT / "Model/bmshj2018_q8_decoder.onnx"),
                           providers=["CPUExecutionProvider"])
dn = dec.get_inputs()[0].name
for name, y in (("ORT", y_ort), ("C", y_c)):
    q = np.round(y).astype(np.float32).reshape(1, 320, 4, 4)
    img = np.clip(dec.run(None, {dn: q})[0][0], 0.0, 1.0)
    mse = float(np.mean((x[0] - img) ** 2))
    psnr = float("inf") if mse == 0 else 10 * np.log10(1.0 / mse)
    ss = float(ssim(x[0].transpose(1, 2, 0), img.transpose(1, 2, 0),
                    channel_axis=2, data_range=1.0))
    print(f"{name}: PSNR {psnr:.4f} dB  SSIM {ss:.4f}")
