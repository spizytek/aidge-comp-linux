import onnxruntime as ort
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image

from packet_codec import *

try:
    from skimage.metrics import structural_similarity as ssim
except ImportError:
    ssim = None


ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent 

MODEL_DIR = BASE/ "Model"
LATENTS_PATH = BASE / "FPGA_latents" / "model2_encoder" / "latents.bin"   # the .bin, not the folder
COMP_LATENTS_PATH = BASE / "FPGA_latents" / "model2_encoder" / "compressed_latents.bin"   # the .bin, not the folder

DECODER_PATH = MODEL_DIR / "bmshj2018_q8_decoder.onnx"                           # g_s, NOT the encoder
IMAGE_PATH = BASE / "DataSet" / "test" / "0300724_000.png"


# 1. Load the ONNX decoder session (synthesis transform g_s)
if not DECODER_PATH.exists():
    raise SystemExit(
        f"decoder not found: {DECODER_PATH}\n"
        "Only g_a (the encoder) was exported in this workspace; add g_s to decode images.")

decoder_session = ort.InferenceSession(str(DECODER_PATH))
ort_dec_input_name = decoder_session.get_inputs()[0].name
ort_dec_output_name = decoder_session.get_outputs()[0].name


# 2. Fetch the latents produced by the FPGA encoder, quantise them
fpga_latents = np.fromfile(LATENTS_PATH, dtype="<f4").reshape(1, 320, 4, 4)
quantised_latents = np.round(fpga_latents).astype(np.float32)


# 3. Run the ONNX decoder
ort_decoded_img = decoder_session.run(
    [ort_dec_output_name], {ort_dec_input_name: quantised_latents})[0][0]      # (3, 64, 64)


# 4. Original image, same normalisation the encoder used (RGB /255)
ref_img = np.asarray(
    Image.open(IMAGE_PATH).convert("RGB").resize((64, 64)), np.float32
).transpose(2, 0, 1) / 255.0                                                   # (3, 64, 64)


# 5. Reconstruction metrics against the original
recon_img = np.clip(ort_decoded_img, 0.0, 1.0)

mse = np.mean((ref_img - recon_img) ** 2)
psnr = float("inf") if mse == 0 else 10 * np.log10(1.0 / mse)

if ssim is not None:
    ssim_value = ssim(ref_img.transpose(1, 2, 0), recon_img.transpose(1, 2, 0),
                      channel_axis=2, data_range=1.0)
    metrics_text = f"PSNR {psnr:.2f} dB | SSIM {ssim_value:.4f}"
else:
    ssim_value = None
    metrics_text = f"PSNR {psnr:.2f} dB | SSIM n/a"

print(f"PSNR: {psnr:.2f} dB")
print(f"SSIM: {ssim_value:.4f}" if ssim_value is not None
      else "SSIM: not available (pip install scikit-image)")

# Save the reconstruction so it can be inspected later
Image.fromarray((recon_img.transpose(1, 2, 0) * 255).round().astype(np.uint8), "RGB").save(
    ROOT / "recon.png")


pkt = open(COMP_LATENTS_PATH, "rb").read()
q   = unpack_latents(pkt)          # (1,320,4,4) int32, CRC-checked
x   = decoder_session.run(None, {decoder_session.get_inputs()[0].name: q.astype("float32")})[0]


# 6. Show side-by-side: original vs reconstructed
fig, axes = plt.subplots(1, 2, figsize=(10, 5))

axes[0].imshow(ref_img.transpose(1, 2, 0))
axes[0].set_title(f"Original\n{IMAGE_PATH.name}")
axes[0].axis("off")

axes[1].imshow(recon_img.transpose(1, 2, 0))
axes[1].set_title(f"FPGA latents -> g_s\n{metrics_text}")
axes[1].axis("off")

plt.tight_layout()
plt.savefig(ROOT / "comparison_model2.png", dpi=150)
plt.show()