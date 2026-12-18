import os, struct, zlib
import onnxruntime as ort
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image

try:
    from skimage.metrics import structural_similarity as ssim
except ImportError:
    ssim = None


# ===================== packet codec (matches the C writer) =====================
class _BR:
    def __init__(self, b): self.b, self.p, self.i = b, 0, 0
    def bit(self):
        if self.p >= len(self.b): raise ValueError("bitstream exhausted")
        v = (self.b[self.p] >> (7 - self.i)) & 1
        self.i += 1
        if self.i == 8: self.i, self.p = 0, self.p + 1
        return v
    def bits(self, k):
        v = 0
        for _ in range(k): v = (v << 1) | self.bit()
        return v
    def unary(self):
        n = 0
        while self.bit(): n += 1
        return n

def unpack_latents(pkt):
    """22 B header | RLE k-table | Rice payload | CRC32  ->  (1,320,4,4) int32"""
    pkt = bytes(pkt)
    if len(pkt) < 22 or pkt[:4] != b"LC01": raise ValueError("bad magic")
    if pkt[4] != 1: raise ValueError(f"unsupported version {pkt[4]}")
    H, W, C = struct.unpack_from("<HHH", pkt, 6)
    n, plen = struct.unpack_from("<II", pkt, 12)
    klen,   = struct.unpack_from("<H", pkt, 20)
    if (H, W, C, n) != (64, 64, 320, 5120): raise ValueError("unexpected shape")
    kt = pkt[22:22 + klen]
    pl = pkt[22 + klen:22 + klen + plen]
    crc, = struct.unpack_from("<I", pkt, 22 + klen + plen)
    if zlib.crc32(pl) != crc: raise ValueError("CRC mismatch")

    r, ks = _BR(kt), []
    while len(ks) < C:
        k, run = r.bits(4), r.bits(8)
        if run == 0: raise ValueError("bad k-table")
        ks += [k] * run
    ks = ks[:C]

    r, q = _BR(pl), np.zeros((C, 16), np.int32)
    for c in range(C):
        for j in range(16):
            m = (r.unary() << ks[c]) | r.bits(ks[c])
            q[c, j] = -m if (m and r.bit()) else m
    return q.reshape(1, C, H // 16, W // 16)


# ================================ paths ======================================
ROOT      = Path(__file__).resolve().parent
BASE = ROOT.parent                         # .../aidge-comp-linux

MODEL_DIR    = BASE / "Model"
DECODER_PATH = MODEL_DIR / "bmshj2018_q8_decoder.onnx" 

IMAGE_PATH   =  BASE / "DataSet" / "test" / "0300724_012.png" #  BASE / "locod_test_encoder_modelFp16" /  "image1.png" 
LATENTS_PATH = BASE / "FPGA_latents" / "model4_encoder_in16split" / "latents.bin"
COMP_LATENTS_PATH = BASE / "FPGA_latents" / "model4_encoder_in16split" / "compressed_latents.bin"
COMP_LATENTS_CDF_PATH = BASE / "FPGA_latents" / "model4_encoder_in16split" / "compressed_latents_cdf.bin"

from packet_codec_cdf import unpack_latents_cdf

for p in (DECODER_PATH, IMAGE_PATH, LATENTS_PATH, COMP_LATENTS_PATH, COMP_LATENTS_CDF_PATH):
    if not p.exists():
        raise SystemExit(f"missing: {p}\n")

PIXELS    = 64 * 64
RAW_BYTES = 64 * 64 * 3


# 1. decoder session
dec = ort.InferenceSession(str(DECODER_PATH), providers=["CPUExecutionProvider"])
dec_in, dec_out = dec.get_inputs()[0].name, dec.get_outputs()[0].name


# 2. original image, same normalisation as the encoder input (RGB /255)
ref_img = np.asarray(Image.open(IMAGE_PATH).convert("RGB").resize((64, 64)),
                     np.float32).transpose(2, 0, 1) / 255.0


# 3. latents: raw (20 KB float dump) and compressed packets (Rice LC01 + Laplace LC02)
q_raw = np.round(np.fromfile(LATENTS_PATH, dtype="<f4").reshape(1, 320, 4, 4)).astype(np.int32)
pkt   = COMP_LATENTS_PATH.read_bytes()
q_cmp = unpack_latents(pkt)
print(f"packet {len(pkt)} B | identical latents after unpack: {np.array_equal(q_raw, q_cmp)}")
pkt_cdf = COMP_LATENTS_CDF_PATH.read_bytes()
q_cdf = unpack_latents_cdf(pkt_cdf)
print(f"packet_cdf {len(pkt_cdf)} B | identical latents after unpack: {np.array_equal(q_raw, q_cdf)}")


# 4. decode + metrics for both paths
def evaluate(q, label):
    x = np.clip(dec.run([dec_out], {dec_in: q.astype(np.float32)})[0][0], 0.0, 1.0)
    mse = float(np.mean((ref_img - x) ** 2))
    psnr_val = float("inf") if mse == 0 else 10 * np.log10(1.0 / mse)
    ssim_val = (ssim(ref_img.transpose(1, 2, 0), x.transpose(1, 2, 0),
                     channel_axis=2, data_range=1.0) if ssim is not None else None)
    print(f"{label:34s} PSNR {psnr_val:6.2f} dB  SSIM "
          + (f"{ssim_val:.4f}" if ssim_val is not None else "n/a"))
    return x, psnr_val, ssim_val

img_raw, psnr_raw, ssim_raw = evaluate(q_raw, "raw latents (20,480 B)")
img_cmp, psnr_cmp, ssim_cmp = evaluate(q_cmp, "compressed packet (Rice LC01)")
img_cdf, psnr_cdf, ssim_cdf = evaluate(q_cdf, "compressed packet (CDF LC02)")


# 5. summary table
png_bytes = os.path.getsize(IMAGE_PATH)
rows = [
    ("original raw RGB",          RAW_BYTES,                 RAW_BYTES * 8 / PIXELS,   None,     None),
    ("original PNG file",         png_bytes,                 png_bytes * 8 / PIXELS,   None,     None),
    ("raw latents (dump)",        LATENTS_PATH.stat().st_size, LATENTS_PATH.stat().st_size * 8 / PIXELS, psnr_raw, ssim_raw),
    ("compressed packet (Rice)",  len(pkt),                  len(pkt) * 8 / PIXELS,    psnr_cmp, ssim_cmp),
    ("compressed packet (CDF)",   len(pkt_cdf),              len(pkt_cdf) * 8 / PIXELS, psnr_cdf, ssim_cdf),
]
print(f"\n{'item':26s} {'bytes':>8s} {'bpp':>7s} {'PSNR':>10s} {'SSIM':>7s} {'vs raw':>8s}")
for name, by, bpp, ps, ss in rows:
    ps_s = f"{ps:10.2f}" if ps is not None else "         -"
    ss_s = f"{ss:7.4f}" if ss is not None else "      -"
    print(f"{name:26s} {by:8d} {bpp:7.2f} {ps_s} {ss_s} {RAW_BYTES/by:7.1f}:1")
if len(pkt):
    print(f"\nLC02 CDF vs LC01 Rice: {len(pkt_cdf) - len(pkt):+d} B "
          f"({100.0 * (len(pkt) - len(pkt_cdf)) / len(pkt):+.1f}% smaller), "
          f"same quantised latents: {np.array_equal(q_cmp, q_cdf)}")


# 6. four-panel figure: original / raw / Rice LC01 / Laplace LC02
fig, ax = plt.subplots(1, 4, figsize=(20, 5))

ax[0].imshow(ref_img.transpose(1, 2, 0))
ax[0].set_title(f"Original\n{IMAGE_PATH.name}\n64x64 RGB, {RAW_BYTES} B raw")
ax[0].axis("off")

ax[1].imshow(img_raw.transpose(1, 2, 0))
ax[1].set_title(f"From raw latents\n{LATENTS_PATH.stat().st_size} B (40.0 bpp)\n"
                f"PSNR {psnr_raw:.2f} dB" + (f" | SSIM {ssim_raw:.4f}" if ssim_raw is not None else ""))
ax[1].axis("off")

ax[2].imshow(img_cmp.transpose(1, 2, 0))
ax[2].set_title(f"From compressed packet (Rice)\n{len(pkt)} B ({len(pkt)*8/PIXELS:.2f} bpp, "
                f"{RAW_BYTES/len(pkt):.1f}:1)\n"
                f"PSNR {psnr_cmp:.2f} dB" + (f" | SSIM {ssim_cmp:.4f}" if ssim_cmp is not None else ""))
ax[2].axis("off")

ax[3].imshow(img_cdf.transpose(1, 2, 0))
ax[3].set_title(f"From compressed packet (Laplace CDF)\n{len(pkt_cdf)} B ({len(pkt_cdf)*8/PIXELS:.2f} bpp, "
                f"{RAW_BYTES/len(pkt_cdf):.1f}:1)\n"
                f"PSNR {psnr_cdf:.2f} dB" + (f" | SSIM {ssim_cdf:.4f}" if ssim_cdf is not None else ""))
ax[3].axis("off")

plt.tight_layout()
plt.savefig(ROOT / "comparison_model4_int16split.png", dpi=150)
plt.show()

Image.fromarray((img_cmp.transpose(1, 2, 0) * 255).round().astype(np.uint8)).save(ROOT / "recon.png")
Image.fromarray((img_cdf.transpose(1, 2, 0) * 255).round().astype(np.uint8)).save(ROOT / "recon_cdf.png")
print(f"\nmax |raw - compressed (Rice)| reconstruction: {np.abs(img_raw - img_cmp).max():.3e}")
print(f"max |raw - compressed (CDF)| reconstruction: {np.abs(img_raw - img_cdf).max():.3e}")
print("saved comparison_model4_int8split.png, recon.png and recon_cdf.png")