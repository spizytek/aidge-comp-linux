#!/usr/bin/env python3
"""Ground-station scorer for the GDN64 INT8 encoder (LC01 / LC02 packets).

Layout: 192 latent channels x 4x4 (16 values/channel), 64x64 input image.
Latents are quantized to integers directly (scale = 1.0); LC01/LC02 packets
store round(y) and the decoder receives those integer latents as float32.

New file; existing Model-1 Ground_station scripts are untouched.
"""
from __future__ import annotations

import argparse
import math
import os
import struct
import zlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from PIL import Image

try:
    from skimage.metrics import structural_similarity as ssim
except ImportError:
    ssim = None

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent

DECODER_PATH = BASE / "Model" / "int8" / "gdn64_qdq_noout" / "g_s_synthesis.onnx"
DEFAULT_IMAGE = BASE / "DataSet" / "test" / "0300724_012.png"
ENC_LATENT_SCALE = 1.0
ENC_CHANNELS = 192
ENC_CPP = 16
ENC_H = 64
ENC_W = 64
ENC_OUT_SIZE = ENC_CHANNELS * ENC_CPP
ENC_HDR = 22
LC_MAX = 4096
LC_KMAX = 512
LC_NSCALE = 16
LC_TOT = 16384
LC_SHIFT = 14
LC_NSYM = LC_KMAX + 2
LC_ESC = LC_KMAX + 1
LC_B_MIN = -3.0
LC_STEP = 10.0 / 14.0
LC_RQ = [0, 22, 500, 3356, 10710, 21726, 33437, 43486,
         51039, 56273, 59723, 61929, 63313, 64172, 64701, 65026]


# ============================ LC01 (Rice) ====================================
class _BR:
    def __init__(self, b):
        self.b, self.p, self.i = b, 0, 0

    def bit(self):
        if self.p >= len(self.b):
            raise ValueError("bitstream exhausted")
        v = (self.b[self.p] >> (7 - self.i)) & 1
        self.i += 1
        if self.i == 8:
            self.i, self.p = 0, self.p + 1
        return v

    def bits(self, k):
        v = 0
        for _ in range(k):
            v = (v << 1) | self.bit()
        return v

    def unary(self):
        n = 0
        while self.bit():
            n += 1
        return n


def unpack_latents_lc01(pkt: bytes) -> np.ndarray:
    pkt = bytes(pkt)
    if len(pkt) < ENC_HDR + 4 or pkt[:4] != b"LC01" or pkt[4] != 1:
        raise ValueError("bad LC01 packet")
    H, W, C = struct.unpack_from("<HHH", pkt, 6)
    n, plen = struct.unpack_from("<II", pkt, 12)
    klen = struct.unpack_from("<H", pkt, 20)[0]
    if (H, W, C, n) != (ENC_H, ENC_W, ENC_CHANNELS, ENC_OUT_SIZE):
        raise ValueError(f"unexpected LC01 shape {(H, W, C, n)}")
    kt = pkt[22:22 + klen]
    pl = pkt[22 + klen:22 + klen + plen]
    crc = struct.unpack_from("<I", pkt, 22 + klen + plen)[0]
    if zlib.crc32(pl) & 0xFFFFFFFF != crc:
        raise ValueError("LC01 CRC mismatch")
    r, ks = _BR(kt), []
    while len(ks) < C:
        k, run = r.bits(4), r.bits(8)
        if run == 0:
            raise ValueError("bad LC01 k-table")
        ks += [k] * run
    ks = ks[:C]
    r = _BR(pl)
    q = np.zeros((C, ENC_CPP), np.int32)
    for c in range(C):
        for j in range(ENC_CPP):
            m = (r.unary() << ks[c]) | r.bits(ks[c])
            q[c, j] = -m if (m and r.bit()) else m
    return q.reshape(1, C, 4, 4)


# ============================ LC02 (Laplace CDF) =============================
def _build_cdfs():
    cdfs = []
    for s in range(LC_NSCALE):
        cdf = [0] * (LC_NSYM + 1)
        if s != 0:
            R = LC_RQ[s]
            w = [0] * (LC_KMAX + 1)
            w[0] = 1 << 30
            w[1] = (2 * w[0] * R) >> 16
            for k in range(2, LC_KMAX + 1):
                w[k] = (w[k - 1] * R) >> 16
            sum_w = sum(w)
            cum = 0
            for k in range(LC_KMAX + 1):
                cum += w[k]
                cdf[k + 1] = (cum * (LC_TOT - 1)) // sum_w
            cdf[LC_NSYM] = LC_TOT
        cdfs.append(cdf)
    return cdfs


LC_CDFS = _build_cdfs()


class _RcDec:
    def __init__(self, data):
        self.data = data
        self.pos = 0
        self.range = 0xFFFFFFFF
        self.code = 0
        self.r = 1
        for _ in range(5):
            self.code = ((self.code << 8) | self._byte()) & 0xFFFFFFFF

    def _byte(self):
        if self.pos >= len(self.data):
            raise ValueError("range decoder overrun")
        b = self.data[self.pos]
        self.pos += 1
        return b

    def target(self, shift):
        self.r = self.range >> shift
        if self.r == 0:
            raise ValueError("range underflow")
        return self.code // self.r

    def update(self, cum, freq):
        self.code -= cum * self.r
        self.range = self.r * freq
        while self.range < (1 << 24):
            self.code = ((self.code << 8) | self._byte()) & 0xFFFFFFFF
            self.range = (self.range << 8) & 0xFFFFFFFF


def unpack_latents_lc02(pkt: bytes) -> np.ndarray:
    pkt = bytes(pkt)
    if len(pkt) < ENC_HDR + 4 or pkt[:4] != b"LC02" or pkt[4] != 2:
        raise ValueError("bad LC02 packet")
    H, W, C, n, plen, _ = struct.unpack_from("<HHHIIH", pkt, 6)
    if (H, W, C, n) != (ENC_H, ENC_W, ENC_CHANNELS, ENC_OUT_SIZE):
        raise ValueError(f"unexpected LC02 shape {(H, W, C, n)}")
    payload = pkt[ENC_HDR:ENC_HDR + plen]
    crc = struct.unpack_from("<I", pkt, ENC_HDR + plen)[0]
    if zlib.crc32(payload) & 0xFFFFFFFF != crc:
        raise ValueError("LC02 CRC mismatch")
    rc = _RcDec(payload)
    counts = [1] * LC_NSCALE
    scales = []
    for _ in range(C):
        total = sum(counts)
        cdf = [0]
        cum = 0
        for i in range(LC_NSCALE):
            cum += counts[i]
            cdf.append(LC_TOT if i == LC_NSCALE - 1 else (cum * LC_TOT) // total)
        t = rc.target(LC_SHIFT)
        s = 0
        while cdf[s + 1] <= t:
            s += 1
        rc.update(cdf[s], cdf[s + 1] - cdf[s])
        scales.append(s)
        counts[s] += 1

    q = np.zeros((C, ENC_CPP), np.int32)
    for c in range(C):
        s = scales[c]
        if s == 0:
            continue
        cdf = LC_CDFS[s]
        for j in range(ENC_CPP):
            t = rc.target(LC_SHIFT)
            lo, hi = 0, LC_NSYM
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if cdf[mid] <= t:
                    lo = mid
                else:
                    hi = mid
            sym = lo
            rc.update(cdf[sym], cdf[sym + 1] - cdf[sym])
            if sym == LC_ESC:
                b2 = rc.target(8); rc.update(b2, 1)
                b1 = rc.target(8); rc.update(b1, 1)
                b0 = rc.target(8); rc.update(b0, 1)
                mag = (b2 << 16) | (b1 << 8) | b0
            else:
                mag = sym
            if mag > 0:
                sign = rc.target(1)
                rc.update(sign, 1)
                q[c, j] = -mag if sign else mag
    return q.reshape(1, C, 4, 4)


# ================================= main ======================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    ap.add_argument("--latents", type=Path, default=BASE / "FPGA_latents" / "model_gdn64_int8" / "latents.bin")
    ap.add_argument("--lc01", type=Path, default=BASE / "FPGA_latents" / "model_gdn64_int8" / "compressed_latents.bin")
    ap.add_argument("--lc02", type=Path, default=BASE / "FPGA_latents" / "model_gdn64_int8" / "compressed_latents_cdf.bin")
    ap.add_argument("--outdir", type=Path, default=ROOT)
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    for p in (DECODER_PATH, args.image, args.latents, args.lc01, args.lc02):
        if not p.exists():
            raise SystemExit(f"missing: {p}")

    pixels = ENC_H * ENC_W
    raw_bytes = ENC_H * ENC_W * 3
    dec = ort.InferenceSession(str(DECODER_PATH), providers=["CPUExecutionProvider"])
    dec_in = dec.get_inputs()[0].name

    ref_img = np.asarray(
        Image.open(args.image).convert("RGB").resize((ENC_W, ENC_H)), np.float32
    ).transpose(2, 0, 1) / 255.0

    raw_y = np.fromfile(args.latents, dtype="<f4").reshape(1, ENC_CHANNELS, 4, 4)
    q_raw = np.rint(raw_y / ENC_LATENT_SCALE).astype(np.int32)

    pkt1 = args.lc01.read_bytes()
    pkt2 = args.lc02.read_bytes()
    q_1 = unpack_latents_lc01(pkt1)
    q_2 = unpack_latents_lc02(pkt2)
    print(f"LC01 {len(pkt1)} B  identical q vs raw: {np.array_equal(q_raw, q_1)}")
    print(f"LC02 {len(pkt2)} B  identical q vs raw: {np.array_equal(q_raw, q_2)}")

    def evaluate(y_latent, label):
        x = dec.run(None, {dec_in: y_latent.astype(np.float32)})[0][0]
        x = np.clip(x, 0.0, 1.0)
        mse = float(np.mean((ref_img - x) ** 2))
        psnr = float("inf") if mse == 0 else 10.0 * math.log10(1.0 / mse)
        ssim_val = (ssim(ref_img.transpose(1, 2, 0), x.transpose(1, 2, 0),
                         channel_axis=2, data_range=1.0) if ssim is not None else None)
        print(f"{label:32s} PSNR {psnr:6.2f} dB  SSIM "
              + (f"{ssim_val:.4f}" if ssim_val is not None else "n/a"))
        return x, psnr, ssim_val

    img_raw, psnr_raw, ssim_raw = evaluate(q_raw * ENC_LATENT_SCALE, "raw latents (rounded float)")
    img_1, psnr_1, ssim_1 = evaluate(q_1 * ENC_LATENT_SCALE, "LC01 Rice packet")
    img_2, psnr_2, ssim_2 = evaluate(q_2 * ENC_LATENT_SCALE, "LC02 Laplace+range packet")

    rows = [
        ("original raw RGB", raw_bytes, raw_bytes * 8 / pixels, None, None),
        ("original PNG file", os.path.getsize(args.image),
         os.path.getsize(args.image) * 8 / pixels, None, None),
        ("raw latents (float dump)", args.latents.stat().st_size,
         args.latents.stat().st_size * 8 / pixels, psnr_raw, ssim_raw),
        ("LC01 Rice packet", len(pkt1), len(pkt1) * 8 / pixels, psnr_1, ssim_1),
        ("LC02 Laplace+range packet", len(pkt2), len(pkt2) * 8 / pixels, psnr_2, ssim_2),
    ]
    print(f"\n{'item':26s} {'bytes':>8s} {'bpp':>7s} {'PSNR':>10s} {'SSIM':>7s} {'vs raw':>8s}")
    for name, by, bpp, ps, ss in rows:
        ps_s = f"{ps:10.2f}" if ps is not None else "         -"
        ss_s = f"{ss:7.4f}" if ss is not None else "      -"
        print(f"{name:26s} {by:8d} {bpp:7.2f} {ps_s} {ss_s} {raw_bytes / by:7.1f}:1")

    fig, ax = plt.subplots(1, 4, figsize=(20, 5))
    for a, img, title in [
        (ax[0], ref_img, f"Original\n{args.image.name}\n64x64 RGB"),
        (ax[1], img_raw, f"Raw latents\n{psnr_raw:.2f} dB"),
        (ax[2], img_1, f"LC01 Rice\n{len(pkt1)} B, {psnr_1:.2f} dB"),
        (ax[3], img_2, f"LC02 Laplace\n{len(pkt2)} B, {psnr_2:.2f} dB"),
    ]:
        a.imshow(img.transpose(1, 2, 0))
        a.set_title(title)
        a.axis("off")
    plt.tight_layout()
    fig_path = args.outdir / "comparison_gdn64_int8_0300724_012.png"
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)
    for name, img in [("recon_gdn64_raw.png", img_raw), ("recon_gdn64_lc01.png", img_1), ("recon_gdn64_lc02.png", img_2)]:
        Image.fromarray((img.transpose(1, 2, 0) * 255).round().astype(np.uint8)).save(args.outdir / name)
    print(f"saved {fig_path}")


if __name__ == "__main__":
    main()
