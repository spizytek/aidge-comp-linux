#!/usr/bin/env python3
"""Fetch GDN64 INT8 batch results from the PYNQ-Z2 board and score them.

Copies the batch output directory produced by batch_test_board.py on the board
(default /tmp/results) into FPGA_latents/model_gdn64_int8_batch/ on this PC:

  - latents_<image>.bin
  - compressed_latents_<image>.bin          (LC01)
  - compressed_latents_cdf_<image>.bin      (LC02)
  - logs/<image>.log
  - batch_results.csv / batch_results.json

Then runs the GDN64 ground-station scoring (compute_score_gdn64 functionality)
on every latents_<image>.bin using the matching original image from DataSet/test
or --images, saving all comparison/reconstruction PNGs under:

    FPGA_latents/model_gdn64_int8_batch/batch_image/
      comparison_gdn64_int8_<stem>.png
      recon_gdn64_<stem>_raw.png
      recon_gdn64_<stem>_lc01.png
      recon_gdn64_<stem>_lc02.png

and the batch score summary to:
    FPGA_latents/model_gdn64_int8_batch/batch_scores.csv
    FPGA_latents/model_gdn64_int8_batch/batch_scores.json

Run from the PC (not the board) with the project venv:

    cd ~/Aidge/aidge-comp-linux/Ground_station
    ~/Aidge/venv/bin/python fetch_gdn64_batch.py

Use --no-score to only fetch/copy without decoding images.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
DEFAULT_DEST = BASE / "FPGA_latents" / "model_gdn64_int8_batch"
DEFAULT_IMAGES = BASE / "DataSet" / "test"


def fetch(args, dest: Path) -> bool:
    dest.mkdir(parents=True, exist_ok=True)
    if shutil.which("scp") is None:
        print("ERROR: scp not found in PATH", file=sys.stderr)
        return False
    remote = f"{args.host}:{args.remote_dir.rstrip('/')}/."
    if args.skip_existing and shutil.which("rsync"):
        ssh_cmd = f"ssh -p {args.port}"
        if args.key:
            ssh_cmd += f" -i {args.key.expanduser()}"
        cmd = ["rsync", "-av", "--ignore-existing", "--partial",
               "-e", ssh_cmd, remote, str(dest) + "/"]
    else:
        cmd = ["scp", "-r", "-p", "-P", str(args.port),
               "-o", "StrictHostKeyChecking=accept-new"]
        if args.key:
            cmd += ["-i", str(args.key.expanduser())]
        cmd += [remote, str(dest) + "/"]
    print("running:", " ".join(str(x) for x in cmd))
    rc = subprocess.run(cmd).returncode
    if rc != 0:
        print(f"ERROR: transfer failed (exit {rc})", file=sys.stderr)
        return False
    return True


def find_image(images_dir: Path, stem: str) -> Path | None:
    for ext in (".png", ".jpg", ".jpeg", ".bmp"):
        p = images_dir / (stem + ext)
        if p.is_file():
            return p
    return None


def score_batch(dest: Path, images_dir: Path, skip_scored: bool = False) -> int:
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

    sys.path.insert(0, str(ROOT))
    from compute_score_gdn64 import (
        DECODER_PATH, ENC_H, ENC_W, ENC_CHANNELS, ENC_CPP, ENC_LATENT_SCALE,
        unpack_latents_lc01, unpack_latents_lc02,
    )

    if not DECODER_PATH.is_file():
        print(f"ERROR: decoder not found: {DECODER_PATH}", file=sys.stderr)
        return 1

    img_out = dest / "batch_image"
    img_out.mkdir(parents=True, exist_ok=True)

    lat_files = sorted(dest.glob("latents_*.bin"))
    if not lat_files:
        print(f"WARNING: no latents_*.bin files found under {dest}")
        return 0

    dec = ort.InferenceSession(str(DECODER_PATH), providers=["CPUExecutionProvider"])
    dec_in = dec.get_inputs()[0].name
    pixels = ENC_H * ENC_W
    raw_bytes = ENC_H * ENC_W * 3

    rows = []
    n_ok = 0
    n_err = 0
    for idx, lat_path in enumerate(lat_files, 1):
        stem = lat_path.name[len("latents_"):-len(".bin")]
        comparison_path = img_out / f"comparison_gdn64_int8_{stem}.png"
        if skip_scored and comparison_path.is_file():
            print(f"[{idx}/{len(lat_files)}] {stem} SKIP-SCORED")
            continue

        img_path = find_image(images_dir, stem)
        if img_path is None:
            print(f"[{idx}/{len(lat_files)}] {stem} MISSING-IMAGE in {images_dir}")
            rows.append({"stem": stem, "error": f"missing image in {images_dir}"})
            n_err += 1
            continue

        lc01_path = dest / f"compressed_latents_{stem}.bin"
        lc02_path = dest / f"compressed_latents_cdf_{stem}.bin"
        if not lc01_path.is_file() or not lc02_path.is_file():
            print(f"[{idx}/{len(lat_files)}] {stem} MISSING-PACKETS")
            rows.append({"stem": stem, "error": "missing compressed packet files"})
            n_err += 1
            continue

        try:
            ref_img = np.asarray(
                Image.open(img_path).convert("RGB").resize((ENC_W, ENC_H)),
                np.float32
            ).transpose(2, 0, 1) / 255.0
            raw_y = np.fromfile(lat_path, dtype="<f4").reshape(1, ENC_CHANNELS, 4, 4)
            q_raw = np.rint(raw_y / ENC_LATENT_SCALE).astype(np.int32)
            pkt1 = lc01_path.read_bytes()
            pkt2 = lc02_path.read_bytes()
            q_1 = unpack_latents_lc01(pkt1)
            q_2 = unpack_latents_lc02(pkt2)
            lat1_ok = bool(np.array_equal(q_raw, q_1))
            lat2_ok = bool(np.array_equal(q_raw, q_2))

            def evaluate(y_latent):
                x = dec.run(None, {dec_in: y_latent.astype(np.float32)})[0][0]
                x = np.clip(x, 0.0, 1.0)
                mse = float(np.mean((ref_img - x) ** 2))
                psnr = float("inf") if mse == 0 else 10.0 * math.log10(1.0 / mse)
                ss = (float(ssim(ref_img.transpose(1, 2, 0), x.transpose(1, 2, 0),
                                 channel_axis=2, data_range=1.0))
                      if ssim is not None else None)
                return x, psnr, ss

            img_raw, psnr_raw, ssim_raw = evaluate(q_raw * ENC_LATENT_SCALE)
            img_1, psnr_1, ssim_1 = evaluate(q_1 * ENC_LATENT_SCALE)
            img_2, psnr_2, ssim_2 = evaluate(q_2 * ENC_LATENT_SCALE)

            fig, ax = plt.subplots(1, 4, figsize=(20, 5))
            for a, img, title in [
                (ax[0], ref_img, f"Original\n{img_path.name}\n64x64 RGB"),
                (ax[1], img_raw, f"Raw latents\n{psnr_raw:.2f} dB"),
                (ax[2], img_1, f"LC01 Rice\n{len(pkt1)} B, {psnr_1:.2f} dB"),
                (ax[3], img_2, f"LC02 Laplace\n{len(pkt2)} B, {psnr_2:.2f} dB"),
            ]:
                a.imshow(img.transpose(1, 2, 0))
                a.set_title(title)
                a.axis("off")
            plt.tight_layout()
            plt.savefig(comparison_path, dpi=150)
            plt.close(fig)

            for suffix, img in [("raw", img_raw), ("lc01", img_1), ("lc02", img_2)]:
                Image.fromarray(
                    (img.transpose(1, 2, 0) * 255).round().astype(np.uint8)
                ).save(img_out / f"recon_gdn64_{stem}_{suffix}.png")

            row = {
                "stem": stem,
                "image": str(img_path),
                "image_name": img_path.name,
                "latents_file": str(lat_path),
                "lc01_file": str(lc01_path),
                "lc02_file": str(lc02_path),
                "lc01_bytes": len(pkt1),
                "lc02_bytes": len(pkt2),
                "lc01_bpp": len(pkt1) * 8.0 / pixels,
                "lc02_bpp": len(pkt2) * 8.0 / pixels,
                "lc01_identical_latents": lat1_ok,
                "lc02_identical_latents": lat2_ok,
                "psnr_raw_db": psnr_raw,
                "ssim_raw": ssim_raw,
                "psnr_lc01_db": psnr_1,
                "ssim_lc01": ssim_1,
                "psnr_lc02_db": psnr_2,
                "ssim_lc02": ssim_2,
                "comparison_png": str(comparison_path),
                "error": "",
            }
            rows.append(row)
            n_ok += 1
            ss_disp = f"{ssim_2:.4f}" if ssim_2 is not None else "n/a"
            print(f"[{idx}/{len(lat_files)}] {stem} "
                  f"PSNR={psnr_2:.2f} dB SSIM={ss_disp} "
                  f"LC01={len(pkt1)}B LC02={len(pkt2)}B "
                  f"lat_eq={lat1_ok and lat2_ok}")
        except Exception as e:
            print(f"[{idx}/{len(lat_files)}] {stem} ERROR: {e}")
            rows.append({"stem": stem, "error": str(e)})
            n_err += 1

    # Summary CSV / JSON (include error rows with common fields blank)
    fields = [
        "stem", "image", "image_name", "latents_file", "lc01_file", "lc02_file",
        "lc01_bytes", "lc02_bytes", "lc01_bpp", "lc02_bpp",
        "lc01_identical_latents", "lc02_identical_latents",
        "psnr_raw_db", "ssim_raw", "psnr_lc01_db", "ssim_lc01",
        "psnr_lc02_db", "ssim_lc02", "comparison_png", "error",
    ]
    csv_path = dest / "batch_scores.csv"
    json_path = dest / "batch_scores.json"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    json_path.write_text(json.dumps(rows, indent=2))

    good = [r for r in rows if not r.get("error") and r.get("psnr_lc02_db") is not None]
    if good:
        avg_psnr = sum(r["psnr_lc02_db"] for r in good) / len(good)
        avg_bpp = sum(r["lc02_bpp"] for r in good) / len(good)
        avg_ssim = (sum(r["ssim_lc02"] for r in good if r["ssim_lc02"] is not None)
                    / sum(1 for r in good if r["ssim_lc02"] is not None)
                    if any(r["ssim_lc02"] is not None for r in good) else None)
        print(f"\nSCORED: {len(good)} images, errors={n_err}")
        print(f"mean LC02 PSNR={avg_psnr:.3f} dB, mean LC02 BPP={avg_bpp:.4f}"
              + (f", mean SSIM={avg_ssim:.4f}" if avg_ssim is not None else ""))
    else:
        print(f"\nSCORED: 0 images, errors={n_err}")
    print(f"images : {img_out}")
    print(f"scores : {csv_path} and {json_path}")
    return 0 if n_err == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--host", default="xilinx@192.168.2.99",
                    help="SSH host/user of the board (default: xilinx@192.168.2.99)")
    ap.add_argument("--remote-dir", default="/tmp/results",
                    help="results directory on the board (default: /tmp/results)")
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST,
                    help=f"local destination directory (default: {DEFAULT_DEST})")
    ap.add_argument("--images", type=Path, default=DEFAULT_IMAGES,
                    help=f"local original images directory for scoring (default: {DEFAULT_IMAGES})")
    ap.add_argument("--key", type=Path, default=None,
                    help="optional SSH private key passed to scp with -i")
    ap.add_argument("--port", type=int, default=22, help="SSH port (default: 22)")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip files already present during scp/rsync")
    ap.add_argument("--skip-scored", action="store_true",
                    help="skip scoring images whose comparison PNG already exists")
    ap.add_argument("--no-score", action="store_true",
                    help="only fetch/copy; skip scoring")
    args = ap.parse_args()

    dest = args.dest.expanduser().resolve()
    images_dir = args.images.expanduser().resolve()

    if not fetch(args, dest):
        return 1

    lat = sorted(dest.glob("latents_*.bin"))
    lc01 = sorted(dest.glob("compressed_latents_*.bin"))
    lc02 = sorted(dest.glob("compressed_latents_cdf_*.bin"))
    logs = sorted((dest / "logs").glob("*.log")) if (dest / "logs").is_dir() else []
    print(f"saved to : {dest}")
    print(f"latents  : {len(lat)} files")
    print(f"LC01     : {len(lc01)} files")
    print(f"LC02     : {len(lc02)} files")
    print(f"logs     : {len(logs)} files")
    for name in ("batch_results.csv", "batch_results.json"):
        p = dest / name
        print(f"{name:20s}: {'OK' if p.is_file() else 'missing'} "
              f"({p.stat().st_size if p.is_file() else 0} B)")

    if args.no_score:
        return 0
    if not images_dir.is_dir():
        print(f"ERROR: images directory not found for scoring: {images_dir}",
              file=sys.stderr)
        return 2
    return score_batch(dest, images_dir, skip_scored=args.skip_scored)


if __name__ == "__main__":
    raise SystemExit(main())
