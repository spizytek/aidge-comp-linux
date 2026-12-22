#!/usr/bin/env python3
"""Batch test runner for locod-cpu on the PYNQ-Z2 board (GDN64 INT8 split).

For each test image it:
  1. invokes locod-cpu <image> <iters>
  2. saves the full output log to <out>/logs/<image_stem>.log
  3. moves/copies /tmp/latents.bin and both compressed packets to
     <out>/latents_<stem>.bin, compressed_latents_<stem>.bin,
     compressed_latents_cdf_<stem>.bin
  4. parses PL/PS/total timing, reference diff, packet sizes/bpp and unpack
     mismatch counts, writes <out>/batch_results.csv and <out>/batch_results.json

Run on the board as root (locod-cpu needs /dev/mem), e.g.:

    sudo python3 batch_test_board.py --images /home/xilinx/aidge/img \
        --out /tmp/results --iters 1
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def parse_output(text: str) -> dict:
    def search(pattern, flags=0):
        m = re.search(pattern, text, flags)
        return m

    out = {}

    m = search(r"PL time \(conv2\+conv4\):\s*([0-9.eE+-]+)\s*ms")
    out["pl_ms"] = float(m.group(1)) if m else None

    m = search(r"PS time \(rest stages\):\s*([0-9.eE+-]+)\s*ms")
    out["ps_ms"] = float(m.group(1)) if m else None

    m = search(r"Total execution time\s*:\s*([0-9.eE+-]+)\s*ms")
    out["total_ms"] = float(m.group(1)) if m else None

    m = search(r"split vs CPU reference:\s*max\|diff\|=([0-9.eE+-]+)\s*max_rel=([0-9.eE+-]+)")
    if m:
        out["max_diff"] = float(m.group(1))
        out["max_rel"] = float(m.group(2))

    m = search(r"LC01 packet:\s*(\d+)\s*B\s*\(([0-9.]+)\s*bpp,\s*([0-9.]+):1 vs raw\),\s*pack\s*([0-9.]+)\s*ms")
    if m:
        out["lc01_bytes"] = int(m.group(1))
        out["lc01_bpp"] = float(m.group(2))
        out["lc01_ratio"] = float(m.group(3))
        out["lc01_pack_ms"] = float(m.group(4))

    m = search(r"LC02 packet:\s*(\d+)\s*B\s*\(([0-9.]+)\s*bpp,\s*([0-9.]+):1 vs raw\),\s*pack\s*([0-9.]+)\s*ms")
    if m:
        out["lc02_bytes"] = int(m.group(1))
        out["lc02_bpp"] = float(m.group(2))
        out["lc02_ratio"] = float(m.group(3))
        out["lc02_pack_ms"] = float(m.group(4))

    m = search(r"LC01 unpack OK,\s*mismatches\s*=\s*(\d+)/(\d+)")
    if m:
        out["lc01_unpack_mismatches"] = int(m.group(1))
        out["lc02_unpack_total"] = int(m.group(2))

    m = search(r"LC02 unpack OK,\s*mismatches\s*=\s*(\d+)/(\d+)")
    if m:
        out["lc02_unpack_mismatches"] = int(m.group(1))

    m = search(r"LC01 unpack FAILED")
    if m:
        out["lc01_unpack_mismatches"] = -1
    m = search(r"LC02 unpack FAILED")
    if m:
        out["lc02_unpack_mismatches"] = -1

    return out


def main() -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, default=Path("/home/xilinx/aidge/img"),
                    help="directory containing test images (default: /home/xilinx/aidge/img)")
    ap.add_argument("--out", type=Path, default=Path("/tmp/results"),
                    help="output directory (default: /tmp/results)")
    ap.add_argument("--locod", type=Path, default=here / "locod-cpu",
                    help="path to locod-cpu binary (default: next to this script)")
    ap.add_argument("--iters", type=int, default=1,
                    help="timing iterations passed to locod-cpu (default: 1)")
    ap.add_argument("--limit", type=int, default=0,
                    help="optional max number of images to run (0 = all)")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip images whose latents_<stem>.bin already exists")
    args = ap.parse_args()

    image_dir = args.images.expanduser().resolve()
    out_dir = args.out.expanduser().resolve()
    locod = args.locod.expanduser().resolve()

    if not image_dir.is_dir():
        print(f"ERROR: image directory not found: {image_dir}", file=sys.stderr)
        return 2
    if not locod.is_file():
        print(f"ERROR: locod-cpu not found: {locod}", file=sys.stderr)
        return 2
    if os.geteuid() != 0:
        print("WARNING: locod-cpu needs root for /dev/mem; run with sudo.",
              file=sys.stderr)

    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in image_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if args.limit > 0:
        images = images[:args.limit]
    if not images:
        print(f"ERROR: no images in {image_dir}", file=sys.stderr)
        return 2

    # Files written by locod-cpu (fixed /tmp names)
    src_lat = Path("/tmp/latents.bin")
    src_lc01 = Path("/tmp/compressed_latents.bin")
    src_lc02 = Path("/tmp/compressed_latents_cdf.bin")

    print(f"images : {len(images)} in {image_dir}")
    print(f"output : {out_dir}")
    print(f"locod  : {locod}  (iters={args.iters})")
    print()

    rows = []
    t_batch0 = time.time()

    for idx, img in enumerate(images, 1):
        stem = img.stem
        dst_lat = out_dir / f"latents_{stem}.bin"
        dst_lc01 = out_dir / f"compressed_latents_{stem}.bin"
        dst_lc02 = out_dir / f"compressed_latents_cdf_{stem}.bin"
        log_path = logs_dir / f"{stem}.log"

        if args.skip_existing and dst_lat.exists():
            print(f"[{idx}/{len(images)}] {img.name} SKIP (exists)")
            continue

        # Remove stale /tmp outputs from previous image before running.
        for p in (src_lat, src_lc01, src_lc02):
            try:
                p.unlink()
            except FileNotFoundError:
                pass

        cmd = [str(locod), str(img), str(args.iters)]
        t0 = time.time()
        proc = subprocess.run(cmd, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True)
        wall_s = time.time() - t0
        log_text = proc.stdout or ""
        log_path.write_text(log_text)

        info = parse_output(log_text)
        copied = {"latents": False, "lc01": False, "lc02": False}
        try:
            if src_lat.is_file():
                shutil.copy2(src_lat, dst_lat); copied["latents"] = True
            if src_lc01.is_file():
                shutil.copy2(src_lc01, dst_lc01); copied["lc01"] = True
            if src_lc02.is_file():
                shutil.copy2(src_lc02, dst_lc02); copied["lc02"] = True
        except Exception as e:
            log_text += f"\n[copy error] {e}\n"
            log_path.write_text(log_text)

        row = {
            "index": idx,
            "image": str(img),
            "image_name": img.name,
            "returncode": proc.returncode,
            "wall_s": round(wall_s, 3),
            "pl_ms": info.get("pl_ms"),
            "ps_ms": info.get("ps_ms"),
            "total_ms": info.get("total_ms"),
            "max_diff": info.get("max_diff"),
            "max_rel": info.get("max_rel"),
            "lc01_bytes": info.get("lc01_bytes"),
            "lc01_bpp": info.get("lc01_bpp"),
            "lc01_ratio": info.get("lc01_ratio"),
            "lc01_pack_ms": info.get("lc01_pack_ms"),
            "lc02_bytes": info.get("lc02_bytes"),
            "lc02_bpp": info.get("lc02_bpp"),
            "lc02_ratio": info.get("lc02_ratio"),
            "lc02_pack_ms": info.get("lc02_pack_ms"),
            "lc01_unpack_mismatches": info.get("lc01_unpack_mismatches"),
            "lc02_unpack_mismatches": info.get("lc02_unpack_mismatches"),
            "latents_saved": copied["latents"],
            "lc01_saved": copied["lc01"],
            "lc02_saved": copied["lc02"],
            "log": str(log_path),
        }
        rows.append(row)

        print(f"[{idx}/{len(images)}] {img.name} rc={proc.returncode} "
              f"total={info.get('total_ms')} ms "
              f"PL={info.get('pl_ms')} PS={info.get('ps_ms')} "
              f"diff={info.get('max_diff')} "
              f"LC01={info.get('lc01_bytes')}B LC02={info.get('lc02_bytes')}B")

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "batch_results.csv"
    json_path = out_dir / "batch_results.json"
    fieldnames = list(rows[0].keys()) if rows else [
        "index", "image", "image_name", "returncode", "wall_s",
        "pl_ms", "ps_ms", "total_ms", "max_diff", "max_rel",
        "lc01_bytes", "lc01_bpp", "lc01_ratio", "lc01_pack_ms",
        "lc02_bytes", "lc02_bpp", "lc02_ratio", "lc02_pack_ms",
        "lc01_unpack_mismatches", "lc02_unpack_mismatches",
        "latents_saved", "lc01_saved", "lc02_saved", "log",
    ]
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    json_path.write_text(json.dumps(rows, indent=2))

    elapsed = time.time() - t_batch0
    ok = sum(1 for r in rows if r["returncode"] == 0)
    print(f"\nDONE: {ok}/{len(rows)} successful, batch wall {elapsed:.1f} s")
    print(f"summary: {csv_path} and {json_path}")
    return 0 if ok == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
