#!/usr/bin/env python3
"""Rank GDN64 INT8 board-batch results and export the best-N images.

Combines the four requested metrics into one balanced score:
  - PSNR (LC02 decode, dB)             -> higher is better
  - Total board execution time (ms)    -> lower is better (parsed from logs)
  - LC01 packet size (bytes)           -> lower is better
  - LC02 packet size (bytes)           -> lower is better

Each metric is min-max normalised over all valid images in the batch (0..1),
then averaged with equal weights (25% each). The composite score is 0..100.
Optional SSIM is reported but not included in the ranking unless --include-ssim.

Usage:
    python3 rank_gdn64_batch.py \
        --batch-dir ../FPGA_latents/model_gdn64_int8_batch \
        --top 20 --montage
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import statistics
from pathlib import Path

TIME_RE = re.compile(
    r"PL time.*?:\s*([\d.]+)\s*ms.*?"
    r"PS time.*?:\s*([\d.]+)\s*ms.*?"
    r"Total execution time\s*:\s*([\d.]+)\s*ms",
    re.S,
)


def parse_log_timings(batch_dir: Path) -> dict[str, tuple[float, float, float]]:
    timings: dict[str, tuple[float, float, float]] = {}
    for path in sorted(glob.glob(str(batch_dir / "logs" / "*.log"))):
        text = Path(path).read_text(errors="ignore")
        match = TIME_RE.search(text)
        if match:
            pl, ps, total = map(float, match.groups())
            timings[Path(path).stem] = (pl, ps, total)
    return timings


def load_batch(batch_dir: Path) -> list[dict]:
    timings = parse_log_timings(batch_dir)
    csv_path = batch_dir / "batch_scores.csv"
    rows: list[dict] = []
    with csv_path.open(newline="") as fh:
        for raw in csv.DictReader(fh):
            stem = raw["stem"]
            if stem not in timings:
                continue
            if raw.get("error", "").strip():
                continue
            pl, ps, total = timings[stem]
            rows.append(
                {
                    "stem": stem,
                    "image": raw["image"],
                    "psnr_db": float(raw["psnr_lc02_db"]),
                    "ssim": float(raw["ssim_lc02"]),
                    "lc01_bytes": int(raw["lc01_bytes"]),
                    "lc02_bytes": int(raw["lc02_bytes"]),
                    "lc01_bpp": float(raw["lc01_bpp"]),
                    "lc02_bpp": float(raw["lc02_bpp"]),
                    "pl_ms": pl,
                    "ps_ms": ps,
                    "total_ms": total,
                    "comparison_png": raw.get("comparison_png", ""),
                }
            )
    if not rows:
        raise SystemExit(f"No valid rows found in {csv_path} (missing logs?)")
    return rows


def add_scores(rows: list[dict], include_ssim: bool = False) -> None:
    # (column, higher_is_better, weight)
    metrics = [
        ("psnr_db", True, 0.25),
        ("total_ms", False, 0.25),
        ("lc01_bytes", False, 0.25),
        ("lc02_bytes", False, 0.25),
    ]
    if include_ssim:
        metrics = [
            ("psnr_db", True, 0.20),
            ("ssim", True, 0.20),
            ("total_ms", False, 0.20),
            ("lc01_bytes", False, 0.20),
            ("lc02_bytes", False, 0.20),
        ]
    norms: dict[str, dict[str, float]] = {}
    for col, higher, _ in metrics:
        vals = [r[col] for r in rows]
        lo, hi = min(vals), max(vals)
        span = (hi - lo) or 1.0
        norms[col] = {
            r["stem"]: ((r[col] - lo) / span if higher else (hi - r[col]) / span)
            for r in rows
        }
        # per-metric rank (1 = best)
        ordered = sorted(rows, key=lambda r: r[col], reverse=higher)
        for rank, r in enumerate(ordered, 1):
            r[f"rank_{col}"] = rank
    for r in rows:
        r["composite_score"] = 100.0 * sum(
            weight * norms[col][r["stem"]] for col, _, weight in metrics
        )
    rows.sort(key=lambda r: (-r["composite_score"], r["stem"]))
    for rank, r in enumerate(rows, 1):
        r["rank"] = rank


def write_best(rows: list[dict], out_csv: Path, out_json: Path, top: int) -> list[dict]:
    best = rows[:top]
    fields = [
        "rank",
        "stem",
        "composite_score",
        "psnr_db",
        "ssim",
        "total_ms",
        "pl_ms",
        "ps_ms",
        "lc01_bytes",
        "lc02_bytes",
        "lc01_bpp",
        "lc02_bpp",
        "rank_psnr_db",
        "rank_total_ms",
        "rank_lc01_bytes",
        "rank_lc02_bytes",
        "image",
        "comparison_png",
    ]
    with out_csv.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in best:
            writer.writerow(
                {k: (round(v, 4) if isinstance(v, float) and k == "composite_score" else v)
                 for k, v in r.items() if k in fields}
            )
    out_json.write_text(json.dumps(best, indent=2))
    return best


def make_montage(best: list[dict], out_png: Path, cols: int = 4, thumb_w: int = 900) -> None:
    from PIL import Image, ImageDraw

    tiles = []
    for rank, r in enumerate(best, 1):
        p = Path(r["comparison_png"])
        if not p.is_file():
            continue
        im = Image.open(p).convert("RGB")
        h = round(im.height * thumb_w / im.width)
        im = im.resize((thumb_w, h), Image.Resampling.LANCZOS)
        tiles.append((rank, r["stem"], r["composite_score"], im))
    if not tiles:
        return
    tile_h = max(im.height for _, _, _, im in tiles)
    label_h = 34
    rows_n = (len(tiles) + cols - 1) // cols
    sheet = Image.new(
        "RGB",
        (cols * thumb_w, rows_n * (tile_h + label_h)),
        (18, 18, 18),
    )
    draw = ImageDraw.Draw(sheet)
    for idx, (rank, stem, score, im) in enumerate(tiles):
        cx, cy = idx % cols, idx // cols
        x, y = cx * thumb_w, cy * (tile_h + label_h)
        draw.text(
            (x + 8, y + 9),
            f"#{rank:02d}  {stem}  score={score:.1f}",
            fill=(255, 255, 255),
        )
        sheet.paste(im, (x, y + label_h))
    sheet.save(out_png)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--batch-dir",
        default="../FPGA_latents/model_gdn64_int8_batch",
        help="Fetched GDN64 batch directory (batch_scores.csv + logs/)",
    )
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--include-ssim", action="store_true",
                    help="Use 5 equal metrics incl. SSIM instead of the 4 requested ones")
    ap.add_argument("--montage", action="store_true",
                    help="Also render best_<N>_contact_sheet.png under batch_image/")
    args = ap.parse_args()

    batch_dir = Path(args.batch_dir).resolve()
    rows = load_batch(batch_dir)
    add_scores(rows, include_ssim=args.include_ssim)

    out_csv = batch_dir / f"best{args.top}.csv"
    out_json = batch_dir / f"best{args.top}.json"
    best = write_best(rows, out_csv, out_json, args.top)

    print(f"Valid images: {len(rows)}")
    print(
        "Means: "
        f"PSNR {statistics.mean(r['psnr_db'] for r in rows):.3f} dB, "
        f"SSIM {statistics.mean(r['ssim'] for r in rows):.4f}, "
        f"total {statistics.mean(r['total_ms'] for r in rows):.1f} ms, "
        f"LC01 {statistics.mean(r['lc01_bytes'] for r in rows):.1f} B, "
        f"LC02 {statistics.mean(r['lc02_bytes'] for r in rows):.1f} B"
    )
    print(f"\nBest {args.top} (equal-weight min-max composite score):")
    print(
        f"{'#':>2}  {'stem':36s} {'score':>6} {'PSNR':>6} {'SSIM':>6} "
        f"{'tot ms':>7} {'LC01':>5} {'LC02':>5}"
    )
    for i, r in enumerate(best, 1):
        print(
            f"{i:2d}  {r['stem']:36s} {r['composite_score']:6.2f} "
            f"{r['psnr_db']:6.2f} {r['ssim']:6.4f} {r['total_ms']:7.1f} "
            f"{r['lc01_bytes']:5d} {r['lc02_bytes']:5d}"
        )
    print(f"\nWrote {out_csv} and {out_json}")
    if args.montage:
        montage = batch_dir / "batch_image" / f"best{args.top}_contact_sheet.png"
        make_montage(best, montage)
        print(f"Wrote {montage}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
