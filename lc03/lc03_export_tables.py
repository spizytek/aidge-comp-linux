"""LC03 step 1 - export learned per-channel entropy tables.

New file.  Does not modify any existing codec or model file.

What it does
------------
Takes a trained CompressAI ``EntropyBottleneck`` (e.g. ``model.entropy_bottleneck``
from ``Int8FactorizedPrior``) and exports the learned per-channel distributions
as an "LC03 table bundle" (an ``.npz`` + a ``.json`` manifest):

    medians     float32 [C]   per-channel median (the model quantises with
                              ``s = round(y - median); y_hat = s + median``)
    s_min       int32   [C]   smallest symbol ``s`` for the channel
    pmf_length  int32   [C]   number L of in-range symbols (s_min .. s_min+L-1)
    cdf_offsets int32   [C+1] start of each channel's CDF row in ``cdf``
    cdf         uint16  [...] flattened cumulative frequencies, total = 16384
                              per channel; each row has L+2 entries: the L
                              normal symbols occupy [0..L], the escape/tail
                              symbol occupies [L..L+1]

Symbol convention (must be mirrored by the LC03 encoder/decoder):

    encoder:  s = round(y - median[c])              (integer, y = g_a output)
              j = s - s_min[c]
              0 <= j < L  -> code with cdf[c][j] .. cdf[c][j+1]
              j == L      -> escape (tail symbol)
    decoder:  j -> s = j + s_min[c];  y_hat = s + median[c]  -> g_s input

The tables are model-side data (stored once, shared by encoder and decoder).
Nothing per-packet is stored in them - no scale-index table is needed.

Usage in Colab (paste this file into a cell first, then call)
-------------------------------------------------------------
    import os, torch

    model = Int8FactorizedPrior(N=CONFIG["N"], M=CONFIG["M"]).to(device)
    ckpt = os.path.join(output_dir, "factorized_prior_fp32_best.pt")
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    model.update(force=True)          # refreshes model's own CDF buffers

    npz_path, json_path = export_lc03_tables(
        model.entropy_bottleneck,
        output_dir,
        tag="fp32_best",
        latent_hw=(CONFIG["img_size"] // 16, CONFIG["img_size"] // 16),
        input_hw=(CONFIG["img_size"], CONFIG["img_size"]),
        checkpoint_path=ckpt,
        extra={"lambda": CONFIG["lmbda"], "model": "Int8FactorizedPrior N=128 M=192"},
    )

CLI-free; requires only ``numpy`` and ``torch``.
"""

from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np
import torch

LC03_TOT = 16384          # cumulative total (2**14); same as LC02's TOT
LC03_SHIFT = 14           # range-coder shift for cum/freq
LC03_FORMAT = "lc03-tables-v1"


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def allocate_freqs(probs, total: int = LC03_TOT) -> np.ndarray:
    """Quantise non-negative probabilities to integer freqs summing to total.

    Every entry gets at least 1 (so the escape/tail bucket is always
    representable).  Remaining units are distributed by largest remainder.
    """
    p = np.asarray(probs, dtype=np.float64)
    p = np.maximum(p, 0.0)
    if p.size == 0 or not np.isfinite(p).all():
        raise ValueError("invalid probability vector")
    s = p.sum()
    if s <= 0:
        p = np.ones_like(p)
        s = p.sum()
    p = p / s
    n = p.size
    if total < n:
        raise ValueError(f"total={total} too small for {n} symbols")
    raw = p * float(total - n)
    base = np.floor(raw).astype(np.int64)
    freqs = base + 1
    rem = int(total - freqs.sum())
    if rem > 0:
        frac = raw - base
        order = np.argsort(-frac, kind="stable")
        freqs[order[:rem]] += 1
    if int(freqs.sum()) != total or (freqs < 1).any():
        raise RuntimeError("frequency allocation invariant failed")
    return freqs


def build_lc03_tables(entropy_bottleneck) -> dict:
    """Build LC03 tables from a CompressAI ``EntropyBottleneck`` module."""
    eb = entropy_bottleneck
    if not hasattr(eb, "quantiles") or not hasattr(eb, "_likelihood"):
        raise TypeError("expected a CompressAI EntropyBottleneck module")

    q = eb.quantiles.detach()
    if q.ndim != 3 or q.shape[1] != 1 or q.shape[2] != 3:
        raise ValueError(f"unexpected quantiles shape {tuple(q.shape)}")
    C = int(q.shape[0])
    q64 = q[:, 0, :].to("cpu", dtype=torch.float64)
    medians = q64[:, 1]
    minima = torch.clamp(torch.ceil(medians - q64[:, 0]), min=0).to(torch.int64)
    maxima = torch.clamp(torch.ceil(q64[:, 2] - medians), min=0).to(torch.int64)
    pmf_length = maxima + minima + 1

    dev = eb.quantiles.device
    dt = eb.quantiles.dtype
    maxL = int(pmf_length.max().item())
    ar = torch.arange(maxL, device=dev)
    s_min_t = (-minima).to(device=dev)
    L_t = pmf_length.to(device=dev)
    med_t = medians.to(device=dev, dtype=dt)

    # y values feeding the entropy model: y = s + median for s in [s_min, s_max]
    valid = ar[None, :] < L_t[:, None]                       # (C, maxL)
    y = (s_min_t[:, None] + ar[None, :]).to(dt) + med_t[:, None]
    y = torch.where(valid, y, med_t[:, None])                # pad with median
    vals = y.unsqueeze(1)                                    # (C, 1, maxL)
    with torch.no_grad():
        pmf = eb._likelihood(vals, stop_gradient=True)[0][:, 0, :]   # (C, maxL)
    pmf = pmf.detach().cpu().double().numpy()

    cdf_rows = []
    offsets = [0]
    tails = []
    for c in range(C):
        L = int(pmf_length[c].item())
        p = np.clip(pmf[c, :L], 0.0, None)
        psum = float(p.sum())
        tail = max(0.0, 1.0 - psum)
        probs = np.concatenate([p, [tail]])                  # L symbols + escape
        freqs = allocate_freqs(probs, LC03_TOT)
        cdf = np.concatenate([[0], np.cumsum(freqs)]).astype(np.uint16)
        if int(cdf[-1]) != LC03_TOT or (np.diff(cdf.astype(np.int64)) < 1).any():
            raise RuntimeError(f"CDF invariant failed for channel {c}")
        cdf_rows.append(cdf)
        offsets.append(offsets[-1] + len(cdf))
        tails.append(float(tail))

    tables = {
        "format": np.array(LC03_FORMAT),
        "tot": np.array(LC03_TOT, dtype=np.int32),
        "shift": np.array(LC03_SHIFT, dtype=np.int32),
        "channels": np.array(C, dtype=np.int32),
        "medians": medians.numpy().astype(np.float32),
        "s_min": (-minima).numpy().astype(np.int32),
        "pmf_length": pmf_length.numpy().astype(np.int32),
        "cdf_offsets": np.asarray(offsets, dtype=np.int64),
        "cdf": np.concatenate(cdf_rows).astype(np.uint16),
    }
    return tables


def export_lc03_tables(entropy_bottleneck, out_dir, tag,
                       latent_hw=None, input_hw=None,
                       checkpoint_path=None, extra=None):
    """Build, save and summarise an LC03 table bundle.

    Returns (npz_path, json_path).
    """
    os.makedirs(out_dir, exist_ok=True)
    tables = build_lc03_tables(entropy_bottleneck)
    npz_path = os.path.join(out_dir, f"lc03_tables_{tag}.npz")
    np.savez_compressed(npz_path, **tables)
    npz_sha256 = _sha256_file(npz_path)

    L = tables["pmf_length"].astype(np.int64)
    meta = {
        "format": LC03_FORMAT,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tag": tag,
        "channels": int(tables["channels"]),
        "tot": int(tables["tot"]),
        "shift": int(tables["shift"]),
        "latent_hw": list(latent_hw) if latent_hw is not None else None,
        "input_hw": list(input_hw) if input_hw is not None else None,
        "cdf_entries": int(tables["cdf"].size),
        "cdf_dtype": "uint16",
        "pmf_length_min": int(L.min()),
        "pmf_length_max": int(L.max()),
        "pmf_length_mean": float(L.mean()),
        "symbol_convention": "s = round(y - median[c]); j = s - s_min[c]; "
                             "in-range j in [0, pmf_length-1]; escape j = pmf_length; "
                             "decoded y_hat = (j + s_min[c]) + median[c]",
        "table_files": {"npz": os.path.basename(npz_path)},
        "npz_sha256": npz_sha256,
        "notes": "Model-side tables; no per-packet scale table needed.",
    }
    if checkpoint_path is not None:
        meta["checkpoint_path"] = str(checkpoint_path)
        meta["checkpoint_sha256"] = (
            _sha256_file(checkpoint_path) if os.path.exists(checkpoint_path) else None
        )
    if extra:
        meta["extra"] = extra
    json_path = os.path.join(out_dir, f"lc03_tables_{tag}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"LC03 tables exported: {npz_path}")
    print(f"  channels={meta['channels']}  tot={meta['tot']}  shift={meta['shift']}  "
          f"CDF entries={meta['cdf_entries']}")
    print(f"  pmf_length min/mean/max = {meta['pmf_length_min']}/"
          f"{meta['pmf_length_mean']:.1f}/{meta['pmf_length_max']}")
    print(f"  manifest: {json_path}")
    return npz_path, json_path


def load_lc03_tables(npz_path):
    """Load an LC03 table bundle back into a dict of numpy arrays."""
    with np.load(npz_path) as z:
        return {k: z[k] for k in z.files}
