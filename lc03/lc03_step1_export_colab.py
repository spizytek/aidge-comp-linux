"""LC03 step 1 (standalone Colab runner, NO compressai import needed).

Paste this ENTIRE file into ONE new Colab code cell and run it.
 - does NOT train anything
 - does NOT download data
 - does NOT pip install anything (uses preinstalled torch + numpy only)
 - mounts Drive, rebuilds the exact model structure with plain torch modules,
   loads the saved FP32 checkpoint, and exports the LC03 table bundle

The checkpoint state_dict is loaded into the minimal model below; the
compressai EntropyBottleneck math (_logits_cumulative / _likelihood) is
reimplemented identically here so no compressai install is required.
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.ao.quantization import QuantStub, DeQuantStub

# 1) mount Drive (checkpoints live there)
try:
    from google.colab import drive
    if not os.path.ismount("/content/drive"):
        drive.mount("/content/drive")
except ImportError:
    pass

OUTPUT_DIR = "/content/drive/MyDrive/int8_factorized_prior_results"
CHECKPOINT = "factorized_prior_fp32_best.pt"     # file inside OUTPUT_DIR
TAG = "fp32_best"                               # output suffix


# 2) minimal replica of compressai's EntropyBottleneck parameters + math
class EntropyBottleneckMinimal(nn.Module):
    """Same parameter names/shapes and likelihood math as compressai 1.2.8."""

    def __init__(self, channels, tail_mass=1e-9, init_scale=10.0,
                 filters=(3, 3, 3, 3)):
        super().__init__()
        self.channels = int(channels)
        self.filters = tuple(int(f) for f in filters)
        self.init_scale = float(init_scale)
        self.tail_mass = float(tail_mass)
        fs = (1,) + self.filters + (1,)
        self.matrices = nn.ParameterList()
        self.biases = nn.ParameterList()
        self.factors = nn.ParameterList()
        for i in range(len(self.filters) + 1):
            self.matrices.append(nn.Parameter(torch.zeros(self.channels, fs[i + 1], fs[i])))
            self.biases.append(nn.Parameter(torch.zeros(self.channels, fs[i + 1], 1)))
            if i < len(self.filters):
                self.factors.append(nn.Parameter(torch.zeros(self.channels, fs[i + 1], 1)))
        self.quantiles = nn.Parameter(torch.zeros(self.channels, 1, 3))

    def _logits_cumulative(self, inputs, stop_gradient=False):
        logits = inputs
        for i in range(len(self.filters) + 1):
            matrix = self.matrices[i]
            bias = self.biases[i]
            if stop_gradient:
                matrix = matrix.detach()
                bias = bias.detach()
            logits = torch.matmul(F.softplus(matrix), logits)
            logits = logits + bias
            if i < len(self.filters):
                factor = self.factors[i]
                if stop_gradient:
                    factor = factor.detach()
                logits = logits + torch.tanh(factor) * torch.tanh(logits)
        return logits

    def _likelihood(self, inputs, stop_gradient=False):
        half = 0.5
        lower = self._logits_cumulative(inputs - half, stop_gradient=stop_gradient)
        upper = self._logits_cumulative(inputs + half, stop_gradient=stop_gradient)
        likelihood = torch.sigmoid(upper) - torch.sigmoid(lower)
        return likelihood, lower, upper


# 3) exact architecture used by the notebook (Int8FactorizedPrior)
class Int8FactorizedPrior(nn.Module):
    def __init__(self, N=128, M=192):
        super().__init__()
        self.entropy_bottleneck = EntropyBottleneckMinimal(M)

        def conv(cin, cout):
            return nn.Conv2d(cin, cout, kernel_size=5, stride=2, padding=2)

        def deconv(cin, cout):
            return nn.ConvTranspose2d(cin, cout, kernel_size=5, stride=2,
                                      output_padding=1, padding=2)

        self.g_a = nn.Sequential(
            QuantStub(),
            conv(3, N), nn.ReLU(inplace=False),
            conv(N, N), nn.ReLU(inplace=False),
            conv(N, N), nn.ReLU(inplace=False),
            conv(N, M), DeQuantStub(),
        )
        self.g_s = nn.Sequential(
            QuantStub(),
            deconv(M, N), nn.ReLU(inplace=False),
            deconv(N, N), nn.ReLU(inplace=False),
            deconv(N, N), nn.ReLU(inplace=False),
            deconv(N, 3), DeQuantStub(),
        )


# 4) load checkpoint (CPU is enough)
device = torch.device("cpu")
model = Int8FactorizedPrior(N=128, M=192).to(device)
ckpt = os.path.join(OUTPUT_DIR, CHECKPOINT)
assert os.path.exists(ckpt), f"checkpoint not found: {ckpt}"
state = torch.load(ckpt, map_location=device)

# reuse compressai's parameter names; drop the entropy-bottleneck buffers that
# are recomputed from quantiles (not needed for table export)
DROP_SUFFIX = ("target", "_offset", "_quantized_cdf", "_cdf_length",
               "likelihood_lower_bound.bound")
filtered = {k: v for k, v in state.items()
            if not (k.startswith("entropy_bottleneck.")
                    and k.split(".", 1)[1] in DROP_SUFFIX)}
missing, unexpected = model.load_state_dict(filtered, strict=False)
print("load_state_dict -> missing:", list(missing), "| unexpected:", list(unexpected))
if missing or unexpected:
    raise RuntimeError(f"checkpoint/model mismatch: missing={missing} unexpected={unexpected}")
print("Loaded:", ckpt)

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


# 5) export the learned per-channel tables
npz_path, json_path = export_lc03_tables(
    model.entropy_bottleneck,
    OUTPUT_DIR,
    tag=TAG,
    latent_hw=(8, 8),
    input_hw=(128, 128),
    checkpoint_path=ckpt,
    extra={"model": "Int8FactorizedPrior N=128 M=192 (standalone loader, no compressai)"},
)
print(npz_path)
print(json_path)
