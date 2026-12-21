"""LC03 learned-CDF range coder (Python reference implementation).

New file.  Does not modify packet_codec.py / packet_codec_cdf.py.

Uses the learned per-channel tables exported by lc03_export_tables.py
(lc03_tables_<tag>.npz) instead of LC02's per-packet scale-index table and
fixed Laplace model.

Symbol convention (must match lc03_export_tables.py and the future C port)
--------------------------------------------------------------------------
    y = latent produced by g_a
    s = round(y - median[c])            (integer symbol, per channel c)
    j = s - s_min[c]
      0 <= j < pmf_length[c]   -> normal symbol, cdf row entry j
      j == pmf_length[c]       -> escape symbol, followed by 24-bit |s| + sign
    decoded:  s = j + s_min[c];  y_hat = s + median[c]

Packet layout (same style header as LC02, magic "LC03", version 3):
    offset  0 : b"LC03"
    offset  4 : version = 3
    offset  5 : 0
    offset  6 : H u16 (image height, e.g. 128)
    offset  8 : W u16 (image width,  e.g. 128)
    offset 10 : C u16 (latent channels, 192)
    offset 12 : n u32 (number of latent values, C * H_lat * W_lat)
    offset 16 : payload length u32
    offset 20 : reserved u16 = 0
    offset 22 : range-coded payload (no scale table!)
    last 4 B  : CRC32(payload)

Model-side data (NOT in each packet): the LC03 tables (medians, s_min,
pmf_length, cdf_offsets, cdf).
"""

from __future__ import annotations

import math
import struct
import sys
import zlib

import numpy as np

LC03_HDR = 22
LC03_MAGIC = b"LC03"
LC03_VERSION = 3
LC03_TOT = 16384
LC03_SHIFT = 14
LC03_KMAX = 1 << 24      # 24-bit raw escape magnitude limit


# ------------------------------------------------------------------------------
# table loading / validation
# ------------------------------------------------------------------------------
def load_lc03_tables(npz_path):
    with np.load(npz_path) as z:
        return {k: z[k] for k in z.files}


def validate_tables(tables):
    for key in ("format", "tot", "shift", "channels", "medians", "s_min",
                "pmf_length", "cdf_offsets", "cdf"):
        if key not in tables:
            raise KeyError(f"missing table array: {key}")
    fmt = str(tables["format"])
    if fmt != "lc03-tables-v1":
        raise ValueError(f"unexpected table format: {fmt}")
    tot = int(tables["tot"])
    shift = int(tables["shift"])
    if tot != LC03_TOT or shift != LC03_SHIFT:
        raise ValueError(f"unexpected tot/shift: {tot}/{shift}")
    C = int(tables["channels"])
    medians = tables["medians"]
    s_min = tables["s_min"]
    L = tables["pmf_length"]
    offsets = tables["cdf_offsets"]
    cdf = tables["cdf"]
    if not (len(medians) == len(s_min) == len(L) == C and len(offsets) == C + 1):
        raise ValueError("table array length mismatch")
    if int(offsets[-1]) != len(cdf):
        raise ValueError("cdf_offsets[-1] != len(cdf)")
    if offsets[0] != 0:
        raise ValueError("cdf_offsets[0] != 0")
    for c in range(C):
        a, b = int(offsets[c]), int(offsets[c + 1])
        lc = int(L[c])
        if b - a != lc + 2:
            raise ValueError(f"channel {c}: row length {b - a} != L+2 ({lc + 2})")
        row = cdf[a:b].astype(np.int64)
        if row[0] != 0 or row[-1] != tot:
            raise ValueError(f"channel {c}: CDF endpoints wrong")
        if (np.diff(row) < 1).any():
            raise ValueError(f"channel {c}: non-increasing CDF / zero frequency")
    return {"channels": C, "tot": tot, "shift": shift,
            "pmf_length_min": int(L.min()), "pmf_length_max": int(L.max())}


# ------------------------------------------------------------------------------
# range coder (same core as LC02)
# ------------------------------------------------------------------------------
class _RcEnc:
    def __init__(self):
        self.low = 0
        self.range = 0xFFFFFFFF
        self.cache = 0
        self.cache_size = 1
        self.out = bytearray()

    def _shift_low(self):
        low = self.low
        if (low & 0xFFFFFFFF) < 0xFF000000 or (low >> 32) != 0:
            carry = (low >> 32) & 0xFF
            temp = self.cache
            while True:
                self.out.append((temp + carry) & 0xFF)
                temp = 0xFF
                self.cache_size -= 1
                if self.cache_size == 0:
                    break
            self.cache = (low >> 24) & 0xFF
        self.cache_size += 1
        self.low = ((low & 0xFFFFFFFF) << 8) & 0xFFFFFFFF

    def encode(self, cum, freq, shift):
        r = self.range >> shift
        if r == 0:
            raise ValueError("range coder underflow")
        self.low += cum * r
        self.range = r * freq
        while self.range < (1 << 24):
            self.range = (self.range << 8) & 0xFFFFFFFF
            self._shift_low()

    def finish(self):
        for _ in range(5):
            self._shift_low()
        return bytes(self.out)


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


# ------------------------------------------------------------------------------
# pack / unpack
# ------------------------------------------------------------------------------
def _find_symbol(cdf_row, t, n_symbols):
    """Return j in [0, n_symbols) with cdf[j] <= t < cdf[j+1]."""
    lo, hi = 0, n_symbols      # cdf_row has length n_symbols + 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if cdf_row[mid] <= t:
            lo = mid
        else:
            hi = mid
    return lo


def pack_latents_lc03(latents, tables, image_hw=(128, 128)):
    """Pack one image's latents into an LC03 packet.

    latents: float array/tensor of shape (C, H_lat, W_lat) or (1, C, H_lat, W_lat)
             or (C, H_lat*W_lat).  y = g_a output (before rounding).
    tables : dict loaded from lc03_tables_*.npz.
    """
    validate_tables(tables)
    if hasattr(latents, "detach"):
        latents = latents.detach().cpu().numpy()
    lat = np.asarray(latents, dtype=np.float32)
    C = int(tables["channels"])
    if lat.ndim == 4:
        lat = lat[0]
    if lat.ndim == 3:
        lat = lat.reshape(C, -1)
    if lat.ndim != 2 or lat.shape[0] != C:
        raise ValueError(f"latents shape {lat.shape} incompatible with C={C}")
    PP = lat.shape[1]

    medians = tables["medians"].astype(np.float32)
    s_min = tables["s_min"].astype(np.int64)
    L = tables["pmf_length"].astype(np.int64)
    offsets = tables["cdf_offsets"].astype(np.int64)
    cdf = tables["cdf"].astype(np.int64)
    tot = int(tables["tot"])
    shift = int(tables["shift"])

    # symbols: s = round(y - median)
    s = np.rint(lat - medians[:, None]).astype(np.int64)
    j = s - s_min[:, None]

    rc = _RcEnc()
    for c in range(C):
        a = int(offsets[c])
        lc = int(L[c])
        row = cdf[a:a + lc + 2]
        s_min_c = int(s_min[c])
        for k in range(PP):
            jj = int(j[c, k])
            if 0 <= jj < lc:
                cum = int(row[jj])
                freq = int(row[jj + 1]) - cum
                rc.encode(cum, freq, shift)
            else:
                # escape symbol is index lc (last bucket)
                cum = int(row[lc])
                freq = int(row[lc + 1]) - cum
                rc.encode(cum, freq, shift)
                v = int(s[c, k])
                mag = -v if v < 0 else v
                if mag >= LC03_KMAX:
                    raise ValueError(f"latent symbol magnitude too large: {v}")
                rc.encode((mag >> 16) & 0xFF, 1, 8)
                rc.encode((mag >> 8) & 0xFF, 1, 8)
                rc.encode(mag & 0xFF, 1, 8)
                if mag > 0:
                    rc.encode(1 if v < 0 else 0, 1, 1)

    payload = rc.finish()
    img_h, img_w = int(image_hw[0]), int(image_hw[1])
    header = struct.pack(
        "<4sBBHHHIIH", LC03_MAGIC, LC03_VERSION, 0,
        img_h, img_w, C, C * PP, len(payload), 0,
    )
    return header + payload + struct.pack("<I", zlib.crc32(payload) & 0xFFFFFFFF)


def unpack_latents_lc03(pkt, tables, latent_hw=None):
    """Decode an LC03 packet back into y_hat (float32), shape (1, C, H_lat, W_lat).

    If latent_hw is None, H_lat = W_lat = sqrt(n / C) is assumed.
    Returns y_hat = (s + median) -- ready to feed to g_s.
    """
    validate_tables(tables)
    pkt = bytes(pkt)
    if len(pkt) < LC03_HDR + 4 or pkt[:4] != LC03_MAGIC or pkt[4] != LC03_VERSION:
        raise ValueError("not an LC03 packet")
    img_h, img_w, C, n, plen, _ = struct.unpack_from("<HHHIIH", pkt, 6)
    if C != int(tables["channels"]):
        raise ValueError(f"packet channels {C} != table channels {int(tables['channels'])}")
    if len(pkt) < LC03_HDR + plen + 4:
        raise ValueError("truncated LC03 packet")
    payload = pkt[LC03_HDR:LC03_HDR + plen]
    crc = struct.unpack_from("<I", pkt, LC03_HDR + plen)[0]
    if (zlib.crc32(payload) & 0xFFFFFFFF) != crc:
        raise ValueError("LC03 CRC mismatch")

    if latent_hw is None:
        pp = n // C
        side = int(round(math.sqrt(pp)))
        if side * side != pp:
            raise ValueError("non-square latent; pass latent_hw explicitly")
        latent_hw = (side, side)
    hl, wl = int(latent_hw[0]), int(latent_hw[1])
    if C * hl * wl != n:
        raise ValueError(f"latent_hw {latent_hw} incompatible with n={n}, C={C}")

    medians = tables["medians"].astype(np.float32)
    s_min = tables["s_min"].astype(np.int64)
    L = tables["pmf_length"].astype(np.int64)
    offsets = tables["cdf_offsets"].astype(np.int64)
    cdf = tables["cdf"].astype(np.int64)
    shift = int(tables["shift"])

    rc = _RcDec(payload)
    PP = hl * wl
    s = np.zeros((C, PP), dtype=np.int64)
    for c in range(C):
        a = int(offsets[c])
        lc = int(L[c])
        row = cdf[a:a + lc + 2]
        n_symbols = lc + 1          # normal symbols + escape
        for k in range(PP):
            t = rc.target(shift)
            jj = _find_symbol(row, t, n_symbols)
            cum = int(row[jj])
            freq = int(row[jj + 1]) - cum
            rc.update(cum, freq)
            if jj == lc:
                b2 = rc.target(8); rc.update(b2, 1)
                b1 = rc.target(8); rc.update(b1, 1)
                b0 = rc.target(8); rc.update(b0, 1)
                mag = (b2 << 16) | (b1 << 8) | b0
                if mag > 0:
                    sign = rc.target(1)
                    rc.update(sign, 1)
                    s[c, k] = -mag if sign else mag
                else:
                    s[c, k] = 0
            else:
                s[c, k] = int(jj) + int(s_min[c])

    y_hat = s.astype(np.float32) + medians.astype(np.float32)[:, None]
    return y_hat.reshape(1, C, hl, wl)


# CLI block only when run as a real script (`python lc03_codec.py ...`),
# NOT when pasted into a notebook cell (Colab's sys.argv[0] is ipykernel_launcher.py).
if __name__ == "__main__" and sys.argv and sys.argv[0].endswith("lc03_codec.py"):
    if len(sys.argv) < 3:
        raise SystemExit("usage: lc03_codec.py tables.npz latents.npy [image_hw_h image_hw_w]")
    tabs = load_lc03_tables(sys.argv[1])
    print("tables:", validate_tables(tabs))
    lat = np.load(sys.argv[2])
    hw = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) >= 5 else (128, 128)
    pkt = pack_latents_lc03(lat, tabs, image_hw=hw)
    yh = unpack_latents_lc03(pkt, tabs)
    print(f"LC03 packet: {len(pkt)} B | payload: {len(pkt) - LC03_HDR - 4} B | y_hat shape: {yh.shape}")
