"""Per-channel discrete Laplace + range coder (packet format LC02).

Standalone alternative to packet_codec.py / packet_codec.c (LC01 Rice).
The existing Rice codec stays untouched.  Import this module to pack/unpack
LC02 packets, or run this file on a saved latents.bin to compare sizes.

Packet layout (same 22 B header, magic "LC02", version 2):
    offset  0 : b"LC02"
    offset  4 : version = 2
    offset  5 : 0
    offset  6 : H u16 = 64
    offset  8 : W u16 = 64
    offset 10 : C u16 = 320
    offset 12 : n u32 = 5120
    offset 16 : payload length u32 (range-coded stream: scales + latents)
    offset 20 : reserved u16 = 0
    offset 22 : range-coded stream
    last 4 B  : CRC32 of the range-coded stream

Model (must match packet_codec_cdf.c exactly):
  - q = round_even(latents) (same as LC01)
  - per channel c (16 values): zero-centred discrete Laplace on |q|
        P(q) = (1-r)/(1+r) * r^|q|
    scale index 0 = dead channel (all 16 values zero, no bits coded)
    scale indices 1..15 = log-spaced b = -1/log(r) in [2^-3, 2^7]
  - scale index table: 320 symbols, adaptive order-0 range coded
  - each magnitude |q| coded with the channel CDF (escape + 24-bit raw if
    CDF interval is zero or |q| > KMAX=512); sign bit coded uniformly if |q|>0
"""

from __future__ import annotations

import math
import struct
import zlib

import numpy as np

# Must match packet_codec_cdf.c
PKT_CH = 320
PKT_HDR = 22
PKT_MAX = 4096
KMAX = 512
NSCALE = 16
TOT = 16384
CDF_SHIFT = 14
NSYM = KMAX + 2                 # magnitudes 0..KMAX + escape
ESC = KMAX + 1

B_MIN_LOG = -3.0
B_MAX_LOG = 7.0
B_STEP = (B_MAX_LOG - B_MIN_LOG) / 14.0

# round(65536 * exp(-1 / b_s)); index 0 is the dead-channel model
R_Q = [0, 22, 500, 3356, 10710, 21726, 33437, 43486,
       51039, 56273, 59723, 61929, 63313, 64172, 64701, 65026]


def _build_cdfs():
    cdfs = []
    for s in range(NSCALE):
        cdf = [0] * (NSYM + 1)
        if s != 0:
            R = R_Q[s]
            w = [0] * (KMAX + 1)
            w[0] = 1 << 30
            w[1] = (2 * w[0] * R) >> 16
            for k in range(2, KMAX + 1):
                w[k] = (w[k - 1] * R) >> 16
            sum_w = sum(w)
            cum = 0
            for k in range(KMAX + 1):
                cum += w[k]
                cdf[k + 1] = (cum * (TOT - 1)) // sum_w
            cdf[NSYM] = TOT
        cdfs.append(cdf)
    return cdfs


CDFS = _build_cdfs()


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


def _estimate_scale(qc):
    S = int(np.abs(qc).sum())
    if S == 0:
        return 0
    m = S / 16.0
    r = (math.sqrt(1.0 + m * m) - 1.0) / m
    b = -1.0 / math.log(r)
    k = int(math.floor((math.log2(b) - B_MIN_LOG) / B_STEP + 0.5))
    if k < 0:
        k = 0
    elif k > 14:
        k = 14
    return k + 1


def pack_latents_cdf(latents):
    """Pack 5,120 float32 latents (any shape) into an LC02 packet."""
    q = np.rint(np.asarray(latents, dtype=np.float32).reshape(PKT_CH, 16)).astype(np.int64)
    scales = [_estimate_scale(q[c]) for c in range(PKT_CH)]
    rc = _RcEnc()

    # adaptive order-0 range coding of the 320 scale indices
    counts = [1] * NSCALE
    for s in scales:
        total = sum(counts)
        cdf = [0]
        cum = 0
        for i in range(NSCALE):
            cum += counts[i]
            cdf.append(TOT if i == NSCALE - 1 else (cum * TOT) // total)
        rc.encode(cdf[s], cdf[s + 1] - cdf[s], CDF_SHIFT)
        counts[s] += 1

    # latent values per channel
    for c in range(PKT_CH):
        s = scales[c]
        if s == 0:
            continue
        cdf = CDFS[s]
        for j in range(16):
            v = int(q[c, j])
            mag = abs(v)
            coded = False
            if mag <= KMAX:
                lo, hi = cdf[mag], cdf[mag + 1]
                if hi > lo:
                    rc.encode(lo, hi - lo, CDF_SHIFT)
                    coded = True
            if not coded:
                rc.encode(TOT - 1, 1, CDF_SHIFT)      # escape
                if mag >= (1 << 24):
                    raise ValueError("latent magnitude too large")
                rc.encode((mag >> 16) & 0xFF, 1, 8)
                rc.encode((mag >> 8) & 0xFF, 1, 8)
                rc.encode(mag & 0xFF, 1, 8)
            if mag > 0:
                rc.encode(1 if v < 0 else 0, 1, 1)

    payload = rc.finish()
    if PKT_HDR + len(payload) + 4 > PKT_MAX:
        raise ValueError(f"packet too large: {PKT_HDR + len(payload) + 4} B")
    hdr = struct.pack("<4sBBHHHIIH", b"LC02", 2, 0, 64, 64, PKT_CH,
                      PKT_CH * 16, len(payload), 0)
    return hdr + payload + struct.pack("<I", zlib.crc32(payload) & 0xFFFFFFFF)


def unpack_latents_cdf(pkt):
    """Unpack an LC02 packet -> int32 array (1, 320, 4, 4), like LC01."""
    pkt = bytes(pkt)
    if len(pkt) < PKT_HDR + 4 or pkt[:4] != b"LC02" or pkt[4] != 2:
        raise ValueError("not an LC02 packet")
    H, W, C, n, plen, _ = struct.unpack_from("<HHHIIH", pkt, 6)
    if (H, W, C, n) != (64, 64, PKT_CH, PKT_CH * 16):
        raise ValueError("unexpected LC02 header")
    payload = pkt[PKT_HDR:PKT_HDR + plen]
    crc = struct.unpack_from("<I", pkt, PKT_HDR + plen)[0]
    if (zlib.crc32(payload) & 0xFFFFFFFF) != crc:
        raise ValueError("LC02 CRC mismatch")

    rc = _RcDec(payload)
    # scale table
    counts = [1] * NSCALE
    scales = []
    for _ in range(PKT_CH):
        total = sum(counts)
        cdf = [0]
        cum = 0
        for i in range(NSCALE):
            cum += counts[i]
            cdf.append(TOT if i == NSCALE - 1 else (cum * TOT) // total)
        t = rc.target(CDF_SHIFT)
        s = 0
        while cdf[s + 1] <= t:
            s += 1
        rc.update(cdf[s], cdf[s + 1] - cdf[s])
        scales.append(s)
        counts[s] += 1

    q = np.zeros((PKT_CH, 16), np.int32)
    for c in range(PKT_CH):
        s = scales[c]
        if s == 0:
            continue
        cdf = CDFS[s]
        for j in range(16):
            t = rc.target(CDF_SHIFT)
            # first index k with cdf[k+1] > t (upper_bound - 1)
            lo, hi = 0, NSYM
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if cdf[mid] <= t:
                    lo = mid
                else:
                    hi = mid
            sym = lo
            rc.update(cdf[sym], cdf[sym + 1] - cdf[sym])
            if sym == ESC:
                b2 = rc.target(8)
                rc.update(b2, 1)
                b1 = rc.target(8)
                rc.update(b1, 1)
                b0 = rc.target(8)
                rc.update(b0, 1)
                mag = (b2 << 16) | (b1 << 8) | b0
            else:
                mag = sym
            if mag > 0:
                t = rc.target(1)
                sign = 1 if t else 0
                rc.update(sign, 1)
                q[c, j] = -mag if sign else mag
            else:
                q[c, j] = 0
    return q.reshape(1, PKT_CH, 4, 4)


if __name__ == "__main__":
    import sys
    # quick CLI: python packet_codec_cdf.py latents.bin [reference_packet.bin]
    if len(sys.argv) < 2:
        raise SystemExit("usage: packet_codec_cdf.py latents.bin [rice_packet.bin]")
    lat = np.fromfile(sys.argv[1], dtype="<f4")
    pkt = pack_latents_cdf(lat)
    q2 = unpack_latents_cdf(pkt)
    q0 = np.rint(lat.reshape(PKT_CH, 16)).astype(np.int32)
    print(f"LC02 packet: {len(pkt)} B | round-trip equal: "
          f"{np.array_equal(q2.reshape(PKT_CH, 16), q0)}")
    if len(sys.argv) >= 3:
        rice = open(sys.argv[2], "rb").read()
        print(f"Rice packet: {len(rice)} B | delta: {len(pkt) - len(rice):+d} B")
