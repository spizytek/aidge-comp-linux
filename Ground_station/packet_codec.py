import struct, zlib, numpy as np

class _BR:
    def __init__(s, b): s.b, s.p, s.i = b, 0, 0
    def bit(s):
        v = (s.b[s.p] >> (7 - s.i)) & 1; s.i += 1
        if s.i == 8: s.i, s.p = 0, s.p + 1
        return v
    def bits(s, k):
        v = 0
        for _ in range(k): v = (v << 1) | s.bit()
        return v
    def unary(s):
        n = 0
        while s.bit(): n += 1
        return n

def unpack_latents(pkt):
    assert pkt[:4] == b"LC01" and pkt[4] == 1
    H, W, C = struct.unpack_from("<HHH", pkt, 6)
    n, plen = struct.unpack_from("<II", pkt, 12)
    klen = struct.unpack_from("<H", pkt, 20)[0]
    kt = pkt[22:22 + klen]
    pl = pkt[22 + klen:22 + klen + plen]
    assert zlib.crc32(pl) == struct.unpack_from("<I", pkt, 22 + klen + plen)[0]

    r, ks = _BR(kt), []
    while len(ks) < C:
        k, run = r.bits(4), r.bits(8)
        ks += [k] * run
    r = _BR(pl)
    q = np.zeros((C, 16), np.int32)
    for c in range(C):
        for j in range(16):
            m = (r.unary() << ks[c]) | r.bits(ks[c])
            q[c, j] = -m if (m and r.bit()) else m
    return q.reshape(1, C, H // 16 if H != 64 else 4, 4)   # -> (1,320,4,4)