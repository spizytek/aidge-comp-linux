"""Compare the existing Rice packet (LC01) with the Laplace+range coder (LC02).

Usage:
    python compare_codecs.py [latents.bin rice.bin cdf.bin]
Default paths are the files written by locod-cpu:
    /tmp/latents.bin /tmp/compressed_latents.bin /tmp/compressed_latents_cdf.bin
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import packet_codec
import packet_codec_cdf


def main() -> None:
    args = sys.argv[1:]
    if len(args) == 0:
        lat_p, rice_p, cdf_p = (Path("/home/user/Aidge/aidge-comp-linux/FPGA_latents/model3_encoder_tile/latents.bin"),
                                Path("/home/user/Aidge/aidge-comp-linux/FPGA_latents/model3_encoder_tile/compressed_latents.bin"),
                                Path("/home/user/Aidge/aidge-comp-linux/FPGA_latents/model3_encoder_tile/compressed_latents_cdf.bin"))
    elif len(args) == 3:
        lat_p, rice_p, cdf_p = map(Path, args)
    else:
        raise SystemExit(__doc__)

    lat = np.fromfile(lat_p, dtype="<f4")
    rice = rice_p.read_bytes()
    cdf = cdf_p.read_bytes()

    q_ref = np.rint(lat.reshape(320, 16)).astype(np.int32)
    q_rice = packet_codec.unpack_latents(rice).reshape(320, 16)
    q_cdf = packet_codec_cdf.unpack_latents_cdf(cdf).reshape(320, 16)

    # sanity: LC01 shape is already (1,320,4,4) -> flatten to (320,16)
    ok_rice = np.array_equal(q_rice, q_ref)
    ok_cdf = np.array_equal(q_cdf, q_ref)
    same_q = np.array_equal(q_rice, q_cdf)

    print(f"latents: {lat_p} ({lat.size} values, {lat.nbytes} B float32)")
    print(f"LC01 Rice    : {len(rice):5d} B  ({len(rice)*8/4096:.2f} bpp, "
          f"{12288/len(rice):.1f}:1 vs raw)  roundtrip={ok_rice}")
    print(f"LC02 Laplace : {len(cdf):5d} B  ({len(cdf)*8/4096:.2f} bpp, "
          f"{12288/len(cdf):.1f}:1 vs raw)  roundtrip={ok_cdf}")
    save = 100.0 * (len(rice) - len(cdf)) / len(rice) if len(rice) else 0.0
    print(f"LC02 vs LC01 : {len(cdf) - len(rice):+d} B  ({save:+.1f}% smaller)  "
          f"same quantised latents={same_q}")


if __name__ == "__main__":
    main()
