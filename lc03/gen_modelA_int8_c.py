#!/usr/bin/env python3
"""Generate a pure-INT8 C implementation of model A's encoder g_a.

Reads Model/int8/A/g_a_analysis.onnx (QDQ) and emits:
    lc03/modelA_int8_c/g_a_int8.c
    lc03/modelA_int8_c/g_a_int8.h

The generated C follows model A's exact quantisation parameters:
  - int8 per-channel weights (symmetric, zero point 0)
  - int32 biases
  - uint8 activations with their scales/zero points (g_a 7-bit range)
  - int32 accumulation: sum((qx - zp_in) * qw) + bias
  - requantisation per output channel: round_half_even(acc * mul[c]) + zp_out
  - ReLU as q = max(q, zp_out)
No existing files are modified.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ONNX = ROOT / "Model" / "int8" / "A" / "g_a_analysis.onnx"
DEFAULT_OUT = ROOT / "lc03" / "modelA_int8_c"


class GraphParser:
    def __init__(self, path: Path):
        self.model = onnx.load(str(path))
        self.g = self.model.graph
        self.prod = {o: n for n in self.g.node for o in n.output}
        self.const = {}
        for n in self.g.node:
            if n.op_type == "Constant":
                t = helper.get_attribute_value(next(a for a in n.attribute if a.name == "value"))
                self.const[n.output[0]] = numpy_helper.to_array(t)

    def resolve(self, name):
        if name in self.const:
            return self.const[name]
        n = self.prod.get(name)
        if n is None:
            raise KeyError(name)
        if n.op_type == "ConstantOfShape":
            shape = tuple(int(v) for v in np.asarray(self.resolve(n.input[0])).reshape(-1))
            vs = [a for a in n.attribute if a.name == "value"]
            if vs:
                tv = numpy_helper.to_array(helper.get_attribute_value(vs[0]))
                return np.full(shape, tv.reshape(-1)[0], dtype=tv.dtype)
            return np.zeros(shape, dtype=np.float32)
        if n.op_type == "Cast":
            to = next(a.i for a in n.attribute if a.name == "to")
            return self.resolve(n.input[0]).astype(helper.tensor_dtype_to_np_dtype(to))
        raise KeyError(n.op_type)

    def qparams(self, node):
        s = self.resolve(node.input[1]).astype(np.float64)
        z = self.resolve(node.input[2]) if len(node.input) > 2 else np.array([0])
        return s, z

    def extract(self):
        convs = [n for n in self.g.node if n.op_type == "Conv"]
        layers = []
        for c in convs:
            attrs = {a.name: helper.get_attribute_value(a) for a in c.attribute}
            dq_in = self.prod[c.input[0]]
            dw = self.prod[c.input[1]]
            db = self.prod[c.input[2]]
            sx, zx = self.qparams(dq_in)
            w_raw = self.resolve(dw.input[0]).astype(np.int8)
            ws, wz = self.qparams(dw)
            b_raw = self.resolve(db.input[0]).astype(np.int32)
            bs, bz = self.qparams(db)
            if np.any(wz != 0) or np.any(bz != 0):
                raise ValueError("non-zero weight/bias zero point not supported")
            qout = next(n for n in self.g.node if n.input and n.input[0] == c.output[0])
            if qout.op_type != "QuantizeLinear":
                raise ValueError("expected QuantizeLinear after Conv")
            so, zo = self.qparams(qout)
            s_in = float(sx.reshape(-1)[0]); zp_in = int(zx.reshape(-1)[0])
            s_out = float(so.reshape(-1)[0]); zp_out = int(zo.reshape(-1)[0])
            # check bias scale consistency (not needed for computation, just sanity)
            exp_bs = s_in * ws.reshape(-1)
            if not np.allclose(bs.reshape(-1), exp_bs, rtol=1e-4, atol=1e-12):
                raise ValueError(f"bias scale mismatch layer {len(layers)}")
            # ReLU detection + verify Q params after ReLU are identical
            relu = False
            cast = next(n for n in self.g.node if n.op_type == "Cast" and n.input[0] == qout.output[0])
            dq2 = next(n for n in self.g.node if n.op_type == "DequantizeLinear" and n.input[0] == cast.output[0])
            cons = [n for n in self.g.node if dq2.output[0] in n.input]
            if cons and cons[0].op_type == "Relu":
                relu = True
                q2 = next(n for n in self.g.node if n.op_type == "QuantizeLinear" and n.input[0] == cons[0].output[0])
                s2, z2 = self.qparams(q2)
                if float(s2.reshape(-1)[0]) != s_out or int(z2.reshape(-1)[0]) != zp_out:
                    raise ValueError("ReLU changes quantisation params (unexpected)")
            layers.append({
                "w": w_raw, "b": b_raw, "ws": ws.reshape(-1).astype(np.float32),
                "s_in": s_in, "zp_in": zp_in, "s_out": s_out, "zp_out": zp_out,
                "relu": relu, "strides": attrs.get("strides", [1, 1]),
                "pads": attrs.get("pads", [0, 0, 0, 0]),
                "kernel": attrs.get("kernel_shape", list(w_raw.shape[2:])),
            })
        # graph input is float; its Q node consumes the graph input
        q_in = next(n for n in self.g.node if n.op_type == "QuantizeLinear" and n.input[0] == self.g.input[0].name)
        sx, zx = self.qparams(q_in)
        return layers, float(sx.reshape(-1)[0]), int(zx.reshape(-1)[0])


def _fmt_int_array(name, ctype, arr, per_line=24):
    flat = np.asarray(arr).reshape(-1)
    out = [f"static const {ctype} {name}[{flat.size}] = {{"]
    for i in range(0, flat.size, per_line):
        out.append("    " + ",".join(str(int(v)) for v in flat[i:i + per_line]) + ",")
    out.append("};")
    return "\n".join(out)


def _fmt_float_array(name, arr, per_line=6):
    flat = np.asarray(arr, dtype=np.float32).reshape(-1)
    out = [f"static const float {name}[{flat.size}] = {{"]
    for i in range(0, flat.size, per_line):
        out.append("    " + ",".join(f"{float(v):.9g}f" for v in flat[i:i + per_line]) + ",")
    out.append("};")
    return "\n".join(out)


def generate(onnx_path: Path, out_dir: Path):
    p = GraphParser(onnx_path)
    layers, s_in0, zp_in0 = p.extract()
    out_dir.mkdir(parents=True, exist_ok=True)

    h = out_dir / "g_a_int8.h"
    h.write_text('''#ifndef G_A_INT8_H
#define G_A_INT8_H
#ifdef __cplusplus
extern "C" {
#endif
/* Model A g_a: float RGB image [1,3,128,128] in [0,1] -> float latent [1,192,8,8] */
void g_a_forward(const float *image, float *latent_y);
#ifdef __cplusplus
}
#endif
#endif
''')

    c = []
    c.append("/* Auto-generated by lc03/gen_modelA_int8_c.py from Model/int8/A/g_a_analysis.onnx */")
    c.append('#include "g_a_int8.h"')
    c.append("#include <stdint.h>")
    c.append("#include <stddef.h>")
    c.append("#include <math.h>")
    c.append("")
    # dimensions
    c.append(f"#define IN_SCALE {s_in0:.9g}f")
    c.append(f"#define IN_ZP {zp_in0}")
    # layer params
    for i, L in enumerate(layers):
        w = L["w"]; b = L["b"]
        c.append(f"\n/* ---- layer {i}: W {tuple(w.shape)}, in scale {L['s_in']:.9g}, zp_in {L['zp_in']}, out scale {L['s_out']:.9g}, zp_out {L['zp_out']}, relu {L['relu']} ---- */")
        c.append(_fmt_int_array(f"L{i}_W", "int8_t", w))
        c.append(_fmt_int_array(f"L{i}_B", "int32_t", b))
        c.append(_fmt_float_array(f"L{i}_MUL", (L["s_in"] * L["ws"] / L["s_out"]).astype(np.float32)))
        c.append(f"#define L{i}_CIN {w.shape[1]}")
        c.append(f"#define L{i}_COUT {w.shape[0]}")
        c.append(f"#define L{i}_K {w.shape[2]}")
        c.append(f"#define L{i}_STRIDE {int(L['strides'][0])}")
        c.append(f"#define L{i}_PAD {int(L['pads'][0])}")
        c.append(f"#define L{i}_ZPIN {L['zp_in']}")
        c.append(f"#define L{i}_ZPOUT {L['zp_out']}")
        c.append(f"#define L{i}_RELU {1 if L['relu'] else 0}")
        c.append(f"#define L{i}_SOUT {L['s_out']:.9g}f")
    c.append("")

    c.append('''
/* Round half to even without calling nearbyintf (Bambu has no FU for it). */
static inline int32_t round_half_even_f32(float x) {
    int32_t i = (int32_t)x;          /* truncate toward zero */
    float d = x - (float)i;
    if (d > 0.5f) return i + 1;
    if (d < -0.5f) return i - 1;
    if (d == 0.5f) return (i & 1) ? i + 1 : i;
    if (d == -0.5f) return (i & 1) ? i - 1 : i;
    return i;
}

static inline uint8_t requant_u8(float v, int zp_out, int relu) {
    int q = (int)round_half_even_f32(v); /* like QuantizeLinear/np.rint */
    if (q < 0) q = 0;
    if (q > 255) q = 255;
    if (relu && q < zp_out) q = zp_out;
    return (uint8_t)q;
}

static void conv_int8(const uint8_t *x, uint8_t *y,
                      int cin, int hin, int win, int cout, int k, int stride, int pad,
                      int zp_in, int zp_out, int relu,
                      const int8_t *w, const int32_t *b, const float *mul) {
    int hout = (hin + 2 * pad - k) / stride + 1;
    int wout = (win + 2 * pad - k) / stride + 1;
    for (int co = 0; co < cout; ++co) {
        const int8_t *wk = w + (size_t)co * cin * k * k;
        for (int oh = 0; oh < hout; ++oh) {
            for (int ow = 0; ow < wout; ++ow) {
                int32_t acc = b[co];
                for (int ci = 0; ci < cin; ++ci) {
                    const uint8_t *xp = x + (size_t)ci * hin * win;
                    const int8_t *kp = wk + (size_t)ci * k * k;
                    for (int kh = 0; kh < k; ++kh) {
                        int ih = oh * stride - pad + kh;
                        if (ih < 0 || ih >= hin) continue;
                        for (int kw = 0; kw < k; ++kw) {
                            int iw = ow * stride - pad + kw;
                            if (iw < 0 || iw >= win) continue;
                            int32_t xv = (int32_t)xp[ih * win + iw] - zp_in;
                            acc += xv * (int32_t)kp[kh * k + kw];
                        }
                    }
                }
                float val = (float)acc * mul[co] + (float)zp_out;
                y[((size_t)co * hout + oh) * wout + ow] = requant_u8(val, zp_out, relu);
            }
        }
    }
}

void g_a_forward(const float *image, float *latent_y) {
    static uint8_t a0[3 * 128 * 128];
    static uint8_t a1[128 * 64 * 64];
    static uint8_t a2[128 * 32 * 32];
    static uint8_t a3[128 * 16 * 16];
    static uint8_t a4[192 * 8 * 8];

    for (size_t i = 0; i < (size_t)(3 * 128 * 128); ++i) {
        float v = image[i] / IN_SCALE + (float)IN_ZP;
        int q = (int)round_half_even_f32(v);
        if (q < 0) q = 0;
        if (q > 255) q = 255;
        a0[i] = (uint8_t)q;
    }

    conv_int8(a0, a1, L0_CIN, 128, 128, L0_COUT, L0_K, L0_STRIDE, L0_PAD, L0_ZPIN, L0_ZPOUT, L0_RELU, L0_W, L0_B, L0_MUL);
    conv_int8(a1, a2, L1_CIN, 64, 64, L1_COUT, L1_K, L1_STRIDE, L1_PAD, L1_ZPIN, L1_ZPOUT, L1_RELU, L1_W, L1_B, L1_MUL);
    conv_int8(a2, a3, L2_CIN, 32, 32, L2_COUT, L2_K, L2_STRIDE, L2_PAD, L2_ZPIN, L2_ZPOUT, L2_RELU, L2_W, L2_B, L2_MUL);
    conv_int8(a3, a4, L3_CIN, 16, 16, L3_COUT, L3_K, L3_STRIDE, L3_PAD, L3_ZPIN, L3_ZPOUT, L3_RELU, L3_W, L3_B, L3_MUL);

    for (size_t i = 0; i < (size_t)(192 * 8 * 8); ++i) {
        latent_y[i] = ((float)a4[i] - (float)L3_ZPOUT) * L3_SOUT;
    }
}
''')
    cpath = out_dir / "g_a_int8.c"
    cpath.write_text("\n".join(c) + "\n")
    return cpath, h


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default=str(DEFAULT_ONNX))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args()
    cpath, hpath = generate(Path(a.onnx), Path(a.out))
    print("wrote", cpath, hpath)
