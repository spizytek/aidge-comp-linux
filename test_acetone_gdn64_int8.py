#!/usr/bin/env python3
"""INT8 QDQ workflow + C reference generator for the GDN64 encoder.

Model: Model/int8/gdn64_qdq_noout/g_a_analysis.onnx
  - input : float RGB image [1, 3, 64, 64] in [0, 1]
  - output: float latent [1, 192, 4, 4]
  - 4 spatial 5x5 stride-2 Convs with int8 per-channel weights and uint8
    quantized inputs, float32 outputs (spatial_noout)
  - 3 GDN layers kept entirely in float32 (gamma/beta 1x1 convs + sqrt/div)

Note on Aidge/ACETONE: Aidge loads the QDQ graph (QuantizeLinear /
DequantizeLinear become GenericOperators), but the ACETONE exporter has no
Lowering for Quantize/Dequantize/Round (and compressai's GDN graph), so the
C code is generated directly from the QDQ graph using the exact integer
accumulation / float GDN semantics.  This mirrors lc03/gen_modelA_int8_c.py
for the older ReLU Model A encoder.

Outputs (default under output_acetone_gdn64_int8/):
  export/g_a_gdn64_int8.c
  export/g_a_gdn64_int8.h
  results.json

The script also compiles the generated C as a shared library with gcc and
validates its output against ONNX Runtime on test images, then evaluates the
quantized encoder + paired quantized decoder (PSNR/SSIM) on test tiles.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper
from PIL import Image

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "Model"
DATA_DIR = ROOT / "DataSet"
DEFAULT_ONNX = MODEL_DIR / "int8" / "gdn64_qdq_noout" / "g_a_analysis.onnx"
DEFAULT_DECODER = MODEL_DIR / "int8" / "gdn64_qdq_noout" / "g_s_synthesis.onnx"
DEFAULT_OUTPUT_DIR = ROOT / "output_acetone_gdn64_int8"
INPUT_SHAPE = (1, 3, 64, 64)

try:
    from skimage.metrics import structural_similarity as ssim
except Exception:  # pragma: no cover
    ssim = None


def load_image(path: Path) -> np.ndarray:
    return np.asarray(
        Image.open(path).convert("RGB").resize((64, 64)), np.float32
    ).transpose(2, 0, 1)[None] / 255.0


class GraphParser:
    """Resolve constants and extract mixed int8-conv / float-GDN parameters."""

    def __init__(self, path: Path):
        self.model = onnx.load(str(path))
        self.g = self.model.graph
        self.prod = {o: n for n in self.g.node for o in n.output}
        self.inits = {i.name: numpy_helper.to_array(i) for i in self.g.initializer}
        self.cache: dict[str, np.ndarray] = {}

    def resolve(self, name: str) -> np.ndarray:
        if name in self.cache:
            return self.cache[name]
        if name in self.inits:
            return self.inits[name]
        n = self.prod.get(name)
        if n is None:
            raise KeyError(f"cannot resolve tensor {name}")
        if n.op_type == "Constant":
            t = helper.get_attribute_value(
                next(a for a in n.attribute if a.name == "value")
            )
            val = numpy_helper.to_array(t)
        elif n.op_type == "Cast":
            to = next(a.i for a in n.attribute if a.name == "to")
            val = self.resolve(n.input[0]).astype(helper.tensor_dtype_to_np_dtype(to))
        elif n.op_type == "Identity":
            val = self.resolve(n.input[0])
        elif n.op_type == "Max":
            val = np.maximum(self.resolve(n.input[0]), self.resolve(n.input[1]))
        elif n.op_type == "Pow":
            val = np.power(self.resolve(n.input[0]), self.resolve(n.input[1]))
        elif n.op_type == "Sub":
            val = self.resolve(n.input[0]) - self.resolve(n.input[1])
        elif n.op_type == "Add":
            val = self.resolve(n.input[0]) + self.resolve(n.input[1])
        elif n.op_type == "Mul":
            val = self.resolve(n.input[0]) * self.resolve(n.input[1])
        elif n.op_type == "Div":
            val = self.resolve(n.input[0]) / self.resolve(n.input[1])
        elif n.op_type == "Reshape":
            data = self.resolve(n.input[0])
            shape = tuple(int(v) for v in self.resolve(n.input[1]).reshape(-1))
            val = data.reshape(shape)
        else:
            raise NotImplementedError(f"resolve unsupported op {n.op_type} ({name})")
        self.cache[name] = val
        return val

    def qparams(self, node: onnx.NodeProto):
        s = self.resolve(node.input[1]).astype(np.float64)
        z = self.resolve(node.input[2]) if len(node.input) > 2 else np.array([0])
        return s, z

    def extract(self):
        convs = []
        for n in self.g.node:
            if n.op_type != "Conv":
                continue
            attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
            kernel = list(attrs.get("kernel_shape", []))
            if kernel != [5, 5]:
                continue
            dq_in = self.prod[n.input[0]]
            dq_w = self.prod[n.input[1]]
            dq_b = self.prod[n.input[2]]
            if not (dq_in.op_type == dq_w.op_type == dq_b.op_type == "DequantizeLinear"):
                raise ValueError(f"expected DQ inputs for {n.name}")
            sx, zx = self.qparams(dq_in)
            s_in, zp_in = float(sx.reshape(-1)[0]), int(zx.reshape(-1)[0])
            w = self.resolve(dq_w.input[0]).astype(np.int8)
            ws, wz = self.qparams(dq_w)
            if np.any(wz != 0):
                raise ValueError("nonzero weight zero-point not supported")
            bq = self.resolve(dq_b.input[0]).astype(np.int32)
            bs, bz = self.qparams(dq_b)
            b_scale = bs if bs.ndim > 0 else np.full((w.shape[0],), float(bs.reshape(-1)[0]))
            b_zp = bz if bz.ndim > 0 else np.zeros((w.shape[0],), dtype=np.int64)
            bias = ((bq.astype(np.float64) - b_zp.astype(np.float64)) * b_scale).astype(
                np.float32
            )
            convs.append(
                dict(
                    name=n.name,
                    w=w,
                    ws=ws.reshape(-1).astype(np.float32),
                    bias=bias.reshape(-1).astype(np.float32),
                    in_scale=s_in,
                    in_zp=zp_in,
                    strides=[int(v) for v in attrs.get("strides", [1, 1])],
                    pads=[int(v) for v in attrs.get("pads", [0, 0, 0, 0])],
                )
            )
        if len(convs) != 4:
            raise ValueError(f"expected 4 spatial 5x5 convs, found {len(convs)}")

        gdns = []
        for gid in (1, 3, 5):
            gamma = self.resolve(f"/{gid}/gamma_reparam/Sub_output_0").astype(np.float32)
            beta = self.resolve(f"/{gid}/beta_reparam/Sub_output_0").astype(np.float32)
            gdns.append(dict(gamma=gamma, beta=beta.reshape(-1)))
        if len(gdns) != 3:
            raise ValueError("expected 3 GDN blocks")
        return convs, gdns


def _fmt_int_array(name: str, ctype: str, arr: np.ndarray, per_line: int = 24) -> str:
    flat = np.asarray(arr).reshape(-1)
    out = [f"static const {ctype} {name}[{flat.size}] = {{"]
    for i in range(0, flat.size, per_line):
        out.append("    " + ",".join(str(int(v)) for v in flat[i:i + per_line]) + ",")
    out.append("};")
    return "\n".join(out)


def _ff(v: float) -> str:
    s = f"{float(v):.9g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s + "f"


def _fmt_float_array(name: str, arr: np.ndarray, per_line: int = 6) -> str:
    flat = np.asarray(arr, dtype=np.float32).reshape(-1)
    vals = [_ff(v) for v in flat]
    out = [f"static const float {name}[{len(vals)}] = {{"]
    for i in range(0, len(vals), per_line):
        out.append("    " + ",".join(vals[i:i + per_line]) + ",")
    out.append("};")
    return "\n".join(out)


def generate_c(parser: GraphParser, out_export: Path) -> tuple[Path, Path]:
    convs, gdns = parser.extract()
    out_export.mkdir(parents=True, exist_ok=True)

    h = out_export / "g_a_gdn64_int8.h"
    h.write_text(
        """#ifndef G_A_GDN64_INT8_H
#define G_A_GDN64_INT8_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* GDN64 g_a: float RGB image [1,3,64,64] in [0,1] -> float latent [1,192,4,4] */
void g_a_gdn64_forward(const float *image, float *latent_y);
void g_a_gdn64_forward_profiled(const float *image, float *latent_y, double *t_stage);
void gdn64_cpu_quant_in(const float *image, uint8_t *q0);
void gdn64_cpu_conv0(const uint8_t *q0, float *f0);
void gdn64_cpu_gdn(int stage, float *f);
void gdn64_cpu_quant(int stage, const float *f, uint8_t *q);
void gdn64_cpu_conv6(const uint8_t *q3, float *latent_y);
#ifdef __cplusplus
}
#endif
#endif
"""
    )

    c = []
    c.append("/* Auto-generated by test_acetone_gdn64_int8.py from Model/int8/gdn64_qdq_noout/g_a_analysis.onnx */")
    c.append('#include "g_a_gdn64_int8.h"')
    c.append("#include <stdint.h>")
    c.append("#include <stddef.h>")
    c.append("#include <math.h>")
    c.append("#ifndef LOCOD_FPGA")
    c.append("#include <time.h>")
    c.append("#endif")
    c.append("")
    for i, L in enumerate(convs):
        w = L["w"]  # [Cout, Cin, 5, 5]
        c.append(
            f"\n/* ---- spatial conv {i}: W {tuple(w.shape)} stride {L['strides'][0]} "
            f"in_scale {L['in_scale']:.9g} zp_in {L['in_zp']} (float output) ---- */"
        )
        c.append(_fmt_int_array(f"L{i}_W", "int8_t", w))
        c.append(_fmt_float_array(f"L{i}_WS", L["ws"]))
        c.append(_fmt_float_array(f"L{i}_B", L["bias"]))
        c.append(f"#define L{i}_CIN {w.shape[1]}")
        c.append(f"#define L{i}_COUT {w.shape[0]}")
        c.append(f"#define L{i}_K 5")
        c.append(f"#define L{i}_STRIDE {L['strides'][0]}")
        c.append(f"#define L{i}_PAD {L['pads'][0]}")
        c.append(f"#define L{i}_IN_SCALE {_ff(L['in_scale'])}")
        c.append(f"#define L{i}_ZPIN {L['in_zp']}")
    for i, G in enumerate(gdns):
        gamma = G["gamma"]  # [C, C] where norm[c] = beta[c] + sum_k gamma[c,k] * x[k]^2
        c.append(f"\n/* ---- GDN {i}: C={gamma.shape[0]} (float32) ---- */")
        c.append(_fmt_float_array(f"GDN{i}_GAMMA", gamma))
        c.append(_fmt_float_array(f"GDN{i}_BETA", G["beta"]))
        c.append(f"#define GDN{i}_C {gamma.shape[0]}")

    c.append(
        r'''

/* Round half to even (matches ONNX QuantizeLinear / numpy.rint). */
static inline int32_t round_half_even_f32(float x) {
    int32_t i = (int32_t)x;
    float d = x - (float)i;
    if (d > 0.5f) return i + 1;
    if (d < -0.5f) return i - 1;
    if (d == 0.5f) return (i & 1) ? i + 1 : i;
    if (d == -0.5f) return (i & 1) ? i - 1 : i;
    return i;
}

static inline uint8_t quant_u8(float x, float scale, int32_t zp) {
    int q = (int)round_half_even_f32(x / scale + (float)zp);
    if (q < 0) q = 0;
    if (q > 255) q = 255;
    return (uint8_t)q;
}

static void quantize_tensor(const float *x, uint8_t *q, size_t n,
                            float scale, int32_t zp) {
    for (size_t i = 0; i < n; ++i) q[i] = quant_u8(x[i], scale, zp);
}

/* Tiled spatial 5x5 stride-2 conv: uint8 input -> float32 output.
   int8 per-channel weights, exact int32 accumulation, float dequant output.
   Tiling over output channels and 8x8 output pixels reuses 5x5 weights
   across the tile and keeps input rows hot in L1 cache. */
#define GDN_SP_TILE_H 8
#define GDN_SP_TILE_W 8
static void conv_spatial_i8_to_f32(
    const uint8_t * restrict x, float * restrict y,
    int cin, int hin, int win, int cout, int stride, int pad,
    float in_scale, int32_t zp_in,
    const int8_t * restrict w, const float * restrict ws,
    const float * restrict bias) {
    const int k = 5;
    const int hout = (hin + 2 * pad - k) / stride + 1;
    const int wout = (win + 2 * pad - k) / stride + 1;
    const size_t hw_in = (size_t)hin * win;
    const size_t hw_out = (size_t)hout * wout;
    int32_t acc[GDN_SP_TILE_H * GDN_SP_TILE_W];

    for (int co = 0; co < cout; ++co) {
        const float comb = in_scale * ws[co];
        const float b = bias[co];
        const int8_t *wco = w + (size_t)co * cin * k * k;
        for (int oh0 = 0; oh0 < hout; oh0 += GDN_SP_TILE_H) {
            const int th_n = (oh0 + GDN_SP_TILE_H <= hout)
                                 ? GDN_SP_TILE_H : (hout - oh0);
            for (int ow0 = 0; ow0 < wout; ow0 += GDN_SP_TILE_W) {
                const int tw_n = (ow0 + GDN_SP_TILE_W <= wout)
                                     ? GDN_SP_TILE_W : (wout - ow0);
                const int npix = th_n * tw_n;
                for (int i = 0; i < npix; ++i) acc[i] = 0;

                for (int ci = 0; ci < cin; ++ci) {
                    const uint8_t *xp = x + (size_t)ci * hw_in;
                    const int8_t *wk = wco + (size_t)ci * k * k;
                    for (int kh = 0; kh < k; ++kh) {
                        for (int kw = 0; kw < k; ++kw) {
                            const int32_t wt = (int32_t)wk[kh * k + kw];
                            if (wt == 0) continue;
                            for (int th = 0; th < th_n; ++th) {
                                const int ih = (oh0 + th) * stride - pad + kh;
                                if (ih < 0 || ih >= hin) continue;
                                const uint8_t *xr = xp + (size_t)ih * win;
                                int32_t *arow = acc + th * tw_n;
                                for (int tw = 0; tw < tw_n; ++tw) {
                                    const int iw = (ow0 + tw) * stride - pad + kw;
                                    if (iw < 0 || iw >= win) continue;
                                    const int32_t xv = (int32_t)xr[iw] - zp_in;
                                    arow[tw] += xv * wt;
                                }
                            }
                        }
                    }
                }
                for (int th = 0; th < th_n; ++th) {
                    float *orow = y + (size_t)co * hw_out +
                                  (size_t)(oh0 + th) * wout + ow0;
                    const int32_t *arow = acc + th * tw_n;
                    for (int tw = 0; tw < tw_n; ++tw)
                        orow[tw] = (float)arow[tw] * comb + b;
                }
            }
        }
    }
}
#undef GDN_SP_TILE_H
#undef GDN_SP_TILE_W

/* Tiled GDN in float32 (in-place safe):
     y[c] = x[c] / sqrt(beta[c] + sum_k gamma[c,k] * x[k]^2)
   Processing a tile of 64 spatial positions at once reuses each gamma scalar
   across 64 pixels and keeps the gamma matrix streaming from memory. */
#define GDN_PIX_TILE 64
static void gdn_float(float * restrict x, int c, int h, int w,
                      const float * restrict gamma,
                      const float * restrict beta) {
    const size_t hw = (size_t)h * w;
    static float norms[256 * GDN_PIX_TILE];
    if (c > 256) return;
    for (size_t p0 = 0; p0 < hw; p0 += GDN_PIX_TILE) {
        const int np = (int)((hw - p0 < GDN_PIX_TILE) ? (hw - p0) : GDN_PIX_TILE);
        for (int co = 0; co < c; ++co) {
            float *nc = norms + (size_t)co * np;
            const float bc = beta[co];
            for (int p = 0; p < np; ++p) nc[p] = bc;
        }
        for (int co = 0; co < c; ++co) {
            const float *gr = gamma + (size_t)co * c;
            float *nc = norms + (size_t)co * np;
            for (int ci = 0; ci < c; ++ci) {
                const float g = gr[ci];
                if (g == 0.0f) continue;
                const float *xi = x + (size_t)ci * hw + p0;
                for (int p = 0; p < np; ++p) {
                    const float v = xi[p];
                    nc[p] += g * v * v;
                }
            }
        }
        for (int co = 0; co < c; ++co) {
            float *xc = x + (size_t)co * hw + p0;
            const float *nc = norms + (size_t)co * np;
            for (int p = 0; p < np; ++p)
                xc[p] = xc[p] / sqrtf(nc[p]);
        }
    }
}
#undef GDN_PIX_TILE

static double gdn_now_s(void) {
#ifdef LOCOD_FPGA
    return 0.0;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
#endif
}

#define GDN_STAGE(IDX, CALL) do { \
    const double _t0 = gdn_now_s(); \
    CALL; \
    if (t_stage) t_stage[IDX] = gdn_now_s() - _t0; \
} while (0)

static void gdn64_pipeline(const float *image, float *latent_y, double *t_stage) {
    static uint8_t q0[3 * 64 * 64];
    static float f0[128 * 32 * 32];
    static uint8_t q1[128 * 32 * 32];
    static float f1[128 * 16 * 16];
    static uint8_t q2[128 * 16 * 16];
    static float f2[128 * 8 * 8];
    static uint8_t q3[128 * 8 * 8];

    GDN_STAGE(0, quantize_tensor(image, q0, (size_t)(3 * 64 * 64),
                                 L0_IN_SCALE, L0_ZPIN));
    GDN_STAGE(1, conv_spatial_i8_to_f32(q0, f0, L0_CIN, 64, 64, L0_COUT,
                                 L0_STRIDE, L0_PAD, L0_IN_SCALE, L0_ZPIN,
                                 L0_W, L0_WS, L0_B));
    GDN_STAGE(2, gdn_float(f0, GDN0_C, 32, 32, GDN0_GAMMA, GDN0_BETA));
    GDN_STAGE(3, quantize_tensor(f0, q1, (size_t)(128 * 32 * 32),
                                 L1_IN_SCALE, L1_ZPIN));
    GDN_STAGE(4, conv_spatial_i8_to_f32(q1, f1, L1_CIN, 32, 32, L1_COUT,
                                 L1_STRIDE, L1_PAD, L1_IN_SCALE, L1_ZPIN,
                                 L1_W, L1_WS, L1_B));
    GDN_STAGE(5, gdn_float(f1, GDN1_C, 16, 16, GDN1_GAMMA, GDN1_BETA));
    GDN_STAGE(6, quantize_tensor(f1, q2, (size_t)(128 * 16 * 16),
                                 L2_IN_SCALE, L2_ZPIN));
    GDN_STAGE(7, conv_spatial_i8_to_f32(q2, f2, L2_CIN, 16, 16, L2_COUT,
                                 L2_STRIDE, L2_PAD, L2_IN_SCALE, L2_ZPIN,
                                 L2_W, L2_WS, L2_B));
    GDN_STAGE(8, gdn_float(f2, GDN2_C, 8, 8, GDN2_GAMMA, GDN2_BETA));
    GDN_STAGE(9, quantize_tensor(f2, q3, (size_t)(128 * 8 * 8),
                                 L3_IN_SCALE, L3_ZPIN));
    GDN_STAGE(10, conv_spatial_i8_to_f32(q3, latent_y, L3_CIN, 8, 8,
                                 L3_COUT, L3_STRIDE, L3_PAD, L3_IN_SCALE,
                                 L3_ZPIN, L3_W, L3_WS, L3_B));
}
#undef GDN_STAGE

void g_a_gdn64_forward(const float *image, float *latent_y) {
    gdn64_pipeline(image, latent_y, NULL);
}

void g_a_gdn64_forward_profiled(const float *image, float *latent_y,
                                double *t_stage) {
    gdn64_pipeline(image, latent_y, t_stage);
}

void gdn64_cpu_quant_in(const float *image, uint8_t *q0) {
    quantize_tensor(image, q0, (size_t)(3 * 64 * 64), L0_IN_SCALE, L0_ZPIN);
}

void gdn64_cpu_conv0(const uint8_t *q0, float *f0) {
    conv_spatial_i8_to_f32(q0, f0, L0_CIN, 64, 64, L0_COUT, L0_STRIDE, L0_PAD,
                           L0_IN_SCALE, L0_ZPIN, L0_W, L0_WS, L0_B);
}

void gdn64_cpu_gdn(int stage, float *f) {
    if (stage == 0) gdn_float(f, GDN0_C, 32, 32, GDN0_GAMMA, GDN0_BETA);
    else if (stage == 1) gdn_float(f, GDN1_C, 16, 16, GDN1_GAMMA, GDN1_BETA);
    else if (stage == 2) gdn_float(f, GDN2_C, 8, 8, GDN2_GAMMA, GDN2_BETA);
}

void gdn64_cpu_quant(int stage, const float *f, uint8_t *q) {
    if (stage == 1) quantize_tensor(f, q, (size_t)(128 * 32 * 32), L1_IN_SCALE, L1_ZPIN);
    else if (stage == 2) quantize_tensor(f, q, (size_t)(128 * 16 * 16), L2_IN_SCALE, L2_ZPIN);
    else if (stage == 3) quantize_tensor(f, q, (size_t)(128 * 8 * 8), L3_IN_SCALE, L3_ZPIN);
}

void gdn64_cpu_conv6(const uint8_t *q3, float *latent_y) {
    conv_spatial_i8_to_f32(q3, latent_y, L3_CIN, 8, 8, L3_COUT, L3_STRIDE,
                           L3_PAD, L3_IN_SCALE, L3_ZPIN, L3_W, L3_WS, L3_B);
}
'''
    )
    cpath = out_export / "g_a_gdn64_int8.c"
    cpath.write_text("\n".join(c) + "\n")
    return cpath, h


def evaluate(enc_path: Path, dec_path: Path, files: list[Path]) -> dict:
    import onnxruntime as ort

    enc = ort.InferenceSession(str(enc_path), providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(str(dec_path), providers=["CPUExecutionProvider"])
    iname = enc.get_inputs()[0].name
    dname = dec.get_inputs()[0].name
    psnrs, ssims = [], []
    for f in files:
        x = load_image(f)
        y = enc.run(None, {iname: x})[0]
        img = np.clip(dec.run(None, {dname: y.astype(np.float32)})[0][0], 0, 1)
        mse = float(np.mean((x[0] - img) ** 2))
        psnrs.append(float("inf") if mse == 0 else 10.0 * np.log10(1.0 / mse))
        if ssim is not None:
            ssims.append(
                float(
                    ssim(
                        x[0].transpose(1, 2, 0),
                        img.transpose(1, 2, 0),
                        channel_axis=2,
                        data_range=1.0,
                    )
                )
            )
    return {
        "n": len(files),
        "psnr": float(np.mean(psnrs)),
        "ssim": float(np.mean(ssims)) if ssims else None,
    }


def build_and_validate_c(
    cpath: Path, hpath: Path, onnx_path: Path, files: list[Path], out_dir: Path
) -> dict:
    import onnxruntime as ort

    so_path = out_dir / "lib_g_a_gdn64_int8.so"
    cmd = ["gcc", "-O2", "-shared", "-fPIC", "-I", str(cpath.parent),
           str(cpath), "-o", str(so_path), "-lm"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stdout + r.stderr)
        raise RuntimeError("gcc failed on generated C")
    lib = ctypes.CDLL(str(so_path))
    fn = lib.g_a_gdn64_forward
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = None

    enc = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    iname = enc.get_inputs()[0].name
    errs, rels = [], []
    n_check = min(5, len(files))
    for f in files[:n_check]:
        x = np.ascontiguousarray(load_image(f), dtype=np.float32)
        ref = enc.run(None, {iname: x})[0].reshape(-1).astype(np.float32)
        out = np.zeros(192 * 4 * 4, dtype=np.float32)
        fn(x.ctypes.data_as(ctypes.c_void_p),
           out.ctypes.data_as(ctypes.c_void_p))
        d = np.abs(out - ref)
        errs.append(float(d.max()))
        rels.append(float(d.max() / max(float(np.abs(ref).max()), 1e-12)))
    max_rel = float(max(rels))
    return {
        "c_file": str(cpath),
        "h_file": str(hpath),
        "shared_lib": str(so_path),
        "checked_images": n_check,
        "max_abs_error": float(max(errs)),
        "max_rel_error": max_rel,
        "allclose_rel_1e-2": bool(max_rel <= 1e-2),
    }


def main() -> None:
    import sys

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    ap.add_argument("--decoder", type=Path, default=DEFAULT_DECODER)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    ap.add_argument("--images", type=int, default=20)
    args = ap.parse_args()

    onnx_path = args.onnx.resolve()
    decoder_path = args.decoder.resolve()
    out_dir = args.output_dir.resolve()
    export_dir = out_dir / "export"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Workspace : {ROOT}")
    print(f"Model     : {onnx_path}")
    print(f"Decoder   : {decoder_path}")
    print(f"Output    : {out_dir}")

    test_files = sorted((DATA_DIR / "test").glob("*.png"))[: args.images]
    if not test_files:
        raise FileNotFoundError(f"No test PNGs under {DATA_DIR / 'test'}")

    print("[1/4] Loading QDQ model (ONNX + optional Aidge check)...")
    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)
    print(f"      ONNX nodes: {len(model.graph.node)}")
    try:
        import aidge_backend_cpu, aidge_core, aidge_onnx  # noqa: F401

        gm = aidge_onnx.load_onnx(str(onnx_path))
        n_generic = sum(
            1 for n in gm.get_nodes() if "Generic" in type(n).__name__ or "Generic" in str(type(n))
        )
        print(f"      Aidge load check OK ({len(gm.get_nodes())} nodes; QDQ ops are GenericOperator)")
    except Exception as e:
        print(f"      Aidge load check skipped: {e}")

    print("[2/4] Generating mixed int8-spatial / float-GDN C reference...")
    parser = GraphParser(onnx_path)
    convs, gdns = parser.extract()
    cpath, hpath = generate_c(parser, export_dir)
    print(f"      wrote {cpath} and {hpath}")
    print(f"      spatial layers: {[tuple(c['w'].shape) for c in convs]}")
    print(f"      GDN gamma shapes: {[tuple(g['gamma'].shape) for g in gdns]}")

    print("[3/4] Compiling and validating C against ONNX Runtime...")
    cinfo = build_and_validate_c(cpath, hpath, onnx_path, test_files, out_dir)
    print(
        f"      checked {cinfo['checked_images']} images: "
        f"max_abs={cinfo['max_abs_error']:.3e} max_rel={cinfo['max_rel_error']:.3e}"
    )

    print("[4/4] Evaluating QDQ encoder + decoder on test tiles...")
    metrics = evaluate(onnx_path, decoder_path, test_files)
    if metrics["ssim"] is not None:
        print(
            f"      GDN64 INT8 QDQ: PSNR {metrics['psnr']:.3f} dB "
            f"SSIM {metrics['ssim']:.4f}"
        )
    else:
        print(f"      GDN64 INT8 QDQ: PSNR {metrics['psnr']:.3f} dB")

    results = {
        "model": str(onnx_path),
        "decoder": str(decoder_path),
        "images": [str(p) for p in test_files],
        "c_generation": cinfo,
        "metrics": metrics,
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    if not cinfo["allclose_rel_1e-2"]:
        raise SystemExit("C reference differs from ONNX Runtime beyond tolerance")
    print("Success: generated C reference matches ONNX Runtime QDQ encoder.")


if __name__ == "__main__":
    main()
