#!/usr/bin/env python3
"""Int16 quantisation workflow for the Ballé factorized encoder.

Reproducible software/hardware workflow for the Aidge in Space competition:

  1. prepare a static-shape fp32 ONNX encoder (same as test_acetone /
     test_acetone_fp16) and constant-fold the gamma/beta reparam branches;
  2. quantise all 7 Conv layers to int16 operands (ORT static QDQ, percentile
     calibration on DataSet/train), keeping float32 Conv outputs and float32
     GDN Pow/Sqrt/Div/Mul  ->  encoder_allconv16_noout.onnx;
  3. evaluate PSNR/SSIM and LC02 packet sizes on DataSet/test;
  4. extract int16 weights, per-channel weight scales, dequantised biases and
     activation scale/zero-points and generate the hardware headers
     `params_int16.h` and `io.h` for locod_test_encoder_modelInt16/.

Note on the toolchain: Aidge/ACETONE are used for the model/operator export
path (see test_acetone.py / test_acetone_fp16.py).  Aidge's PTQ (`aidge_quantization`)
cannot quantise this Ballé graph directly: it has no strategy for `Sqrt`/`Div`
(and `Pow` in the original graph), so the int16 calibration below uses ONNX
Runtime static QDQ.  The extracted scales are plain per-tensor/per-channel
integers/floats consumed by the Aidge/LoCod int16 kernel.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
from PIL import Image
from skimage.metrics import structural_similarity as ssim
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "Model"
DATA_DIR = ROOT / "DataSet"
INPUT_SHAPE = (1, 3, 64, 64)
sys.path.insert(0, str(ROOT / "Ground_station"))
import packet_codec_cdf  # noqa: E402

ort.set_default_logger_severity(3)


def load_image(path: Path) -> np.ndarray:
    return np.asarray(
        Image.open(path).convert("RGB").resize((64, 64)), np.float32
    ).transpose(2, 0, 1)[None] / 255.0


class Reader(CalibrationDataReader):
    def __init__(self, files: list[Path], input_name: str):
        self.files = iter(files)
        self.input_name = input_name

    def get_next(self):
        try:
            f = next(self.files)
        except StopIteration:
            return None
        return {self.input_name: load_image(f)}


# --------------------------------------------------------------------------- #
# 1. static shape + constant folding
# --------------------------------------------------------------------------- #
def prepare_static_encoder(out_dir: Path) -> Path:
    from test_acetone import prepare_encoder_model
    work = out_dir / "model"
    unfolded = prepare_encoder_model(
        MODEL_DIR / "bmshj2018_factorized_encoder.onnx", INPUT_SHAPE, work
    )
    folded = work / "encoder_static_folded.onnx"
    fold_constants(unfolded, folded)
    return folded


def fold_constants(src: Path, dst: Path) -> None:
    """Evaluate all reparam branches that depend only on initializers."""
    m = onnx.load(str(src))
    g = m.graph
    init_names = {i.name for i in g.initializer}
    const_names = set(init_names)
    const_nodes = []
    for node in g.node:
        if node.op_type == "Constant":
            const_nodes.append(node)
            const_names.add(node.output[0])
            continue
        ins = [x for x in node.input if x]
        if ins and all(x in const_names for x in ins):
            const_nodes.append(node)
            const_names.add(node.output[0])
    if const_nodes:
        wanted = [n.output[0] for n in const_nodes]
        aug = onnx.ModelProto()
        aug.CopyFrom(m)
        existing = {o.name for o in aug.graph.output}
        for name in wanted:
            if name not in existing:
                aug.graph.output.append(helper.make_empty_tensor_value_info(name))
        try:
            aug = onnx.shape_inference.infer_shapes(aug)
        except Exception:
            pass
        sess = ort.InferenceSession(aug.SerializeToString(),
                                    providers=["CPUExecutionProvider"])
        iname = sess.get_inputs()[0].name
        vals = sess.run(wanted, {iname: np.zeros(INPUT_SHAPE, np.float32)})
        const_vals = dict(zip(wanted, vals))
        remove = {(n.op_type, n.name) for n in const_nodes}
        kept = [n for n in g.node if (n.op_type, n.name) not in remove]
        used = {x for n in kept for x in n.input if x}
        used.update(o.name for o in g.output)
        del g.node[:]
        g.node.extend(kept)
        for name in wanted:
            if name in used:
                g.initializer.append(
                    numpy_helper.from_array(np.asarray(const_vals[name], np.float32), name)
                )
        keep_init = [i for i in g.initializer if i.name in used]
        del g.initializer[:]
        g.initializer.extend(keep_init)
    onnx.checker.check_model(m)
    onnx.save(m, str(dst))


# --------------------------------------------------------------------------- #
# 2. int16 QDQ quantisation (spatial + GDN convs, float outputs)
# --------------------------------------------------------------------------- #
def bypass_conv_output_qdq(src: Path, dst: Path) -> None:
    m = onnx.load(str(src))
    g = m.graph
    orig = list(g.node)
    prod = {o: n for n in orig for o in n.output}
    bypass, remove = {}, set()
    for q in orig:
        if q.op_type != "QuantizeLinear":
            continue
        x = q.input[0]
        if x not in prod or prod[x].op_type != "Conv":
            continue
        for dq in orig:
            if dq.op_type == "DequantizeLinear" and dq.input[0] == q.output[0]:
                bypass[dq.output[0]] = x
                remove.add(("QuantizeLinear", q.name))
                remove.add(("DequantizeLinear", dq.name))
    kept = []
    for n in orig:
        if (n.op_type, n.name) in remove:
            continue
        for i, name in enumerate(n.input):
            if name in bypass:
                n.input[i] = bypass[name]
        kept.append(n)
    for o in g.output:
        if o.name in bypass:
            o.name = bypass[o.name]
    del g.node[:]
    g.node.extend(kept)
    onnx.save(m, str(dst))


def quantise_int16(src: Path, dst: Path, calib: list[Path]) -> None:
    sess = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    quantize_static(
        str(src), str(dst), Reader(calib, iname),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt16,
        weight_type=QuantType.QInt16,
        per_channel=True,
        calibrate_method=CalibrationMethod.Percentile,
        op_types_to_quantize=["Conv"],
    )
    bypass_conv_output_qdq(dst, dst)


# --------------------------------------------------------------------------- #
# 3. evaluation
# --------------------------------------------------------------------------- #
def evaluate(enc_path: Path, test_files: list[Path], decoder_path: Path) -> dict:
    enc = ort.InferenceSession(str(enc_path), providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(str(decoder_path), providers=["CPUExecutionProvider"])
    iname = enc.get_inputs()[0].name
    dname = dec.get_inputs()[0].name
    psnrs, ssims, pkts = [], [], []
    for f in test_files:
        x = load_image(f)
        y = enc.run(None, {iname: x})[0]
        q = np.round(np.asarray(y, np.float32)).astype(np.float32)
        pkts.append(len(packet_codec_cdf.pack_latents_cdf(q.reshape(-1))))
        img = np.clip(dec.run(None, {dname: q.reshape(1, 320, 4, 4)})[0][0], 0, 1)
        mse = float(np.mean((x[0] - img) ** 2))
        psnrs.append(float("inf") if mse == 0 else 10 * np.log10(1.0 / mse))
        ssims.append(float(ssim(x[0].transpose(1, 2, 0), img.transpose(1, 2, 0),
                                channel_axis=2, data_range=1.0)))
    return {
        "psnr": float(np.mean(psnrs)),
        "ssim": float(np.mean(ssims)),
        "pkt_mean": float(np.mean(pkts)),
        "pkt_median": float(np.median(pkts)),
    }


# --------------------------------------------------------------------------- #
# 4. generate hardware headers
# --------------------------------------------------------------------------- #
def fmt_i16(arr: np.ndarray) -> str:
    flat = arr.reshape(-1)
    lines = []
    for i in range(0, flat.size, 20):
        lines.append("    " + ", ".join(str(int(v)) for v in flat[i:i + 20]) + ",")
    return "\n".join(lines)


def fmt_f32(arr: np.ndarray) -> str:
    flat = np.asarray(arr, np.float32).reshape(-1)
    vals = [repr(float(v)) for v in flat]
    lines = []
    for i in range(0, len(vals), 8):
        lines.append("    " + ", ".join(vals[i:i + 8]) + ",")
    return "\n".join(lines)


def generate_hw_headers(model_path: Path, hw_dir: Path) -> None:
    m = onnx.load(str(model_path))
    g = m.graph
    inits = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    prod = {o: n for n in g.node for o in n.output}

    def deq(t):
        n = prod.get(t)
        return n if n is not None and n.op_type == "DequantizeLinear" else None

    convs = []
    for conv in [n for n in g.node if n.op_type == "Conv"]:
        x, w, b = conv.input[:3]
        dx, dw, db = deq(x), deq(w), deq(b)
        assert dx and dw and db, conv.name
        wq = inits[dw.input[0]].astype(np.int16)
        wscale = inits[dw.input[1]].astype(np.float32)
        bq = inits[db.input[0]]
        bscale = inits[db.input[1]].astype(np.float32)
        bzp = inits[db.input[2]]
        bias = ((bq.astype(np.float32) - bzp.astype(np.float32)) * bscale).astype(np.float32)
        convs.append(dict(name=conv.name, w=wq, wscale=wscale, bias=bias,
                          act_scale=float(inits[dx.input[1]]),
                          act_zp=int(inits[dx.input[2]])))
    assert len(convs) == 7

    hw_dir.mkdir(parents=True, exist_ok=True)
    p = ["/* Auto-generated by test_acetone_int16.py */\n",
         "#ifndef PARAMS_INT16_H\n#define PARAMS_INT16_H\n#include <stdint.h>\n\n"]
    for k, cv in enumerate(convs):
        p.append(f"static const int16_t w{k}[{cv['w'].size}] = {{\n{fmt_i16(cv['w'])}\n}};\n\n")
        p.append(f"static const float ws{k}[{len(cv['wscale'])}] = {{\n{fmt_f32(cv['wscale'])}\n}};\n\n")
        p.append(f"static const float b{k}[{len(cv['bias'])}] = {{\n{fmt_f32(cv['bias'])}\n}};\n\n")
        p.append(f"static const float as{k} = {float(cv['act_scale'])!r}f;\n")
        p.append(f"static const int32_t az{k} = {int(cv['act_zp'])};\n\n")
    p.append("#endif /* PARAMS_INT16_H */\n")
    (hw_dir / "params_int16.h").write_text("".join(p))

    W_TOTAL = int(sum(cv["w"].size for cv in convs))
    W_BYTES = W_TOTAL * 2
    META_BASE_WORD = W_TOTAL // 2
    cur = META_BASE_WORD
    meta = []
    for cv in convs:
        co = len(cv["bias"])
        meta.append((cur, cur + co, cur + 2 * co, cur + 2 * co + 1))
        cur += 2 * co + 2
    META_WORDS = cur - META_BASE_WORD
    BLOB = W_BYTES + META_WORDS * 4
    w_off, cur_e = [], 0
    for cv in convs:
        w_off.append(cur_e)
        cur_e += int(cv["w"].size)

    fp16_io = (ROOT / "locod_test_encoder_modelFp16" / "io.h").read_text()
    golden = fp16_io[fp16_io.index("#ifndef LOCOD_FPGA\n/* Golden test vector"):]
    top = f'''/* Auto-generated by test_acetone_int16.py */
#ifndef IO_H
#define IO_H
#include <stdint.h>
#define ENC_IN_SIZE   12288
#define ENC_OUT_SIZE   5120
struct param_encoder {{
    float in[ENC_IN_SIZE];
    uint32_t w_off;
    uint32_t ws_off;
}};
#define PL_W_OFFSET   0x00100000u
#define PL_WS_OFFSET  0x01000000u
struct result_encoder {{ float out[ENC_OUT_SIZE]; }};
#define WS_IN_E       1553408u
#define WS_FLOATS     1565696u
#define WS_SIZE       (WS_FLOATS * 4u)
'''
    for k, off in enumerate(w_off):
        top += f"#define W_OFF_W{k} {off}u\n"
    top += f"#define W_TOTAL_I16 {W_TOTAL}u\n#define W_META_BASE_WORD {META_BASE_WORD}u\n"
    for k, (ws_o, b_o, as_o, az_o) in enumerate(meta):
        top += (f"#define W_META_WS{k} {ws_o}u\n#define W_META_B{k} {b_o}u\n"
                f"#define W_META_AS{k} {as_o}u\n#define W_META_AZ{k} {az_o}u\n")
    top += f"#define W_BLOB_BYTES {BLOB}u\n\n"
    top += "void forward(struct param_encoder *param, struct result_encoder *result);\n\n"
    top += "void aidge_load_weights(int16_t *dst);\n\n"
    (hw_dir / "io.h").write_text(top + golden)
    (hw_dir / "layout.json").write_text(json.dumps([
        {"name": cv["name"], "w_off": w_off[k], "wscale_off": meta[k][0],
         "bias_off": meta[k][1], "as_off": meta[k][2], "az_off": meta[k][3],
         "act_scale": cv["act_scale"], "act_zp": cv["act_zp"]}
        for k, cv in enumerate(convs)
    ], indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", type=Path, default=ROOT / "output_acetone_int16")
    ap.add_argument("--hw-dir", type=Path, default=ROOT / "locod_test_encoder_modelInt16",
                    help="where to write generated params_int16.h and io.h")
    ap.add_argument("--calib", type=int, default=100)
    ap.add_argument("--images", type=int, default=20)
    args = ap.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "model").mkdir(exist_ok=True)

    print("[1/4] Preparing static fp32 encoder + constant folding...")
    src = prepare_static_encoder(out)
    print("     ", src.relative_to(out))

    # optional Aidge load check (Aidge is used for the model/export path)
    try:
        import aidge_core, aidge_backend_cpu, aidge_onnx  # noqa: F401
        gm = aidge_onnx.load_onnx(str(src))
        print(f"      Aidge load check OK ({len(gm.get_nodes())} nodes)")
    except Exception as e:
        print(f"      Aidge load check skipped: {e}")

    print("[2/4] Quantising Conv layers to int16 (ORT QDQ, float Conv outputs)...")
    qmodel = out / "model" / "encoder_allconv16_noout.onnx"
    calib = sorted((DATA_DIR / "train").glob("*.png"))[: args.calib]
    quantise_int16(src, qmodel, calib)
    print("     ", qmodel.relative_to(out))

    print("[3/4] Evaluating on test tiles...")
    test_files = sorted((DATA_DIR / "test").glob("*.png"))[: args.images]
    dec = MODEL_DIR / "bmshj2018_q8_decoder.onnx"
    r32 = evaluate(src, test_files, dec)
    r16 = evaluate(qmodel, test_files, dec)
    print(f"      fp32 : PSNR {r32['psnr']:.3f} SSIM {r32['ssim']:.4f} "
          f"LC02 {r32['pkt_mean']:.0f} B")
    print(f"      int16: PSNR {r16['psnr']:.3f} SSIM {r16['ssim']:.4f} "
          f"LC02 {r16['pkt_mean']:.0f} B")
    results = {"calib": len(calib), "test": len(test_files),
               "fp32": r32, "int16": r16}
    (out / "results_int16.json").write_text(json.dumps(results, indent=2))

    print("[4/4] Generating hardware headers (params_int16.h, io.h)...")
    generate_hw_headers(qmodel, args.hw_dir.resolve())
    print(f"      wrote {args.hw_dir}/params_int16.h and io.h")


if __name__ == "__main__":
    main()
