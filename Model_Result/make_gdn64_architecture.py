#!/usr/bin/env python3
"""Render the verified GDN64 INT8 architecture diagram from ONNX metadata."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent / "gdn64_int8_architecture.png"

PS_FC, PS_EC = "#dbeafe", "#2563eb"
PL_FC, PL_EC = "#ffedd5", "#ea580c"
GDN_FC, GDN_EC = "#dcfce7", "#16a34a"
Q_FC, Q_EC = "#ede9fe", "#7c3aed"
DEC_FC, DEC_EC = "#ccfbf1", "#0d9488"
PKT_FC, PKT_EC = "#fef9c3", "#ca8a04"
IN_FC, IN_EC = "#f3f4f6", "#4b5563"


def box(ax, x, y, w, h, title, body, fc, ec, title_fs=9.5, body_fs=8.2):
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.12,rounding_size=0.55",
        linewidth=1.6, facecolor=fc, edgecolor=ec, zorder=2,
    )
    ax.add_patch(patch)
    ax.text(x, y + h / 2 - h * 0.16, title, ha="center", va="center",
            fontsize=title_fs, fontweight="bold", color="#111827", zorder=3)
    if body:
        ax.text(x, y - h * 0.12, body, ha="center", va="center",
                fontsize=body_fs, color="#111827", linespacing=1.22, zorder=3)


def arrow(ax, x0, y0, x1, y1, color="#374151"):
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=13,
        linewidth=1.7, color=color, zorder=4, shrinkA=0, shrinkB=0,
    ))


def main():
    fig = plt.figure(figsize=(25, 14.5), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(50, 97.1,
            "GDN64 INT8 Factorized Prior — N=128, M=192  |  64×64 RGB → 192×4×4 latent",
            ha="center", va="center", fontsize=17, fontweight="bold", color="#111827")
    ax.text(50, 91.6,
            "Encoder g_a_analysis.onnx — PYNQ-Z2 PS/PL split (4 spatial 5×5 Conv + 3 float32 GDN; QDQ on spatial layers only)",
            ha="center", va="center", fontsize=11.5, color="#1f2937")
    ax.text(50, 35.0,
            "Decoder g_s_synthesis.onnx — paired ground-station reconstruction (4 spatial 5×5 ConvTranspose + 3 float32 inverse-GDN)",
            ha="center", va="center", fontsize=11.5, color="#1f2937")

    xs = [5, 14, 23, 32, 41, 50, 59, 68, 77, 86, 95]
    yt, yb = 78.0, 21.5
    w, h = 8.15, 17.0

    # ---------------- Encoder (left -> right) ----------------
    box(ax, xs[0], yt, w, h, "RGB input",
        "float32 [3,64,64]\nvalues in [0,1]", IN_FC, IN_EC)
    box(ax, xs[1], yt, w, h, "Conv0 + Q0 (PS)",
        "Q0 uint8 [3,64,64]\ns=1/255, zp=0\nConv0 5×5 s2 p2: 3→128\nW int8 [128,3,5,5]\nout F0 float32 [128,32,32]", PS_FC, PS_EC)
    box(ax, xs[2], yt, w, h, "GDN0 (PS, float32)",
        "F0 [128,32,32]\ny = x / sqrt(beta + Γ·x²)\nΓ [128,128], beta [128]", GDN_FC, GDN_EC)
    box(ax, xs[3], yt, w, h, "Q1 (PS)",
        "uint8 [128,32,32]\ns=0.0089964\nzp=141", Q_FC, Q_EC)
    box(ax, xs[4], yt, w, h, "Conv2 (PL)",
        "5×5 s2 p2: 128→128\nW int8 [128,128,5,5]\nint32 acc → float32\nout F1 [128,16,16]", PL_FC, PL_EC)
    box(ax, xs[5], yt, w, h, "GDN1 (PS, float32)",
        "F1 [128,16,16]\ny = x / sqrt(beta + Γ·x²)\nΓ [128,128], beta [128]", GDN_FC, GDN_EC)
    box(ax, xs[6], yt, w, h, "Q2 (PS)",
        "uint8 [128,16,16]\ns=0.0286132\nzp=149", Q_FC, Q_EC)
    box(ax, xs[7], yt, w, h, "Conv4 (PL)",
        "5×5 s2 p2: 128→128\nW int8 [128,128,5,5]\nint32 acc → float32\nout F2 [128,8,8]", PL_FC, PL_EC)
    box(ax, xs[8], yt, w, h, "GDN2 (PS, float32)",
        "F2 [128,8,8]\ny = x / sqrt(beta + Γ·x²)\nΓ [128,128], beta [128]", GDN_FC, GDN_EC)
    box(ax, xs[9], yt, w, h, "Q3 (PS)",
        "uint8 [128,8,8]\ns=0.0529387\nzp=136", Q_FC, Q_EC)
    box(ax, xs[10], yt, w, h, "Conv6 (PS)",
        "5×5 s2 p2: 128→192\nW int8 [192,128,5,5]\nint32 acc → float32\nout latent_y [192,4,4]", PS_FC, PS_EC)

    for i in range(len(xs) - 1):
        arrow(ax, xs[i] + w / 2, yt, xs[i + 1] - w / 2, yt)

    # ---------------- Bottleneck packets ----------------
    box(ax, 95, 50.0, 8.6, 13.5, "Latent packets",
        "q = round(y) [192,4,4]\nscale = 1.0 (integer latents)\nLC01: Rice\nLC02: Laplace + range", PKT_FC, PKT_EC,
        title_fs=9.0, body_fs=7.9)
    arrow(ax, 95, yt - h / 2, 95, 50 + 6.75)
    arrow(ax, 95, 50 - 6.75, 95, yb + h / 2)

    # ---------------- Decoder (right -> left) ----------------
    box(ax, xs[10], yb, w, h, "Decoder input",
        "latent_y float32 [192,4,4]\ninternal Q/DQ latent_y uint8\ns=1.0307326, zp=104", Q_FC, Q_EC)
    box(ax, xs[9], yb, w, h, "ConvTranspose0",
        "5×5 s2 p2, out_pad 1\n192→128\nW int8 [192,128,5,5]\nout [128,8,8] float32", DEC_FC, DEC_EC)
    box(ax, xs[8], yb, w, h, "InvGDN /1 (float32)",
        "[128,8,8]\ny = x · sqrt(beta + Γ·x²)\nΓ [128,128], beta [128]", GDN_FC, GDN_EC)
    box(ax, xs[7], yb, w, h, "Q /1 (QDQ)",
        "uint8 [128,8,8]\ns=0.1592422\nzp=88", Q_FC, Q_EC)
    box(ax, xs[6], yb, w, h, "ConvTranspose2",
        "5×5 s2 p2, out_pad 1\n128→128\nW int8 [128,128,5,5]\nout [128,16,16] float32", DEC_FC, DEC_EC)
    box(ax, xs[5], yb, w, h, "InvGDN /3 (float32)",
        "[128,16,16]\ny = x · sqrt(beta + Γ·x²)\nΓ [128,128], beta [128]", GDN_FC, GDN_EC)
    box(ax, xs[4], yb, w, h, "Q /3 (QDQ)",
        "uint8 [128,16,16]\ns=0.0225243\nzp=125", Q_FC, Q_EC)
    box(ax, xs[3], yb, w, h, "ConvTranspose4",
        "5×5 s2 p2, out_pad 1\n128→128\nW int8 [128,128,5,5]\nout [128,32,32] float32", DEC_FC, DEC_EC)
    box(ax, xs[2], yb, w, h, "InvGDN /5 (float32)",
        "[128,32,32]\ny = x · sqrt(beta + Γ·x²)\nΓ [128,128], beta [128]", GDN_FC, GDN_EC)
    box(ax, xs[1], yb, w, h, "Q /5 (QDQ)",
        "uint8 [128,32,32]\ns=0.0168177\nzp=133", Q_FC, Q_EC)
    box(ax, xs[0], yb, w, h, "ConvTranspose6",
        "5×5 s2 p2, out_pad 1\n128→3\nW int8 [128,3,5,5]\nout recon_x float32\n[3,64,64]", DEC_FC, DEC_EC)

    for i in range(len(xs) - 1, 0, -1):
        arrow(ax, xs[i] - w / 2, yb, xs[i - 1] + w / 2, yb)

    # ---------------- Legend / notes ----------------
    note = (
        "Color key: blue = encoder PS (ARM Cortex-A9); orange = encoder PL (LoCod accelerator, conv2 + conv4 only); "
        "purple = uint8 Q/DQ stages (encoder PS / decoder ground station); green = float32 GDN; teal = decoder g_s on ground station (ORT).\n"
        "All quantised 5×5 spatial layers use uint8 activations (scale s, zero-point zp) + int8 per-channel weights, "
        "int32 accumulation, dequantised bias and float32 output (spatial_noout).\n"
        "GDN 1×1 Convs, gamma/beta parameters and GDN themselves stay float32. "
        "Encoder g_a uses forward GDN: y = x / sqrt(beta + Γ·x²); decoder g_s uses inverse GDN: y = x · sqrt(beta + Γ·x²).\n"
        "Encoder weights: int8 per-channel axis 0; decoder ConvTranspose weights: int8 per-channel axis 1. "
        "Latent: 192×4×4 float32 (12,288 B raw) → integer packets."
    )
    note_box = FancyBboxPatch(
        (7, 43.5), 78, 13,
        boxstyle="round,pad=0.12,rounding_size=0.55",
        linewidth=1.3, facecolor="#f9fafb", edgecolor="#6b7280", zorder=1,
    )
    ax.add_patch(note_box)
    ax.text(46, 50, note, ha="center", va="center", fontsize=9.4,
            color="#111827", linespacing=1.35, zorder=2)

    fig.savefig(OUT, dpi=150, facecolor="white")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
