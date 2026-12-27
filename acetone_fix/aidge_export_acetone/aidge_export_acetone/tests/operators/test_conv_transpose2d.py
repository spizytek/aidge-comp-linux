"""Test float and quantized ConvTranspose2D ACETONE kernel templates."""

import numpy as np

from ._quant_test_utils import Fragment, run_kernel_template


def _conv_transpose2d_reference(
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray | None,
    *,
    stride: tuple[int, int] = (2, 2),
    dilation: tuple[int, int] = (1, 1),
    padding_dims: tuple[int, int, int, int] = (-2, -2, -1, -1),
    out_shape: tuple[int, int, int, int],
    in_scale: float = 1.0,
    in_zero_point: float = 0.0,
    ws: np.ndarray | None = None,
) -> np.ndarray:
    """Reference float or quantized ConvTranspose2D matching the templates."""
    batch, cin, hin, win = x.shape
    _, cout, kh_size, kw_size = w.shape
    sh, sw = stride
    dh, dw = dilation
    pad_top, pad_left, _, _ = padding_dims
    hout, wout = out_shape[2], out_shape[3]
    y = np.zeros(out_shape, dtype=np.float32)

    for n in range(batch):
        for co in range(cout):
            comb = in_scale * float(ws[co]) if ws is not None else 1.0
            for oh in range(hout):
                full_oh = oh - pad_top
                for ow in range(wout):
                    full_ow = ow - pad_left
                    acc = 0.0
                    for ci in range(cin):
                        for ih in range(hin):
                            num_h = full_oh - ih * sh
                            if num_h < 0 or (num_h % dh) != 0:
                                continue
                            kh = num_h // dh
                            if kh < 0 or kh >= kh_size:
                                continue
                            for iw in range(win):
                                num_w = full_ow - iw * sw
                                if num_w < 0 or (num_w % dw) != 0:
                                    continue
                                kw = num_w // dw
                                if kw < 0 or kw >= kw_size:
                                    continue
                                xv = float(x[n, ci, ih, iw])
                                if in_zero_point:
                                    xv -= float(in_zero_point)
                                acc += xv * float(w[ci, co, kh, kw])
                    if ws is None:
                        value = acc if b is None else acc + float(b[co])
                    else:
                        bias = 0.0 if b is None else float(b[co])
                        value = acc * comb + bias
                    y[n, co, oh, ow] = value
    return y


def test_conv_transpose2d_template_matches_reference() -> None:
    rng = np.random.default_rng(2)
    x = rng.normal(size=(1, 2, 4, 4)).astype(np.float32)
    w = rng.normal(size=(2, 3, 5, 5)).astype(np.float32)
    b = rng.normal(size=(3,)).astype(np.float32)
    out_shape = (1, 3, 8, 8)
    padding = (-2, -2, -1, -1)

    attrs = {
        "name": "conv_transpose_test",
        "X": Fragment("in_x", x.shape, "float"),
        "W": Fragment("in_w", w.shape, "float"),
        "B": Fragment("in_b", b.shape, "float"),
        "Y": Fragment("out_y", out_shape, "float"),
        "mem_info_offset": [0],
        "kernel_dims": [5, 5],
        "stride_dims": [2, 2],
        "dilation_dims": [1, 1],
        "padding_dims": list(padding),
        "padding_value": 0,
    }
    got = run_kernel_template(
        "conv_transpose2d_forward.jinja",
        attrs,
        [("X", x), ("W", w), ("B", b)],
        out_shape,
        np.float32,
    )
    expected = _conv_transpose2d_reference(
        x, w, b, padding_dims=padding, out_shape=out_shape
    )
    np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4)


def test_qconv_transpose2d_template_matches_reference() -> None:
    rng = np.random.default_rng(3)
    x = rng.integers(0, 256, size=(1, 2, 4, 4), dtype=np.uint8)
    w = rng.integers(-128, 128, size=(2, 3, 5, 5), dtype=np.int8)
    b = rng.normal(size=(3,)).astype(np.float32)
    ws = np.array([0.02, 0.03, 0.04], dtype=np.float32)
    in_scale = 0.015
    in_zero_point = 115.0
    out_shape = (1, 3, 8, 8)
    padding = (-2, -2, -1, -1)

    attrs = {
        "name": "qconv_transpose_test",
        "X": Fragment("in_x", x.shape, "uint8_t"),
        "W": Fragment("in_w", w.shape, "int8_t"),
        "B": Fragment("in_b", b.shape, "float"),
        "WS": Fragment("in_ws", ws.shape, "float"),
        "Y": Fragment("out_y", out_shape, "float"),
        "mem_info_offset": [0],
        "kernel_dims": [5, 5],
        "stride_dims": [2, 2],
        "dilation_dims": [1, 1],
        "padding_dims": list(padding),
        "padding_value": 0,
        "in_scale": in_scale,
        "in_zero_point": in_zero_point,
        "weight_scale": 1.0,
    }
    got = run_kernel_template(
        "qconv_transpose2d_forward.jinja",
        attrs,
        [("X", x), ("W", w), ("B", b), ("WS", ws)],
        out_shape,
        np.float32,
    )
    expected = _conv_transpose2d_reference(
        x,
        w,
        b,
        padding_dims=padding,
        out_shape=out_shape,
        in_scale=in_scale,
        in_zero_point=in_zero_point,
        ws=ws,
    )
    np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4)
