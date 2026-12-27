"""Test the quantized Conv2D ACETONE kernel template against NumPy."""

import numpy as np

from ._quant_test_utils import Fragment, run_kernel_template


def _qconv2d_reference(
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray,
    ws: np.ndarray,
    in_scale: float,
    in_zero_point: float,
    stride: tuple[int, int],
    dilation: tuple[int, int],
    padding: tuple[int, int, int, int],
) -> np.ndarray:
    """Reference uint8 x int8 -> int32 -> float32 Conv2D."""
    batch, cin, hin, win = x.shape
    cout, _, kh_size, kw_size = w.shape
    sh, sw = stride
    dh, dw = dilation
    pad_top, pad_left, _, _ = padding
    hout = (hin + pad_top + padding[2] - dh * (kh_size - 1) - 1) // sh + 1
    wout = (win + pad_left + padding[3] - dw * (kw_size - 1) - 1) // sw + 1
    y = np.zeros((batch, cout, hout, wout), dtype=np.float32)

    for n in range(batch):
        for co in range(cout):
            for oh in range(hout):
                for ow in range(wout):
                    acc = np.int64(0)
                    for ci in range(cin):
                        for kh in range(kh_size):
                            ih = oh * sh + kh * dh - pad_top
                            if ih < 0 or ih >= hin:
                                continue
                            for kw in range(kw_size):
                                iw = ow * sw + kw * dw - pad_left
                                if iw < 0 or iw >= win:
                                    continue
                                xv = int(x[n, ci, ih, iw]) - int(in_zero_point)
                                wv = int(w[co, ci, kh, kw])
                                acc += xv * wv
                    y[n, co, oh, ow] = (
                        float(acc) * in_scale * float(ws[co]) + float(b[co])
                    )
    return y


def test_qconv2d_template_matches_reference() -> None:
    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, size=(1, 2, 6, 6), dtype=np.uint8)
    w = rng.integers(-128, 128, size=(3, 2, 5, 5), dtype=np.int8)
    b = rng.normal(size=(3,)).astype(np.float32)
    ws = np.array([0.01, 0.02, 0.03], dtype=np.float32)
    in_scale = 0.02
    in_zero_point = 128.0
    stride = (2, 2)
    dilation = (1, 1)
    padding = (2, 2, 2, 2)
    out_shape = (1, 3, 3, 3)

    attrs = {
        "name": "qconv_test",
        "X": Fragment("in_x", x.shape, "uint8_t"),
        "W": Fragment("in_w", w.shape, "int8_t"),
        "B": Fragment("in_b", b.shape, "float"),
        "WS": Fragment("in_ws", ws.shape, "float"),
        "Y": Fragment("out_y", out_shape, "float"),
        "mem_info_offset": [0],
        "kernel_dims": [5, 5],
        "stride_dims": list(stride),
        "dilation_dims": list(dilation),
        "padding_dims": list(padding),
        "padding_value": 0,
        "in_scale": in_scale,
        "in_zero_point": in_zero_point,
        "weight_scale": 1.0,
    }
    got = run_kernel_template(
        "qconv2d_forward.jinja",
        attrs,
        [("X", x), ("W", w), ("B", b), ("WS", ws)],
        out_shape,
        np.float32,
    )
    expected = _qconv2d_reference(
        x, w, b, ws, in_scale, in_zero_point, stride, dilation, padding
    )
    np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4)


def test_qconv2d_scalar_weight_scale() -> None:
    rng = np.random.default_rng(1)
    x = rng.integers(0, 256, size=(1, 1, 5, 5), dtype=np.uint8)
    w = rng.integers(-128, 128, size=(1, 1, 5, 5), dtype=np.int8)
    b = np.array([0.25], dtype=np.float32)
    in_scale = 0.05
    in_zero_point = 100.0
    weight_scale = 0.03
    out_shape = (1, 1, 1, 1)

    attrs = {
        "name": "qconv_scalar_scale",
        "X": Fragment("in_x", x.shape, "uint8_t"),
        "W": Fragment("in_w", w.shape, "int8_t"),
        "B": Fragment("in_b", b.shape, "float"),
        "WS": None,
        "Y": Fragment("out_y", out_shape, "float"),
        "mem_info_offset": [0],
        "kernel_dims": [5, 5],
        "stride_dims": [1, 1],
        "dilation_dims": [1, 1],
        "padding_dims": [0, 0, 0, 0],
        "padding_value": 0,
        "in_scale": in_scale,
        "in_zero_point": in_zero_point,
        "weight_scale": weight_scale,
    }
    got = run_kernel_template(
        "qconv2d_forward.jinja",
        attrs,
        [("X", x), ("W", w), ("B", b)],
        out_shape,
        np.float32,
    )
    expected = _qconv2d_reference(
        x,
        w,
        b,
        np.array([weight_scale], dtype=np.float32),
        in_scale,
        in_zero_point,
        (1, 1),
        (1, 1),
        (0, 0, 0, 0),
    )
    np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4)
