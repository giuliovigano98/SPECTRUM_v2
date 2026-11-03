"""Tests for corruptions/enhancers. Run: python -m experiments.tests.test_lighting [--grid out.jpg]"""
from __future__ import annotations

import sys

import cv2
import numpy as np

from experiments.lighting import corruptions as C
from experiments.lighting.enhancers import ARMS


def _img(seed=0, h=97, w=131):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def test_srgb_roundtrip_exact():
    u = np.arange(256, dtype=np.uint8).reshape(1, -1, 1).repeat(3, 2)
    assert np.array_equal(C.linear_to_srgb_u8(C.srgb_to_linear(u)), u)


def test_identity_conditions():
    conds = C.lighting_conditions()
    img = _img()
    assert np.array_equal(conds["ev0"]["fn"](img, "x"), img)


def test_exposure_direction_and_clipping():
    conds = C.lighting_conditions()
    img = _img()
    assert conds["ev-2"]["fn"](img, "x").mean() < img.mean() < conds["ev+1"]["fn"](img, "x").mean()
    lin = C.srgb_to_linear(img[..., ::-1])
    assert np.allclose(C.exposure(lin, -2), lin / 4)


def test_lowlight_statistics_and_determinism():
    lin = np.full((400, 400, 3), 0.5)
    for k in (8, 128):
        out = C.lowlight(lin, k, np.random.default_rng(0))
        n = 0.5 * C.Q0 / k  # expected electrons
        expected_std = np.sqrt(n + C.SIGMA_READ ** 2) * k / C.Q0
        assert abs(out.mean() - 0.5) < 3 * expected_std / 400
        assert abs(out.std() / expected_std - 1) < 0.02, (k, out.std(), expected_std)
    f = C.lighting_conditions()["lowlight_k32"]["fn"]
    img = _img()
    assert np.array_equal(f(img, "a"), f(img, "a")) and not np.array_equal(f(img, "a"), f(img, "b"))


def test_shadow_vignette_haze_cct():
    lin = np.ones((101, 151, 3)) * 0.5
    s = C.shadow_gradient(lin, 4.0, np.random.default_rng(3))
    assert np.isclose(s.max(), 0.5) and np.isclose(s.min(), 0.5 / 16)
    v = C.vignette(lin)
    assert np.isclose(v[50, 75, 0], 0.5) and np.isclose(v[0, 0, 0], 0.5 * C.VIGNETTE_CORNER)
    hz = C.haze(np.zeros((11, 5, 3)), 2.0)
    assert np.isclose(hz[0, 0, 0], C.HAZE_A * (1 - np.exp(-2.0))) and np.isclose(hz[-1, 0, 0], C.HAZE_A * (1 - np.exp(-0.4)))
    d65 = C.white_point_gains(0.3127, 0.3290)
    assert np.allclose(d65, 1.0, atol=1e-3)  # D65 white -> neutral gains
    gA = C.white_point_gains(*C.CCT_WHITES["cct2850"])
    assert gA[0] > 1 > gA[2] and np.isclose(C._LUMA @ gA, 1.0)


def test_arms_shapes():
    img = _img(h=120, w=160)
    for name, fn in ARMS.items():
        if fn is None:
            continue
        out = fn(img, "x")
        assert out.shape == img.shape and out.dtype == np.uint8, name


def test_zerodce_brightens_dark():
    dark = (np.random.default_rng(1).random((128, 128, 3)) * 40).astype(np.uint8)
    assert ARMS["zerodce_pp"](dark).mean() > dark.mean() + 20


def make_grid(path: str, img_path: str):
    img = cv2.imread(img_path)
    from experiments.eval.canonical import canonical
    img = cv2.resize(canonical(img), (320, 240))
    conds = C.lighting_conditions()
    tiles = []
    for cid, c in conds.items():
        t = c["fn"](img, "grid").copy()
        cv2.putText(t, cid, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        tiles.append(t)
    while len(tiles) % 6:
        tiles.append(np.zeros_like(img))
    rows = [np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]
    cv2.imwrite(path, np.vstack(rows))


if __name__ == "__main__":
    if "--grid" in sys.argv:
        make_grid(sys.argv[sys.argv.index("--grid") + 1], sys.argv[sys.argv.index("--grid") + 2])
        sys.exit(0)
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
