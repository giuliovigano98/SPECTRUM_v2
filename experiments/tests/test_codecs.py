"""Tests for still-image codecs. Run: python -m experiments.tests.test_codecs"""
from __future__ import annotations

import cv2
import numpy as np

from experiments.common import REPO
from experiments.compression.stills import CodecTransform, encode_decode, luma709, psnr, ssim
from experiments.eval.canonical import canonical


def _real_odd():
    p = sorted((REPO / "datasets/DS2R/test/images").glob("[!.]*.jpg"))[50]
    img = canonical(cv2.imread(str(p)))
    return np.ascontiguousarray(img[: img.shape[0] - (1 - img.shape[0] % 2), : img.shape[1] - (1 - img.shape[1] % 2)])


def test_shapes_quality_monotonic():
    img = _real_odd()
    assert img.shape[0] % 2 == 1 and img.shape[1] % 2 == 1
    for codec, params, min_psnr in (("jpeg", [95, 50, 5], 36), ("h264", [18, 33, 51], 38),
                                    ("h265", [18, 33, 51], 38), ("av1", [20, 44, 63], 36)):
        sizes, quals = [], []
        for prm in params:
            dec, nbytes, _ = encode_decode(img, codec, prm)
            assert dec.shape == img.shape and dec.dtype == np.uint8, codec
            sizes.append(nbytes)
            quals.append(psnr(luma709(img), luma709(dec)))
        assert sizes[0] > sizes[1] > sizes[2], (codec, sizes)
        assert quals[0] > quals[1] > quals[2], (codec, quals)
        assert quals[0] > min_psnr, (codec, quals[0])


def test_colour_matrix_no_shift():
    patches = np.zeros((128, 192, 3), np.uint8)
    cols = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255), (40, 120, 200)]
    for i, c in enumerate(cols):
        patches[:, i * 32:(i + 1) * 32] = c
    for codec in ("h264", "h265", "av1"):
        dec, _, _ = encode_decode(patches, codec, 18 if codec != "av1" else 20)
        for i, c in enumerate(cols):
            m = dec[32:96, i * 32 + 8:(i + 1) * 32 - 8].reshape(-1, 3).mean(0)
            assert np.all(np.abs(m - np.array(c)) < 6), (codec, c, m)


def test_ssim_and_transform_summary():
    img = _real_odd()
    y = luma709(img)
    assert abs(ssim(y, y) - 1.0) < 1e-12
    t = CodecTransform("jpeg", 50)
    t(img, "a"); t(img, "b")
    s = t.summary()
    assert s["n"] == 2 and 0 < s["bpp"] < 24 and abs(s["CR"] - 24 / s["bpp"]) < 1e-9


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
