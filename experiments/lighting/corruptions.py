"""Physically based lighting/visibility corruptions (PROTOCOL.md §5.1).

All operations act on linear-light RGB: 8-bit sRGB -> linear (IEC 61966-2-1) -> op ->
sRGB -> round to 8 bit. Images are OpenCV BGR uint8 in and out. Stochastic operations
use ``seed = crc32(stem) ^ crc32(condition_id)`` so every image/condition pair is
reproducible and independent of evaluation order.
"""
from __future__ import annotations

import zlib
from typing import Callable

import numpy as np

Q0 = 10_000.0      # full-scale photo-electrons at the reference exposure
SIGMA_READ = 3.0   # read noise (electrons, rms)
HAZE_A = 0.85
VIGNETTE_CORNER = 0.2


# ----------------------------------------------------------------------------- colour
def srgb_to_linear(u8: np.ndarray) -> np.ndarray:
    c = u8.astype(np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb_u8(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin, 0.0, 1.0)
    c = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1 / 2.4) - 0.055)
    return np.clip(np.rint(c * 255.0), 0, 255).astype(np.uint8)


def _seed(stem: str, cond_id: str) -> int:
    return zlib.crc32(stem.encode()) ^ zlib.crc32(cond_id.encode())


_XYZ_TO_LIN_SRGB = np.array([[3.2404542, -1.5371385, -0.4985314],
                             [-0.9692660, 1.8760108, 0.0415560],
                             [0.0556434, -0.2040259, 1.0572252]])
_LUMA = np.array([0.2126, 0.7152, 0.0722])  # linear-sRGB luminance weights (R, G, B)


def white_point_gains(x: float, y: float) -> np.ndarray:
    """Linear-sRGB (R, G, B) of an illuminant white with chromaticity (x, y), unit luminance."""
    xyz = np.array([x / y, 1.0, (1 - x - y) / y])
    rgb = _XYZ_TO_LIN_SRGB @ xyz
    return rgb / float(_LUMA @ rgb)


CCT_WHITES = {"cct2850": (0.44757, 0.40745),   # CIE illuminant A
              "cct7500": (0.29902, 0.31485)}   # CIE D75


# ----------------------------------------------------------------------------- ops (linear RGB, HxWx3, R-G-B order)
def exposure(lin: np.ndarray, ev: float) -> np.ndarray:
    return np.clip(lin * (2.0 ** ev), 0.0, 1.0)


def lowlight(lin: np.ndarray, k: float, rng: np.random.Generator) -> np.ndarray:
    """Photon starvation by factor k with Poisson shot + Gaussian read noise, then digital gain k."""
    electrons = rng.poisson(lin * (Q0 / k)).astype(np.float64)
    electrons += rng.normal(0.0, SIGMA_READ, size=lin.shape)
    return np.clip(electrons * (k / Q0), 0.0, 1.0)


def shadow_gradient(lin: np.ndarray, stops: float, rng: np.random.Generator) -> np.ndarray:
    h, w = lin.shape[:2]
    theta = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    proj = (xx - (w - 1) / 2) * np.cos(theta) + (yy - (h - 1) / 2) * np.sin(theta)
    t = (proj - proj.min()) / max(proj.max() - proj.min(), 1e-12)
    return lin * (2.0 ** (-stops * t))[..., None]


def vignette(lin: np.ndarray, corner: float = VIGNETTE_CORNER) -> np.ndarray:
    h, w = lin.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    r = np.hypot(xx - (w - 1) / 2, yy - (h - 1) / 2)
    r_corner = np.hypot((w - 1) / 2, (h - 1) / 2)
    f = r_corner / np.tan(np.arccos(corner ** 0.25))
    return lin * (np.cos(np.arctan(r / f)) ** 4)[..., None]


def color_temperature(lin: np.ndarray, cond: str) -> np.ndarray:
    return np.clip(lin * white_point_gains(*CCT_WHITES[cond])[None, None, :], 0.0, 1.0)


def haze(lin: np.ndarray, beta: float, A: float = HAZE_A) -> np.ndarray:
    h = lin.shape[0]
    y = np.arange(h, dtype=np.float64)
    d = 0.2 + 0.8 * (1.0 - y / max(h - 1, 1))
    t = np.exp(-beta * d)[:, None, None]
    return lin * t + A * (1.0 - t)


# ----------------------------------------------------------------------------- registry of conditions
def _wrap(op: Callable[[np.ndarray, str], np.ndarray]) -> Callable[[np.ndarray, str], np.ndarray]:
    """BGR uint8 -> linear RGB -> op -> BGR uint8."""
    def f(bgr: np.ndarray, stem: str) -> np.ndarray:
        lin = srgb_to_linear(bgr[..., ::-1])
        return np.ascontiguousarray(linear_to_srgb_u8(op(lin, stem))[..., ::-1])
    return f


def _cond(family: str, level: str, op) -> dict:
    return {"family": family, "level": level, "fn": _wrap(op)}


def lighting_conditions() -> dict[str, dict]:
    """condition_id -> {family, level, fn(bgr, stem) -> bgr}. ``ev0`` is the identity reference."""
    c: dict[str, dict] = {}
    for ev in (-4, -3, -2, -1, 0, 1, 2):
        cid = f"ev{ev:+d}" if ev else "ev0"
        c[cid] = _cond("exposure", cid, lambda lin, s, ev=ev: exposure(lin, ev))
    for k in (8, 32, 128):
        cid = f"lowlight_k{k}"
        c[cid] = _cond("lowlight", cid,
                       lambda lin, s, k=k, cid=cid: lowlight(lin, k, np.random.default_rng(_seed(s, cid))))
    c["shadow4"] = _cond("nonuniform", "shadow4",
                         lambda lin, s: shadow_gradient(lin, 4.0, np.random.default_rng(_seed(s, "shadow4"))))
    c["vignette"] = _cond("nonuniform", "vignette", lambda lin, s: vignette(lin))
    for cid in CCT_WHITES:
        c[cid] = _cond("colortemp", cid, lambda lin, s, cid=cid: color_temperature(lin, cid))
    for b in (1, 2, 3):
        cid = f"haze_b{b}"
        c[cid] = _cond("haze", cid, lambda lin, s, b=b: haze(lin, float(b)))
    return c
