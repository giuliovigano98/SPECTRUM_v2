"""Pre-processing arms for E1 (PROTOCOL.md §5.1). All map BGR uint8 -> BGR uint8 of equal size."""
from __future__ import annotations

import importlib.util
from functools import lru_cache

import cv2
import numpy as np

from experiments.common import REPO

ZERO_DCE_DIR = REPO / "third_party" / "zero_dce_pp"


# --- the deployed SPECTRUM enhancement, imported (not copied) so the arm is exactly what ships
def spectrum_enh(bgr: np.ndarray, stem: str = "") -> np.ndarray:
    from spectrum_live.inference.enhancement import enhance_frame
    return enhance_frame(bgr)


def clahe_only(bgr: np.ndarray, stem: str = "") -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def sat_only(bgr: np.ndarray, stem: str = "") -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = cv2.split(hsv)
    s = np.clip(s * 1.25, 0, 255)
    return cv2.cvtColor(cv2.merge([h, s, v]).astype(np.uint8), cv2.COLOR_HSV2BGR)


# --- Zero-DCE++ (Li, Guo, Loy, TPAMI 2021), official code + Epoch99.pth, scale_factor 1
@lru_cache(maxsize=1)
def _zero_dce(device: str):
    import torch
    spec = importlib.util.spec_from_file_location("zero_dce_pp_model", ZERO_DCE_DIR / "model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    net = mod.enhance_net_nopool(scale_factor=1)
    net.load_state_dict(torch.load(ZERO_DCE_DIR / "Epoch99.pth", map_location="cpu"))
    return net.to(device).eval()


def zerodce_pp(bgr: np.ndarray, stem: str = "", device: str = "mps") -> np.ndarray:
    import torch
    net = _zero_dce(device)
    x = torch.from_numpy(bgr[..., ::-1].astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(device)
    with torch.no_grad():
        y, _ = net(x)
    y = y[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
    return np.ascontiguousarray(np.rint(y * 255.0).astype(np.uint8)[..., ::-1])


# --- Dark Channel Prior dehazing (He, Sun, Tang, TPAMI 2011) with guided-filter refinement (He et al., TPAMI 2013)
DCP_PATCH, DCP_OMEGA, DCP_T0, DCP_TOP, GF_R, GF_EPS = 15, 0.95, 0.1, 0.001, 60, 1e-3


def _dark_channel(img: np.ndarray, patch: int) -> np.ndarray:
    return cv2.erode(img.min(axis=2), cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch)))


def _guided_filter(I: np.ndarray, p: np.ndarray, r: int, eps: float) -> np.ndarray:
    box = lambda x: cv2.boxFilter(x, cv2.CV_64F, (2 * r + 1, 2 * r + 1), normalize=True,
                                  borderType=cv2.BORDER_REFLECT)
    mI, mp = box(I), box(p)
    a = (box(I * p) - mI * mp) / (box(I * I) - mI * mI + eps)
    b = mp - a * mI
    return box(a) * I + box(b)


def dcp(bgr: np.ndarray, stem: str = "") -> np.ndarray:
    I = bgr.astype(np.float64) / 255.0
    dark = _dark_channel(I, DCP_PATCH)
    n = max(1, int(dark.size * DCP_TOP))
    idx = np.argsort(dark.ravel())[-n:]
    cand = I.reshape(-1, 3)[idx]
    A = np.maximum(cand[np.argmax(cand.sum(axis=1))], 1e-6)  # highest-intensity input pixel among top-0.1% dark channel
    t = 1.0 - DCP_OMEGA * _dark_channel(I / A, DCP_PATCH)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255.0
    t = np.clip(_guided_filter(gray, t, GF_R, GF_EPS), DCP_T0, 1.0)
    J = (I - A) / t[..., None] + A
    return np.clip(np.rint(J * 255.0), 0, 255).astype(np.uint8)


ARMS = {"none": None, "spectrum_enh": spectrum_enh, "clahe_only": clahe_only, "sat_only": sat_only,
        "zerodce_pp": zerodce_pp, "dcp": dcp}
