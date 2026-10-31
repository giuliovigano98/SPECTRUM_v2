"""Canonical input (PROTOCOL.md §4): long side <= 1280 px, INTER_AREA, never upscaled."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

CANON_MAX_SIDE = 1280


def canonical(img: np.ndarray, max_side: int = CANON_MAX_SIDE) -> np.ndarray:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1.0:
        return img
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)


def load_canonical(path: Path | str) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return canonical(img)
