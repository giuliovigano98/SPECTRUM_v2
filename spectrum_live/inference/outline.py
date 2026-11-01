"""Polygon outline utilities (pure numpy + cv2; deterministic, no torch).

Used to compact instance-segmentation polygons for the wire format and to
derive a mask centroid as the entity's ground point.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np


def simplify_polygon(xy: np.ndarray, eps_px: float = 1.5, max_vertices: int = 48) -> np.ndarray:
    """Douglas-Peucker simplify an (K,2) polygon; grow eps until <= max_vertices."""
    xy = np.asarray(xy, dtype=np.float32).reshape(-1, 2)
    if len(xy) < 3:
        return xy
    eps = float(eps_px)
    out = cv2.approxPolyDP(xy.reshape(-1, 1, 2), eps, closed=True).reshape(-1, 2)
    while len(out) > max_vertices:
        eps *= 1.5
        out = cv2.approxPolyDP(xy.reshape(-1, 1, 2), eps, closed=True).reshape(-1, 2)
    return out.astype(np.float32)


def polygon_centroid(xy: np.ndarray) -> Optional[Tuple[float, float]]:
    """Area-weighted shoelace centroid; vertex mean when degenerate."""
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    if len(xy) == 0:
        return None
    x, y = xy[:, 0], xy[:, 1]
    a = 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    if abs(a) < 1e-6:
        return float(x.mean()), float(y.mean())
    cx = float(((x + np.roll(x, -1)) * (x * np.roll(y, -1) - np.roll(x, -1) * y)).sum() / (6 * a))
    cy = float(((y + np.roll(y, -1)) * (x * np.roll(y, -1) - np.roll(x, -1) * y)).sum() / (6 * a))
    return cx, cy


def to_wire(xy: np.ndarray, w: int, h: int) -> List[List[int]]:
    """Round to ints and clip to the frame; returns a JSON-friendly point list."""
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    xs = np.clip(np.rint(xy[:, 0]), 0, w - 1).astype(int)
    ys = np.clip(np.rint(xy[:, 1]), 0, h - 1).astype(int)
    return [[int(a), int(b)] for a, b in zip(xs, ys)]
