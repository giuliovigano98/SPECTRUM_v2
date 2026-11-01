"""E4 outline compression: mask AP vs. size of the transmitted outline (DEVIATIONS: added analysis).

Each level applies exactly the deployed wire encoding (``spectrum_live.inference.outline``:
Douglas-Peucker simplification, then integer rounding/clipping) to every predicted polygon before
COCO mask evaluation, so AP measures what a client receives. Payload is counted as the deployed
``/ws/world`` serialisation of the polygons (``json.dumps`` default separators) of the detections a
client is actually sent, i.e. those at the deployment operating point (conf >= 0.25).
"""
from __future__ import annotations

import json
import zlib

import numpy as np

from spectrum_live.inference.outline import simplify_polygon, to_wire

DEPLOY_CONF = 0.25
UNCAPPED = 10 ** 9
# level -> (eps_px, max_vertices); "deployed" = spectrum_live defaults (config.py)
LEVELS = {**{f"eps{e:g}": (e, UNCAPPED) for e in (0, 0.5, 1, 1.5, 2, 3, 5, 8)},
          "eps1.5_cap32": (1.5, 32), "eps1.5_cap16": (1.5, 16), "deployed": (1.5, 48)}


class OutlineLevel:
    """EvalSpec.poly_transform for one level; accumulates per-image payload statistics."""

    def __init__(self, eps_px: float, max_vertices: int):
        self.eps, self.maxv = eps_px, max_vertices
        self.bytes, self.deflate, self.vertices = [], [], []

    def __call__(self, pred, h: int, w: int) -> list:
        out, wire = [], []
        for poly, score in zip(pred.polygons, pred.scores):
            if poly is None or len(poly) < 3:
                out.append(poly)
                continue
            q = to_wire(simplify_polygon(poly, self.eps, self.maxv), w, h)
            out.append(np.asarray(q, dtype=np.float64))
            if score >= DEPLOY_CONF:
                wire.append(q)
                self.vertices.append(len(q))
        msg = json.dumps(wire).encode()
        self.bytes.append(len(msg))
        self.deflate.append(len(zlib.compress(msg, 6)))
        return out

    def rows(self, jpeg_bytes_mean: float) -> list[dict]:
        b = float(np.mean(self.bytes))
        return [{"class": "all", "metric": k, "value": v} for k, v in (
            ("payload_bytes_per_frame", b),
            ("payload_deflate_bytes_per_frame", float(np.mean(self.deflate))),
            ("vertices_per_instance", float(np.mean(self.vertices)) if self.vertices else 0.0),
            ("instances_per_frame@0.25", len(self.vertices) / max(1, len(self.bytes))),
            ("jpeg_q70_bytes_per_frame", jpeg_bytes_mean),
            ("outline_CR_vs_jpeg_q70", jpeg_bytes_mean / b if b else float("nan")))]


def jpeg_bytes_mean(images, quality: int = 70) -> float:
    """Mean JPEG size of the native-resolution frames at the live default quality (SPECTRUM_JPEG_QUALITY)."""
    import cv2
    sizes = [len(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, quality])[1]) for im in images]
    return float(np.mean(sizes))
