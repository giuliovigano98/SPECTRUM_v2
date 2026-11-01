"""In-memory inference with the fixed protocol settings (PROTOCOL.md §4).

* 640x640 letterbox for every image (``rect=False``), identical for any batch composition
  and for exported (static-shape) ONNX/CoreML models;
* conf 0.001, max_det 300;
* YOLO26: end-to-end one-to-one head (``nms=False``); YOLO11: NMS IoU 0.7; RT-DETR: native.

Returns per-image predictions in canonical-image pixel coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Iterator

import numpy as np
from pycocotools import mask as mask_util

IMGSZ = 640
CONF = 0.001
MAX_DET = 300
NMS_IOU = 0.7


@dataclass
class Pred:
    boxes: np.ndarray            # (N, 4) xyxy, float32
    scores: np.ndarray           # (N,)
    classes: np.ndarray          # (N,) int class index (0-based)
    polygons: list | None = None  # per detection: (K, 2) float array in pixels, or None
    extra: dict = field(default_factory=dict)


def arch_of(model_id_or_path: str) -> str:
    s = str(model_id_or_path).lower()
    if "rtdetr" in s:
        return "rtdetr"
    if "yolo26" in s or "y26" in s:
        return "yolo26"
    if "yolo11" in s or "y11" in s:
        return "yolo11"
    raise ValueError(f"cannot infer architecture from {model_id_or_path!r}")


def load_model(path: str):
    from ultralytics import RTDETR, YOLO
    return RTDETR(path) if arch_of(path) == "rtdetr" else YOLO(path)


def predict_kwargs(arch: str, device: str) -> dict:
    kw = dict(imgsz=IMGSZ, conf=CONF, max_det=MAX_DET, rect=False, verbose=False, device=device)
    if arch == "yolo26":
        kw["nms"] = False
    elif arch == "yolo11":
        kw["iou"] = NMS_IOU
    return kw


def predict(model, images: Iterable[np.ndarray], arch: str, device: str = "mps", batch: int = 8,
            with_masks: bool = False, nms_mode: bool = False) -> Iterator[Pred]:
    """Yield one ``Pred`` per input BGR image (order preserved).

    ``nms_mode=True`` is only used for the YOLO26 NMS-mode reference row (nms=None).
    """
    kw = predict_kwargs(arch, device)
    if nms_mode:
        kw.pop("nms", None)
    buf: list[np.ndarray] = []

    def flush():
        results = list(model.predict(buf, batch=len(buf), **kw))
        if arch == "yolo26":  # ultralytics keeps the head chosen at a model object's first predict
            got = bool(getattr(model.predictor.model, "end2end", False))
            assert got == (not nms_mode), (f"YOLO26 head mismatch: end2end={got}, nms_mode={nms_mode}; "
                                           "use a fresh model object per head mode")
        for r in results:
            b = r.boxes
            p = Pred(boxes=b.xyxy.cpu().numpy().astype(np.float32),
                     scores=b.conf.cpu().numpy().astype(np.float32),
                     classes=b.cls.cpu().numpy().astype(int))
            if with_masks:
                p.polygons = ([np.asarray(xy, dtype=np.float64) for xy in r.masks.xy]
                              if r.masks is not None else [None] * len(p.scores))
                assert len(p.polygons) == len(p.scores)
            yield p
        buf.clear()

    for img in images:
        buf.append(img)
        if len(buf) == batch:
            yield from flush()
    if buf:
        yield from flush()


def polygon_rle(poly: np.ndarray | None, h: int, w: int) -> dict:
    if poly is None or len(poly) < 3:
        rle = mask_util.encode(np.zeros((h, w), dtype=np.uint8, order="F"))
    else:
        rle = mask_util.merge(mask_util.frPyObjects([poly.reshape(-1).tolist()], h, w))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


def to_coco_results(image_id: int, pred: Pred, h: int, w: int, segm: bool = False) -> list[dict]:
    out = []
    for i in range(len(pred.scores)):
        x1, y1, x2, y2 = pred.boxes[i].tolist()
        d = {"image_id": image_id, "category_id": int(pred.classes[i]) + 1,
             "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(pred.scores[i])}
        if segm:
            d["segmentation"] = polygon_rle(pred.polygons[i], h, w)
        out.append(d)
    return out
