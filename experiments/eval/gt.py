"""COCO-format ground truth from YOLO label files, in canonical-image pixel coordinates.

Category ids are ``class_index + 1``. Image ids are 0..N-1 in sorted-stem order. A
label row whose class is ``IGNORE_CLASS`` (-1) is stored with ``iscrowd=1``, so that
COCOeval neither rewards nor penalises detections of any class on it (it is
replicated once per category).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_util

from experiments.common import DS2_NAMES, IMG_SUFFIXES, is_data_file

IGNORE_CLASS = -1


@dataclass
class ImageRef:
    image_id: int
    stem: str
    path: Path
    width: int  # canonical size
    height: int


def list_images(img_dir: Path) -> list[Path]:
    return sorted(p for p in img_dir.iterdir() if is_data_file(p) and p.suffix.lower() in IMG_SUFFIXES)


def _parse_rows(label: Path) -> list[list[float]]:
    if not label.exists():
        return []
    return [[float(v) for v in r.split()] for r in label.read_text().splitlines() if r.strip()]


def poly_area(flat: list[float], h: int, w: int) -> float:
    rle = mask_util.merge(mask_util.frPyObjects([flat], h, w))
    return float(mask_util.area(rle))


def build_coco_gt(images: list[ImageRef], label_dir: Path, kind: str = "box",
                  names: list[str] = DS2_NAMES, ignore_dir: Path | None = None) -> dict:
    """kind='box': rows are ``cls cx cy w h``; kind='segm': rows are ``cls x1 y1 x2 y2 ...`` (normalised).

    ``ignore_dir`` (optional) holds YOLO box rows ``cx cy w h`` or ``<any> cx cy w h`` of ignore
    regions, kept out of ``label_dir`` so the label folders stay valid for Ultralytics.
    """
    assert kind in ("box", "segm")
    anns, aid = [], 1
    for im in images:
        W, H = im.width, im.height
        rows = _parse_rows(label_dir / f"{im.stem}.txt")
        if ignore_dir is not None:
            for r in _parse_rows(ignore_dir / f"{im.stem}.txt"):
                cx, cy, bw, bh = r[-4:]
                if kind == "box":
                    rows.append([IGNORE_CLASS, cx, cy, bw, bh])
                else:
                    rows.append([IGNORE_CLASS, cx - bw / 2, cy - bh / 2, cx + bw / 2, cy - bh / 2,
                                 cx + bw / 2, cy + bh / 2, cx - bw / 2, cy + bh / 2])
        for r in rows:
            c = int(r[0])
            if kind == "box":
                cx, cy, bw, bh = r[1] * W, r[2] * H, r[3] * W, r[4] * H
                x1, y1 = cx - bw / 2, cy - bh / 2
                bbox = [x1, y1, bw, bh]
                ann = {"bbox": bbox, "area": bw * bh}
            else:
                xy = np.asarray(r[1:], dtype=np.float64).reshape(-1, 2) * [W, H]
                flat = xy.reshape(-1).tolist()
                x1, y1 = xy.min(0)
                x2, y2 = xy.max(0)
                ann = {"segmentation": [flat], "bbox": [x1, y1, x2 - x1, y2 - y1],
                       "area": poly_area(flat, H, W)}
            # an ignore region must suppress detections of *any* class -> one crowd ann per category
            for cat in ([c + 1] if c != IGNORE_CLASS else range(1, len(names) + 1)):
                anns.append(ann | {"id": aid, "image_id": im.image_id, "category_id": cat,
                                   "iscrowd": int(c == IGNORE_CLASS)})
                aid += 1
    return {
        "images": [{"id": im.image_id, "file_name": im.stem, "width": im.width, "height": im.height}
                   for im in images],
        "annotations": anns,
        "categories": [{"id": i + 1, "name": n} for i, n in enumerate(names)],
    }
