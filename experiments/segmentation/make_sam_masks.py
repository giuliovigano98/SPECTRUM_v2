"""Generate instance-segmentation pseudo-labels for DS2-R with box-prompted SAM 2.1.

DS2 provides only bounding boxes. Each ground-truth box is used as a prompt for
SAM 2.1-B (Ravi et al., 2024); the returned mask is converted to a YOLO
segmentation polygon. Quality controls (all logged per instance in
``experiments/data/sam_qc.csv``):

  * the mask is clipped to the GT box dilated by 2% of its size (min 2 px);
  * connected components smaller than 5% of the mask area are discarded;
    remaining components are merged into one polygon (Ultralytics'
    ``merge_multi_segment`` convention); holes are not represented;
  * fallback to the GT box polygon when: the box is < 8 px in either side
    (``fallback_tiny``), SAM returns no/empty mask (``fallback_empty``), the
    mask covers < 10% of the box (``fallback_small``), or IoU(bbox(mask), GT
    box) < 0.5 (``fallback_iou``).

Output: ``datasets/DS2R_seg/{split}/{images,labels}`` + ``ds2r_seg.yaml``.
The pipeline is resumable: existing label files are kept unless ``--force``.

Usage: python -m experiments.segmentation.make_sam_masks [--splits test val train] [--limit N]
"""
from __future__ import annotations

import argparse
import csv
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from experiments.common import DATASETS, DS2_NAMES, REPO, SPLITS, WEIGHTS, is_data_file

SRC = DATASETS / "DS2R"
OUT = DATASETS / "DS2R_seg"
QC_CSV = REPO / "experiments" / "data" / "sam_qc.csv"
SAM_WEIGHTS = WEIGHTS / "sam2.1_b.pt"

DILATE_FRAC = 0.02
MIN_COMPONENT_FRAC = 0.05
MIN_MASK_BOX_FRAC = 0.10
MIN_BBOX_IOU = 0.5
MIN_BOX_PX = 8
APPROX_EPS_FRAC = 0.0015  # of contour perimeter

QC_FIELDS = ["split", "stem", "idx", "cls", "box_w", "box_h", "mask_area", "mask_box_frac",
             "bbox_iou", "n_components", "n_points", "status"]


def read_boxes(label: Path, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    rows = [r.split() for r in label.read_text().splitlines() if r.strip()]
    if not rows:
        return np.zeros(0, int), np.zeros((0, 4))
    a = np.array(rows, dtype=np.float64)
    cls = a[:, 0].astype(int)
    cx, cy, bw, bh = a[:, 1] * w, a[:, 2] * h, a[:, 3] * w, a[:, 4] * h
    return cls, np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)


def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def merge_multi_segment(segments: list[np.ndarray]) -> np.ndarray:
    """Join several polygons into one by connecting closest points (Ultralytics convention)."""
    from ultralytics.data.converter import merge_multi_segment as _m
    return np.concatenate(_m([s.reshape(-1, 2) for s in segments]), axis=0)


def mask_to_polygon(mask: np.ndarray, box: np.ndarray, w: int, h: int):
    """Return (polygon Nx2 in pixels or None, stats dict)."""
    x1, y1, x2, y2 = box
    dx = max(2.0, DILATE_FRAC * (x2 - x1))
    dy = max(2.0, DILATE_FRAC * (y2 - y1))
    clip = np.zeros_like(mask)
    cx1, cy1 = int(max(0, np.floor(x1 - dx))), int(max(0, np.floor(y1 - dy)))
    cx2, cy2 = int(min(w, np.ceil(x2 + dx))), int(min(h, np.ceil(y2 + dy)))
    clip[cy1:cy2, cx1:cx2] = mask[cy1:cy2, cx1:cx2]
    area = int(clip.sum())
    st = {"mask_area": area, "mask_box_frac": area / max(1.0, (x2 - x1) * (y2 - y1)),
          "bbox_iou": 0.0, "n_components": 0, "n_points": 0}
    if area == 0:
        return None, st | {"status": "fallback_empty"}
    contours, _ = cv2.findContours(clip.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    keep = [c for c in contours if cv2.contourArea(c) >= MIN_COMPONENT_FRAC * area and len(c) >= 3]
    if not keep:
        keep = [max(contours, key=cv2.contourArea)]
    st["n_components"] = len(keep)
    ys, xs = np.nonzero(clip)
    st["bbox_iou"] = box_iou((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1), box)
    if st["mask_box_frac"] < MIN_MASK_BOX_FRAC:
        return None, st | {"status": "fallback_small"}
    if st["bbox_iou"] < MIN_BBOX_IOU:
        return None, st | {"status": "fallback_iou"}
    simp = [cv2.approxPolyDP(c, APPROX_EPS_FRAC * cv2.arcLength(c, True), True).reshape(-1, 2) for c in keep]
    simp = [s for s in simp if len(s) >= 3] or [keep[0].reshape(-1, 2)]
    poly = simp[0] if len(simp) == 1 else merge_multi_segment(simp)
    st["n_points"] = len(poly)
    return poly.astype(np.float64), st | {"status": "sam"}


def box_polygon(box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = box
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)


def fmt_row(c: int, poly: np.ndarray, w: int, h: int) -> str:
    p = poly.copy()
    p[:, 0] = np.clip(p[:, 0] / w, 0, 1)
    p[:, 1] = np.clip(p[:, 1] / h, 0, 1)
    return f"{c} " + " ".join(f"{v:.6f}" for v in p.reshape(-1))


def process_split(split: str, sam, device: str, force: bool, limit: int | None, qc_writer) -> None:
    img_dir, lbl_dir = SRC / split / "images", SRC / split / "labels"
    out_img, out_lbl = OUT / split / "images", OUT / split / "labels"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)
    images = sorted(p for p in img_dir.iterdir() if is_data_file(p))[:limit]
    t0 = time.time()
    for k, img_path in enumerate(images):
        dst_lbl = out_lbl / f"{img_path.stem}.txt"
        if not (out_img / img_path.name).exists():
            shutil.copyfile(img_path, out_img / img_path.name)
        if dst_lbl.exists() and not force:
            continue
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        cls, boxes = read_boxes(lbl_dir / f"{img_path.stem}.txt", w, h)
        if len(cls) == 0:
            dst_lbl.write_text("")
            continue
        prompt = [i for i, b in enumerate(boxes) if min(b[2] - b[0], b[3] - b[1]) >= MIN_BOX_PX]
        masks = {}
        if prompt:
            res = sam(img, bboxes=boxes[prompt].tolist(), verbose=False, device=device)[0]
            if res.masks is not None:
                data = res.masks.data.cpu().numpy() > 0.5
                assert data.shape[1:] == (h, w), f"mask shape {data.shape} != image {(h, w)}"
                if len(data) == len(prompt):
                    masks = {i: data[j] for j, i in enumerate(prompt)}
        rows = []
        for i, (c, b) in enumerate(zip(cls, boxes)):
            if i not in prompt:
                poly, st = None, {"mask_area": 0, "mask_box_frac": 0, "bbox_iou": 0, "n_components": 0,
                                  "n_points": 0, "status": "fallback_tiny"}
            elif i not in masks:
                poly, st = None, {"mask_area": 0, "mask_box_frac": 0, "bbox_iou": 0, "n_components": 0,
                                  "n_points": 0, "status": "fallback_empty"}
            else:
                poly, st = mask_to_polygon(masks[i].astype(np.uint8), b, w, h)
            if poly is None:
                poly = box_polygon(np.clip(b, [0, 0, 0, 0], [w, h, w, h]))
                st["n_points"] = 4
            rows.append(fmt_row(int(c), poly, w, h))
            qc_writer.writerow({"split": split, "stem": img_path.stem, "idx": i, "cls": int(c),
                                "box_w": round(b[2] - b[0], 1), "box_h": round(b[3] - b[1], 1),
                                **{k2: (round(v, 4) if isinstance(v, float) else v) for k2, v in st.items()}})
        dst_lbl.write_text("".join(r + "\n" for r in rows))
        if k % 200 == 0:
            el = time.time() - t0
            print(f"[{split}] {k + 1}/{len(images)}  {el / (k + 1):.2f}s/img", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=list(SPLITS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    from ultralytics import SAM
    sam = SAM(str(SAM_WEIGHTS))
    new = not QC_CSV.exists()
    with open(QC_CSV, "a", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=QC_FIELDS)
        if new:
            wr.writeheader()
        for split in args.splits:
            process_split(split, sam, args.device, args.force, args.limit, wr)
            f.flush()
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(DS2_NAMES))
    (OUT / "ds2r_seg.yaml").write_text(
        "# DS2-R with SAM 2.1-B pseudo-mask polygons (experiments/segmentation/make_sam_masks.py)\n"
        f"path: {OUT}\ntrain: train/images\nval: val/images\ntest: test/images\n\nnames:\n{names}\n")


if __name__ == "__main__":
    main()
