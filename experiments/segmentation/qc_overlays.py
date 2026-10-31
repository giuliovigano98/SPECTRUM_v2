"""QC overlays for SAM pseudo-masks.

Draws GT boxes (green, 2 px) from ``datasets/DS2R/<split>/labels`` and the
generated polygon (red fill alpha 0.4 + red outline) from
``datasets/DS2R_seg/<split>/labels``, annotated with class name + QC status
from ``experiments/data/sam_qc.csv`` (last row wins on duplicates). Selected
images are composed into contact sheets of 10 (2 rows x 5, each cell
letterboxed to 360x360) written as ``sheet_<k>.jpg`` in ``--out``.

Usage:
    python -m experiments.segmentation.qc_overlays --split test --n 40
    python -m experiments.segmentation.qc_overlays --split test --stems 000001 000002
    python -m experiments.segmentation.qc_overlays --split val --status fallback_iou
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import cv2
import numpy as np

from experiments.common import DATASETS, DS2_NAMES, REPO, is_data_file

SRC = DATASETS / "DS2R"
SEG = DATASETS / "DS2R_seg"
QC_CSV = REPO / "experiments" / "data" / "sam_qc.csv"
CELL = 360
COLS, ROWS = 5, 2


def load_status(split: str) -> dict[tuple[str, int], str]:
    """Map (stem, idx) -> status; later rows overwrite earlier ones."""
    out: dict[tuple[str, int], str] = {}
    if not QC_CSV.exists():
        return out
    for r in csv.DictReader(open(QC_CSV)):
        if r["split"] == split:
            out[(r["stem"], int(r["idx"]))] = r["status"]
    return out


def read_yolo_rows(label: Path) -> list[list[float]]:
    if not label.exists():
        return []
    return [[float(v) for v in ln.split()] for ln in label.read_text().splitlines() if ln.strip()]


def render(img_path: Path, split: str, status: dict[tuple[str, int], str]) -> np.ndarray:
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    stem = img_path.stem
    overlay = img.copy()
    gt_rows = read_yolo_rows(SRC / split / "labels" / f"{stem}.txt")
    seg_rows = read_yolo_rows(SEG / split / "labels" / f"{stem}.txt")
    for i, row in enumerate(seg_rows):
        c = int(row[0])
        pts = (np.array(row[1:], dtype=np.float64).reshape(-1, 2) * [w, h]).astype(np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(overlay, [pts], (0, 0, 255))
    img = cv2.addWeighted(overlay, 0.4, img, 0.6, 0)
    for i, row in enumerate(seg_rows):
        c = int(row[0])
        pts = (np.array(row[1:], dtype=np.float64).reshape(-1, 2) * [w, h]).astype(np.int32)
        st = status.get((stem, i), "?")
        name = DS2_NAMES[c] if c < len(DS2_NAMES) else str(c)
        if len(pts) >= 3:
            cv2.polylines(img, [pts], True, (0, 0, 255), 2)
            tx, ty = pts[:, 0].min(), max(14, pts[:, 1].min() - 4)
        else:
            tx, ty = 4, 14 + 16 * i
        cv2.putText(img, f"{name}:{st}", (int(tx), int(ty)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 0, 255), 1, cv2.LINE_AA)
    for row in gt_rows:
        cx, cy, bw, bh = row[1] * w, row[2] * h, row[3] * w, row[4] * h
        p1 = (int(cx - bw / 2), int(cy - bh / 2))
        p2 = (int(cx + bw / 2), int(cy + bh / 2))
        cv2.rectangle(img, p1, p2, (0, 255, 0), 2)
    return img


def letterbox(img: np.ndarray, size: int = CELL) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(size / w, size / h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    out = np.full((size, size, 3), 32, np.uint8)
    y, x = (size - nh) // 2, (size - nw) // 2
    out[y:y + nh, x:x + nw] = cv2.resize(img, (nw, nh))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=("train", "val", "test"))
    ap.add_argument("--n", type=int, default=None, help="random sample size (seed 0)")
    ap.add_argument("--stems", nargs="+", default=None)
    ap.add_argument("--status", default=None, help="keep only images having an instance with this status")
    ap.add_argument("--out", type=Path, default=REPO / "experiments" / "work" / "sam_qc")
    args = ap.parse_args()

    status = load_status(args.split)
    img_dir = SRC / args.split / "images"
    images = sorted(p for p in img_dir.iterdir() if is_data_file(p))
    seg_lbl = SEG / args.split / "labels"
    images = [p for p in images if (seg_lbl / f"{p.stem}.txt").exists()]
    if args.status:
        keep_stems = {s for (s, _i), st in status.items() if st == args.status}
        images = [p for p in images if p.stem in keep_stems]
    if args.stems:
        wanted = set(args.stems)
        images = [p for p in images if p.stem in wanted]
    elif args.n is not None:
        random.seed(0)
        images = random.sample(images, min(args.n, len(images)))

    args.out.mkdir(parents=True, exist_ok=True)
    per = COLS * ROWS
    paths = []
    for k in range(0, len(images), per):
        batch = images[k:k + per]
        cells = [letterbox(render(p, args.split, status)) for p in batch]
        cells += [np.full((CELL, CELL, 3), 16, np.uint8)] * (per - len(cells))
        sheet = np.vstack([np.hstack(cells[r * COLS:(r + 1) * COLS]) for r in range(ROWS)])
        out = args.out / f"sheet_{k // per}.jpg"
        cv2.imwrite(str(out), sheet)
        paths.append(out)
    print(f"{len(images)} images -> {len(paths)} sheet(s) in {args.out}")
    for p in paths:
        print(p)


if __name__ == "__main__":
    main()
