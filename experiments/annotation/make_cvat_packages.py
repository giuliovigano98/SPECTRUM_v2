"""Build CVAT import packages ("Ultralytics YOLO" formats) for the annotation protocol.

Archive layout (CVAT docs, Ultralytics YOLO family)::

    archive.zip/
    ├── data.yaml          # path: ./ , train: train.txt , names: {0: .., ...}
    ├── train.txt          # image paths relative to root: images/train/<file>
    ├── images/train/      # subset dir (we always use "train" for a single task)
    └── labels/train/      # YOLO txt, may be empty / absent for background

Subcommands
    A   150-image DS2R-human mask-verification package (segmentation).
    B   48 empty-label DS2-R test images, background audit (detection, + `ignore`).
    C   video.mp4 frames 0,10,...,2480, pre-labelled by a detector (detection).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
import yaml

from experiments.common import DATASETS, DS2_NAMES, REPO, WEIGHTS, is_data_file

SRC = DATASETS / "DS2R"
SEG = DATASETS / "DS2R_seg"
ANNOT = REPO / "experiments" / "annotation"
OUT_DIR = WORK_DIR = REPO / "experiments" / "work" / "cvat"
STEMS_FILE = ANNOT / "ds2r_human_stems.txt"
N_A, PER_CLASS = 150, 13
SUBSET = "train"


def _label_rows(p: Path) -> list[str]:
    if not p.exists():
        return []
    return [ln.strip() for ln in p.read_text().splitlines() if ln.strip()]


def _classes_of(stem_labels: dict[str, list[str]]) -> dict[str, set[int]]:
    return {s: {int(float(r.split()[0])) for r in rows} for s, rows in stem_labels.items()}


def select_task_a() -> list[str]:
    """Deterministic selection per ANNOTATION_PROTOCOL.md (seed 0)."""
    lbl_dir = SRC / "test" / "labels"
    img_stems = {p.stem for p in (SRC / "test" / "images").iterdir() if is_data_file(p)}
    labelled = {s: _label_rows(lbl_dir / f"{s}.txt") for s in sorted(img_stems)}
    labelled = {s: r for s, r in labelled.items() if r}  # background never selected
    cls_of = _classes_of(labelled)

    counts = {c: sum(c in v for v in cls_of.values()) for c in range(len(DS2_NAMES))}
    order = sorted(counts, key=lambda c: (counts[c], c))  # ascending image count, id tiebreak

    rng = np.random.default_rng(0)
    selected: list[str] = []
    sel_set: set[str] = set()
    for c in order:
        cand = sorted(s for s, cs in cls_of.items() if c in cs and s not in sel_set)
        if not cand:
            continue
        take = rng.permutation(len(cand))[:PER_CLASS]
        for i in take:
            selected.append(cand[int(i)])
            sel_set.add(cand[int(i)])
    if len(selected) < N_A:
        cand = sorted(s for s in labelled if s not in sel_set)
        take = rng.permutation(len(cand))[: N_A - len(selected)]
        for i in take:
            selected.append(cand[int(i)])
            sel_set.add(cand[int(i)])
    return sorted(selected)


def _write_package(out_zip: Path, items: list[tuple[Path, list[str]]], names: list[str],
                   kind: str, tmp: Path) -> Path:
    """items: (image_path, yolo_label_rows). kind: 'det' or 'seg' (only affects nothing but docs)."""
    root = tmp / out_zip.stem
    img_d, lbl_d = root / "images" / SUBSET, root / "labels" / SUBSET
    img_d.mkdir(parents=True)
    lbl_d.mkdir(parents=True)
    lines = []
    for img_path, rows in items:
        shutil.copyfile(img_path, img_d / img_path.name)
        if rows:
            (lbl_d / f"{img_path.stem}.txt").write_text("\n".join(rows) + "\n")
        lines.append(f"images/{SUBSET}/{img_path.name}")
    (root / f"{SUBSET}.txt").write_text("\n".join(sorted(lines)) + "\n")
    (root / "data.yaml").write_text(yaml.safe_dump(
        {"path": "./", "train": f"{SUBSET}.txt",
         "names": {i: n for i, n in enumerate(names)}}, sort_keys=False))
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(root))
    return out_zip


def cmd_a(out: Path) -> Path:
    stems = select_task_a()
    STEMS_FILE.write_text("\n".join(stems) + "\n")
    cls_of = _classes_of({s: _label_rows(SRC / "test" / "labels" / f"{s}.txt") for s in stems})
    per = {DS2_NAMES[c]: sum(c in v for v in cls_of.values()) for c in range(len(DS2_NAMES))}
    print("[A] selection:", ", ".join(f"{k}={v}" for k, v in per.items() if v))
    print(f"[A] {len(stems)} stems -> {STEMS_FILE}")
    img_dir = SRC / "test" / "images"
    items = []
    for s in stems:
        imgs = [p for p in img_dir.iterdir() if p.stem == s and is_data_file(p)]
        items.append((imgs[0], _label_rows(SEG / "test" / "labels" / f"{s}.txt")))
    with tempfile.TemporaryDirectory() as td:
        z = _write_package(out, items, DS2_NAMES, "seg", Path(td))
    print(f"[A] wrote {z} ({z.stat().st_size / 1e6:.1f} MB)")
    return z


def cmd_b(out: Path) -> Path:
    lbl_dir, img_dir = SRC / "test" / "labels", SRC / "test" / "images"
    stems = sorted(p.stem for p in img_dir.iterdir()
                   if is_data_file(p) and not _label_rows(lbl_dir / f"{p.stem}.txt"))
    print(f"[B] {len(stems)} empty-label test images")
    items = [([p for p in img_dir.iterdir() if p.stem == s and is_data_file(p)][0], []) for s in stems]
    with tempfile.TemporaryDirectory() as td:
        z = _write_package(out, items, DS2_NAMES + ["ignore"], "det", Path(td))
    print(f"[B] wrote {z} ({z.stat().st_size / 1e6:.1f} MB)")
    return z


def cmd_c(out: Path, model_path: str, video: Path, dst_images: Path | None) -> Path:
    dst = dst_images or (DATASETS / "SPECTRUM_video" / "images")
    dst.mkdir(parents=True, exist_ok=True)
    for p in dst.glob("frame_*.png"):
        p.unlink()
    # exact source-frame indices 0,10,...,2480 via ffmpeg select filter (n = decoded frame no.)
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video),
         "-vf", "select='not(mod(n\\,10))'", "-vsync", "0",
         "-start_number", "0", str(dst / "frame_%05d.png")],
        check=True)
    # rename so the stem carries the *source* frame index (0,10,20,...).
    # Two passes: targets collide with existing sequential names otherwise.
    seq = sorted(dst.glob("frame_*.png"))
    for i, p in enumerate(seq):
        p.rename(p.with_name(f".tmp_{i}.png"))
    for i, p in enumerate(sorted(dst.glob(".tmp_*.png"), key=lambda q: int(q.stem.split("_")[1]))):
        p.rename(dst / f"frame_{i * 10:05d}.png")
    frames = sorted(dst.glob("frame_*.png"))
    assert len(frames) == 249, f"expected 249 frames, got {len(frames)}"
    # cross-check frame indices against cv2 seeking
    cap = cv2.VideoCapture(str(video))
    for fr in (0, 1240, 2480):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
        ok, a = cap.read()
        b = cv2.imread(str(dst / f"frame_{fr:05d}.png"))
        # PNG is lossless; small pixel deltas are decoder YUV->RGB rounding
        assert ok and a.shape == b.shape and np.abs(a.astype(int) - b.astype(int)).max() < 8, \
            f"frame {fr} mismatch"
    cap.release()
    print(f"[C] extracted {len(frames)} frames to {dst}")

    from ultralytics import YOLO
    det = YOLO(model_path)
    items = []
    for f in frames:
        r = det.predict(str(f), conf=0.10, imgsz=640, rect=False, nms=False, verbose=False)[0]
        h, w = r.orig_shape
        rows = []
        for b in r.boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
            bw, bh = (x2 - x1) / w, (y2 - y1) / h
            rows.append(f"{int(b.cls)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        items.append((f, rows))
    with tempfile.TemporaryDirectory() as td:
        z = _write_package(out, items, DS2_NAMES + ["ignore"], "det", Path(td))
    print(f"[C] wrote {z} ({z.stat().st_size / 1e6:.1f} MB)")
    return z


def write_labels_json() -> Path:
    labels = [
        {"name": n, "attributes": [
            {"name": "unresolvable", "mutable": True, "input_type": "checkbox",
             "default_value": "false", "values": ["true", "false"]}]}
        for n in DS2_NAMES]
    labels.append({"name": "ignore", "attributes": []})
    labels.append({"name": "missing_objects", "type": "tag", "attributes": []})
    out = ANNOT / "cvat_labels.json"
    import json
    out.write_text(json.dumps(labels, indent=2) + "\n")
    print(f"labels JSON -> {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["A", "B", "C", "labels"])
    ap.add_argument("--model", default=str(WEIGHTS / "yolo26s.pt"))
    ap.add_argument("--video", type=Path, default=REPO / "video.mp4")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--images", type=Path, default=None, help="frame output dir (C; default datasets/SPECTRUM_video/images)")
    args = ap.parse_args()
    if args.task == "A":
        cmd_a(args.out or OUT_DIR / "A.zip")
    elif args.task == "B":
        cmd_b(args.out or OUT_DIR / "B.zip")
    elif args.task == "C":
        cmd_c(args.out or OUT_DIR / "C.zip", args.model, args.video, args.images)
    elif args.task == "labels":
        write_labels_json()


if __name__ == "__main__":
    main()
