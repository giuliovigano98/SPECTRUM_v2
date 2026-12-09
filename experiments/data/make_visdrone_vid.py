"""Build the eval layout for VisDrone-VID test-dev (PROTOCOL.md §2, §5.2).

Every test-dev sequence becomes ``<dst>/<seq>/{images,labels,ignore}`` in the
same convention as ``datasets/SPECTRUM_video``: ``images/`` holds copies named
``frame_%05d.jpg`` for every Nth frame only (default 5th; all frames are
still encoded from the original sequence), ``labels/`` holds YOLO rows
``cls cx cy w h`` for categories 1-10, and ``ignore/`` holds crowd-style boxes
for VisDrone categories 0 (ignored regions) and 11 (others) plus score==0
objects. ``meta.json`` records the sequence resolution and frame count for the
runner's FFmpeg ``image2`` source.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2

from experiments.common import DATASETS

SRC = DATASETS / "VisDrone2019-VID" / "VisDrone2019-VID-test-dev" / "VisDrone2019-VID-test-dev"
DST = DATASETS / "VisDrone2019-VID_eval"
IGNORE_CATS = {0, 11}  # ignored regions, "others"


def convert_sequence(seq_dir: Path, ann_path: Path, dst: Path, every: int) -> dict:
    frames = sorted(seq_dir.glob("*.jpg"))
    assert frames, f"no jpgs in {seq_dir}"
    img = cv2.imread(str(frames[0]))
    H, W = img.shape[:2]
    n_frames = len(frames)

    labels: dict[int, list[str]] = {}
    ignores: dict[int, list[str]] = {}
    for line in ann_path.read_text().splitlines():
        if not line.strip():
            continue
        f = line.split(",")
        # VID format: <frame>,<target_id>,<x>,<y>,<w>,<h>,<score>,<cat>,<trunc>,<occ>
        n, x, y, w, h, score, cat = (int(f[0]) - 1, float(f[2]), float(f[3]),
                                   float(f[4]), float(f[5]), float(f[6]), int(f[7]))
        cx, cy, bw, bh = (x + w / 2) / W, (y + h / 2) / H, w / W, h / H
        if cat in IGNORE_CATS or score == 0:
            ignores.setdefault(n, []).append(f"{cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        else:
            labels.setdefault(n, []).append(f"{cat - 1} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

    img_out, lab_out, ign_out = dst / "images", dst / "labels", dst / "ignore"
    for d in (img_out, lab_out, ign_out):
        d.mkdir(parents=True, exist_ok=True)
    wanted = [n for n in range(n_frames) if n % every == 0]
    for n in wanted:
        stem = f"frame_{n:05d}"
        tgt = img_out / f"{stem}.jpg"
        if not tgt.exists():
            shutil.copy2(frames[n], tgt)
        (lab_out / f"{stem}.txt").write_text("\n".join(labels.get(n, [])) + "\n" if labels.get(n) else "")
        ig = ignores.get(n, [])
        if ig:
            (ign_out / f"{stem}.txt").write_text("\n".join(ig) + "\n")

    meta = {"sequence": seq_dir.name, "width": W, "height": H, "n_frames": n_frames,
            "eval_every": every, "n_eval_frames": len(wanted), "source_glob": "%07d.jpg",
            "source_dir": str(seq_dir)}
    (dst / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, default=SRC)
    p.add_argument("--dst", type=Path, default=DST)
    p.add_argument("--every", type=int, default=5)
    args = p.parse_args()

    seq_root, ann_root = args.src / "sequences", args.src / "annotations"
    for seq_dir in sorted(seq_root.iterdir()):
        if not seq_dir.is_dir():
            continue
        meta = convert_sequence(seq_dir, ann_root / f"{seq_dir.name}.txt", args.dst / seq_dir.name, args.every)
        print(f"{meta['sequence']}: {meta['width']}x{meta['height']} {meta['n_frames']}f -> "
              f"{meta['n_eval_frames']} eval frames")


if __name__ == "__main__":
    main()
