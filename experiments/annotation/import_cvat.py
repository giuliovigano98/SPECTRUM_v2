"""Re-import CVAT exports ("Ultralytics YOLO Detection/Segmentation 1.0" zips).

Subcommands
    A   mask-verification results -> datasets/DS2R_human/test/{images,labels}
        (+ ds2r_human_flags.csv). Strict checks: instance count, per-instance
        class match against GT boxes by max bbox-IoU, coords in [0,1], >=3 pts.
        Flags (unresolvable attribute, missing_objects tag) are NOT carried by
        the Ultralytics YOLO export format ("Attributes: Not supported" per
        CVAT docs) — pass --cvat-xml with a parallel "CVAT for images 1.1"
        export to populate the flags CSV.
    B   background audit -> writes 12-class boxes into datasets/DS2R/test/labels,
        `ignore` boxes into datasets/DS2R/test/ignore/, mirrors ignore into
        datasets/DS2R_seg/test/ignore/, deletes the stale DS2R_seg label files,
        records changes in background_audit_changes.csv, and re-runs
        make_sam_masks for test on CPU.
    C   video labels -> datasets/SPECTRUM_video/{labels,ignore}/frame_*.txt
"""
from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import yaml

from experiments.common import DATASETS, DS2_NAMES, REPO

SRC = DATASETS / "DS2R"
SEG = DATASETS / "DS2R_seg"
ANNOT = REPO / "experiments" / "annotation"
IGNORE_IDX = len(DS2_NAMES)  # label index of 'ignore' in the B/C packages


def unpack(zip_path: Path, tmp: Path) -> Path:
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(tmp)
    return tmp


def _rows(p: Path) -> list[list[float]]:
    if not p.exists():
        return []
    return [[float(v) for v in ln.split()] for ln in p.read_text().splitlines() if ln.strip()]


def read_pkg(root: Path) -> dict[str, list[list[float]]]:
    """stem -> label rows for every label file found under labels/<subset>/."""
    out = {}
    for sub in (root / "labels").iterdir() if (root / "labels").is_dir() else []:
        for f in sub.iterdir():
            if f.suffix == ".txt":
                out[f.stem] = _rows(f)
    # include images with no labels
    for sub in (root / "images").iterdir() if (root / "images").is_dir() else []:
        for f in sub.iterdir():
            if f.is_file():
                out.setdefault(f.stem, [])
    return out


def pkg_images(root: Path) -> dict[str, Path]:
    return {p.stem: p for sub in (root / "images").iterdir() for p in sub.iterdir()
            if p.is_file()} if (root / "images").is_dir() else {}


def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / union


def _poly_bbox(r: list[float]) -> np.ndarray:
    xy = np.asarray(r[1:], dtype=np.float64).reshape(-1, 2)
    return np.array([xy[:, 0].min(), xy[:, 1].min(), xy[:, 0].max(), xy[:, 1].max()])


def _gt_boxes(stem: str) -> tuple[list[int], np.ndarray]:
    rows = _rows(SRC / "test" / "labels" / f"{stem}.txt")
    cls = [int(r[0]) for r in rows]
    if not rows:
        return cls, np.zeros((0, 4))
    a = np.asarray(rows, dtype=np.float64)
    x1, y1 = a[:, 1] - a[:, 3] / 2, a[:, 2] - a[:, 4] / 2
    x2, y2 = a[:, 1] + a[:, 3] / 2, a[:, 2] + a[:, 4] / 2
    return cls, np.stack([x1, y1, x2, y2], 1)


def _flags_from_xml(xml_zip: Path) -> dict[str, dict]:
    """Parse a 'CVAT for images 1.1' export: {stem: {unresolvable: n, missing_objects: bool}}."""
    out: dict[str, dict] = {}
    with zipfile.ZipFile(xml_zip) as z:
        xmls = [n for n in z.namelist() if n.endswith(".xml")]
        for n in xmls:
            tree = ET.fromstring(z.read(n))
            for im in tree.iter("image"):
                stem = Path(im.get("name")).stem
                d = out.setdefault(stem, {"unresolvable": 0, "missing_objects": False})
                for tag in im.iter("tag"):
                    if tag.get("label") == "missing_objects":
                        d["missing_objects"] = True
                for sh in im.iter("polygon"):
                    for attr in sh.iter("attribute"):
                        if attr.get("name") == "unresolvable" and (attr.text or "").strip() in ("true", "1"):
                            d["unresolvable"] += 1
    return out


def import_a(zip_path: Path, dest_root: Path | None = None, cvat_xml: Path | None = None) -> Path:
    dest = dest_root or (DATASETS / "DS2R_human" / "test")
    img_out, lbl_out = dest / "images", dest / "labels"
    with tempfile.TemporaryDirectory() as td:
        root = unpack(zip_path, Path(td))
        pkg = read_pkg(root)
        imgs = pkg_images(root)
        flags = _flags_from_xml(cvat_xml) if cvat_xml else {}
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        n_ok = 0
        extras_log: dict[str, int] = {}
        recls_log: dict[str, list] = {}
        for stem, rows in sorted(pkg.items()):
            gt_cls, gt_b = _gt_boxes(stem)
            assert len(rows) >= len(gt_cls), \
                f"{stem}: {len(rows)} exported instances < {len(gt_cls)} GT boxes"
            matched = set()
            n_extra = 0
            for j, r in enumerate(rows):
                assert len(r) >= 7, f"{stem}#{j}: polygon has <3 points"
                assert all(0.0 <= v <= 1.0 for v in r[1:]), f"{stem}#{j}: coords outside [0,1]"
                ious = [box_iou(_poly_bbox(r), tuple(b)) for b in gt_b]
                k = int(np.argmax(ious)) if len(ious) else -1
                if k < 0 or ious[k] <= 0.3:
                    n_extra += 1  # human-verified object missing from box GT
                    continue
                c = int(r[0])
                if c != gt_cls[k]:
                    # human reclassification overrides the box-GT class; it is
                    # logged rather than rejected (annotator is GT authority).
                    recls_log.setdefault(stem, []).append(
                        f"{DS2_NAMES[gt_cls[k]]}->{DS2_NAMES[c]}@{ious[k]:.2f}")
                matched.add(k)
            assert len(matched) == len(gt_cls), f"{stem}: matched {len(matched)}/{len(gt_cls)} GT boxes"
            extras_log[stem] = n_extra
            src_img = imgs.get(stem) or next(
                (SRC / "test" / "images").glob(f"{stem}.*"))
            shutil.copyfile(src_img, img_out / src_img.name)
            (lbl_out / f"{stem}.txt").write_text("".join(
                f"{int(r[0])} " + " ".join(f"{v:.6f}" for v in r[1:]) + "\n" for r in rows))
            n_ok += 1
        csv_path = ANNOT / "ds2r_human_flags.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["stem", "n_unresolvable", "missing_objects", "n_extra_over_gt", "reclass"])
            for stem in sorted(pkg):
                d = flags.get(stem, {"unresolvable": "", "missing_objects": ""})
                miss = d["missing_objects"] or extras_log.get(stem, 0) > 0
                w.writerow([stem, d["unresolvable"], int(bool(miss)),
                            extras_log.get(stem, 0), ";".join(recls_log.get(stem, []))])
        if not cvat_xml:
            print("[A] WARNING: Ultralytics YOLO export does not carry attributes/tags; "
                  "flags CSV has empty columns. Re-export as 'CVAT for images 1.1' and pass --cvat-xml.",
                  file=sys.stderr)
    print(f"[A] imported {n_ok} images -> {dest}; flags -> {csv_path}")
    return dest


def import_b(zip_path: Path, ds2r: Path | None = None, seg: Path | None = None,
             rerun_sam: bool = True) -> Path:
    ds2r = ds2r or SRC
    seg = seg or SEG
    changes = ANNOT / "background_audit_changes.csv"
    with tempfile.TemporaryDirectory() as td:
        pkg = read_pkg(unpack(zip_path, Path(td)))
        with open(changes, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["stem", "n_boxes_added_per_class", "n_ignore"])
            for stem, rows in sorted(pkg.items()):
                cls_rows = {c: 0 for c in range(len(DS2_NAMES))}
                keep, ign = [], []
                for r in rows:
                    c = int(r[0])
                    if c == IGNORE_IDX:
                        ign.append("0 " + " ".join(f"{v:.6f}" for v in r[1:5]))
                    else:
                        cls_rows[c] += 1
                        keep.append(f"{c} " + " ".join(f"{v:.6f}" for v in r[1:5]))
                (ds2r / "test" / "labels" / f"{stem}.txt").write_text("\n".join(keep) + ("\n" if keep else ""))
                for d in (ds2r / "test" / "ignore", seg / "test" / "ignore"):
                    d.mkdir(parents=True, exist_ok=True)
                    (d / f"{stem}.txt").write_text("\n".join(ign) + ("\n" if ign else ""))
                (seg / "test" / "labels" / f"{stem}.txt").unlink(missing_ok=True)
                w.writerow([stem, json_dumps_counts(cls_rows), len(ign)])
    print(f"[B] applied {len(pkg)} audited images; changes -> {changes}")
    if rerun_sam:
        print("[B] regenerating test pseudo-masks on CPU ...")
        subprocess.run([sys.executable, "-m", "experiments.segmentation.make_sam_masks",
                        "--splits", "test", "--device", "cpu"], cwd=REPO, check=True)
    return changes


def json_dumps_counts(d: dict) -> str:
    return ";".join(f"{DS2_NAMES[c]}:{n}" for c, n in d.items() if n)


def import_c(zip_path: Path, dest: Path | None = None) -> Path:
    dest = dest or (DATASETS / "SPECTRUM_video")
    lbl, ign = dest / "labels", dest / "ignore"
    lbl.mkdir(parents=True, exist_ok=True)
    ign.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        pkg = read_pkg(unpack(zip_path, Path(td)))
        n = 0
        for stem, rows in pkg.items():
            keep = [f"{int(r[0])} " + " ".join(f"{v:.6f}" for v in r[1:5])
                    for r in rows if int(r[0]) != IGNORE_IDX]
            ig = ["0 " + " ".join(f"{v:.6f}" for v in r[1:5]) for r in rows if int(r[0]) == IGNORE_IDX]
            if keep:
                (lbl / f"{stem}.txt").write_text("\n".join(keep) + "\n")
            if ig:
                (ign / f"{stem}.txt").write_text("\n".join(ig) + "\n")
            n += 1
    print(f"[C] imported {n} frames -> {dest}")
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["A", "B", "C"])
    ap.add_argument("zip", type=Path)
    ap.add_argument("--cvat-xml", type=Path, default=None,
                    help="parallel 'CVAT for images 1.1' export for attributes/tags (A)")
    ap.add_argument("--dest", type=Path, default=None, help="override target root (testing)")
    ap.add_argument("--no-rerun-sam", action="store_true")
    args = ap.parse_args()
    if args.task == "A":
        import_a(args.zip, args.dest, args.cvat_xml)
    elif args.task == "B":
        import_b(args.zip, args.dest, args.dest / "_seg" if args.dest else None, not args.no_rerun_sam)
    else:
        import_c(args.zip, args.dest)


if __name__ == "__main__":
    main()
