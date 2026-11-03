"""Build DS3-ext, the external test set (PROTOCOL.md §2; deviation logged in DEVIATIONS.md).

DS3's ``test_labels.csv`` is an exact subset of ``train_labels.csv``, so its split carries no
meaning. DS3 is never used for training: every annotated image (``train_labels.csv``) is
used, minus images that are near-duplicates of *any* DS2 image (same criteria as DS2-R:
pHash Hamming <= 8 incl. mirror, SSCD cosine >= 0.60, or identical MD5).

Class map onto the DS2 taxonomy: military tank -> 2, military truck -> 3,
military aircraft -> 10, military helicopter -> 10 (DS2 'military_aircraft' covers planes
and helicopters), civilian car -> 7. 'civilian aircraft' boxes are removed from the ground
truth: predictions on them therefore count as false positives of the predicted class.

Usage: python -m experiments.data.make_ds3_ext [--force]
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import torch

from experiments.common import DATASETS, DS2_NAMES, REPO
from experiments.data.make_ds2r import EMB_CACHE, SSCD_SIZE, SSCD_WEIGHTS, _hash_one, load_hashes

SRC = REPO / "DS3"
CSV_PATH = SRC / "Labels" / "CSV Format" / "train_labels.csv"
OUT = DATASETS / "DS3_ext"
REPORT = REPO / "experiments" / "data" / "ds3_ext_report.json"
MANIFEST = REPO / "experiments" / "data" / "ds3_ext_manifest.csv"
CLASS_MAP = {"military tank": 2, "military truck": 3, "military aircraft": 10,
             "military helicopter": 10, "civilian car": 7}
DROPPED_CLASS = "civilian aircraft"
PHASH_T, SSCD_T = 8, 0.60


def sscd_embed(paths: list) -> np.ndarray:
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = torch.jit.load(str(SSCD_WEIGHTS), map_location="cpu").to(dev).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    out = np.zeros((len(paths), 512), np.float32)
    with torch.no_grad():
        for b0 in range(0, len(paths), 64):
            batch = []
            for p in paths[b0:b0 + 64]:
                img = cv2.imread(str(p))
                batch.append(cv2.cvtColor(cv2.resize(img, (SSCD_SIZE, SSCD_SIZE), interpolation=cv2.INTER_AREA),
                                          cv2.COLOR_BGR2RGB))
            x = torch.from_numpy(np.stack(batch)).to(dev).permute(0, 3, 1, 2).float().div(255)
            x = (x - mean) / std
            e = model(x) + model(torch.flip(x, dims=[3]))
            out[b0:b0 + 64] = torch.nn.functional.normalize(e, dim=1).cpu().numpy()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(CSV_PATH)))
    key = lambda r: (r["filename"], r["class"], r["xmin"], r["ymin"], r["xmax"], r["ymax"])
    seen, uniq = set(), []
    for r in rows:
        if key(r) not in seen:
            seen.add(key(r)); uniq.append(r)
    by_file: dict[str, list] = {}
    for r in uniq:
        by_file.setdefault(r["filename"], []).append(r)
    missing = sorted(f for f in by_file if not (SRC / "Images" / f).exists())
    files = sorted(f for f in by_file if f not in set(missing))
    paths = [SRC / "Images" / f for f in files]

    # --- near-duplicates of DS2
    with ProcessPoolExecutor(8) as ex:
        h = list(ex.map(_hash_one, [str(p) for p in paths], chunksize=32))
    ds2 = [r for r in load_hashes() if r["phash"]]
    ds2_idx = [i for i, r in enumerate(load_hashes()) if r["phash"]]
    ds2_ph = np.array([int(r["phash"], 16) for r in ds2], dtype=np.uint64)
    ds2_md5 = {r["md5"] for r in ds2}
    ds2_emb = torch.from_numpy(np.load(EMB_CACHE)[ds2_idx])
    emb = torch.from_numpy(sscd_embed(paths))
    reason = {}
    for i, (_, md5, ph, phf, _, _) in enumerate(h):
        if ph < 0:
            reason[files[i]] = "undecodable"; continue
        d = np.minimum(np.bitwise_count(np.uint64(ph) ^ ds2_ph), np.bitwise_count(np.uint64(phf) ^ ds2_ph))
        if md5 in ds2_md5:
            reason[files[i]] = "md5_duplicate_of_DS2"
        elif d.min() <= PHASH_T:
            reason[files[i]] = f"phash<= {PHASH_T}"
        elif float((emb[i:i + 1] @ ds2_emb.T).max()) >= SSCD_T:
            reason[files[i]] = f"sscd>= {SSCD_T}"

    if OUT.exists():
        if not args.force:
            raise SystemExit(f"{OUT} exists; pass --force")
        shutil.rmtree(OUT)
    (OUT / "test" / "images").mkdir(parents=True)
    (OUT / "test" / "labels").mkdir(parents=True)
    kept_cls, dropped_boxes, man = Counter(), 0, []
    for f, p in zip(files, paths):
        if f in reason:
            man.append([f, "excluded", reason[f], 0]); continue
        out_rows = []
        for r in by_file[f]:
            if r["class"] == DROPPED_CLASS:
                dropped_boxes += 1; continue
            W, H = float(r["width"]), float(r["height"])
            x1, y1, x2, y2 = (float(r[k]) for k in ("xmin", "ymin", "xmax", "ymax"))
            c = CLASS_MAP[r["class"]]
            kept_cls[DS2_NAMES[c]] += 1
            out_rows.append(f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
        stem = p.stem
        shutil.copyfile(p, OUT / "test" / "images" / p.name)
        (OUT / "test" / "labels" / f"{stem}.txt").write_text("".join(x + "\n" for x in out_rows))
        man.append([f, "kept", "", len(out_rows)])
    with open(MANIFEST, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["filename", "status", "reason", "n_boxes"]); w.writerows(man)
    rep = {"images_annotated": len(files), "annotated_but_image_missing": missing, "csv_rows": len(rows), "exact_duplicate_rows_removed": len(rows) - len(uniq),
           "excluded": dict(Counter(v.split()[0] for v in reason.values())),
           "images_kept": sum(1 for m in man if m[1] == "kept"),
           "civilian_aircraft_boxes_removed": dropped_boxes, "instances_kept": dict(kept_cls),
           "criteria": {"phash": PHASH_T, "sscd": SSCD_T}}
    REPORT.write_text(json.dumps(rep, indent=2))
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(DS2_NAMES))
    (OUT / "ds3_ext.yaml").write_text(f"path: {OUT}\ntrain: test/images\nval: test/images\ntest: test/images\n\nnames:\n{names}\n")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
