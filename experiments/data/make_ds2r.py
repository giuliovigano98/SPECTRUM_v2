"""Build DS2-R: a stratified, leakage-free 80/10/10 re-split of the DS2 dataset.

Why: the official DS2 split has no `weapon`, `civilian` or `military_warship`
instances in its test split, and may contain near-duplicate images across
splits. DS2-R fixes both.

Procedure (all deterministic, seed ``SEED``):
  1. Inventory every image of the official train/val/test splits.
  2. Clean labels: YOLO boxes kept; polygon rows converted to their tight
     bounding box; invalid/degenerate rows dropped; exact duplicate rows removed;
     boxes clipped to the image. Images whose label file is missing are
     background images only if their original label file (moved by an earlier
     cleaning step to ``DS2/_bad_labels/<stem>__invalid.txt``) is empty.
     Images in ``EXCLUDE`` are removed.
  3. Hash every image: MD5 of the bytes and a 64-bit DCT perceptual hash
     (pHash, as in the `imagehash` library) of the image and of its horizontal
     mirror. Images whose min(pHash distance, mirrored-pHash distance) <= T, or
     with identical MD5, are joined into the same group (union-find).
  4. Iterative multi-label stratification (Sechidis et al., ECML-PKDD 2011) at
     group level on per-class image presence, so all near-duplicates land in
     the same split and every class is represented in every split.
  5. Materialise ``datasets/DS2R/{train,val,test}/{images,labels}`` (images are
     byte-copied: the exFAT volume has no symlinks), a YOLO data YAML, a
     manifest CSV and a JSON report (incl. leakage statistics of the official
     split).

Usage:
  python -m experiments.data.make_ds2r hash            # cache hashes
  python -m experiments.data.make_ds2r embed           # cache SSCD descriptors
  python -m experiments.data.make_ds2r analyze -t 8 -e 0.75   # inspect grouping only
  python -m experiments.data.make_ds2r build -t 8 -e 0.75     # split + materialise
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.fft import dct

from experiments.common import DATASETS, DS2_NAMES, IMG_SUFFIXES, NC, REPO, SPLITS, WEIGHTS, WORK, is_data_file

SRC = REPO / "DS2"
BAD_LABELS = SRC / "_bad_labels"
OUT = DATASETS / "DS2R"
HASH_CACHE = WORK / "ds2_hashes.csv"
EMB_CACHE = WORK / "ds2_sscd.npy"
SSCD_WEIGHTS = WEIGHTS / "sscd_disc_mixup.torchscript.pt"
SSCD_SIZE = 288
MANIFEST = REPO / "experiments" / "data" / "ds2r_manifest.csv"
REPORT = REPO / "experiments" / "data" / "ds2r_report.json"
FRACTIONS = {"train": 0.8, "val": 0.1, "test": 0.1}
SEED = 20261031
EXCLUDE = {
    "000003": "label file corrupted (class names written into coordinates); "
    "original kept at DS2/_bad_labels/000003__invalid.txt",
}


# --------------------------------------------------------------------------- inventory
def inventory() -> list[tuple[str, str, Path]]:
    items = []
    for split in SPLITS:
        for p in sorted((SRC / split / "images").iterdir()):
            if is_data_file(p) and p.suffix.lower() in IMG_SUFFIXES:
                items.append((p.stem, split, p))
    stems = [s for s, _, _ in items]
    assert len(stems) == len(set(stems)), "image stems are not unique across splits"
    return items


# --------------------------------------------------------------------------- labels
def clean_label(stem: str, split: str) -> tuple[list[str] | None, str, Counter]:
    """Return (cleaned YOLO rows or None if excluded, status, row statistics)."""
    st: Counter = Counter()
    if stem in EXCLUDE:
        return None, "excluded", st
    path = SRC / split / "labels" / f"{stem}.txt"
    if not path.exists():
        bad = BAD_LABELS / f"{stem}__invalid.txt"
        if bad.exists() and not bad.read_text().strip():
            return [], "background", st
        raise RuntimeError(f"{stem}: no label file and no empty _bad_labels entry")

    rows = []
    for raw in path.read_text().splitlines():
        p = raw.split()
        if not p:
            continue
        try:
            vals = [float(v) for v in p]
        except ValueError:
            st["dropped_unparseable"] += 1
            continue
        c = vals[0]
        coords = np.asarray(vals[1:], dtype=np.float64)
        if c != int(c) or not 0 <= int(c) < NC:
            st["dropped_bad_class"] += 1
            continue
        if not np.all(np.isfinite(coords)):
            st["dropped_nonfinite"] += 1
            continue
        if len(coords) == 4:
            cx, cy, w, h = coords
            x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        elif len(coords) >= 6 and len(coords) % 2 == 0:
            xs, ys = coords[0::2], coords[1::2]
            x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
            st["polygon_to_box"] += 1
        else:
            st["dropped_bad_length"] += 1
            continue
        cx1, cy1, cx2, cy2 = max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2)
        if cx2 - cx1 <= 1e-6 or cy2 - cy1 <= 1e-6:
            st["dropped_degenerate"] += 1
            continue
        if max(abs(cx1 - x1), abs(cy1 - y1), abs(cx2 - x2), abs(cy2 - y2)) > 1e-6:
            st["clipped"] += 1
        rows.append(
            f"{int(c)} {(cx1 + cx2) / 2:.6f} {(cy1 + cy2) / 2:.6f} {cx2 - cx1:.6f} {cy2 - cy1:.6f}"
        )
    uniq = list(dict.fromkeys(rows))
    st["dropped_duplicate"] += len(rows) - len(uniq)
    return uniq, ("labelled" if uniq else "empty_after_cleaning"), st


# --------------------------------------------------------------------------- hashing
def _phash(gray: np.ndarray) -> int:
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float64)
    low = dct(dct(small, axis=0), axis=1)[:8, :8]
    bits = (low > np.median(low)).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def _hash_one(path: str) -> tuple[str, str, int, int, int, int]:
    data = Path(path).read_bytes()
    md5 = hashlib.md5(data).hexdigest()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return path, md5, -1, -1, 0, 0
    h, w = img.shape
    return path, md5, _phash(img), _phash(np.ascontiguousarray(img[:, ::-1])), w, h


def cmd_hash(_args) -> None:
    items = inventory()
    WORK.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(_hash_one, [str(p) for _, _, p in items], chunksize=64))
    with open(HASH_CACHE, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["stem", "orig_split", "md5", "phash", "phash_flip", "width", "height"])
        for (stem, split, _), (_, md5, ph, phf, w, h) in zip(items, results):
            wr.writerow([stem, split, md5, f"{ph:016x}" if ph >= 0 else "",
                         f"{phf:016x}" if phf >= 0 else "", w, h])
    print(f"hashed {len(items)} images -> {HASH_CACHE}")


def load_hashes() -> list[dict]:
    with open(HASH_CACHE) as f:
        return list(csv.DictReader(f))


def cmd_embed(_args) -> None:
    """SSCD copy-detection descriptors (Pizzi et al., CVPR 2022), flip-averaged, L2-normalised.

    Rows follow the order of the hash cache; undecodable images get a zero vector.
    """
    recs = load_hashes()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = torch.jit.load(str(SSCD_WEIGHTS), map_location="cpu").to(dev).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    def load(r: dict) -> np.ndarray:
        img = cv2.imread(str(SRC / r["orig_split"] / "images" / f"{r['stem']}.jpg"))
        if img is None:
            return np.zeros((SSCD_SIZE, SSCD_SIZE, 3), np.uint8)
        return cv2.cvtColor(cv2.resize(img, (SSCD_SIZE, SSCD_SIZE), interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2RGB)

    out = np.zeros((len(recs), 512), np.float32)
    bs = 64
    with ThreadPoolExecutor(max_workers=8) as ex, torch.no_grad():
        for b0 in range(0, len(recs), bs):
            batch = np.stack(list(ex.map(load, recs[b0:b0 + bs])))
            x = torch.from_numpy(batch).to(dev).permute(0, 3, 1, 2).float().div(255)
            x = (x - mean) / std
            e = model(x) + model(torch.flip(x, dims=[3]))
            out[b0:b0 + bs] = torch.nn.functional.normalize(e, dim=1).cpu().numpy()
    for i, r in enumerate(recs):
        if not r["phash"]:
            out[i] = 0
    np.save(EMB_CACHE, out)
    print(f"embedded {len(recs)} images -> {EMB_CACHE}")


# --------------------------------------------------------------------------- grouping
class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, a: int) -> int:
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def near_duplicate_pairs(ph: np.ndarray, phf: np.ndarray, thr: int, block: int = 512):
    """Yield (i, j, distance) for i<j with min(d(ph_i, ph_j), d(ph_i, mirror_j)) <= thr."""
    n = len(ph)
    for i0 in range(0, n, block):
        blk = ph[i0:i0 + block, None]
        d = np.minimum(np.bitwise_count(blk ^ ph[None, :]), np.bitwise_count(blk ^ phf[None, :]))
        ii, jj = np.nonzero(d <= thr)
        ii = ii + i0
        keep = jj > ii
        for i, j in zip(ii[keep], jj[keep]):
            yield int(i), int(j), int(d[i - i0, j])


def embedding_pairs(emb: np.ndarray, thr: float, block: int = 1024):
    """Yield (i, j, cosine) for i<j with cosine(emb_i, emb_j) >= thr (rows L2-normalised)."""
    e = torch.from_numpy(emb.astype(np.float32))
    for i0 in range(0, len(e), block):
        sim = e[i0:i0 + block] @ e.T
        ii, jj = torch.nonzero(sim >= thr, as_tuple=True)
        ii = ii + i0
        keep = jj > ii
        for i, j in zip(ii[keep].tolist(), jj[keep].tolist()):
            yield i, j, float(sim[i - i0, j])


def build_groups(recs: list[dict], thr: int, emb_thr: float | None = None, emb: np.ndarray | None = None):
    n = len(recs)
    ph = np.array([int(r["phash"], 16) for r in recs], dtype=np.uint64)
    phf = np.array([int(r["phash_flip"], 16) for r in recs], dtype=np.uint64)
    uf = UnionFind(n)
    dist_hist: Counter = Counter()
    for i, j, d in near_duplicate_pairs(ph, phf, thr):
        uf.union(i, j)
        dist_hist[d] += 1
    if emb_thr is not None:
        for i, j, _ in embedding_pairs(emb, emb_thr):
            uf.union(i, j)
            dist_hist["embedding"] += 1
    first_md5: dict[str, int] = {}
    n_md5 = 0
    for i, r in enumerate(recs):
        if r["md5"] in first_md5:
            uf.union(first_md5[r["md5"]], i)
            n_md5 += 1
        else:
            first_md5[r["md5"]] = i
    roots = [uf.find(i) for i in range(n)]
    remap = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return np.array([remap[r] for r in roots]), dist_hist, n_md5


def leakage_stats(recs: list[dict], gid: np.ndarray) -> dict:
    """Near-duplicate leakage of the *official* split."""
    split_of_group: dict[int, set] = {}
    for r, g in zip(recs, gid):
        split_of_group.setdefault(int(g), set()).add(r["orig_split"])
    cross = {g for g, s in split_of_group.items() if len(s) > 1}
    out = {"groups_spanning_official_splits": len(cross)}
    for split in ("val", "test"):
        n_split = sum(r["orig_split"] == split for r in recs)
        leaked = sum(r["orig_split"] == split and "train" in split_of_group[int(g)]
                     for r, g in zip(recs, gid))
        out[f"official_{split}_images_with_near_duplicate_in_train"] = leaked
        out[f"official_{split}_images"] = n_split
    return out


def group_size_summary(gid: np.ndarray) -> dict:
    sizes = Counter(Counter(gid.tolist()).values())
    return {
        "n_groups": int(len(set(gid.tolist()))),
        "n_groups_size_gt1": int(sum(v for k, v in sizes.items() if k > 1)),
        "images_in_groups_size_gt1": int(sum(k * v for k, v in sizes.items() if k > 1)),
        "max_group_size": int(max(sizes)),
        "group_size_histogram": {str(k): v for k, v in sorted(sizes.items())},
    }


# --------------------------------------------------------------------------- stratification
def iterative_stratification(presence: np.ndarray, sizes: np.ndarray, rng) -> np.ndarray:
    """Sechidis et al. (2011) iterative stratification over groups.

    presence[g, l] = number of images of group g containing class l.
    sizes[g]       = number of images in group g.
    Returns fold index per group (index into SPLITS).
    """
    r = np.array([FRACTIONS[s] for s in SPLITS])
    desired_lab = np.outer(r, presence.sum(0)).astype(np.float64)
    desired_size = r * sizes.sum()
    fold = -np.ones(len(sizes), dtype=int)

    def pick(scores: np.ndarray, tie: np.ndarray) -> int:
        best = np.flatnonzero(scores == scores.max())
        if len(best) > 1:
            t = tie[best]
            best = best[t == t.max()]
        return int(rng.choice(best))

    while True:
        unassigned = fold < 0
        rem = presence[unassigned].sum(0)
        if not rem.any():
            break
        lab = int(np.argmin(np.where(rem > 0, rem, np.iinfo(np.int64).max)))
        cands = np.flatnonzero(unassigned & (presence[:, lab] > 0))
        for g in rng.permutation(cands):
            f = pick(desired_lab[:, lab], desired_size)
            fold[g] = f
            desired_lab[f] -= presence[g]
            desired_size[f] -= sizes[g]
    for g in rng.permutation(np.flatnonzero(fold < 0)):
        f = pick(desired_size, desired_size)
        fold[g] = f
        desired_size[f] -= sizes[g]
    return fold


# --------------------------------------------------------------------------- main steps
def prepare(thr: int, emb_thr: float | None = None):
    recs = load_hashes()
    labels, statuses, row_stats = {}, {}, Counter()
    for r in recs:
        rows, status, st = clean_label(r["stem"], r["orig_split"])
        labels[r["stem"]], statuses[r["stem"]] = rows, status
        row_stats.update(st)
    undecodable = [r["stem"] for r in recs if not r["phash"]]
    for s in undecodable:
        statuses[s] = "excluded_undecodable"
    keep_idx = [i for i, r in enumerate(recs) if statuses[r["stem"]] not in ("excluded", "excluded_undecodable")]
    kept = [recs[i] for i in keep_idx]
    emb = np.load(EMB_CACHE)[keep_idx] if emb_thr is not None else None
    gid, dist_hist, n_md5 = build_groups(kept, thr, emb_thr, emb)
    return recs, kept, labels, statuses, row_stats, gid, dist_hist, n_md5


def split_stats(kept, labels, assign) -> dict:
    out = {}
    for s in SPLITS:
        imgs = [r["stem"] for r, a in zip(kept, assign) if SPLITS[a] == s]
        inst, pres = Counter(), Counter()
        for stem in imgs:
            cls = [int(row.split()[0]) for row in labels[stem]]
            inst.update(cls)
            pres.update(set(cls))
        out[s] = {
            "images": len(imgs),
            "background_images": sum(not labels[st] for st in imgs),
            "instances": {DS2_NAMES[c]: inst.get(c, 0) for c in range(NC)},
            "images_with_class": {DS2_NAMES[c]: pres.get(c, 0) for c in range(NC)},
        }
    return out


def cmd_analyze(args) -> None:
    recs, kept, labels, statuses, row_stats, gid, dist_hist, n_md5 = prepare(args.threshold, args.emb_threshold)
    print(json.dumps({
        "threshold": args.threshold,
        "emb_threshold": args.emb_threshold,
        "images_total": len(recs),
        "images_kept": len(kept),
        "status_counts": Counter(statuses.values()),
        "label_row_stats": row_stats,
        "pair_distance_histogram": {str(k): v for k, v in sorted(dist_hist.items(), key=lambda kv: str(kv[0]))},
        "md5_duplicates": n_md5,
        **group_size_summary(gid),
        "official_split_leakage": leakage_stats(kept, gid),
    }, indent=2, default=int))
    if args.examples:
        sizes = Counter(gid.tolist())
        big = [g for g, _ in sizes.most_common(args.examples)]
        for g in big:
            members = [r["stem"] for r, x in zip(kept, gid) if x == g]
            print(f"group {g} (size {len(members)}): {members[:12]}")


def cmd_build(args) -> None:
    recs, kept, labels, statuses, row_stats, gid, dist_hist, n_md5 = prepare(args.threshold, args.emb_threshold)
    n_groups = int(gid.max()) + 1
    presence = np.zeros((n_groups, NC), dtype=np.int64)
    sizes = np.zeros(n_groups, dtype=np.int64)
    for r, g in zip(kept, gid):
        sizes[g] += 1
        for c in {int(row.split()[0]) for row in labels[r["stem"]]}:
            presence[g, c] += 1
    rng = np.random.default_rng(SEED)
    gfold = iterative_stratification(presence, sizes, rng)
    assign = gfold[gid]

    # verification: no group crosses splits; every class present in every split
    for g in range(n_groups):
        assert len(set(assign[gid == g].tolist())) == 1
    stats = split_stats(kept, labels, assign)
    missing = [(s, c) for s in SPLITS for c, v in stats[s]["instances"].items() if v == 0]

    if OUT.exists():
        if not args.force:
            raise SystemExit(f"{OUT} exists; pass --force to rebuild (it will be replaced)")
        shutil.rmtree(OUT)
    for s in SPLITS:
        (OUT / s / "images").mkdir(parents=True)
        (OUT / s / "labels").mkdir(parents=True)

    src_of = {r["stem"]: SRC / r["orig_split"] / "images" for r in recs}
    jobs = []
    for r, a in zip(kept, assign):
        stem, split = r["stem"], SPLITS[a]
        src = next(p for p in (src_of[stem] / f"{stem}{ext}" for ext in (".jpg", ".jpeg", ".png", ".JPG"))
                   if p.exists())
        jobs.append((src, OUT / split / "images" / src.name))
        (OUT / split / "labels" / f"{stem}.txt").write_text(
            "".join(row + "\n" for row in labels[stem]))
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(lambda sd: shutil.copyfile(*sd), jobs))

    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(DS2_NAMES))
    (OUT / "ds2r.yaml").write_text(
        f"# DS2-R: stratified, leakage-free re-split of DS2 (see experiments/data/make_ds2r.py)\n"
        f"path: {OUT}\ntrain: train/images\nval: val/images\ntest: test/images\n\nnames:\n{names}\n")

    split_of = {r["stem"]: SPLITS[a] for r, a in zip(kept, assign)}
    gid_of = {r["stem"]: int(g) for r, g in zip(kept, gid)}
    gsize = Counter(gid.tolist())
    with open(MANIFEST, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["stem", "orig_split", "new_split", "status", "group_id", "group_size",
                     "md5", "phash", "phash_flip", "width", "height", "n_instances", "class_counts"])
        for r in recs:
            stem = r["stem"]
            rows = labels.get(stem) or []
            cc = Counter(int(x.split()[0]) for x in rows)
            wr.writerow([stem, r["orig_split"], split_of.get(stem, ""), statuses[stem],
                         gid_of.get(stem, ""), gsize[gid_of[stem]] if stem in gid_of else "",
                         r["md5"], r["phash"], r["phash_flip"], r["width"], r["height"], len(rows),
                         "|".join(f"{c}:{cc[c]}" for c in sorted(cc))])

    report = {
        "seed": SEED,
        "fractions": FRACTIONS,
        "phash_threshold": args.threshold,
        "sscd_cosine_threshold": args.emb_threshold,
        "excluded": {s: EXCLUDE[s] for s in EXCLUDE},
        "images_total": len(recs),
        "images_kept": len(kept),
        "status_counts": dict(Counter(statuses.values())),
        "label_row_stats": dict(row_stats),
        "pair_distance_histogram": {str(k): v for k, v in sorted(dist_hist.items(), key=lambda kv: str(kv[0]))},
        "md5_duplicates": n_md5,
        "grouping": group_size_summary(gid),
        "official_split_leakage": leakage_stats(kept, gid),
        "splits": stats,
        "classes_missing_from_a_split": missing,
    }
    REPORT.write_text(json.dumps(report, indent=2, default=int))
    print(json.dumps({k: report[k] for k in ("images_kept", "grouping", "official_split_leakage",
                                              "classes_missing_from_a_split")}, indent=2, default=int))
    print(f"wrote {OUT}, {MANIFEST}, {REPORT}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("hash").set_defaults(fn=cmd_hash)
    sub.add_parser("embed").set_defaults(fn=cmd_embed)
    a = sub.add_parser("analyze")
    a.add_argument("-t", "--threshold", type=int, default=8)
    a.add_argument("-e", "--emb-threshold", type=float, default=None, help="SSCD cosine threshold")
    a.add_argument("--examples", type=int, default=0, help="print members of the N largest groups")
    a.set_defaults(fn=cmd_analyze)
    b = sub.add_parser("build")
    b.add_argument("-t", "--threshold", type=int, default=8)
    b.add_argument("-e", "--emb-threshold", type=float, default=None, help="SSCD cosine threshold")
    b.add_argument("--force", action="store_true")
    b.set_defaults(fn=cmd_build)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
