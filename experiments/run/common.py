"""Shared plumbing for the E0-E3 experiment runners.

Runners only orchestrate: they build ``EvalSpec`` objects and call
``experiments.eval.evaluate.evaluate``; all measurement logic lives in the
lead-authored modules. ``--scratch`` redirects the registry so smoke tests can
never touch the real ``experiments/registry/evaluations.csv``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from experiments.common import DATASETS, REPO
from experiments.eval import registry
from experiments.eval.gt import list_images

CATALOG_PATH = REPO / "experiments" / "configs" / "models.yaml"
DS2R = DATASETS / "DS2R"
DS2R_SEG = DATASETS / "DS2R_seg"
DS2R_HUMAN = DATASETS / "DS2R_human"
DS3_EXT = DATASETS / "DS3_ext"
SPECTRUM_VIDEO = DATASETS / "SPECTRUM_video"
HUMAN_STEMS = REPO / "experiments" / "annotation" / "ds2r_human_stems.txt"


# --------------------------------------------------------------------------- args / catalog
def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--models", help="comma-separated catalog keys (default: the coverage list)")
    p.add_argument("--limit", type=int, help="first N sorted images only (smoke; requires --scratch)")
    p.add_argument("--scratch", type=Path, help="redirect ALL registry writes to this dir")
    p.add_argument("--device", default="mps")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--catalog-override", action="append", default=[], metavar="MID=PATH",
                   help="use PATH as the weights for catalog model MID (smoke stand-ins)")
    return p


def setup(args) -> None:
    """Apply --scratch/--limit policy; call at the top of every runner."""
    if args.limit is not None and not args.scratch:
        sys.exit("--limit requires --scratch (smoke runs must not write the real registry)")
    if args.scratch:
        apply_scratch(args.scratch)
        print(f"[run] registry redirected to {registry.REG}")
    else:
        print(f"[run] registry = {registry.REG}")


def apply_scratch(d: Path) -> None:
    d.mkdir(parents=True, exist_ok=True)
    registry.REG = d
    registry.EVAL_CSV = d / "evaluations.csv"
    registry.MODELS_CSV = d / "models.csv"
    registry.ACCESS_LOG = d / "test_access_log.csv"
    registry.PRED_DIR = d / "predictions"
    registry.CURVE_DIR = d / "curves"


def load_catalog() -> dict:
    return yaml.safe_load(CATALOG_PATH.read_text())


def _overrides(args) -> dict[str, str]:
    out = {}
    for pair in args.catalog_override:
        k, _, v = pair.partition("=")
        out[k.strip()] = v.strip()
    return out


def weights_path(entry: dict) -> Path:
    p = Path(entry["path"])
    return p if p.is_absolute() else REPO / p


def select_models(coverage_key: str, args) -> list[dict]:
    """Catalog entries for a coverage list, filtered by --models and to weights on disk."""
    cat = load_catalog()
    ov = _overrides(args)
    keys = cat["coverage"][coverage_key]
    if args.models:  # --models filters the coverage list, it does not extend it
        want = {k.strip() for k in args.models.split(",")}
        keys = [k for k in keys if k in want]
    out = []
    for k in keys:
        e = dict(cat["models"][k])
        e["key"] = k
        if k in ov:
            e["path"] = ov[k]
            e["_override"] = True
        if not weights_path(e).exists():
            print(f"[run] {k} ({e['id']}): no weights at {e['path']} -- skipped")
            continue
        out.append(e)
    return out


class ClampClasses:
    """Smoke adapter for --catalog-override stand-ins: drops detections whose class
    id is outside the dataset's names (e.g. COCO-class weights standing in for a
    DS2 model). Real-run models can never emit out-of-range classes, so this is
    only wrapped around overridden entries and touches nothing in the eval path."""

    def __init__(self, model, n: int):
        self.model, self.n = model, n

    def __getattr__(self, k):
        return getattr(self.model, k)

    def predict(self, imgs, **kw):
        for r in self.model.predict(imgs, **kw):
            keep = r.boxes.cls < self.n
            r.boxes = r.boxes[keep]
            if r.masks is not None:
                from ultralytics.engine.results import Masks
                r.masks = Masks(r.masks.data[keep], r.masks.orig_shape)
            yield r


def load_eval_model(entry: dict):
    """One model object per catalog entry, reused across all its evaluations."""
    from experiments.eval.infer import load_model
    m = load_model(str(weights_path(entry)))
    return ClampClasses(m, 12) if entry.get("_override") else m


def model_keys(args) -> set[str] | None:
    return {k.strip() for k in args.models.split(",")} if args.models else None


def coverage_set(key: str) -> set[str]:
    return set(load_catalog()["coverage"][key])


# --------------------------------------------------------------------------- datasets
def ds2r_split(split: str) -> dict:
    base = DS2R / split
    return {"img_dir": base / "images", "box_label_dir": base / "labels",
            "ignore_dir": _ignore(base)}


def ds2r_seg_split(split: str) -> dict:
    base = DS2R_SEG / split
    return {"segm_label_dir": base / "labels", "segm_ignore_dir": _ignore(base)}


def _ignore(base: Path) -> Path | None:
    d = base / "ignore"
    return d if d.is_dir() else None


def ds3_ext() -> dict:
    base = DS3_EXT / "test"
    return {"img_dir": base / "images", "box_label_dir": base / "labels",
            "ignore_dir": _ignore(base)}


def spectrum_video(root: Path | None = None) -> dict:
    base = root or SPECTRUM_VIDEO
    return {"img_dir": base / "images", "box_label_dir": base / "labels",
            "ignore_dir": _ignore(base)}


def human_stems() -> list[str]:
    return [s.strip() for s in HUMAN_STEMS.read_text().splitlines() if s.strip()]


def limit_stems(args, img_dir: Path) -> list[str] | None:
    if args.limit is None:
        return None
    return [p.stem for p in list_images(img_dir)[: args.limit]]


def frame_indices(img_dir: Path, stems: list[str] | None = None) -> set[int]:
    """Source frame numbers from ``frame_%05d`` stems."""
    names = stems if stems is not None else [p.stem for p in list_images(img_dir)]
    return {int(s.rsplit("_", 1)[1]) for s in names}


def numeric_rows(stats: dict, drop: set[str] = frozenset({"n"})) -> list[dict]:
    """extra_rows payload: numeric condition stats as metric rows."""
    import numpy as np
    return [{"class": "all", "metric": k, "value": float(v)}
            for k, v in stats.items() if k not in drop and np.isscalar(v)]
