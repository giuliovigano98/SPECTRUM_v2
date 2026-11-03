"""Metrics registry I/O (schema: experiments/registry/REGISTRY_SCHEMA.md).

Every metric value of every evaluation is one row of ``evaluations.csv`` with full
provenance. Raw predictions and bootstrap replicates are stored alongside, keyed by
``eval_id``, so that any number can be recomputed and any two evaluations of the same
image set can be compared with a paired test.
"""
from __future__ import annotations

import csv
import datetime as dt
import gzip
import hashlib
import json
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments.common import REPO

REG = REPO / "experiments" / "registry"
EVAL_CSV = REG / "evaluations.csv"
MODELS_CSV = REG / "models.csv"
ACCESS_LOG = REG / "test_access_log.csv"
PRED_DIR = REG / "predictions"
CURVE_DIR = REG / "curves"
PROTOCOL_VERSION = "protocol-v1"

EVAL_FIELDS = ["eval_id", "model_id", "dataset", "split", "iou_type", "condition_family",
               "condition_level", "arm", "condition_json", "class", "metric", "value", "ci_low",
               "ci_high", "n_images", "n_instances", "predictions_sha256", "git_commit", "env_hash",
               "protocol_version", "timestamp"]
MODEL_FIELDS = ["model_id", "architecture", "size", "task", "train_data", "init_weights",
                "init_sha256", "weights_path", "weights_sha256", "train_config_sha256",
                "data_manifest_sha256", "epochs", "best_epoch", "train_wall_s", "params", "gflops",
                "file_mb", "export_format", "precision", "device", "ultralytics", "torch", "notes"]
ACCESS_FIELDS = ["timestamp", "git_commit", "eval_id", "model_id", "dataset", "condition_json", "purpose"]


def sha256_file(path: Path | str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


@lru_cache(maxsize=1)
def git_commit() -> str:
    try:
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
        dirty = subprocess.run(["git", "diff", "--quiet", "--", "experiments", "spectrum_live"],
                               cwd=REPO).returncode != 0
        return rev + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


@lru_cache(maxsize=1)
def env_hash() -> str:
    import cv2, numpy, pycocotools, torch, ultralytics  # noqa: E401
    s = f"ultralytics={ultralytics.__version__};torch={torch.__version__};numpy={numpy.__version__};" \
        f"cv2={cv2.__version__};pycocotools={getattr(pycocotools, '__version__', '2.0.11')}"
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def make_eval_id(model_id: str, dataset: str, split: str, iou_type: str, condition: dict) -> str:
    key = json.dumps([model_id, dataset, split, iou_type, condition], sort_keys=True)
    return hashlib.sha1(key.encode()).hexdigest()[:16]


def _append(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def save_predictions(eval_id: str, results: list[dict], image_index: list[dict]) -> str:
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    path = PRED_DIR / f"{eval_id}.json.gz"
    payload = json.dumps({"images": image_index, "results": results}, separators=(",", ":")).encode()
    with gzip.GzipFile(path, "wb", mtime=0) as f:
        f.write(payload)
    return hashlib.sha256(payload).hexdigest()


def save_curves(eval_id: str, image_ids_sha: str, **arrays) -> None:
    CURVE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CURVE_DIR / f"{eval_id}.npz", image_ids_sha=image_ids_sha, **arrays)


def load_curves(eval_id: str) -> dict:
    with np.load(CURVE_DIR / f"{eval_id}.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def write_eval_rows(base: dict, rows: list[dict]) -> None:
    ts = dt.datetime.now().isoformat(timespec="seconds")
    common = base | {"git_commit": git_commit(), "env_hash": env_hash(),
                     "protocol_version": PROTOCOL_VERSION, "timestamp": ts}
    _append(EVAL_CSV, EVAL_FIELDS, [common | r for r in rows])


def log_test_access(eval_id: str, model_id: str, dataset: str, condition: dict, purpose: str) -> None:
    _append(ACCESS_LOG, ACCESS_FIELDS, [{
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"), "git_commit": git_commit(),
        "eval_id": eval_id, "model_id": model_id, "dataset": dataset,
        "condition_json": json.dumps(condition, sort_keys=True), "purpose": purpose}])


def register_model(row: dict) -> None:
    _append(MODELS_CSV, MODEL_FIELDS, [row])


def existing_eval_ids() -> set[str]:
    if not EVAL_CSV.exists():
        return set()
    with open(EVAL_CSV) as f:
        return {r["eval_id"] for r in csv.DictReader(f)}
