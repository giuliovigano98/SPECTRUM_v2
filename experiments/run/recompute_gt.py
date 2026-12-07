"""Recompute every DS2R/test metric on the post-audit ground truth (DEVIATIONS entry).

The Task-B background audit added boxes to 36 test images and ignore regions, and SAM
masks were regenerated for them. Ground truth changed, so every metric computed against
it must be recomputed. Raw predictions are immutable and keyed by eval_id, so we:

  1. reload the saved COCO results of each DS2R/test evaluation (no inference),
  2. rebuild the GT from the *current* label dirs,
  3. re-run COCOeval + bootstrap + operating points + D_ECE + TIDE,
  4. append new rows whose condition_json carries ``"gt": "audit_v2"`` — the original
     rows stay untouched as the audit trail.

Condition-statistic rows that do not depend on GT (bpp, psnr, latency, ...) are copied
verbatim into the new evaluation so downstream tables keep working.

Usage: python -m experiments.run.recompute_gt [--workers 8] [--limit N] [--dry-run]
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from experiments.common import REPO
from experiments.eval import cocoboot as cb
from experiments.eval import extra
from experiments.eval import registry
from experiments.eval.evaluate import _metric_rows, _op_rows
from experiments.eval.gt import ImageRef, build_coco_gt
from experiments.run import common

GT_TAG = "audit_v2"
VAL_THR = registry.REG / "val_thresholds.json"

# rows that do NOT depend on GT -> copied verbatim into the new eval_id
STATIC_METRICS = {
    "infer_wall_s", "bpp", "bpp_mean_per_image", "encode_ms_per_image", "encode_fps",
    "psnr_rgb", "psnr_y", "ssim_y", "CR", "jpeg_q70_bytes_per_frame",
    "payload_bytes_per_frame", "payload_deflate_bytes_per_frame",
    "outline_CR_vs_jpeg_q70", "vertices_per_instance", "kbps_achieved", "ts_kbps",
    "es_bytes", "frozen_frac", "decoded_frames", "loss_realised", "burst_realised",
    "n_frames", "live_wall_s", "pipeline_fps", "export_ok", "export_ap_drop",
    "latency_ms_median", "latency_ms_mean", "latency_ms_p95", "latency_ms_p99",
    "throughput_fps", "peak_mem_mb", "mps_driver_peak_mb", "detections_per_frame",
    "load1_before", "load1_after", "cpu_speed_limit_before", "cpu_speed_limit_after",
    "n_warmup", "n_timed",
}

_IMG_INDEX: dict[str, Path] | None = None


def _stem_to_path() -> dict[str, Path]:
    global _IMG_INDEX
    if _IMG_INDEX is None:
        from experiments.eval.gt import list_images
        _IMG_INDEX = {p.stem: p for p in list_images(common.DS2R / "test" / "images")}
    return _IMG_INDEX


def _load_predictions(eval_id: str) -> tuple[list[dict], list[dict]]:
    with gzip.open(registry.PRED_DIR / f"{eval_id}.json.gz", "rt") as f:
        d = json.load(f)
    return d["images"], d["results"]


def recompute_one(job: dict) -> dict:
    """Worker: recompute one eval_id on the current GT. Returns rows + curve arrays."""
    eval_id, cond, model_id, iou_type, val_thr, want_tide = (
        job["eval_id"], job["cond"], job["model_id"], job["iou_type"],
        job["val_thr"], job["want_tide"])

    images, res = _load_predictions(eval_id)
    s2p = _stem_to_path()
    refs = [ImageRef(int(im["id"]), im["stem"], s2p[im["stem"]],
                     int(im["width"]), int(im["height"])) for im in images]
    refs.sort(key=lambda r: r.image_id)

    if iou_type == "bbox":
        label_dir = common.DS2R / "test" / "labels"
    else:
        label_dir = common.DS2R_SEG / "test" / "labels"
    ignore_dir = common.DS2R / "test" / "ignore"
    ignore_dir = ignore_dir if ignore_dir.is_dir() else None

    gt = build_coco_gt(refs, label_dir, kind="box" if iou_type == "bbox" else "segm",
                       ignore_dir=ignore_dir)
    E = cb.run_cocoeval(cb.make_coco(gt), res, iou_type=iou_type)
    curves = cb.extract_curves(E)
    W = cb.bootstrap_weights(len(refs), cb.N_BOOT)
    reps = cb.bootstrap(curves, W)

    names = [c["name"] for c in sorted(gt["categories"], key=lambda c: c["id"])]
    rows = _metric_rows(E, curves, reps, gt, names, {})
    op25 = extra.operating_point(E, 0.25)
    rows += _op_rows(op25, names, "0.25")
    if val_thr is not None:
        rows += _op_rows(extra.operating_point(E, val_thr), names, "valF1")
    de = extra.d_ece(E)
    rows.append({"class": "all", "metric": "D_ECE", "value": de["D_ECE"]})
    if want_tide:
        te = extra.tide_errors(gt, res, mode="box" if iou_type == "bbox" else "mask")
        rows += [{"class": "all", "metric": f"TIDE_{k}", "value": v} for k, v in te["main"].items()]
        rows += [{"class": "all", "metric": f"TIDE_{k}", "value": v} for k, v in te["special"].items()]

    cm = (extra.confusion_matrix(gt, res, len(names)) if iou_type == "bbox"
          else np.zeros((0, 0), int))
    ids_sha = hashlib.sha256(json.dumps([r.stem for r in refs]).encode()).hexdigest()[:16]
    curve_arrays = dict(precision=E.eval["precision"], recall=E.eval["recall"],
                        boot_W_seed=np.array(cb.BOOT_SEED), confusion=cm,
                        dece_conf=np.array(de["bin_conf"]),
                        dece_prec=np.array(de["bin_precision"]),
                        dece_count=np.array(de["bin_count"]),
                        **{f"boot_{k}": v for k, v in reps.items()})

    return {"eval_id": eval_id, "rows": rows, "curve_arrays": curve_arrays,
            "ids_sha": ids_sha, "n_instances": len(gt["annotations"]),
            "ap": float(E.stats[0]), "model_id": model_id, "iou_type": iou_type,
            "cond": cond}


def collect_jobs() -> tuple[list[dict], dict[str, list[dict]]]:
    """Group registry rows by eval_id for DS2R/test; build job specs + static rows."""
    by_eval: dict[str, dict] = {}
    static_rows: dict[str, list[dict]] = {}
    with open(registry.EVAL_CSV) as f:
        for r in csv.DictReader(f):
            if r["dataset"] != "DS2R" or r["split"] != "test":
                continue
            e = by_eval.setdefault(r["eval_id"], {
                "eval_id": r["eval_id"], "model_id": r["model_id"],
                "iou_type": r["iou_type"], "cond": json.loads(r["condition_json"]),
                "has_valf1": False, "has_tide": False})
            if r["metric"].endswith("@valF1"):
                e["has_valf1"] = True
            if r["metric"].startswith("TIDE_"):
                e["has_tide"] = True
            if r["metric"] in STATIC_METRICS:
                row = {"class": r["class"], "metric": r["metric"], "value": r["value"]}
                if r.get("ci_low"):
                    row |= {"ci_low": r["ci_low"], "ci_high": r["ci_high"]}
                static_rows.setdefault(r["eval_id"], []).append(row)
    thrs = json.loads(VAL_THR.read_text()) if VAL_THR.exists() else {}
    jobs = []
    for e in by_eval.values():
        thr = thrs.get(e["model_id"], {}).get(e["iou_type"]) if e["has_valf1"] else None
        jobs.append({"eval_id": e["eval_id"], "cond": e["cond"], "model_id": e["model_id"],
                     "iou_type": e["iou_type"], "val_thr": thr, "want_tide": e["has_tide"]})
    return jobs, static_rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    jobs, static_rows = collect_jobs()
    if a.limit:
        jobs = jobs[: a.limit]
    existing = registry.existing_eval_ids()
    jobs = [j for j in jobs
            if registry.make_eval_id(j["model_id"], "DS2R", "test", j["iou_type"],
                                     j["cond"] | {"gt": GT_TAG}) not in existing]
    print(f"[recompute] {len(jobs)} evaluations to redo on GT {GT_TAG}", flush=True)
    if a.dry_run:
        return

    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(recompute_one, j): j for j in jobs}
        for fut in as_completed(futs):
            j = futs[fut]
            try:
                out = fut.result()
            except Exception as e:
                print(f"[recompute] FAILED {j['eval_id']} {j['model_id']} {j['iou_type']}: {e}",
                      flush=True)
                continue
            new_cond = out["cond"] | {"gt": GT_TAG}
            new_id = registry.make_eval_id(out["model_id"], "DS2R", "test",
                                           out["iou_type"], new_cond)
            images, res = _load_predictions(out["eval_id"])
            sha = registry.save_predictions(new_id, res, images)
            base = {"eval_id": new_id, "model_id": out["model_id"], "dataset": "DS2R",
                    "split": "test", "iou_type": out["iou_type"],
                    "condition_family": new_cond.get("family", ""),
                    "condition_level": new_cond.get("level", ""),
                    "arm": new_cond.get("arm", ""),
                    "condition_json": json.dumps(new_cond, sort_keys=True),
                    "n_images": len(images), "n_instances": out["n_instances"],
                    "predictions_sha256": sha}
            registry.write_eval_rows(base, out["rows"] + static_rows.get(out["eval_id"], []))
            registry.save_curves(new_id, out["ids_sha"], **out["curve_arrays"])
            done += 1
            if done % 10 == 0 or done == len(jobs):
                el = time.time() - t0
                print(f"[recompute] {done}/{len(jobs)}  ({el/60:.1f} min, "
                      f"~{el/done*(len(jobs)-done)/60:.0f} min left)", flush=True)
    print(f"[recompute] finished: {done} recomputed", flush=True)


if __name__ == "__main__":
    main()
