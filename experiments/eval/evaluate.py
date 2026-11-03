"""One evaluation = (model, dataset split, condition) -> every registered metric.

All experiment runners call :func:`evaluate`; nothing else writes to the registry.
"""
from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from experiments.common import DS2_NAMES
from experiments.eval import cocoboot as cb
from experiments.eval import extra, registry
from experiments.eval.canonical import load_canonical
from experiments.eval.gt import ImageRef, build_coco_gt, list_images
from experiments.eval.infer import load_model, predict, to_coco_results

Transform = Callable[[np.ndarray, str], np.ndarray]


@dataclass
class EvalSpec:
    model_id: str
    model_path: str
    arch: str                          # yolo26 | yolo11 | rtdetr
    dataset: str                       # e.g. DS2R, DS2R-human, DS3-ext, SPECTRUM-video
    split: str                         # train | val | test
    img_dir: Path
    box_label_dir: Path
    segm_label_dir: Path | None = None  # evaluate masks against this GT if given
    ignore_dir: Path | None = None      # ignore regions (crowd) kept outside the label dirs
    condition: dict = field(default_factory=lambda: {"family": "clean", "level": "none", "arm": "none"})
    transform: Transform | None = None
    image_stems: list[str] | None = None
    purpose: str = ""
    device: str = "mps"
    batch: int = 8
    nms_mode: bool = False             # YOLO26 NMS-mode reference row only
    val_f1_thr: float | None = None    # F1-optimal threshold chosen on val (PROTOCOL §6.3)
    names: list[str] = field(default_factory=lambda: list(DS2_NAMES))
    run_tide: bool = True
    n_boot: int = cb.N_BOOT
    workers: int = 1                   # >1: threaded prefetch of load+transform (transform must be thread-safe)
    extra_rows: Callable[[], list[dict]] | None = None  # condition-specific rows (e.g. bpp), called after inference
    # (pred, h, w) -> replacement polygon list; applied to masks only (E4 outline compression)
    poly_transform: Callable[..., list] | None = None


def _image_refs(spec: EvalSpec) -> list[tuple[int, str, Path]]:
    paths = list_images(spec.img_dir)
    if spec.image_stems is not None:
        keep = set(spec.image_stems)
        paths = [p for p in paths if p.stem in keep]
        assert len(paths) == len(keep), f"{len(keep) - len(paths)} requested images not found"
    return [(i, p.stem, p) for i, p in enumerate(paths)]


def _metric_rows(E, curves, reps, gt: dict, names: list[str], prefix_rows: dict) -> list[dict]:
    rows = []
    ci_map = {"AP": "AP", "AP50": "AP50", "AP75": "AP75", "AR100": "AR100"}
    n_inst = np.zeros(len(names), dtype=int)
    for a in gt["annotations"]:
        if not a["iscrowd"]:
            n_inst[a["category_id"] - 1] += 1
    for idx, name in enumerate(cb.STAT_NAMES):
        lo = hi = ""
        if name in ci_map:
            lo, hi = cb.ci(reps[ci_map[name]])
        rows.append({"class": "all", "metric": name, "value": float(E.stats[idx]), "ci_low": lo,
                     "ci_high": hi, "n_instances": int(n_inst.sum())})
    rec = E.eval["recall"][:, :, 0, 2]
    pt = cb.summary_from_curves(E.eval["precision"][:, :, :, 0, 2], rec, curves.iou_thrs)
    for k, cname in enumerate(names):
        for metric, arr in (("AP", "per_class_AP"), ("AP50", "per_class_AP50")):
            point = pt[arr][k]
            col = reps[arr][:, k]
            lo, hi = cb.ci(col[col > -1]) if np.any(col > -1) else ("", "")
            rows.append({"class": cname, "metric": metric, "value": float(point), "ci_low": lo, "ci_high": hi,
                         "n_instances": int(n_inst[k])})
        r = rec[:, k]
        rows.append({"class": cname, "metric": "AR100", "value": float(r[r > -1].mean()) if np.any(r > -1) else -1.0,
                     "n_instances": int(n_inst[k])})
    return [prefix_rows | r for r in rows]


def _op_rows(op: dict, names: list[str], tag: str) -> list[dict]:
    rows = [{"class": "all", "metric": f"{m}@{tag}", "value": op[m]} for m in ("P", "R", "F1", "TP", "FP", "FN")]
    rows.append({"class": "all", "metric": f"conf_threshold@{tag}", "value": op["thr"]})
    for k, cname in enumerate(names):
        rows += [{"class": cname, "metric": f"{m}@{tag}", "value": op["per_class"][k][m]}
                 for m in ("P", "R", "F1", "TP", "FP", "FN")]
    return rows


def evaluate(spec: EvalSpec, model=None, skip_existing: bool = True) -> dict:
    iou_types = ["bbox"] + (["segm"] if spec.segm_label_dir is not None else [])
    cond = dict(spec.condition) | ({"nms_mode": True} if spec.nms_mode else {})
    eval_ids = {t: registry.make_eval_id(spec.model_id, spec.dataset, spec.split, t, cond) for t in iou_types}
    if skip_existing and all(e in registry.existing_eval_ids() for e in eval_ids.values()):
        return {"skipped": True, "eval_ids": eval_ids}
    if spec.split == "test":
        for t, e in eval_ids.items():
            registry.log_test_access(e, spec.model_id, spec.dataset, cond, spec.purpose)

    refs = _image_refs(spec)
    sizes: dict[int, tuple[int, int]] = {}

    def load(ref):
        i, stem, p = ref
        img = load_canonical(p)
        h, w = img.shape[:2]
        if spec.transform is not None:
            img = spec.transform(img, stem)
            assert img.shape[:2] == (h, w), f"transform changed size for {stem}"
        sizes[i] = (h, w)
        return img

    def images():
        if spec.workers <= 1:
            yield from map(load, refs)
            return
        with ThreadPoolExecutor(spec.workers) as ex:  # bounded, order-preserving prefetch
            for c0 in range(0, len(refs), 4 * spec.workers):
                yield from ex.map(load, refs[c0:c0 + 4 * spec.workers])

    model = model or load_model(spec.model_path)
    t0 = time.time()
    box_res, seg_res = [], []
    for (i, _, _), pred in zip(refs, predict(model, images(), spec.arch, spec.device, spec.batch,
                                             with_masks="segm" in iou_types, nms_mode=spec.nms_mode)):
        h, w = sizes[i]
        box_res += to_coco_results(i, pred, h, w, segm=False)
        if spec.poly_transform is not None and pred.polygons is not None:
            pred.polygons = spec.poly_transform(pred, h, w)
            assert len(pred.polygons) == len(pred.scores)
        if "segm" in iou_types:
            seg_res += to_coco_results(i, pred, h, w, segm=True)
    infer_s = time.time() - t0

    image_refs = [ImageRef(i, stem, p, sizes[i][1], sizes[i][0]) for i, stem, p in refs]
    image_index = [{"id": r.image_id, "stem": r.stem, "width": r.width, "height": r.height} for r in image_refs]
    ids_sha = hashlib.sha256(json.dumps([r.stem for r in image_refs]).encode()).hexdigest()[:16]
    W = cb.bootstrap_weights(len(image_refs), spec.n_boot)
    out = {"eval_ids": eval_ids, "infer_s": infer_s}

    for t in iou_types:
        gt = build_coco_gt(image_refs, spec.box_label_dir if t == "bbox" else spec.segm_label_dir,
                           kind="box" if t == "bbox" else "segm", names=spec.names,
                           ignore_dir=spec.ignore_dir)
        res = box_res if t == "bbox" else seg_res
        E = cb.run_cocoeval(cb.make_coco(gt), res, iou_type=t)
        curves = cb.extract_curves(E)
        reps = cb.bootstrap(curves, W)
        base = {"eval_id": eval_ids[t], "model_id": spec.model_id, "dataset": spec.dataset, "split": spec.split,
                "iou_type": t, "condition_family": cond.get("family", ""), "condition_level": cond.get("level", ""),
                "arm": cond.get("arm", ""), "condition_json": json.dumps(cond, sort_keys=True),
                "n_images": len(image_refs),
                "predictions_sha256": registry.save_predictions(eval_ids[t], res, image_index)}
        rows = _metric_rows(E, curves, reps, gt, spec.names, {})
        op25 = extra.operating_point(E, 0.25)
        rows += _op_rows(op25, spec.names, "0.25")
        if spec.split == "val":  # PROTOCOL §6.3: the F1-optimal threshold is chosen on val only
            f1_thr = extra.f1_optimal_threshold(E)
            rows.append({"class": "all", "metric": "F1_optimal_threshold", "value": f1_thr})
            out.setdefault("f1_thr", {})[t] = f1_thr
        if spec.val_f1_thr is not None:
            rows += _op_rows(extra.operating_point(E, spec.val_f1_thr), spec.names, "valF1")
        de = extra.d_ece(E)
        rows.append({"class": "all", "metric": "D_ECE", "value": de["D_ECE"]})
        if spec.run_tide:
            te = extra.tide_errors(gt, res, mode="box" if t == "bbox" else "mask")
            rows += [{"class": "all", "metric": f"TIDE_{k}", "value": v} for k, v in te["main"].items()]
            rows += [{"class": "all", "metric": f"TIDE_{k}", "value": v} for k, v in te["special"].items()]
        if t == "bbox":
            rows.append({"class": "all", "metric": "infer_wall_s", "value": infer_s})
        if spec.extra_rows is not None:
            rows += spec.extra_rows()
        cm = extra.confusion_matrix(gt, res, len(spec.names)) if t == "bbox" else np.zeros((0, 0), int)
        registry.save_curves(eval_ids[t], ids_sha, precision=E.eval["precision"], recall=E.eval["recall"],
                             boot_W_seed=np.array(cb.BOOT_SEED), confusion=cm,
                             dece_conf=np.array(de["bin_conf"]), dece_prec=np.array(de["bin_precision"]),
                             dece_count=np.array(de["bin_count"]),
                             **{f"boot_{k}": v for k, v in reps.items()})
        registry.write_eval_rows(base, rows)
        out[t] = {"stats": dict(zip(cb.STAT_NAMES, map(float, E.stats))),
                  "AP_ci": cb.ci(reps["AP"]), "op25": {k: op25[k] for k in ("P", "R", "F1")},
                  "D_ECE": de["D_ECE"]}
    return out


def paired(eval_id_a: str, eval_id_b: str, metric: str = "AP") -> dict:
    """Paired bootstrap Δ(b − a) between two registered evaluations of the same image set."""
    a, b = registry.load_curves(eval_id_a), registry.load_curves(eval_id_b)
    assert str(a["image_ids_sha"]) == str(b["image_ids_sha"]), "evaluations are on different image sets"
    ra, rb = a[f"boot_{metric}"], b[f"boot_{metric}"]
    pa = cb.summary_from_curves(a["precision"][:, :, :, 0, 2], a["recall"][:, :, 0, 2],
                                np.linspace(0.5, 0.95, 10))[metric]
    pb = cb.summary_from_curves(b["precision"][:, :, :, 0, 2], b["recall"][:, :, 0, 2],
                                np.linspace(0.5, 0.95, 10))[metric]
    return cb.paired_test(ra, rb, pa, pb)
