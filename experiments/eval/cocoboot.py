"""COCOeval with image-level bootstrap and paired comparisons (PROTOCOL.md §6.1, §7).

Point estimates are pycocotools' own ``COCOeval.stats``. For uncertainty, per-image
evaluations (``evalImgs``) are computed once; a bootstrap replicate re-accumulates the
precision/recall curves with integer image multiplicities ``w`` (an image drawn twice
counts twice). ``accumulate_weighted`` mirrors ``COCOeval.accumulate`` line by line and
reproduces it exactly for ``w = 1`` (tested in experiments/tests/test_cocoboot.py).

Bootstrap CIs are computed for area='all', maxDets=100: AP, AP50, AP75, AR100 and
per-class AP / AP50.
"""
from __future__ import annotations

import contextlib
import copy
import io
from dataclasses import dataclass

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

STAT_NAMES = ["AP", "AP50", "AP75", "AP_S", "AP_M", "AP_L",
              "AR1", "AR10", "AR100", "AR_S", "AR_M", "AR_L"]
N_BOOT = 1000
BOOT_SEED = 0


def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


def make_coco(gt_dict: dict) -> COCO:
    c = COCO()
    c.dataset = copy.deepcopy(gt_dict)
    with _quiet():
        c.createIndex()
    return c


def run_cocoeval(gt: COCO, results: list[dict], iou_type: str = "bbox") -> COCOeval:
    with _quiet():
        dt = gt.loadRes(results) if results else COCO()
        if not results:  # pycocotools cannot load an empty result list
            dt.dataset = {"images": gt.dataset["images"], "categories": gt.dataset["categories"],
                          "annotations": []}
            dt.createIndex()
        E = COCOeval(gt, dt, iou_type)
        E.params.imgIds = sorted(gt.getImgIds())
        E.evaluate()
        E.accumulate()
        E.summarize()
    return E


@dataclass
class Curves:
    """Per-category sorted match arrays for area='all', maxDet=100."""
    tps: list          # per k: (T, D) float or None
    fps: list
    img: list          # per k: (D,) image index of each sorted detection
    ngt: list          # per k: (I,) non-ignored GT count per image, or None if category absent
    n_images: int
    iou_thrs: np.ndarray
    rec_thrs: np.ndarray


def extract_curves(E: COCOeval, area_idx: int = 0, max_det: int = 100) -> Curves:
    p = E.params
    I0, A0 = len(E._paramsEval.imgIds), len(E._paramsEval.areaRng)
    tps, fps, imgs, ngts = [], [], [], []
    for k0 in range(len(p.catIds)):
        Nk, Na = k0 * A0 * I0, area_idx * I0
        entries = [(i, E.evalImgs[Nk + Na + i]) for i in range(I0)]
        entries = [(i, e) for i, e in entries if e is not None]
        if not entries:
            tps.append(None); fps.append(None); imgs.append(None); ngts.append(None)
            continue
        scores = np.concatenate([e["dtScores"][0:max_det] for _, e in entries])
        inds = np.argsort(-scores, kind="mergesort")
        dtm = np.concatenate([e["dtMatches"][:, 0:max_det] for _, e in entries], axis=1)[:, inds]
        dtig = np.concatenate([e["dtIgnore"][:, 0:max_det] for _, e in entries], axis=1)[:, inds]
        img = np.concatenate([np.full(len(e["dtScores"][0:max_det]), i) for i, e in entries])[inds]
        ngt = np.zeros(I0)
        for i, e in entries:
            ngt[i] = np.count_nonzero(np.asarray(e["gtIgnore"]) == 0)
        tps.append(np.logical_and(dtm, np.logical_not(dtig)).astype(float))
        fps.append(np.logical_and(np.logical_not(dtm), np.logical_not(dtig)).astype(float))
        imgs.append(img.astype(int))
        ngts.append(ngt)
    return Curves(tps, fps, imgs, ngts, I0, np.asarray(p.iouThrs), np.asarray(p.recThrs))


def accumulate_weighted(c: Curves, w: np.ndarray):
    """Return precision (T, R, K) and recall (T, K) with -1 for absent categories."""
    T, R, K = len(c.iou_thrs), len(c.rec_thrs), len(c.tps)
    precision = -np.ones((T, R, K))
    recall = -np.ones((T, K))
    for k in range(K):
        if c.tps[k] is None:
            continue
        npig = float(np.dot(c.ngt[k], w))
        if npig == 0:
            continue
        dw = w[c.img[k]]
        tp_sum = np.cumsum(c.tps[k] * dw, axis=1)
        fp_sum = np.cumsum(c.fps[k] * dw, axis=1)
        nd = tp_sum.shape[1]
        for t in range(T):
            tp, fp = tp_sum[t], fp_sum[t]
            rc = tp / npig
            pr = tp / (fp + tp + np.spacing(1))
            recall[t, k] = rc[-1] if nd else 0
            q = np.zeros(R)
            if nd:
                pr = np.maximum.accumulate(pr[::-1])[::-1]
                inds = np.searchsorted(rc, c.rec_thrs, side="left")
                ok = inds < nd
                q[ok] = pr[inds[ok]]
            precision[t, :, k] = q
    return precision, recall


def summary_from_curves(precision: np.ndarray, recall: np.ndarray, iou_thrs: np.ndarray) -> dict:
    def mean_valid(x):
        x = x[x > -1]
        return float(np.mean(x)) if x.size else -1.0

    t50 = int(np.argmin(np.abs(iou_thrs - 0.5)))
    t75 = int(np.argmin(np.abs(iou_thrs - 0.75)))
    out = {"AP": mean_valid(precision), "AP50": mean_valid(precision[t50]),
           "AP75": mean_valid(precision[t75]), "AR100": mean_valid(recall)}
    K = precision.shape[2]
    out["per_class_AP"] = np.array([mean_valid(precision[:, :, k]) for k in range(K)])
    out["per_class_AP50"] = np.array([mean_valid(precision[t50, :, k]) for k in range(K)])
    return out


def bootstrap_weights(n_images: int, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> np.ndarray:
    """(n_boot, n_images) integer multiplicities; identical for any two evaluations of the same image set."""
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n_images, n_images), minlength=n_images)
                     for _ in range(n_boot)]).astype(float)


def bootstrap(c: Curves, W: np.ndarray) -> dict:
    """Replicates of AP, AP50, AP75, AR100 (B,) and per-class AP/AP50 (B, K)."""
    reps = [summary_from_curves(*accumulate_weighted(c, w), c.iou_thrs) for w in W]
    return {k: np.array([r[k] for r in reps]) for k in reps[0]}


def ci(x: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    x = x[x > -1] if x.ndim == 1 else x
    return float(np.percentile(x, 100 * alpha / 2)), float(np.percentile(x, 100 * (1 - alpha / 2)))


def paired_test(rep_a: np.ndarray, rep_b: np.ndarray, point_a: float, point_b: float) -> dict:
    """Δ = b − a with percentile CI and two-sided bootstrap p-value (same resamples for a and b)."""
    d = rep_b - rep_a
    lo, hi = ci(d)
    p = 2 * min(np.mean(d <= 0), np.mean(d >= 0))
    return {"delta": point_b - point_a, "ci_low": lo, "ci_high": hi, "p": float(min(1.0, p))}


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(1.0, running)
    return adj.tolist()
