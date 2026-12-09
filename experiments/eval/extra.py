"""Secondary metrics (PROTOCOL.md §6.3–6.5): operating points, confusion matrix, D-ECE, TIDE."""
from __future__ import annotations

import contextlib
import io

import numpy as np
from pycocotools.cocoeval import COCOeval

F1_GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)


def _t50(E: COCOeval) -> int:
    return int(np.argmin(np.abs(np.asarray(E.params.iouThrs) - 0.5)))


def match_table(E: COCOeval, area_idx: int = 0, max_det: int = 100):
    """All non-ignored detections at IoU 0.5 (same-class COCO matching) and GT counts.

    Returns (scores, is_tp, k_of_det, npig_per_class).
    """
    p, t = E.params, _t50(E)
    I0, A0 = len(E._paramsEval.imgIds), len(E._paramsEval.areaRng)
    K = len(p.catIds)
    scores, tps, ks = [], [], []
    npig = np.zeros(K, dtype=int)
    for k in range(K):
        for i in range(I0):
            e = E.evalImgs[k * A0 * I0 + area_idx * I0 + i]
            if e is None:
                continue
            s = np.asarray(e["dtScores"][:max_det])
            m = e["dtMatches"][t, :max_det] > 0
            ig = e["dtIgnore"][t, :max_det].astype(bool)
            scores.append(s[~ig]); tps.append(m[~ig]); ks.append(np.full((~ig).sum(), k))
            npig[k] += int(np.count_nonzero(np.asarray(e["gtIgnore"]) == 0))
    cat = lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt)
    return cat(scores, float), cat(tps, bool), cat(ks, int), npig


def operating_point(E: COCOeval, thr: float) -> dict:
    s, tp, k, npig = match_table(E)
    keep = s >= thr
    K = len(npig)
    TP = np.bincount(k[keep & tp], minlength=K)
    FP = np.bincount(k[keep & ~tp], minlength=K)
    FN = npig - TP

    def prf(tp_, fp_, fn_):
        P = tp_ / (tp_ + fp_) if tp_ + fp_ else 0.0
        R = tp_ / (tp_ + fn_) if tp_ + fn_ else 0.0
        return P, R, (2 * P * R / (P + R) if P + R else 0.0)

    P, R, F1 = prf(TP.sum(), FP.sum(), FN.sum())
    per = [dict(zip(("P", "R", "F1"), prf(TP[i], FP[i], FN[i])), TP=int(TP[i]), FP=int(FP[i]), FN=int(FN[i]))
           for i in range(K)]
    return {"thr": float(thr), "P": P, "R": R, "F1": F1, "TP": int(TP.sum()), "FP": int(FP.sum()),
            "FN": int(FN.sum()), "per_class": per}


def f1_optimal_threshold(E_val: COCOeval) -> float:
    """Global confidence threshold maximising micro-F1 on a *validation* evaluation."""
    s, tp, _, npig = match_table(E_val)
    best, best_thr = -1.0, 0.25
    for thr in F1_GRID:
        keep = s >= thr
        TP, FP = int((keep & tp).sum()), int((keep & ~tp).sum())
        FN = int(npig.sum()) - TP
        f1 = 2 * TP / (2 * TP + FP + FN) if TP else 0.0
        if f1 > best:
            best, best_thr = f1, float(thr)
    return best_thr


def d_ece(E: COCOeval, conf_min: float = 0.25, n_bins: int = 10) -> dict:
    """Detection ECE (Küppers et al., 2020) over confidence only; precision per bin at IoU 0.5."""
    s, tp, _, _ = match_table(E)
    keep = s >= conf_min
    s, tp = s[keep], tp[keep]
    edges = np.linspace(conf_min, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(s, edges[1:-1]), 0, n_bins - 1)
    conf_b, prec_b, n_b = np.zeros(n_bins), np.zeros(n_bins), np.zeros(n_bins, dtype=int)
    for b in range(n_bins):
        m = idx == b
        n_b[b] = int(m.sum())
        if n_b[b]:
            conf_b[b], prec_b[b] = float(s[m].mean()), float(tp[m].mean())
    N = max(1, int(n_b.sum()))
    value = float(np.sum(n_b / N * np.abs(prec_b - conf_b)))
    return {"D_ECE": value, "bin_edges": edges.tolist(), "bin_conf": conf_b.tolist(),
            "bin_precision": prec_b.tolist(), "bin_count": n_b.tolist()}


def _iou_xywh(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax2, ay2, bx2, by2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, 0][:, None], b[:, 0][None]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, 1][:, None], b[:, 1][None]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return np.where(union > 0, inter / union, 0.0)


def confusion_matrix(gt: dict, results: list[dict], n_cls: int, conf: float = 0.25, iou: float = 0.5) -> np.ndarray:
    """(n_cls+1)^2 matrix, rows = GT class, cols = predicted class, last index = background.

    Class-agnostic greedy one-to-one matching by descending IoU >= ``iou``. Detections
    whose centre lies in a crowd/ignore box of the same image are dropped.
    """
    cm = np.zeros((n_cls + 1, n_cls + 1), dtype=int)
    by_img_gt: dict[int, list] = {}
    for a in gt["annotations"]:
        by_img_gt.setdefault(a["image_id"], []).append(a)
    by_img_dt: dict[int, list] = {}
    for d in results:
        if d["score"] >= conf:
            by_img_dt.setdefault(d["image_id"], []).append(d)
    for im in gt["images"]:
        anns = by_img_gt.get(im["id"], [])
        crowd = np.array([a["bbox"] for a in anns if a["iscrowd"]]).reshape(-1, 4)
        g = [a for a in anns if not a["iscrowd"]]  # crowd/ignore regions are the only replicated anns
        dts = by_img_dt.get(im["id"], [])
        if len(crowd):
            def in_crowd(d):
                cx, cy = d["bbox"][0] + d["bbox"][2] / 2, d["bbox"][1] + d["bbox"][3] / 2
                return np.any((crowd[:, 0] <= cx) & (cx <= crowd[:, 0] + crowd[:, 2]) &
                              (crowd[:, 1] <= cy) & (cy <= crowd[:, 1] + crowd[:, 3]))
            dts = [d for d in dts if not in_crowd(d)]
        gb = np.array([a["bbox"] for a in g]).reshape(-1, 4)
        db = np.array([d["bbox"] for d in dts]).reshape(-1, 4)
        gm, dm = np.zeros(len(g), bool), np.zeros(len(dts), bool)
        if len(g) and len(dts):
            M = _iou_xywh(gb, db)
            pairs = np.argwhere(M >= iou)
            for gi, di in sorted(pairs.tolist(), key=lambda x: -M[x[0], x[1]]):
                if not gm[gi] and not dm[di]:
                    gm[gi] = dm[di] = True
                    cm[g[gi]["category_id"] - 1, dts[di]["category_id"] - 1] += 1
        for gi in np.flatnonzero(~gm):
            cm[g[gi]["category_id"] - 1, n_cls] += 1
        for di in np.flatnonzero(~dm):
            cm[n_cls, dts[di]["category_id"] - 1] += 1
    return cm


def tide_errors(gt: dict, results: list[dict], mode: str = "box") -> dict:
    """TIDE (Bolya et al., ECCV 2020) main + special error dAP at IoU 0.5 (bg threshold 0.1)."""
    from tidecv import TIDE, Data
    g, p = Data("gt"), Data("pred")
    key = "box" if mode == "box" else "mask"

    def _mask_of(a):
        seg = a.get("segmentation")
        if isinstance(seg, list):  # polygon(s) -> RLE; TIDE/pycocotools.iou needs RLE dicts
            from pycocotools import mask as mask_util
            im = next(i for i in gt["images"] if i["id"] == a["image_id"])
            seg = mask_util.merge(mask_util.frPyObjects(seg, im["height"], im["width"]))
        return seg

    for a in gt["annotations"]:
        payload = {"box": a["bbox"]} if key == "box" else {"mask": _mask_of(a)}
        if a["iscrowd"]:
            g.add_ignore_region(a["image_id"], a["category_id"], **payload)
        else:
            g.add_ground_truth(a["image_id"], a["category_id"], **payload)
    for d in results:
        payload = {"box": d["bbox"]} if key == "box" else {"mask": d["segmentation"]}
        p.add_detection(d["image_id"], d["category_id"], d["score"], **payload)
    t = TIDE(mode=TIDE.BOX if key == "box" else TIDE.MASK)
    empty = {"main": {}, "special": {}}
    if not any(not a["iscrowd"] for a in gt["annotations"]):
        return empty  # tidecv get_mAP divides by zero when no class has usable GT
    with contextlib.redirect_stdout(io.StringIO()):
        t.evaluate(g, p, name="run")
        try:
            main, special = t.get_main_errors()["run"], t.get_special_errors()["run"]
        except ZeroDivisionError:
            return empty
    return {"main": {k: float(v) for k, v in main.items()}, "special": {k: float(v) for k, v in special.items()}}
