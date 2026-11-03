"""Correctness tests for the evaluation core. Run: python -m experiments.tests.test_cocoboot"""
from __future__ import annotations

import numpy as np

from experiments.eval.cocoboot import (accumulate_weighted, bootstrap_weights, extract_curves, holm,
                                       make_coco, run_cocoeval, summary_from_curves)


def synthetic(n_images=60, n_cls=4, seed=1, crowd=True):
    """Random GT + noisy detections (TPs with jitter, FPs, misses, duplicates, some crowd GT)."""
    rng = np.random.default_rng(seed)
    images, anns, dets = [], [], []
    aid = 1
    for i in range(n_images):
        W, H = int(rng.integers(300, 1280)), int(rng.integers(300, 900))
        images.append({"id": i, "file_name": f"im{i}", "width": W, "height": H})
        for _ in range(int(rng.integers(0, 6))):
            c = int(rng.integers(1, n_cls + 1))
            bw, bh = rng.uniform(8, W / 2), rng.uniform(8, H / 2)
            x, y = rng.uniform(0, W - bw), rng.uniform(0, H - bh)
            is_crowd = int(crowd and rng.random() < 0.05)
            anns.append({"id": aid, "image_id": i, "category_id": c, "bbox": [x, y, bw, bh],
                         "area": bw * bh, "iscrowd": is_crowd})
            aid += 1
            if rng.random() < 0.8:  # detected, with jitter, maybe wrong class
                j = rng.normal(0, 0.08, 4) * [bw, bh, bw, bh]
                cc = c if rng.random() < 0.85 else int(rng.integers(1, n_cls + 1))
                dets.append({"image_id": i, "category_id": cc, "bbox": [x + j[0], y + j[1], bw + j[2], bh + j[3]],
                             "score": float(rng.uniform(0.2, 1.0))})
                if rng.random() < 0.15:  # duplicate
                    dets.append({"image_id": i, "category_id": cc, "bbox": [x, y, bw * 1.1, bh * 0.9],
                                 "score": float(rng.uniform(0.001, 0.6))})
        for _ in range(int(rng.integers(0, 4))):  # false positives
            bw, bh = rng.uniform(8, W / 3), rng.uniform(8, H / 3)
            dets.append({"image_id": i, "category_id": int(rng.integers(1, n_cls + 1)),
                         "bbox": [rng.uniform(0, W - bw), rng.uniform(0, H - bh), bw, bh],
                         "score": float(np.round(rng.uniform(0.001, 0.7), 2))})  # rounded -> score ties
    cats = [{"id": c, "name": f"c{c}"} for c in range(1, n_cls + 2)]  # last category absent
    return {"images": images, "annotations": anns, "categories": cats}, dets


def test_weighted_equals_pycocotools():
    for seed in range(5):
        gt, dets = synthetic(seed=seed)
        E = run_cocoeval(make_coco(gt), dets)
        c = extract_curves(E)
        prec, rec = accumulate_weighted(c, np.ones(c.n_images))
        ref_p = E.eval["precision"][:, :, :, 0, 2]
        ref_r = E.eval["recall"][:, :, 0, 2]
        assert np.array_equal(prec, ref_p), f"precision mismatch (seed {seed}): {np.abs(prec - ref_p).max()}"
        assert np.array_equal(rec, ref_r), f"recall mismatch (seed {seed})"
        s = summary_from_curves(prec, rec, c.iou_thrs)
        for name, idx in (("AP", 0), ("AP50", 1), ("AP75", 2), ("AR100", 8)):
            assert abs(s[name] - E.stats[idx]) < 1e-12, (name, s[name], E.stats[idx])


def test_weight_two_equals_physical_duplicate():
    """An image with weight 2 must match a dataset where that image physically appears twice."""
    gt, dets = synthetic(n_images=40, seed=7, crowd=False)
    dup = 3
    gt2 = {"images": gt["images"] + [dict(gt["images"][dup], id=1000)],
           "annotations": gt["annotations"] + [dict(a, id=10000 + a["id"], image_id=1000)
                                               for a in gt["annotations"] if a["image_id"] == dup],
           "categories": gt["categories"]}
    dets2 = dets + [dict(d, image_id=1000) for d in dets if d["image_id"] == dup]
    E2 = run_cocoeval(make_coco(gt2), dets2)
    E = run_cocoeval(make_coco(gt), dets)
    c = extract_curves(E)
    w = np.ones(c.n_images)
    w[dup] = 2
    s = summary_from_curves(*accumulate_weighted(c, w), c.iou_thrs)
    # tie order between the two copies can differ from pycocotools' concatenation order;
    # the difference must be negligible
    for name, idx in (("AP", 0), ("AP50", 1), ("AR100", 8)):
        assert abs(s[name] - E2.stats[idx]) < 2e-3, (name, s[name], E2.stats[idx])


def test_perfect_and_empty():
    gt, _ = synthetic(n_images=20, seed=3, crowd=False)
    perfect = [{"image_id": a["image_id"], "category_id": a["category_id"], "bbox": a["bbox"], "score": 0.9}
               for a in gt["annotations"]]
    E = run_cocoeval(make_coco(gt), perfect)
    assert abs(E.stats[0] - 1.0) < 1e-9 and abs(E.stats[8] - 1.0) < 1e-9
    E0 = run_cocoeval(make_coco(gt), [])
    c = extract_curves(E0)
    s = summary_from_curves(*accumulate_weighted(c, np.ones(c.n_images)), c.iou_thrs)
    assert s["AP"] == 0.0 and s["AR100"] == 0.0


def test_bootstrap_and_holm():
    W = bootstrap_weights(50, n_boot=20)
    assert W.shape == (20, 50) and np.all(W.sum(1) == 50)
    assert np.array_equal(W, bootstrap_weights(50, n_boot=20))
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def _ref_tp(gt, dets, thr, iou=0.5):
    """Independent greedy same-class matching (COCO rule: by descending score, best IoU unmatched GT)."""
    from experiments.eval.extra import _iou_xywh
    tp = fp = 0
    npig = sum(1 for a in gt["annotations"] if not a["iscrowd"])
    for im in gt["images"]:
        for c in {a["category_id"] for a in gt["annotations"]} | {d["category_id"] for d in dets}:
            g = [a for a in gt["annotations"] if a["image_id"] == im["id"] and a["category_id"] == c]
            d = sorted([x for x in dets if x["image_id"] == im["id"] and x["category_id"] == c],
                       key=lambda x: -x["score"])[:100]
            used = np.zeros(len(g), bool)
            for x in d:
                best, bi = iou, -1
                for j, a in enumerate(g):
                    if used[j]:
                        continue
                    v = _iou_xywh(np.array([x["bbox"]]), np.array([a["bbox"]]))[0, 0]
                    if v >= best:
                        best, bi = v, j
                if x["score"] < thr:
                    if bi >= 0:
                        used[bi] = True
                    continue
                if bi >= 0:
                    used[bi] = True
                    tp += 1
                else:
                    fp += 1
    return tp, fp, npig - tp


def test_operating_point_matches_reference():
    from experiments.eval.extra import operating_point
    for seed in range(3):
        gt, dets = synthetic(seed=seed, crowd=False)
        E = run_cocoeval(make_coco(gt), dets)
        op = operating_point(E, 0.25)
        assert (op["TP"], op["FP"], op["FN"]) == _ref_tp(gt, dets, 0.25), (op["TP"], op["FP"], op["FN"])


def test_confusion_dece_tide():
    from experiments.eval.extra import confusion_matrix, d_ece, tide_errors
    gt, _ = synthetic(n_images=15, seed=4, crowd=False)
    perfect = [{"image_id": a["image_id"], "category_id": a["category_id"], "bbox": a["bbox"], "score": 0.95}
               for a in gt["annotations"]]
    swapped = [dict(d, category_id=(d["category_id"] % 4) + 1) for d in perfect]
    n = len(gt["annotations"])
    cm = confusion_matrix(gt, perfect, n_cls=5)
    assert np.trace(cm) == n and cm.sum() == n
    cm2 = confusion_matrix(gt, swapped, n_cls=5)
    assert np.trace(cm2[:5, :5]) == 0 and cm2[:5, :5].sum() == n
    de = d_ece(run_cocoeval(make_coco(gt), perfect))
    assert abs(de["D_ECE"] - 0.05) < 1e-9  # all TP at conf 0.95 -> |1 - 0.95|
    te = tide_errors(gt, swapped)
    assert te["main"]["Cls"] > 50  # misclassification dominates


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
