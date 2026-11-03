"""E1: lighting corruptions x enhancement arms on DS2-R test (PROTOCOL §5.1).

Arms: e1_all_arms models get {none, spectrum_enh, clahe_only, sat_only, zerodce_pp}
on every condition plus ``dcp`` on the haze family; e1_none models get ``none``.
transform = corruption then arm. Includes the real-luminance tertile analysis
(boundaries from val, bins evaluated on test).
"""
from __future__ import annotations

import json
from functools import partial

import cv2
import numpy as np

from experiments.eval import registry
from experiments.eval.canonical import load_canonical
from experiments.eval.evaluate import EvalSpec, evaluate
from experiments.lighting.corruptions import lighting_conditions
from experiments.lighting.enhancers import ARMS
from experiments.run import common

ALL_ARMS = ["none", "spectrum_enh", "clahe_only", "sat_only", "zerodce_pp"]
BIN_ARMS = ["none", "spectrum_enh", "clahe_only", "sat_only", "zerodce_pp"]


def _arm_fn(arm: str, device: str):
    if arm == "none":
        return None
    if arm == "zerodce_pp":
        return lambda bgr, stem: ARMS[arm](bgr, stem, device=device)
    return ARMS[arm]


def _transform(cond_fn, arm_fn):
    def t(bgr, stem):
        x = cond_fn(bgr, stem)
        return arm_fn(x, stem) if arm_fn is not None else x
    return t


def _spec(e, args, condition, transform, stems, workers, purpose):
    d = common.ds2r_split("test")
    if e["task"] == "seg":
        d.update(common.ds2r_seg_split("test"))
    return EvalSpec(model_id=e["id"], model_path=str(common.weights_path(e)), arch=e["arch"],
                    dataset="DS2R", split="test", img_dir=d["img_dir"],
                    box_label_dir=d["box_label_dir"], segm_label_dir=d.get("segm_label_dir"),
                    ignore_dir=d.get("ignore_dir"), condition=condition, transform=transform,
                    image_stems=stems, purpose=purpose, device=args.device, batch=args.batch,
                    workers=workers)


def _mean_lstar(img_dir, stems) -> dict[str, float]:
    out = {}
    for s in stems:
        img = load_canonical(img_dir / f"{s}.jpg") if (img_dir / f"{s}.jpg").exists() else None
        if img is None:  # fall back to any suffix
            p = next((q for q in img_dir.iterdir() if q.stem == s and q.is_file()), None)
            img = load_canonical(p)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        out[s] = float(lab[..., 0].mean() * 100.0 / 255.0)  # CIELAB L* in 0-100
    return out


def _luminance_bins(args) -> dict:
    """Tertile boundaries on val canonical L*; per-stem L* for val and test."""
    path = registry.REG / "luminance_bins.json"
    if path.exists():
        return json.loads(path.read_text())
    from experiments.eval.gt import list_images
    val_dir, test_dir = common.DS2R / "val" / "images", common.DS2R / "test" / "images"
    val_stems = [p.stem for p in list_images(val_dir)]
    test_stems = [p.stem for p in list_images(test_dir)]
    if args.limit:
        val_stems, test_stems = val_stems[: args.limit * 4], test_stems[: args.limit * 4]
    print(f"[luminance] computing L* on {len(val_stems)} val + {len(test_stems)} test images")
    val_L, test_L = _mean_lstar(val_dir, val_stems), _mean_lstar(test_dir, test_stems)
    b1, b2 = np.percentile(list(val_L.values()), [100 / 3, 200 / 3]).tolist()
    data = {"boundaries": [b1, b2], "val": val_L, "test": test_L}
    path.write_text(json.dumps(data))
    return data


def main():
    p = common.base_parser("E1 lighting evaluations")
    p.add_argument("--conditions", help="comma-separated condition ids (e.g. ev-1,haze_b1)")
    p.add_argument("--arms", help="comma-separated arm names")
    p.add_argument("--skip-luminance", action="store_true")
    args = p.parse_args()
    common.setup(args)

    conds = lighting_conditions()
    if args.conditions:
        keep = {c.strip() for c in args.conditions.split(",")}
        conds = {k: v for k, v in conds.items() if k in keep}
        missing = keep - set(conds)
        assert not missing, f"unknown conditions {missing}"
    arm_filter = {a.strip() for a in args.arms.split(",")} if args.arms else None
    all_arms_keys = common.coverage_set("e1_all_arms")

    bins = None if args.skip_luminance else _luminance_bins(args)

    for e in common.select_models("e1_none", args):  # e1_none = superset coverage
        mid, model = e["id"], common.load_eval_model(e)
        arms = ALL_ARMS + ["dcp"] if e["key"] in all_arms_keys else ["none"]
        if arm_filter:
            arms = [a for a in arms if a in arm_filter]
        d = common.ds2r_split("test")
        stems = common.limit_stems(args, d["img_dir"])

        for cid, c in conds.items():
            for arm in arms:
                if arm == "dcp" and c["family"] != "haze":
                    continue
                afn = _arm_fn(arm, args.device)
                spec = _spec(e, args, {"family": c["family"], "level": c["level"], "arm": arm},
                             _transform(c["fn"], afn), stems,
                             workers=1 if arm == "zerodce_pp" else 6,
                             purpose="E1: lighting")
                r = evaluate(spec, model=model)
                ap = r.get("bbox", {}).get("stats", {}).get("AP50")
                print(f"[{mid}] {cid} arm={arm} AP50={ap}{' (skipped)' if r.get('skipped') else ''}")

        # real-luminance tertiles (clean images, arm transforms only)
        if bins is not None:
            b1, b2 = bins["boundaries"]
            levels = {"dark": lambda L: L <= b1, "mid": lambda L: b1 < L <= b2,
                      "bright": lambda L: L > b2}
            bin_arms = [a for a in (BIN_ARMS if e["key"] in all_arms_keys else ["none"])
                        if not arm_filter or a in arm_filter]
            for level, pred in levels.items():
                sel = [s for s, L in bins["test"].items() if pred(L)]
                if args.limit:
                    sel = sel[: args.limit]
                if not sel:
                    continue
                for arm in bin_arms:
                    afn = _arm_fn(arm, args.device)
                    spec = _spec(e, args, {"family": "luminance_bin", "level": level, "arm": arm},
                                 afn, sel, workers=1 if arm == "zerodce_pp" else 6,
                                 purpose="E1: real-luminance bin")
                    evaluate(spec, model=model)
            print(f"[{mid}] luminance bins done (b={b1:.1f},{b2:.1f})")


if __name__ == "__main__":
    main()
