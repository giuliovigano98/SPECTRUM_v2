"""E1b: adaptive enhancement -- apply spectrum_enh iff corrupted-frame luma < tau
(PROTOCOL §5.1). tau is selected on DS2-R val (mean AP50:95 over clean+lighting
conditions) from saved prediction files, then evaluated once on test.
"""
from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import cv2
import numpy as np

from experiments.common import DS2_NAMES
from experiments.eval import cocoboot as cb
from experiments.eval import registry
from experiments.eval.canonical import load_canonical
from experiments.eval.evaluate import EvalSpec, evaluate
from experiments.eval.gt import ImageRef, build_coco_gt, list_images
from experiments.lighting.corruptions import lighting_conditions
from experiments.lighting.enhancers import ARMS
from experiments.run import common
from experiments.run.e1_lighting import _luminance_bins, _transform

TAUS = list(range(0, 251, 10)) + [255]
IDENTITY = {"family": "clean", "level": "none", "fn": lambda bgr, stem: bgr}


def mean_luma(bgr: np.ndarray) -> float:
    """BT.601 luma mean (8-bit scale, float64) of the corrupted frame."""
    rgb = bgr[..., ::-1].astype(np.float64)
    return float((0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).mean())


def _conditions(keep: set[str] | None) -> dict[str, dict]:
    conds = {"clean": IDENTITY} | lighting_conditions()
    if keep is not None:
        missing = keep - set(conds)
        assert not missing, f"unknown conditions {missing}"
        conds = {k: v for k, v in conds.items() if k in keep}
    return conds


def _test_spec(e, args, condition, transform, stems, workers, purpose):
    d = common.ds2r_split("test")
    if e["task"] == "seg":
        d.update(common.ds2r_seg_split("test"))
    return EvalSpec(model_id=e["id"], model_path=str(common.weights_path(e)), arch=e["arch"],
                    dataset="DS2R", split="test", img_dir=d["img_dir"],
                    box_label_dir=d["box_label_dir"], segm_label_dir=d.get("segm_label_dir"),
                    ignore_dir=d.get("ignore_dir"), condition=condition, transform=transform,
                    image_stems=stems, purpose=purpose, device=args.device, batch=args.batch,
                    workers=workers)


def _val_spec(e, args, condition, transform, stems):
    d = common.ds2r_split("val")
    return EvalSpec(model_id=e["id"], model_path=str(common.weights_path(e)), arch=e["arch"],
                    dataset="DS2R", split="val", img_dir=d["img_dir"],
                    box_label_dir=d["box_label_dir"], segm_label_dir=None,
                    ignore_dir=d.get("ignore_dir"), condition=condition, transform=transform,
                    image_stems=stems, purpose="E1b: val tau selection",
                    device=args.device, batch=args.batch, workers=6, run_tide=False)


# -------------------------------------------------------------------------- stage: val
def stage_val(models, conds, args):
    for e in models:
        mid, model = e["id"], common.load_eval_model(e)
        stems = common.limit_stems(args, common.ds2r_split("val")["img_dir"])
        for cid, c in conds.items():
            for arm in ("none", "spectrum_enh"):
                afn = ARMS[arm]
                spec = _val_spec(e, args, {"family": c["family"], "level": c["level"], "arm": arm},
                                 _transform(c["fn"], afn), stems)
                r = evaluate(spec, model=model)
                ap = r.get("bbox", {}).get("stats", {}).get("AP50")
                print(f"[{mid}] val {cid} arm={arm} AP50={ap}{' (skipped)' if r.get('skipped') else ''}",
                      flush=True)


# -------------------------------------------------------------------------- stage: select
def _load_pred(eval_id: str) -> dict:
    with gzip.open(registry.PRED_DIR / f"{eval_id}.json.gz", "rt") as f:
        return json.load(f)


def _registry_ap(eval_id: str) -> float | None:
    if not registry.EVAL_CSV.exists():
        return None
    with open(registry.EVAL_CSV) as f:
        for r in csv.DictReader(f):
            if r["eval_id"] == eval_id and r["metric"] == "AP" and r["class"] == "all":
                return float(r["value"])
    return None


def _cond_lumas(cid, c, stems, img_dir, cache) -> dict[str, float]:
    got = cache.setdefault(cid, {})
    missing = [s for s in stems if s not in got]
    for s in missing:
        p = img_dir / f"{s}.jpg"
        img = load_canonical(p if p.exists() else next(q for q in img_dir.iterdir()
                                                       if q.stem == s and q.is_file()))
        got[s] = mean_luma(c["fn"](img, s))
    if missing:
        print(f"[select] luma computed for {len(missing)} images @ {cid}", flush=True)
    return got


def stage_select(models, conds, args):
    val_dir = common.ds2r_split("val")["img_dir"]
    stems_all = common.limit_stems(args, val_dir)
    luma_path = registry.REG / "e1b_luma_val.json"
    luma_cache = json.loads(luma_path.read_text()) if luma_path.exists() else {}
    tau_path = registry.REG / "e1b_tau.json"
    taus = json.loads(tau_path.read_text()) if tau_path.exists() else {}

    for e in models:
        mid = e["id"]
        stems = stems_all or [p.stem for p in list_images(val_dir)]
        gt = None
        per_cond, frac, obj_sum = {}, {}, {t: 0.0 for t in TAUS}
        for cid, c in conds.items():
            ids = {}
            payloads = {}
            for arm in ("none", "spectrum_enh"):
                cond = {"family": c["family"], "level": c["level"], "arm": arm}
                eid = registry.make_eval_id(mid, "DS2R", "val", "bbox", cond)
                payloads[arm] = _load_pred(eid)
                ids[arm] = eid
            im_n, im_e = payloads["none"]["images"], payloads["spectrum_enh"]["images"]
            assert im_n == im_e, f"{mid} {cid}: val image indices differ between arms"
            if gt is None:
                refs = [ImageRef(im["id"], im["stem"], val_dir / f"{im['stem']}.jpg",
                                 im["width"], im["height"]) for im in im_n]
                d = common.ds2r_split("val")
                gt = cb.make_coco(build_coco_gt(refs, d["box_label_dir"], kind="box",
                                              names=DS2_NAMES, ignore_dir=d["ignore_dir"]))
            lumas = _cond_lumas(cid, c, [im["stem"] for im in im_n], val_dir, luma_cache)
            by_img = {arm: {} for arm in payloads}
            for arm, pl in payloads.items():
                for r in pl["results"]:
                    by_img[arm].setdefault(r["image_id"], []).append(r)
            ap_by_tau, fr_by_tau = {}, {}
            for tau in TAUS:
                mixed = []
                n_enh = 0
                for im in im_n:
                    use_enh = lumas[im["stem"]] < tau
                    n_enh += use_enh
                    mixed += by_img["spectrum_enh" if use_enh else "none"].get(im["id"], [])
                ap_by_tau[tau] = float(cb.run_cocoeval(gt, mixed, "bbox").stats[0])
                fr_by_tau[tau] = n_enh / len(im_n)
                obj_sum[tau] += ap_by_tau[tau]
            # sanity: tau=0 == registry AP of arm none for this condition
            reg_ap = _registry_ap(ids["none"])
            if reg_ap is not None:
                assert abs(ap_by_tau[0] - reg_ap) < 1e-9, \
                    f"{mid} {cid}: tau=0 AP {ap_by_tau[0]} != registry {reg_ap}"
            if all(lumas[s] < 255 for s in [im["stem"] for im in im_n]):
                reg_e = _registry_ap(ids["spectrum_enh"])
                if reg_e is not None:
                    assert abs(ap_by_tau[255] - reg_e) < 1e-9, \
                        f"{mid} {cid}: tau=255 AP {ap_by_tau[255]} != registry {reg_e}"
            else:
                print(f"[select] {mid} {cid}: not all luma<255, skipping tau=255 check")
            per_cond[cid] = ap_by_tau
            frac[cid] = fr_by_tau
        objective = {t: obj_sum[t] / len(conds) for t in TAUS}
        best = max(objective.values())
        tau_star = min(t for t in TAUS if objective[t] == best)
        for t in TAUS:
            marker = " <== tau*" if t == tau_star else ""
            print(f"[select] {mid} tau={t:3d} meanAP={objective[t]:.6f}{marker}", flush=True)
        taus[mid] = {"tau": tau_star, "objective": {str(t): objective[t] for t in TAUS},
                     "per_condition_ap": {c: {str(t): v for t, v in a.items()}
                                          for c, a in per_cond.items()},
                     "frac_enhanced": {c: {str(t): v for t, v in f.items()}
                                       for c, f in frac.items()}}
    luma_path.write_text(json.dumps(luma_cache))
    tau_path.write_text(json.dumps(taus, indent=1))
    print(f"[select] wrote {tau_path}")


# -------------------------------------------------------------------------- stage: test
def stage_test(models, conds, args):
    taus = json.loads((registry.REG / "e1b_tau.json").read_text())
    bins = _luminance_bins(args)
    enh = ARMS["spectrum_enh"]

    def adaptive_tau(cond_fn, tau):
        def t(bgr, stem):
            x = cond_fn(bgr, stem)
            return enh(x, stem) if mean_luma(x) < tau else x
        return t

    for e in models:
        mid, model = e["id"], common.load_eval_model(e)
        assert mid in taus, f"no tau for {mid} -- run stage select first"
        tau = taus[mid]["tau"]
        stems = common.limit_stems(args, common.ds2r_split("test")["img_dir"])
        for cid, c in conds.items():
            cond = {"family": c["family"], "level": c["level"], "arm": "adaptive", "tau": tau}
            spec = _test_spec(e, args, cond, adaptive_tau(c["fn"], tau), stems, 6,
                              "E1b: adaptive test")
            r = evaluate(spec, model=model)
            ap = r.get("bbox", {}).get("stats", {}).get("AP50")
            print(f"[{mid}] {cid} arm=adaptive tau={tau} AP50={ap}"
                  f"{' (skipped)' if r.get('skipped') else ''}", flush=True)
        # real-luminance tertile bins: adaptive enhancement on clean images
        if bins is not None:
            b1, b2 = bins["boundaries"]
            for level, pred in {"dark": lambda L: L <= b1, "mid": lambda L: b1 < L <= b2,
                                "bright": lambda L: L > b2}.items():
                sel = [s for s, L in bins["test"].items() if pred(L)]
                if args.limit:
                    sel = sel[: args.limit]
                if not sel:
                    continue
                cond = {"family": "luminance_bin", "level": level, "arm": "adaptive", "tau": tau}
                spec = _test_spec(e, args, cond, adaptive_tau(IDENTITY["fn"], tau), sel, 6,
                                  "E1b: adaptive luminance bin")
                evaluate(spec, model=model)
            print(f"[{mid}] luminance bins done (tau={tau})", flush=True)


def main():
    p = common.base_parser("E1b adaptive enhancement")
    p.add_argument("--stage", default="all", choices=["val", "select", "test", "all"])
    p.add_argument("--conditions", help="comma-separated condition ids (incl. 'clean')")
    args = p.parse_args()
    common.setup(args)

    keep = {c.strip() for c in args.conditions.split(",")} if args.conditions else None
    conds = _conditions(keep)
    print(f"[run] {len(conds)} conditions: {', '.join(conds)}")
    models = common.select_models("e1b", args)

    if args.stage in ("val", "all"):
        stage_val(models, conds, args)
    if args.stage in ("select", "all"):
        stage_select(models, conds, args)
    if args.stage in ("test", "all"):
        stage_test(models, conds, args)


if __name__ == "__main__":
    main()
