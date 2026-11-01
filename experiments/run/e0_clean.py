"""E0: clean DS2-R evaluations (PROTOCOL §3-4, coverage ``e0_clean``/``e0_ds3``).

(a) val -> F1-optimal thresholds -> experiments/registry/val_thresholds.json
(b) test clean (with val-F1 operating point; seg models also evaluated on DS2-R-seg)
(c) seg models -> DS2-R-human mask eval (skipped until the human set exists)
(d) YOLO26 NMS-mode (nms=None) clean-test reference row
(e) DS3-ext (box only)
(f) det-model sanity gate: ultralytics model.val vs. this harness' AP
"""
from __future__ import annotations

import csv
import json

from experiments.common import WORK
from experiments.eval import registry
from experiments.eval.evaluate import EvalSpec, evaluate
from experiments.run import common


def _spec(e, args, dataset, split, dirs, stems, purpose, **kw):
    return EvalSpec(model_id=e["id"], model_path=str(common.weights_path(e)), arch=e["arch"],
                    dataset=dataset, split=split, img_dir=dirs["img_dir"],
                    box_label_dir=dirs["box_label_dir"], segm_label_dir=dirs.get("segm_label_dir"),
                    ignore_dir=dirs.get("ignore_dir"), image_stems=stems, purpose=purpose,
                    device=args.device, batch=args.batch, **kw)


def main():
    p = common.base_parser("E0 clean evaluations")
    p.add_argument("--skip-sanity", action="store_true")
    args = p.parse_args()
    common.setup(args)

    thr_path = registry.REG / "val_thresholds.json"
    thresholds = json.loads(thr_path.read_text()) if thr_path.exists() else {}
    sanity_path = registry.REG / "sanity_gate.csv"
    ds3_keys = common.coverage_set("e0_ds3")
    is_smoke = args.scratch is not None

    for e in common.select_models("e0_clean", args):
        mid, model = e["id"], common.load_eval_model(e)
        seg = e["task"] == "seg"

        # (a) val -> thresholds
        d = common.ds2r_split("val")
        d.update(common.ds2r_seg_split("val") if seg else {})
        out = evaluate(_spec(e, args, "DS2R", "val", d, common.limit_stems(args, d["img_dir"]),
                             "val: threshold selection"), model=model)
        if "f1_thr" in out:
            thresholds.setdefault(mid, {}).update(out["f1_thr"])
            thr_path.write_text(json.dumps(thresholds, indent=1, sort_keys=True))
            print(f"[{mid}] val f1_thr={out['f1_thr']}")

        # (b) test clean
        d = common.ds2r_split("test")
        d.update(common.ds2r_seg_split("test") if seg else {})
        spec = _spec(e, args, "DS2R", "test", d, common.limit_stems(args, d["img_dir"]),
                     "E0: clean test", val_f1_thr=thresholds.get(mid, {}).get("bbox"))
        out_test = evaluate(spec, model=model)
        print(f"[{mid}] test clean {out_test.get('bbox', {}).get('stats', {})}")

        # (d) YOLO26 NMS-mode reference row
        if e["arch"] == "yolo26":  # fresh object: the head mode is fixed at a model's first predict
            spec.nms_mode = True
            evaluate(spec, model=common.load_eval_model(e))
            spec.nms_mode = False

        # (c) seg models: DS2-R-human mask eval
        if seg:
            hd = common.DS2R_HUMAN / "test"
            if hd.is_dir():
                stems = common.human_stems()
                if args.limit:
                    stems = stems[: args.limit]
                d = common.ds2r_split("test") | {"segm_label_dir": hd / "labels"}
                evaluate(_spec(e, args, "DS2R-human", "test", d, stems,
                               "E0: human mask GT"), model=model)
            else:
                print(f"[{mid}] datasets/DS2R_human not present -- human mask eval skipped")

        # (e) DS3-ext, box only
        if e["key"] in ds3_keys and common.DS3_EXT.is_dir():
            d = common.ds3_ext()
            evaluate(_spec(e, args, "DS3-ext", "test", d, common.limit_stems(args, d["img_dir"]),
                           "E0: external test"), model=model)

        # (f) sanity gate: ultralytics val vs. harness AP (det models only)
        if e["task"] == "det" and not args.skip_sanity and not is_smoke:
            kw = {"nms": False} if e["arch"] == "yolo26" else {}
            r = model.val(data=str(common.DS2R / "ds2r.yaml"), split="test", imgsz=640, batch=16,
                          conf=0.001, rect=False, plots=False, device=args.device,
                          project=str(WORK / "sanity"), name=mid, **kw)
            map5095, map50 = float(r.box.map), float(r.box.map50)
            h = out_test.get("bbox", {}).get("stats", {})
            diff = abs(map50 - h.get("AP50", float("nan")))
            registry.log_test_access(out_test.get("eval_ids", {}).get("bbox", ""), mid, "DS2R",
                                     {"family": "clean", "level": "none", "arm": "none",
                                      "sanity_gate": True}, "sanity gate: ultralytics val")
            new = not sanity_path.exists()
            with open(sanity_path, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["model_id", "ultralytics_map50_95", "ultralytics_map50",
                                "harness_AP", "harness_AP50", "abs_diff_ap50"])
                w.writerow([mid, map5095, map50, h.get("AP"), h.get("AP50"), diff])
            if diff > 0.01:
                print(f"!! SANITY GATE {mid}: |AP50 diff| = {diff:.4f} > 0.01 "
                      f"(ultralytics {map50:.4f} vs harness {h.get('AP50')})")
            else:
                print(f"[{mid}] sanity gate ok: |AP50 diff| = {diff:.4f}")


if __name__ == "__main__":
    main()
