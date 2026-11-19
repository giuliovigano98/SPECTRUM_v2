"""E2a: still-image codec conditions on DS2-R test (PROTOCOL §5.2, coverage e2a).

CodecTransform (lead-authored) records rate/distortion per image; its summary is
attached via ``extra_rows``. Video-codec bitstreams are bit-exact and cached on
disk (``experiments/work/e2a_bitstreams``), so later models only decode.
"""
from __future__ import annotations

import time

from experiments.compression.stills import CodecTransform, still_conditions
from experiments.eval.evaluate import EvalSpec, evaluate
from experiments.run import common


def main():
    p = common.base_parser("E2a still-image codec evaluations")
    p.add_argument("--conditions", help="comma-separated ids, e.g. jpeg_q90,h264_crf28")
    args = p.parse_args()
    common.setup(args)

    conds = still_conditions()
    ids = [f"{c['codec']}_{c['level']}" for c in conds]
    if args.conditions:
        keep = {c.strip() for c in args.conditions.split(",")}
        conds = [c for c, i in zip(conds, ids) if i in keep]
        assert conds, f"no conditions matched {keep} (ids look like {ids[:3]}...)"

    d = common.ds2r_split("test")
    stems = common.limit_stems(args, d["img_dir"])

    for e in common.select_models("e2a", args):
        model = common.load_eval_model(e)
        seg = common.ds2r_seg_split("test") if e["task"] == "seg" else {}
        for c in conds:
            t = CodecTransform(c["codec"], c["param"])
            cid = f"{c['codec']}_{c['level']}"
            spec = EvalSpec(model_id=e["id"], model_path=str(common.weights_path(e)), arch=e["arch"],
                            dataset="DS2R", split="test", img_dir=d["img_dir"],
                            box_label_dir=d["box_label_dir"], segm_label_dir=seg.get("segm_label_dir"),
                            ignore_dir=d.get("ignore_dir"),
                            condition={"family": c["family"], "level": c["level"], "arm": "none",
                                       "codec": c["codec"], "param": c["param"]},
                            transform=t, image_stems=stems, purpose="E2a: still codec",
                            device=args.device, batch=args.batch, workers=12,
                            extra_rows=lambda t=t: common.numeric_rows(t.summary()))
            t0 = time.time()
            r = evaluate(spec, model=model)
            if r.get("skipped"):
                print(f"[{e['id']}] {cid} skipped (already in registry)")
            else:
                print(f"[{e['id']}] {cid} wall={time.time() - t0:.1f}s summary={t.summary()}")


if __name__ == "__main__":
    main()
