"""VisDrone-VID test-dev evaluations (PROTOCOL.md §5.2/§5.3, coverage visdrone).

Cross-content replication of the video results on 17 independent sequences:
E2b runs the codec ladder, E3 the loss grid (seeds 0-2, per protocol), with
model M12 (trained on VisDrone-DET). Each sequence is its own FFmpeg
``image2`` source encoded at native resolution and 30 fps; every 5th frame is
evaluated against the official VisDrone ground truth (categories 0/11 and
score==0 objects are crowd regions).
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import cv2
import numpy as np

from experiments.common import DATASETS, VISDRONE_NAMES
from experiments.compression.video import EncCfg, Source, encode_ts, transmit_ts
from experiments.eval.evaluate import EvalSpec, evaluate
from experiments.run import common
from experiments.run.e2_video import VideoTransform, conditions as e2b_conditions
from experiments.run.e3_network import BURSTS, LOSS_P

EVAL_ROOT = DATASETS / "VisDrone2019-VID_eval"
VIS_SEEDS = [0, 1, 2]  # PROTOCOL §5.3: seeds 0-2 for VisDrone


def probe_seq(seq_dir: Path, meta: dict) -> Source:
    return Source(input_args=["-framerate", "30", "-i", str(seq_dir / meta["source_glob"])],
                  width=meta["width"], height=meta["height"], n_frames=meta["n_frames"], fps=30.0)


class CanonResize:
    """Wraps a decoded-frame transform so output matches the canonical input size."""

    def __init__(self, inner):
        self.inner = inner

    def stats(self) -> dict:
        return self.inner.stats()

    def __call__(self, bgr: np.ndarray, stem: str) -> np.ndarray:
        fr = self.inner(bgr, stem)
        h, w = bgr.shape[:2]
        return fr if fr.shape[:2] == (h, w) else cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA)


def vis_runs() -> list[dict]:
    runs = []
    for cfg in (EncCfg("h264", 1000), EncCfg("h265", 1000)):
        for p_ in LOSS_P:
            for b in BURSTS:
                if p_ == 0 and b == 5:
                    continue
                for s in VIS_SEEDS:
                    runs.append({"id": f"grid_{cfg.tag()}_p{p_:g}_b{b}_s{s}", "cfg": cfg,
                                 "loss_p": p_, "burst": b, "seed": s})
    return runs


def e2b(seq: str, vdirs: dict, src: Source, stems, wanted, models, args) -> None:
    loaded = {e["id"]: common.load_eval_model(e) for e in models}
    for tag, cfg in e2b_conditions():
        vt = None if cfg is None else CanonResize(VideoTransform(src, cfg, wanted))
        cond = ({"family": "source", "level": "reference", "arm": "none", "sequence": seq}
                if cfg is None else
                {"family": "video_codec", "level": tag, "arm": "none", "sequence": seq,
                 "codec": cfg.codec, "kbps": cfg.kbps, "height": cfg.height or src.height,
                 "gop_s": cfg.gop_s})
        for e in models:
            spec = EvalSpec(model_id=e["id"], model_path=str(common.weights_path(e)), arch=e["arch"],
                            dataset="VisDrone-VID", split="test", img_dir=vdirs["img_dir"],
                            box_label_dir=vdirs["box_label_dir"], ignore_dir=vdirs["ignore_dir"],
                            condition=cond, transform=vt, image_stems=stems,
                            purpose="E2b: VisDrone-VID codec", device=args.device, batch=args.batch,
                            workers=1 if vt is None else 4, names=list(VISDRONE_NAMES),
                            extra_rows=(lambda vt=vt: common.numeric_rows(vt.stats()))
                                        if vt is not None else None)
            r = evaluate(spec, model=loaded[e["id"]])
            print(f"[{e['id']}] {seq}/{tag} done{' (skipped)' if r.get('skipped') else ''}")
        if vt is not None:
            vt.inner._t = None  # free decoded frames


def e3(seq: str, vdirs: dict, src: Source, stems, wanted, models, args) -> None:
    loaded = {e["id"]: common.load_eval_model(e) for e in models}
    ts_cache: dict[str, object] = {}
    ts_lock = threading.Lock()

    for r in vis_runs():
        cfg = r["cfg"]
        cond = {"family": "packet_loss", "level": r["id"], "arm": "none", "sequence": seq,
                "codec": cfg.codec, "kbps": cfg.kbps, "gop_s": cfg.gop_s,
                "intra_refresh": cfg.intra_refresh, "loss_p": r["loss_p"], "burst": r["burst"],
                "seed": r["seed"], "profile": ""}

        class TxTransform:
            def __init__(self):
                self._lock = threading.Lock()
                self._t = None

            def _ensure(self):
                with self._lock:
                    if self._t is None:
                        with ts_lock:
                            enc = ts_cache.setdefault(cfg.tag(), encode_ts(src, cfg))
                        self._t = transmit_ts(enc, src, cfg, wanted, loss_p=r["loss_p"],
                                              burst=r["burst"], seed=r["seed"])
                    return self._t

            def stats(self):
                return dict(self._ensure().stats)

            def __call__(self, bgr, stem):
                return self._ensure().frames[int(stem.rsplit("_", 1)[1])]

        tx = CanonResize(TxTransform())
        for e in models:
            spec = EvalSpec(model_id=e["id"], model_path=str(common.weights_path(e)), arch=e["arch"],
                            dataset="VisDrone-VID", split="test", img_dir=vdirs["img_dir"],
                            box_label_dir=vdirs["box_label_dir"], ignore_dir=vdirs["ignore_dir"],
                            condition=cond, transform=tx, image_stems=stems,
                            purpose="E3: VisDrone-VID packet loss", device=args.device,
                            batch=args.batch, workers=4, names=list(VISDRONE_NAMES),
                            extra_rows=lambda tx=tx: common.numeric_rows(tx.stats()))
            res = evaluate(spec, model=loaded[e["id"]])
            print(f"[{e['id']}] {seq}/{r['id']}{' (skipped)' if res.get('skipped') else ''}")
        if tx.inner._t is not None:
            s = tx.stats()
            print(f"[vis-e3] {seq}/{r['id']}: loss_realised={s['loss_realised']:.4f} "
                  f"frozen={s['frozen_frac']:.3f} ts={s['ts_kbps']:.0f}kbps")
        tx.inner._t = None


def main():
    p = common.base_parser("VisDrone-VID test-dev evaluations")
    p.add_argument("--eval-root", type=Path, default=EVAL_ROOT)
    p.add_argument("--suite", choices=["e2b", "e3"], required=True)
    p.add_argument("--sequences", help="comma-separated sequence names (default: all)")
    args = p.parse_args()
    common.setup(args)

    seqs = sorted(d for d in args.eval_root.iterdir() if (d / "meta.json").exists())
    if args.sequences:
        keep = {s.strip() for s in args.sequences.split(",")}
        seqs = [d for d in seqs if d.name in keep]
    assert seqs, f"no sequences under {args.eval_root} (run experiments.data.make_visdrone_vid first)"
    models = common.select_models("visdrone", args)
    print(f"[vis] {len(seqs)} sequences x {len(models)} models, suite={args.suite}")

    for seq_dir in seqs:
        meta = json.loads((seq_dir / "meta.json").read_text())
        src = probe_seq(Path(meta["source_dir"]), meta)
        vdirs = {"img_dir": seq_dir / "images", "box_label_dir": seq_dir / "labels",
                 "ignore_dir": (seq_dir / "ignore") if (seq_dir / "ignore").is_dir() else None}
        stems = common.limit_stems(args, vdirs["img_dir"])
        wanted = common.frame_indices(vdirs["img_dir"], stems)
        print(f"[vis] {seq_dir.name}: {src.width}x{src.height} {src.n_frames}f, "
              f"wanted={len(wanted)}")
        (e2b if args.suite == "e2b" else e3)(seq_dir.name, vdirs, src, stems, wanted, models, args)


if __name__ == "__main__":
    main()
