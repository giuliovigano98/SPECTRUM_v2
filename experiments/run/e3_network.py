"""E3: packet-loss transmission on SPECTRUM-video (PROTOCOL §5.3, coverage e3).

(a) loss grid: p x b x seeds x {h264,h265} at 1000 kbps native, GOP 2 s, plus
    h264 GOP 0.5 s and h264 intra-refresh ablations on the same grid
    (b=5 skipped at p=0: identical to b=1).
(b) link profiles P1-P5 (P5 at 10% and 20% loss): rung = highest NATIVE_KBPS
    <= 0.8 x capacity, h264 and h265, seeds 0-4.

The loss-free TS of each encoder configuration is encoded once and cached (encoders are
single-threaded and bit-exact, so the cached stream is identical to a re-encode); every loss
draw is applied to that same stream.
"""
from __future__ import annotations

import argparse
import threading
from pathlib import Path

import numpy as np

from experiments.compression.video import EncCfg, NATIVE_KBPS, Source, encode_ts, transmit_ts
from experiments.eval.evaluate import EvalSpec, evaluate
from experiments.run import common
from experiments.run.e2_video import VIDEO, probe

LOSS_P = [0.0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
BURSTS = [1, 5]
SEEDS = [0, 1, 2, 3, 4]
# profile id -> (uplink capacity kbps, loss p, burst b) from PROTOCOL §5.3
PROFILES = {"P1": (40_000, 0.001, 1), "P2": (4_000, 0.01, 5), "P3": (7_000, 0.02, 1),
            "P4": (1_000, 0.02, 5), "P5a": (250, 0.10, 5), "P5b": (250, 0.20, 5)}


def run_list() -> list[dict]:
    runs = []
    cfgs = [(EncCfg("h264", 1000), "grid"), (EncCfg("h265", 1000), "grid"),
            (EncCfg("h264", 1000, gop_s=0.5), "ablation_gop0.5"),
            (EncCfg("h264", 1000, intra_refresh=True), "ablation_ir")]
    for cfg, group in cfgs:
        for p_ in LOSS_P:
            for b in BURSTS:
                if p_ == 0 and b == 5:
                    continue  # identical to b=1
                for s in SEEDS:
                    runs.append({"id": f"{group}_{cfg.tag()}_p{p_:g}_b{b}_s{s}", "cfg": cfg,
                                 "loss_p": p_, "burst": b, "seed": s, "profile": None,
                                 "family": "packet_loss"})
    for pid, (cap, lp, b) in PROFILES.items():
        rung = max(k for k in NATIVE_KBPS if k <= 0.8 * cap)
        for codec in ("h264", "h265"):
            cfg = EncCfg(codec, rung)
            for s in SEEDS:
                runs.append({"id": f"profile_{pid}_{cfg.tag()}_s{s}", "cfg": cfg,
                             "loss_p": lp, "burst": b, "seed": s, "profile": pid,
                             "family": "link_profile"})
    return runs


_TS_CACHE: dict[str, object] = {}
_TS_LOCK = threading.Lock()


def cached_ts(src: Source, cfg: EncCfg):
    with _TS_LOCK:
        if cfg.tag() not in _TS_CACHE:
            _TS_CACHE[cfg.tag()] = encode_ts(src, cfg)
        return _TS_CACHE[cfg.tag()]


class TxTransform:
    """Lazily runs one loss-grid transmission (thread-safe) and serves frames by stem."""

    def __init__(self, src: Source, run: dict, wanted: set[int]):
        self._src, self._run, self._wanted = src, run, wanted
        self._lock = threading.Lock()
        self._t = None

    def _ensure(self):
        with self._lock:
            if self._t is None:
                r = self._run
                self._t = transmit_ts(cached_ts(self._src, r["cfg"]), self._src, r["cfg"], self._wanted,
                                      loss_p=r["loss_p"], burst=r["burst"], seed=r["seed"])
            return self._t

    def stats(self) -> dict:
        return dict(self._ensure().stats)

    def __call__(self, bgr: np.ndarray, stem: str) -> np.ndarray:
        return self._ensure().frames[int(stem.rsplit("_", 1)[1])]


def main():
    p = common.base_parser("E3 packet-loss evaluations")
    p.add_argument("--video-root", type=Path)
    p.add_argument("--source", type=Path, default=VIDEO)
    p.add_argument("--conditions", help="comma-separated run-id substrings")
    p.add_argument("--max-runs", type=int, help="only the first N runs (smoke)")
    args = p.parse_args()
    common.setup(args)

    src = probe(args.source)
    vdirs = common.spectrum_video(args.video_root)
    assert vdirs["img_dir"].is_dir(), f"no image dir {vdirs['img_dir']}"
    stems = common.limit_stems(args, vdirs["img_dir"])
    wanted = common.frame_indices(vdirs["img_dir"], stems)

    runs = run_list()
    if args.conditions:
        keep = [c.strip() for c in args.conditions.split(",")]
        runs = [r for r in runs if any(k in r["id"] for k in keep)]
    if args.max_runs:
        runs = runs[: args.max_runs]
    assert runs, "no runs selected"
    models = common.select_models("e3", args)
    print(f"[e3] {len(runs)} transmissions x {len(models)} models, wanted={len(wanted)} frames")

    for r in runs:
        cfg = r["cfg"]
        cond = {"family": r["family"], "level": r["id"], "arm": "none", "codec": cfg.codec,
                "kbps": cfg.kbps, "gop_s": cfg.gop_s, "intra_refresh": cfg.intra_refresh,
                "loss_p": r["loss_p"], "burst": r["burst"], "seed": r["seed"],
                "profile": r["profile"] or ""}
        tx = TxTransform(src, r, wanted)
        for e in models:
            model = common.load_eval_model(e)
            spec = EvalSpec(model_id=e["id"], model_path=str(common.weights_path(e)), arch=e["arch"],
                            dataset="SPECTRUM-video", split="test", img_dir=vdirs["img_dir"],
                            box_label_dir=vdirs["box_label_dir"], ignore_dir=vdirs.get("ignore_dir"),
                            condition=cond, transform=tx, image_stems=stems,
                            purpose="E3: packet loss", device=args.device, batch=args.batch,
                            workers=4, extra_rows=lambda tx=tx: common.numeric_rows(tx.stats()))
            res = evaluate(spec, model=model)
            print(f"[{e['id']}] {r['id']}{' (skipped)' if res.get('skipped') else ''}")
        if tx._t is not None:
            s = tx.stats()
            print(f"[e3] {r['id']}: loss_realised={s['loss_realised']:.4f} "
                  f"burst={s['burst_realised']:.2f} frozen={s['frozen_frac']:.3f} "
                  f"ts={s['ts_kbps']:.0f}kbps decoded={s['decoded_frames']}")
        else:
            print(f"[e3] {r['id']}: all models skipped")
        tx._t = None


if __name__ == "__main__":
    main()
