"""E2b: live-coded video conditions on SPECTRUM-video (PROTOCOL §5.2, coverage e2b).

Source is video.mp4 (verified with ffprobe). Only frames present in
``<video-root>/images`` (``frame_%05d``) are evaluated; the GT lives in
``labels/`` (+ optional ``ignore/``). Each condition is encoded once and the
decoded frames are reused across the condition's models, then freed.
"""
from __future__ import annotations

import subprocess
import threading
from pathlib import Path

import numpy as np

from experiments.common import REPO
from experiments.compression.video import EncCfg, LADDER_HEIGHTS, LADDER_KBPS, NATIVE_KBPS, Source, run_condition
from experiments.eval.evaluate import EvalSpec, evaluate
from experiments.run import common

VIDEO = REPO / "video.mp4"


def probe(path: Path) -> Source:
    import json
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,nb_frames,r_frame_rate", "-of", "json", str(path)],
                       capture_output=True, check=True)
    s = json.loads(p.stdout)["streams"][0]
    num, den = s["r_frame_rate"].split("/")
    src = Source(input_args=["-i", str(path)], width=int(s["width"]), height=int(s["height"]),
                 n_frames=int(s["nb_frames"]), fps=float(num) / float(den))
    assert (src.width, src.height, round(src.fps)) == (1280, 720, 30), \
        f"unexpected source {src.width}x{src.height}@{src.fps} (protocol expects 1280x720@30)"
    return src


class VideoTransform:
    """Lazily encodes the source once (thread-safe) and serves decoded frames by stem."""

    def __init__(self, src: Source, cfg: EncCfg, wanted: set[int]):
        self._src, self._cfg, self._wanted = src, cfg, wanted
        self._lock = threading.Lock()
        self._t = None

    def _ensure(self):
        with self._lock:
            if self._t is None:
                self._t = run_condition(self._src, self._cfg, self._wanted, transmit=False)
            return self._t

    def stats(self) -> dict:
        return dict(self._ensure().stats)

    def __call__(self, bgr: np.ndarray, stem: str) -> np.ndarray:
        return self._ensure().frames[int(stem.rsplit("_", 1)[1])]


def conditions() -> list[tuple[str, EncCfg | None]]:
    out = [("source", None)]  # reference: the PNG frames as-is
    for codec in ("h264", "h265", "av1"):
        out += [(EncCfg(codec, k).tag(), EncCfg(codec, k)) for k in NATIVE_KBPS]
        out += [(EncCfg(codec, k, hgt).tag(), EncCfg(codec, k, hgt))
                for k in LADDER_KBPS for hgt in LADDER_HEIGHTS]
    return out


def main():
    p = common.base_parser("E2b video codec evaluations")
    p.add_argument("--video-root", type=Path, help="dir with images/ labels/ ignore/ "
                                                 "(default datasets/SPECTRUM_video)")
    p.add_argument("--source", type=Path, default=VIDEO, help="source video (default video.mp4)")
    p.add_argument("--conditions", help="comma-separated tags, e.g. source,h264_1000k")
    args = p.parse_args()
    common.setup(args)

    src = probe(args.source)
    print(f"[e2_video] source {src.width}x{src.height} {src.fps:g}fps {src.n_frames} frames")

    vdirs = common.spectrum_video(args.video_root)
    stems = common.limit_stems(args, vdirs["img_dir"])
    wanted = common.frame_indices(vdirs["img_dir"], stems)
    conds = conditions()
    if args.conditions:
        keep = {c.strip() for c in args.conditions.split(",")}
        conds = [(t, c) for t, c in conds if t in keep]
        assert conds, f"no conditions matched {keep}"
    models = common.select_models("e2b", args)
    assert vdirs["img_dir"].is_dir(), f"no image dir {vdirs['img_dir']}"

    for tag, cfg in conds:
        vt = None if cfg is None else VideoTransform(src, cfg, wanted)
        cond = ({"family": "source", "level": "reference", "arm": "none"}
                if cfg is None else
                {"family": "video_codec", "level": tag, "arm": "none", "codec": cfg.codec,
                 "kbps": cfg.kbps, "height": cfg.height or src.height, "gop_s": cfg.gop_s})
        for e in models:
            model = common.load_eval_model(e)
            spec = EvalSpec(model_id=e["id"], model_path=str(common.weights_path(e)), arch=e["arch"],
                            dataset="SPECTRUM-video", split="test", img_dir=vdirs["img_dir"],
                            box_label_dir=vdirs["box_label_dir"],
                            segm_label_dir=None, ignore_dir=vdirs.get("ignore_dir"),
                            condition=cond, transform=vt, image_stems=stems,
                            purpose="E2b: video codec", device=args.device, batch=args.batch,
                            workers=1 if vt is None else 4,
                            extra_rows=(lambda vt=vt: common.numeric_rows(vt.stats()))
                                        if vt is not None else None)
            r = evaluate(spec, model=model)
            print(f"[{e['id']}] {tag} done{' (skipped)' if r.get('skipped') else ''}")
        if vt is not None:
            if vt._t is not None:
                print(f"[e2_video] {tag} stats: {vt.stats()}")
            vt._t = None  # free decoded frames


if __name__ == "__main__":
    main()
