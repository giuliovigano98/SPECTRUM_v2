"""Cross-content validation: packet-loss codec inversion on MOT17 pedestrians.

Uses the same MPEG-TS loss simulator as E3 (experiments.compression.video) but a
completely different content type (street-scene pedestrians, static camera),
different model weights (COCO-pretrained yolo26s, not DS2-trained), and a
different annotation source (MOT17 ground truth). If the codec-resilience
ordering replicates here, it is not a property of the SPECTRUM clip.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.compression.video import Source, EncCfg, run_condition  # noqa: E402

W, H = 960, 540  # downscaled from 1920x1080 for tractable single-thread encoding
FPS = 30.0


def build_source(seq_dir: Path, n_frames: int, out_dir: Path) -> Source:
    """Symlink the first n_frames images at half resolution into an image2 sequence."""
    img2 = out_dir / "seq"
    img2.mkdir(parents=True, exist_ok=True)
    srcs = sorted((seq_dir / "img1").glob("*.jpg"))[:n_frames]
    for i, s in enumerate(srcs, 1):
        dst = img2 / f"{i:06d}.jpg"
        if not dst.exists():
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(s),
                            "-vf", f"scale={W}:{H}", "-q:v", "2", str(dst)], check=True)
    return Source(input_args=["-framerate", str(int(FPS)), "-i", str(img2 / "%06d.jpg")],
                  width=W, height=H, n_frames=len(srcs), fps=FPS)


def load_mot_gt(gt_file: Path, n_frames: int, vis_min: float = 0.25) -> dict[int, list]:
    """frame index (0-based) -> list of [x,y,w,h] pixel boxes, pedestrians only."""
    out: dict[int, list] = {}
    for line in gt_file.open():
        fr, _id, x, y, w, h, conf, cls, vis = line.strip().split(",")[:9]
        if int(cls) != 1 or int(conf) != 1 or float(vis) < vis_min:
            continue
        fi = int(fr) - 1
        if fi >= n_frames:
            continue
        out.setdefault(fi, []).append([float(x) * W / 1920, float(y) * H / 1080,
                                       float(w) * W / 1920, float(h) * H / 1080])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=Path, required=True, help="MOT17 sequence dir (with img1/ gt/)")
    ap.add_argument("--n-frames", type=int, default=300)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--workdir", type=Path, default=Path("/tmp/mot17val"))
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()

    args.workdir.mkdir(parents=True, exist_ok=True)
    src = build_source(args.seq, args.n_frames, args.workdir)
    print(f"[mot17val] source {src.n_frames} frames {src.width}x{src.height}")

    gt = load_mot_gt(args.seq / "gt" / "gt.txt", src.n_frames)
    wanted = set(range(0, src.n_frames, args.stride))
    print(f"[mot17val] {len(wanted)} wanted frames, gt frames with boxes: "
          f"{len([w for w in wanted if gt.get(w)])}")

    from ultralytics import YOLO
    model = YOLO("weights/yolo26s.pt")

    grid = []
    for codec in ("h264", "h265"):
        for mode, burst in (("rand", 1), ("burst", 5)):
            for p in (0.0, 0.1, 0.2):
                for seed in (0, 1):
                    grid.append((codec, mode, p, burst, seed))

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    results = {}
    for codec, mode, p, burst, seed in grid:
        cfg = EncCfg(codec=codec, kbps=1000)
        tr = run_condition(src, cfg, wanted, loss_p=p, burst=float(burst), seed=seed,
                           transmit=(p > 0))
        # inference on wanted frames
        frames_sorted = sorted(tr.frames)
        imgs = [tr.frames[i] for i in frames_sorted]
        preds = model.predict(imgs, verbose=False, device=args.device, conf=0.001, max_det=300)
        # score person class AP50
        images, anns, res = [], [], []
        aid = 0
        for k, fi in enumerate(frames_sorted):
            images.append({"id": k, "width": W, "height": H})
            for (x, y, w, h) in gt.get(fi, []):
                anns.append({"id": aid, "image_id": k, "category_id": 0,
                             "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0})
                aid += 1
            boxes = preds[k].boxes
            if boxes is not None and len(boxes):
                xyxy = boxes.xyxy.cpu().numpy()
                cls = boxes.cls.cpu().numpy().astype(int)
                conf = boxes.conf.cpu().numpy()
                for b, c, s in zip(xyxy, cls, conf):
                    if c != 0:
                        continue
                    x1, y1, x2, y2 = b
                    res.append({"image_id": k, "category_id": 0,
                                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                                "score": float(s)})
        gtj = {"images": images, "annotations": anns,
               "categories": [{"id": 0, "name": "person"}]}
        coco = COCO()
        coco.dataset = gtj
        coco.createIndex()
        cd = coco.loadRes(res) if res else None
        ap50 = float("nan")
        if cd is not None and anns:
            ev = COCOeval(coco, cd, "bbox")
            ev.params.maxDets = [1, 10, 300]
            ev.evaluate(); ev.accumulate(); ev.summarize()
            ap50 = float(ev.stats[1])
        frozen = tr.stats.get("frozen_frac", 0.0)
        results[f"{codec}_{mode}_p{p}_s{seed}"] = {"ap50": ap50, "frozen": frozen}
        print(f"[mot17val] {codec} {mode} p={p} seed={seed}: AP50={ap50:.3f} frozen={frozen:.2f}")

    out = args.workdir / "mot17_results.json"
    out.write_text(json.dumps(results, indent=1))
    print(f"[mot17val] written {out}")


if __name__ == "__main__":
    main()
