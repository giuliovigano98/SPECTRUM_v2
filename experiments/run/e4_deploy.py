"""E4: deployment (PROTOCOL §5.4 + DEVIATIONS E4 rows).

Parts: export | accuracy | latency | outline | live  (--parts csv, default all).

Exports: ONNX FP32, CoreML FP16 and CoreML W8A16 (quantize=8) of the catalog
.pt weights, each in its own tag dir with a `best.pt` copy so the output keeps
a `best.*` name (`arch_of` needs "yolo26" in the path). Latency runs each
(model, backend) in a fresh subprocess (`--latency-child`) so ru_maxrss is that
backend's peak. Timings require an idle machine unless --allow-busy.
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from experiments.common import REPO, WORK
from experiments.deploy import latency as lat
from experiments.deploy.outline import LEVELS, OutlineLevel, jpeg_bytes_mean
from experiments.eval import registry
from experiments.eval.evaluate import EvalSpec, evaluate
from experiments.eval.gt import list_images
from experiments.eval.infer import arch_of
from experiments.run import common

EXPORTS = {
    "onnx-fp32":    {"format": "onnx", "imgsz": 640, "batch": 1, "dynamic": False, "simplify": True},
    "coreml-fp16":  {"format": "coreml", "imgsz": 640, "quantize": 16},
    "coreml-w8a16": {"format": "coreml", "imgsz": 640, "quantize": 8},
}
PRECISION = {"onnx-fp32": "fp32", "coreml-fp16": "fp16", "coreml-w8a16": "w8a16"}
TAG_BACKEND = {"onnx-fp32": "onnx-cpu", "coreml-fp16": "coreml-fp16", "coreml-w8a16": "coreml-w8a16"}
TAG_FILE = {"onnx-fp32": "best.onnx", "coreml-fp16": "best.mlpackage", "coreml-w8a16": "best.mlpackage"}
VIDEO = REPO / "video.mp4"
GATE_CSV = "e4_export_gate.csv"


# --------------------------------------------------------------------------- helpers
def _export_dir(args, e, tag) -> Path:
    if args.scratch:
        return Path(args.scratch) / "exports" / e["id"] / tag
    return REPO / "runs_v2" / e["id"] / "exports" / tag


def _artifact(args, e, tag) -> Path:
    return _export_dir(args, e, tag) / TAG_FILE[tag]


def _backend_ok(args, tag: str) -> bool:
    if not args.backends:
        return True
    b = {x.strip() for x in args.backends.split(",")}
    return tag in b or TAG_BACKEND.get(tag) in b


def _wait_idle(args, what: str, timeout_s: float = 900) -> bool:
    """Wait for an idle machine before a timed measurement.

    Timed runs themselves push load1 above the 3.0 gate for ~1 min, so
    skip-on-busy would lock out every measurement after the first. Waiting
    keeps the guarantee that each measurement *starts* idle; a real external
    load that does not clear within timeout_s still skips the item."""
    t0 = time.time()
    while True:
        idle, why = lat.is_idle()
        if idle:
            return True
        if time.time() - t0 > timeout_s:
            print(f"[wait] {what}: still busy after {timeout_s:.0f}s ({why}) -- skipped", flush=True)
            return False
        time.sleep(15)


def _sha(path: Path) -> str:
    import hashlib
    if path.is_file():
        return registry.sha256_file(path)
    lines = []
    for f in sorted(path.rglob("*")):
        if f.is_file() and not f.name.startswith("."):
            lines.append(f"{f.relative_to(path)}:{registry.sha256_file(f)}")
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def _size_mb(path: Path) -> float:
    if path.is_file():
        return path.stat().st_size / 2 ** 20
    return sum(f.stat().st_size for f in path.rglob("*")
               if f.is_file() and not f.name.startswith(".")) / 2 ** 20


def _registered_ids() -> set[str]:
    if not registry.MODELS_CSV.exists():
        return set()
    with open(registry.MODELS_CSV) as f:
        return {r["model_id"] for r in csv.DictReader(f)}


def _thresholds() -> dict:
    p = registry.REG / "val_thresholds.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _base_ap(model_id: str) -> float | None:
    """Base model's clean DS2R/test bbox AP (class all), excluding nms_mode rows."""
    if not registry.EVAL_CSV.exists():
        return None
    with open(registry.EVAL_CSV) as f:
        for r in csv.DictReader(f):
            if (r["model_id"] == model_id and r["dataset"] == "DS2R" and r["split"] == "test"
                    and r["iou_type"] == "bbox" and r["metric"] == "AP" and r["class"] == "all"
                    and "nms_mode" not in json.loads(r["condition_json"])):
                return float(r["value"])
    return None


# --------------------------------------------------------------------------- export
def _register_export(args, e, tag, out: Path) -> None:
    mid = f"{e['id']}@{tag}"
    if mid in _registered_ids():
        print(f"[export] {mid} already registered")
        return
    import torch, ultralytics
    from ultralytics.utils.torch_utils import get_flops, get_num_params
    from ultralytics import YOLO
    base = YOLO(str(common.weights_path(e)))
    registry.register_model({
        "model_id": mid, "architecture": e["arch"], "size": e["size"], "task": e["task"],
        "train_data": e["train"], "weights_path": str(out), "weights_sha256": _sha(out),
        "file_mb": round(_size_mb(out), 3), "export_format": EXPORTS[tag]["format"],
        "precision": PRECISION[tag], "device": "cpu",
        "params": get_num_params(base.model), "gflops": get_flops(base.model, imgsz=640),
        "ultralytics": ultralytics.__version__, "torch": torch.__version__,
        "notes": f"exported from {e['path']}"})


def part_export(args) -> None:
    for e in common.select_models("e4_export", args):
        for tag, kw in EXPORTS.items():
            if not _backend_ok(args, tag):
                continue
            out = _artifact(args, e, tag)
            if out.exists():
                print(f"[export] {e['id']} {tag} exists -- skipped")
            else:
                d = _export_dir(args, e, tag)
                d.mkdir(parents=True, exist_ok=True)
                shutil.copy(common.weights_path(e), d / "best.pt")
                from ultralytics import YOLO
                # nms=False embeds the YOLO26 one-to-one head (PROTOCOL §4); the default (None) exports
                # the one-to-many graph with runtime NMS
                head = {"nms": False} if e["arch"] == "yolo26" else {}
                res = YOLO(str(d / "best.pt")).export(device="cpu", **kw, **head)
                assert out.exists(), f"export missing at {out} (returned {res})"
                print(f"[export] {e['id']} {tag} -> {out} ({_size_mb(out):.1f} MB)")
            _register_export(args, e, tag, out)


# --------------------------------------------------------------------------- accuracy
def part_accuracy(args) -> int:
    exit_code = 0
    thr = _thresholds()
    gate_path = Path(args.scratch) / GATE_CSV if args.scratch else WORK / GATE_CSV
    for e in common.select_models("e4_export", args):
        for tag in EXPORTS:
            if not _backend_ok(args, tag):
                continue
            art = _artifact(args, e, tag)
            if not art.exists():
                print(f"[accuracy] {e['id']} {tag}: no export -- skipped")
                continue
            mid = f"{e['id']}@{tag}"
            model = common.load_eval_model(e | {"path": str(art)})
            d = common.ds2r_split("test")
            if e["task"] == "seg":
                d.update(common.ds2r_seg_split("test"))
            spec = EvalSpec(model_id=mid, model_path=str(art), arch=e["arch"], dataset="DS2R",
                            split="test", img_dir=d["img_dir"], box_label_dir=d["box_label_dir"],
                            segm_label_dir=d.get("segm_label_dir"), ignore_dir=d.get("ignore_dir"),
                            image_stems=common.limit_stems(args, d["img_dir"]),
                            purpose="E4: export accuracy", device="cpu", batch=1,
                            val_f1_thr=thr.get(e["id"], {}).get("bbox"))
            out = evaluate(spec, model=model)
            ap = out.get("bbox", {}).get("stats", {}).get("AP")
            print(f"[accuracy] {mid} AP={ap}{' (skipped)' if out.get('skipped') else ''}")
            if tag != "onnx-fp32":
                continue
            base = _base_ap(e["id"])
            if base is None:
                print(f"[gate] {e['id']}: base DS2R/test clean AP row missing -- gate pending")
            elif ap is not None and abs(ap - base) > 0.005:
                print(f"!! EXPORT GATE {e['id']}: ONNX AP {ap:.4f} vs base {base:.4f} "
                      f"(|d|={abs(ap - base):.4f} > 0.005)")
                gate_path.parent.mkdir(parents=True, exist_ok=True)
                new = not gate_path.exists()
                with open(gate_path, "a", newline="") as f:
                    w = csv.writer(f)
                    if new:
                        w.writerow(["model_id", "onnx_ap", "base_ap", "abs_diff"])
                    w.writerow([e["id"], ap, base, abs(ap - base)])
                exit_code = 3
    return exit_code


# --------------------------------------------------------------------------- latency
def _latency_backends(args, e) -> list[tuple[str, Path]]:
    out = [("torch-mps", common.weights_path(e)), ("torch-cpu", common.weights_path(e))]
    if e["key"] in common.coverage_set("e4_export"):
        for tag, b in TAG_BACKEND.items():
            art = _artifact(args, e, tag)
            if art.exists():
                out.append((b, art))
    return out


def _latency_child(payload: dict) -> None:
    if payload.get("quick"):
        lat.N_WARMUP, lat.N_TIMED = 5, 20
    if payload.get("enhance"):
        from spectrum_live.inference.enhancement import enhance_frame

        class _Enh:
            def infer(self, im):
                enhance_frame(im)
                return []
        engine, device = _Enh(), "cpu"
    else:
        from spectrum_live.config import InferenceConfig
        from spectrum_live.inference.engine import InferenceEngine
        device = payload["device"]
        cfg = InferenceConfig(model_path=payload["model_path"], device=device,
                              enable_enhancement=False, enable_thermal=False,
                              confidence_threshold=0.25, max_det=300, img_size=640,
                              enable_masks=True)
        engine = InferenceEngine(cfg)
    from experiments.eval.canonical import load_canonical
    val_imgs = list_images(common.DS2R / "val" / "images")
    n = payload.get("limit") or 550
    frames = [load_canonical(p) for p in val_imgs[:n]]
    res = lat.time_engine(engine, frames, device)
    print(json.dumps(res))


def _write_eval(model_id, dataset, split, iou_type, cond, n_images, rows, tag="eval") -> None:
    eval_id = registry.make_eval_id(model_id, dataset, split, iou_type, cond)
    base = {"eval_id": eval_id, "model_id": model_id, "dataset": dataset, "split": split,
            "iou_type": iou_type, "condition_family": cond.get("family", ""),
            "condition_level": cond.get("level", ""), "arm": cond.get("arm", ""),
            "condition_json": json.dumps(cond, sort_keys=True), "n_images": n_images,
            "predictions_sha256": ""}
    registry.write_eval_rows(base, rows)
    print(f"[{tag}] {model_id} wrote {len(rows)} rows ({eval_id})")


def part_latency(args) -> None:
    jobs: list[tuple[str, str, Path, str]] = []  # model_id, backend, weights, device
    for e in common.select_models("e4_latency", args):
        for backend, wpath in _latency_backends(args, e):
            dev = "mps" if backend == "torch-mps" else "cpu"
            jobs.append((e["id"], backend, wpath, dev))
    jobs.append(("spectrum_enh", "cpu", None, "cpu"))
    backend_filter = {x.strip() for x in args.backends.split(",")} if args.backends else None

    for model_id, backend, wpath, dev in jobs:
        if backend_filter and backend not in backend_filter:
            continue
        cond = {"family": "latency", "level": backend, "arm": "none", "imgsz": 640,
                "batch": 1, "conf": 0.25, "frames": "DS2R val sorted 1-550"}
        eval_id = registry.make_eval_id(model_id, "DS2R", "val", "latency", cond)
        if eval_id in registry.existing_eval_ids():
            print(f"[latency] {model_id} {backend} skipped (already in registry)")
            continue
        if not args.allow_busy and not _wait_idle(args, f"latency {model_id} {backend}"):
            continue
        payload = ({"enhance": True} if model_id == "spectrum_enh" else
                   {"model_path": str(wpath), "device": dev})
        payload["limit"] = args.limit
        payload["quick"] = bool(args.latency_quick)
        env = dict(os.environ)
        if model_id.startswith("DS2R_rtdetr"):
            env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
        p = subprocess.run([sys.executable, "-m", "experiments.run.e4_deploy",
                            "--latency-child", json.dumps(payload)],
                           capture_output=True, text=True, cwd=REPO, env=env)
        if p.returncode != 0:
            print(f"[latency] {model_id} {backend} FAILED rc={p.returncode}\n{p.stderr[-2000:]}")
            continue
        res = json.loads(p.stdout.strip().splitlines()[-1])
        rows = [{"class": "all", "metric": k, "value": float(v)} for k, v in res.items()]
        _write_eval(model_id, "DS2R", "val", "latency", cond, res["n_timed"], rows,
                    tag="latency")


# --------------------------------------------------------------------------- outline
def _jpeg_mean(args, img_dir: Path, stems: list[str]) -> float:
    import hashlib
    key = hashlib.sha256(json.dumps(stems).encode()).hexdigest()[:16]
    cache = (registry.REG if args.scratch else WORK) / f"e4_jpeg_q70_{key}.json"
    if cache.exists():
        return json.loads(cache.read_text())["jpeg_q70_mean"]
    from experiments.eval.canonical import load_canonical
    imgs = [load_canonical(img_dir / f"{s}.jpg") if (img_dir / f"{s}.jpg").exists()
            else load_canonical(next(p for p in img_dir.iterdir() if p.stem == s and p.is_file()))
            for s in stems]
    m = jpeg_bytes_mean(imgs)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"stems": len(stems), "jpeg_q70_mean": m}))
    return m


def part_outline(args) -> None:
    thr = _thresholds()
    levels = {k: v for k, v in LEVELS.items()
              if not args.levels or k in {x.strip() for x in args.levels.split(",")}}
    human_dir = common.DS2R_HUMAN / "test" / "labels"
    for e in common.select_models("e4_outline", args):
        model = common.load_eval_model(e)
        d = common.ds2r_split("test")
        d.update(common.ds2r_seg_split("test"))
        stems = common.limit_stems(args, d["img_dir"]) or [p.stem for p in list_images(d["img_dir"])]
        jpeg_mean = _jpeg_mean(args, d["img_dir"], stems)
        for lvl, (eps, maxv) in levels.items():
            obj = OutlineLevel(eps, maxv)
            spec = EvalSpec(model_id=e["id"], model_path=str(common.weights_path(e)),
                            arch=e["arch"], dataset="DS2R", split="test", img_dir=d["img_dir"],
                            box_label_dir=d["box_label_dir"], segm_label_dir=d["segm_label_dir"],
                            ignore_dir=d.get("ignore_dir"), image_stems=stems,
                            condition={"family": "outline", "level": lvl, "arm": "none",
                                       "eps_px": eps, "max_vertices": maxv},
                            poly_transform=obj, extra_rows=lambda o=obj: o.rows(jpeg_mean),
                            run_tide=False, val_f1_thr=thr.get(e["id"], {}).get("segm"),
                            purpose="E4: outline compression",
                            device=args.device, batch=args.batch)
            out = evaluate(spec, model=model)
            ap = out.get("segm", {}).get("stats", {}).get("AP50")
            print(f"[outline] {e['id']} {lvl} AP50(segm)={ap}"
                  f"{' (skipped)' if out.get('skipped') else ''}")
        # DS2-R-human mask GT
        if human_dir.is_dir():
            hstems = common.human_stems()[: args.limit or None]
            hd = common.ds2r_split("test") | {"segm_label_dir": human_dir}
            hjm = _jpeg_mean(args, common.DS2R / "test" / "images", hstems)
            for lvl, (eps, maxv) in levels.items():
                obj = OutlineLevel(eps, maxv)
                spec = EvalSpec(model_id=e["id"], model_path=str(common.weights_path(e)),
                                arch=e["arch"], dataset="DS2R-human", split="test",
                                img_dir=hd["img_dir"], box_label_dir=hd["box_label_dir"],
                                segm_label_dir=hd["segm_label_dir"], ignore_dir=hd.get("ignore_dir"),
                                image_stems=hstems,
                                condition={"family": "outline", "level": lvl, "arm": "none",
                                           "eps_px": eps, "max_vertices": maxv},
                                poly_transform=obj, extra_rows=lambda o=obj: o.rows(hjm),
                                run_tide=False, val_f1_thr=thr.get(e["id"], {}).get("segm"),
                                purpose="E4: outline compression (human GT)",
                                device=args.device, batch=args.batch)
                evaluate(spec, model=model)
            print(f"[outline] {e['id']} DS2R-human done")
        else:
            print(f"[outline] {e['id']}: datasets/DS2R_human missing -- human eval skipped")


# --------------------------------------------------------------------------- live
def part_live(args) -> None:
    from spectrum_live.config import AppConfig
    from spectrum_live.server.pipeline_runner import PipelineRunner
    for e in common.select_models("e4_live", args):
        for enhance, arm in ((True, "spectrum_enh"), (False, "none")):
            cond = {"family": "live", "level": args.device, "arm": arm,
                    "frames": args.live_frames, "summarised": "last 300"}
            eval_id = registry.make_eval_id(e["id"], "SPECTRUM-video", "stream", "live", cond)
            if eval_id in registry.existing_eval_ids():
                print(f"[live] {e['id']} arm={arm} skipped (already in registry)")
                continue
            if not args.allow_busy and not _wait_idle(args, f"live {e['id']} arm={arm}"):
                continue
            cfg = AppConfig()
            cfg.source.kind, cfg.source.uri = "file", str(VIDEO)
            cfg.source.target_fps = 0
            cfg.server.stream_video = True
            cfg.inference.model_path = str(common.weights_path(e))
            cfg.inference.device = args.device
            cfg.inference.enable_enhancement = enhance
            runner = PipelineRunner(cfg)
            runner.start()
            t0 = time.time()
            try:
                while time.time() - t0 < 900:
                    snap = runner.world.snapshot()
                    if snap["stats"]["frames_processed"] >= args.live_frames:
                        break
                    if runner.status["state"] == "error":
                        raise RuntimeError(runner.status["error"])
                    time.sleep(0.5)
                snap = runner.world.snapshot()
                perf = runner.perf_summary()
            finally:
                runner.stop()
            rows = [{"class": "all", "metric": f"{k}_{s}", "value": v[s]}
                    for k, v in perf.items() for s in ("mean", "p50", "p95")]
            rows += [{"class": "all", "metric": "frames_processed",
                      "value": snap["stats"]["frames_processed"]},
                     {"class": "all", "metric": "n_summarised",
                      "value": max((v["n"] for v in perf.values()), default=0)}]
            _write_eval(e["id"], "SPECTRUM-video", "stream", "live", cond,
                        snap["stats"]["frames_processed"], rows, tag="live")


# --------------------------------------------------------------------------- main
def main() -> None:
    import argparse
    p = common.base_parser("E4 deployment evaluations")
    p.add_argument("--parts", default="export,accuracy,latency,outline,live")
    p.add_argument("--backends")
    p.add_argument("--levels")
    p.add_argument("--allow-busy", action="store_true")
    p.add_argument("--latency-quick", action="store_true")
    p.add_argument("--live-frames", type=int, default=350)
    p.add_argument("--latency-child", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.latency_child:
        _latency_child(json.loads(args.latency_child))
        return
    common.setup(args)
    if args.allow_busy and not args.scratch:
        sys.exit("--allow-busy requires --scratch")
    if args.latency_quick and not args.scratch:
        sys.exit("--latency-quick requires --scratch")
    if args.live_frames != 350 and not args.scratch:
        sys.exit("--live-frames other than 350 requires --scratch")

    code = 0
    for part in [x.strip() for x in args.parts.split(",")]:
        if part == "export":
            part_export(args)
        elif part == "accuracy":
            code = part_accuracy(args) or code
        elif part == "latency":
            part_latency(args)
        elif part == "outline":
            part_outline(args)
        elif part == "live":
            part_live(args)
    sys.exit(code)


if __name__ == "__main__":
    main()
