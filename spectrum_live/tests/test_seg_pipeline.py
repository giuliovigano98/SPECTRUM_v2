"""Segmentation-pipeline tests (CPU only). Run: python -m spectrum_live.tests.test_seg_pipeline"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
os.environ.setdefault("SPECTRUM_DEVICE", "cpu")
os.environ.setdefault("SPECTRUM_SOURCE_FPS", "0")

from spectrum_live.inference.outline import polygon_centroid, simplify_polygon, to_wire  # noqa: E402


def _raster(poly, size=300):
    m = np.zeros((size, size), np.uint8)
    cv2.fillPoly(m, [np.asarray(poly, np.int32).reshape(-1, 1, 2)], 1)
    return m


def test_outline():
    # dense 400-point square -> 4 vertices
    sq = np.concatenate([
        np.stack([np.linspace(0, 99, 100), np.zeros(100)], 1),
        np.stack([np.full(100, 99.0), np.linspace(0, 99, 100)], 1),
        np.stack([np.linspace(99, 0, 100), np.full(100, 99.0)], 1),
        np.stack([np.zeros(100), np.linspace(99, 0, 100)], 1)])
    s = simplify_polygon(sq)
    assert len(s) == 4, len(s)

    # 1000-point circle r=100 -> <=48 vertices, rasterised IoU > 0.97
    t = np.linspace(0, 2 * np.pi, 1000, endpoint=False)
    circ = np.stack([150 + 100 * np.cos(t), 150 + 100 * np.sin(t)], 1).astype(np.float32)
    sc = simplify_polygon(circ)
    assert 3 <= len(sc) <= 48, len(sc)
    a, b = _raster(circ.astype(np.int32)), _raster(sc.astype(np.int32))
    iou = np.logical_and(a, b).sum() / np.logical_or(a, b).sum()
    assert iou > 0.97, iou
    assert len(simplify_polygon(circ, max_vertices=8)) <= 8

    # centroids: exact for a rectangle, analytic for an L-shape
    rect = np.array([[0, 0], [10, 0], [10, 6], [0, 6]], np.float64)
    cx, cy = polygon_centroid(rect)
    assert abs(cx - 5.0) < 1e-9 and abs(cy - 3.0) < 1e-9
    L = np.array([[0, 0], [4, 0], [4, 2], [2, 2], [2, 6], [0, 6]], np.float64)
    # L = 4x2 bar (centroid 2,1, area 8) + 2x4 bar (centroid 1,4, area 8)
    cx, cy = polygon_centroid(L)
    assert abs(cx - 1.5) < 1e-6 and abs(cy - 2.5) < 1e-6, (cx, cy)
    assert polygon_centroid(np.zeros((0, 2))) is None

    # wire: rounding + clipping
    w = to_wire(np.array([[-5.4, 3.6], [9.6, 200.0], [4.5, 4.5]]), 10, 100)
    assert w == [[0, 4], [9, 99], [4, 4]], w


def _engine(model_path):
    from spectrum_live.config import InferenceConfig
    from spectrum_live.inference.engine import InferenceEngine
    cfg = InferenceConfig(model_path=str(REPO / model_path), device="cpu")
    return InferenceEngine(cfg)


def _bus():
    import ultralytics
    img = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
    assert img is not None
    return img


def test_engine_seg():
    eng = _engine("weights/yolo26s-seg.pt")
    assert eng.is_seg and eng.end2end
    dets = eng.infer(_bus())
    h, w = _bus().shape[:2]
    assert len(dets) >= 1
    for d in dets:
        assert d.polygon is not None and 3 <= len(d.polygon) <= 48
        xs = [p[0] for p in d.polygon]
        ys = [p[1] for p in d.polygon]
        assert min(xs) >= 0 and max(xs) <= w - 1 and min(ys) >= 0 and max(ys) <= h - 1
        gx, gy = d.ground_point
        assert d.bbox[0] - 1 <= gx <= d.bbox[2] + 1 and d.bbox[1] - 1 <= gy <= d.bbox[3] + 1
        json.dumps(d.to_dict())
    assert eng.last_timing["model_ms"] > 0 and eng.last_timing["outline_ms"] >= 0


def test_engine_det():
    eng = _engine("weights/yolo26s.pt")
    assert not eng.is_seg and eng.end2end
    for d in eng.infer(_bus()):
        assert d.polygon is None
        assert d.ground_point == d.center


def test_engine_yolo11():
    eng = _engine("weights/yolo11s.pt")
    assert not eng.end2end


def test_pipeline():
    from spectrum_live.config import AppConfig
    from spectrum_live.server.pipeline_runner import PipelineRunner
    cfg = AppConfig()
    cfg.source.kind = "file"
    cfg.source.uri = str(REPO / "video.mp4")
    cfg.source.target_fps = 0
    cfg.inference.model_path = str(REPO / "weights/yolo26s-seg.pt")
    cfg.inference.device = "cpu"
    r = PipelineRunner(cfg)
    r.start()
    try:
        t0 = time.time()
        while time.time() - t0 < 180:
            if r.world.snapshot()["stats"]["frames_processed"] >= 15:
                break
            if r.status["state"] == "error":
                raise AssertionError(r.status["error"])
            time.sleep(0.5)
        snap = r.world.snapshot()
        assert snap["stats"]["frames_processed"] >= 15, snap["stats"]
        perf = r.perf_summary()
        for k in ("enhance_ms", "model_ms", "outline_ms", "ul_pre_ms", "ul_inf_ms",
                  "ul_post_ms", "world_ms", "render_ms", "total_ms", "jpeg_bytes",
                  "world_json_bytes", "world_deflate_bytes", "n_polygon_vertices"):
            assert k in perf and perf[k]["n"] >= 15, (k, perf.get(k))
        assert r.latest_jpeg()
        json.dumps(snap)
        for e in snap["entities"]:
            assert e["ground_point"] is not None
    finally:
        r.stop()


def test_onnx_end2end():
    import os
    import shutil
    import tempfile
    from ultralytics import YOLO
    with tempfile.TemporaryDirectory() as d:
        shutil.copy(REPO / "weights/yolo26s.pt", f"{d}/y26.pt")
        shutil.copy(REPO / "weights/yolo11s.pt", f"{d}/y11.pt")
        YOLO(f"{d}/y26.pt").export(format="onnx", imgsz=640, device="cpu", verbose=False)
        os.replace(f"{d}/y26.onnx", f"{d}/y26_default.onnx")
        YOLO(f"{d}/y26.pt").export(format="onnx", imgsz=640, device="cpu",
                                   verbose=False, nms=False)
        os.replace(f"{d}/y26.onnx", f"{d}/y26_e2e.onnx")
        YOLO(f"{d}/y11.pt").export(format="onnx", imgsz=640, device="cpu", verbose=False)

        assert _engine(f"{d}/y26_e2e.onnx").end2end is True            # NMS-free export
        assert _engine(f"{d}/y26_default.onnx").end2end is False       # runtime NMS
        assert _engine(f"{d}/y11.onnx").end2end is False


def test_status_endpoint():
    try:
        from fastapi.testclient import TestClient  # noqa: F401
    except Exception:
        print("SKIP test_status_endpoint (httpx missing)")
        return
    from spectrum_live.config import AppConfig
    from spectrum_live.server.app import create_app
    cfg = AppConfig()
    cfg.inference.model_path = str(REPO / "weights/yolo26s-seg.pt")
    cfg.inference.device = "cpu"
    cfg.source.target_fps = 0
    app = create_app(cfg)
    with TestClient(app) as c:
        r = c.get("/api/status")
        assert r.status_code == 200
        body = r.json()
        assert "perf" in body and "stream_video" in body["config"]
        assert "masks" in body["config"] and "model_task" in body["config"]
        assert "end2end" in body["config"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
