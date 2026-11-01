"""
PipelineRunner — the background loop that is the live 'brain'.

Runs in its own thread: pulls frames from the drone source, runs the
InferenceEngine, updates the WorldModel, and renders an annotated JPEG for the
dashboard video panel. The FastAPI app reads `world.snapshot()` and
`latest_jpeg()` to broadcast to dashboard + HUD clients.
"""
from __future__ import annotations

import collections
import json
import logging
import threading
import time
import zlib
from typing import List, Optional

import cv2
import numpy as np

from ..config import AppConfig
from ..inference import InferenceEngine
from ..inference.types import Detection
from ..sources import create_source
from ..world import WorldModel

logger = logging.getLogger(__name__)

# BGR colors per threat level for annotation.
_THREAT_COLORS = {
    "critical": (0, 0, 255),
    "high": (0, 80, 255),
    "medium": (0, 200, 255),
    "low": (0, 255, 120),
}


class PipelineRunner:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.world = WorldModel(cfg.geo, cfg.tracker)
        self._engine: Optional[InferenceEngine] = None
        self._source = create_source(cfg.source)
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._jpeg_lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None
        self._perf_lock = threading.Lock()
        self._perf: dict = collections.defaultdict(lambda: collections.deque(maxlen=300))
        self.status = {"state": "init", "source": cfg.source.uri,
                       "model": cfg.inference.model_path, "error": None}

    def _perf_add(self, key: str, value: float) -> None:
        with self._perf_lock:
            self._perf[key].append(float(value))

    def perf_summary(self) -> dict:
        """Rolling {key: {mean, p50, p95, n}} over the last 300 samples per key."""
        with self._perf_lock:
            snap = {k: np.asarray(v) for k, v in self._perf.items()}
        return {k: {"mean": float(v.mean()), "p50": float(np.percentile(v, 50)),
                    "p95": float(np.percentile(v, 95)), "n": int(v.size)}
                for k, v in snap.items() if v.size}

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, name="spectrum-pipeline",
                                        daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        self._source.stop()
        if self._thread:
            self._thread.join(timeout=5.0)

    # -- main loop ---------------------------------------------------------
    def _run(self) -> None:
        try:
            self.status["state"] = "loading_model"
            self._engine = InferenceEngine(self.cfg.inference)
            self.status["state"] = "running"
            logger.info("Pipeline running. Source=%s", self.cfg.source.uri)
            for frame in self._source.frames():
                if not self._running:
                    break
                t0 = time.perf_counter()
                detections = self._engine.infer(frame.image)
                t1 = time.perf_counter()
                self.world.update(detections, frame.width, frame.height)
                t2 = time.perf_counter()
                for k, v in (self._engine.last_timing or {}).items():
                    self._perf_add(k, v)
                self._perf_add("world_ms", (t2 - t1) * 1e3)
                self._perf_add("n_polygon_vertices",
                               sum(len(d.polygon) for d in detections if d.polygon))
                if self.cfg.server.stream_video:
                    jpeg = self._render_jpeg(frame.image, detections)
                    self._perf_add("render_ms", (time.perf_counter() - t2) * 1e3)
                    if jpeg is not None:
                        self._perf_add("jpeg_bytes", len(jpeg))
                world_json = json.dumps(self.world_payload()).encode()
                self._perf_add("world_json_bytes", len(world_json))
                self._perf_add("world_deflate_bytes", len(zlib.compress(world_json, 6)))
                self._perf_add("total_ms", (time.perf_counter() - t0) * 1e3)
        except Exception as e:  # keep server alive, surface the error
            logger.exception("Pipeline crashed: %s", e)
            self.status["state"] = "error"
            self.status["error"] = str(e)
        finally:
            if self.status["state"] != "error":
                self.status["state"] = "stopped"

    # -- annotated video ---------------------------------------------------
    def _render_jpeg(self, image: np.ndarray, detections: List[Detection]) -> Optional[bytes]:
        annotated = image.copy()
        seg_dets = [d for d in detections if d.polygon]
        if seg_dets:  # one shared alpha-blended fill for all masks
            overlay = annotated.copy()
            for det in seg_dets:
                color = _THREAT_COLORS.get(det.threat_level, (0, 255, 0))
                cv2.fillPoly(overlay, [np.asarray(det.polygon, np.int32)], color)
            annotated = cv2.addWeighted(overlay, 0.35, annotated, 0.65, 0)
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det.bbox]
            color = _THREAT_COLORS.get(det.threat_level, (0, 255, 0))
            if det.polygon:
                cv2.polylines(annotated, [np.asarray(det.polygon, np.int32)], True, color, 2)
            else:
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            label = f"{det.class_name} {det.confidence:.2f}"
            cv2.putText(annotated, label, (x1, max(0, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", annotated,
                               [cv2.IMWRITE_JPEG_QUALITY, self.cfg.server.jpeg_quality])
        if ok:
            with self._jpeg_lock:
                self._latest_jpeg = buf.tobytes()
            return self._latest_jpeg
        return None

    def world_payload(self) -> dict:
        """Exactly what /ws/world serialises each tick."""
        payload = self.world.snapshot()
        payload["pipeline_state"] = self.status["state"]
        return payload

    def latest_jpeg(self) -> Optional[bytes]:
        with self._jpeg_lock:
            return self._latest_jpeg
