"""
PipelineRunner — the background loop that is the live 'brain'.

Runs in its own thread: pulls frames from the drone source, runs the
InferenceEngine, updates the WorldModel, and renders an annotated JPEG for the
dashboard video panel. The FastAPI app reads `world.snapshot()` and
`latest_jpeg()` to broadcast to dashboard + HUD clients.
"""
from __future__ import annotations

import logging
import threading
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
        self.status = {"state": "init", "source": cfg.source.uri,
                       "model": cfg.inference.model_path, "error": None}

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
                detections = self._engine.infer(frame.image)
                self.world.update(detections, frame.width, frame.height)
                if self.cfg.server.stream_video:
                    self._render_jpeg(frame.image, detections)
        except Exception as e:  # keep server alive, surface the error
            logger.exception("Pipeline crashed: %s", e)
            self.status["state"] = "error"
            self.status["error"] = str(e)
        finally:
            if self.status["state"] != "error":
                self.status["state"] = "stopped"

    # -- annotated video ---------------------------------------------------
    def _render_jpeg(self, image: np.ndarray, detections: List[Detection]) -> None:
        annotated = image.copy()
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det.bbox]
            color = _THREAT_COLORS.get(det.threat_level, (0, 255, 0))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            label = f"{det.class_name} {det.confidence:.2f}"
            cv2.putText(annotated, label, (x1, max(0, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", annotated,
                               [cv2.IMWRITE_JPEG_QUALITY, self.cfg.server.jpeg_quality])
        if ok:
            with self._jpeg_lock:
                self._latest_jpeg = buf.tobytes()

    def latest_jpeg(self) -> Optional[bytes]:
        with self._jpeg_lock:
            return self._latest_jpeg
