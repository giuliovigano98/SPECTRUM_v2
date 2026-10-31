"""Webcam source — handy for local testing without a drone."""
from __future__ import annotations

import logging
import time
from typing import Iterator

import cv2

from ..config import SourceConfig
from .base import FrameSource, Frame

logger = logging.getLogger(__name__)


class WebcamSource(FrameSource):
    def __init__(self, cfg: SourceConfig, source_id: str = "drone-webcam"):
        super().__init__(source_id)
        self.cfg = cfg

    def frames(self) -> Iterator[Frame]:
        self._running = True
        limit = self._fps_limiter(self.cfg.target_fps)
        try:
            index = int(self.cfg.uri)
        except (TypeError, ValueError):
            index = 0
        cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            logger.error("Cannot open webcam index %s", index)
            return
        logger.info("WebcamSource streaming index %s", index)
        idx = 0
        while self._running:
            ok, img = cap.read()
            if not ok:
                break
            limit()
            yield Frame(image=img, timestamp=time.time(),
                        frame_index=idx, source_id=self.source_id)
            idx += 1
        cap.release()
