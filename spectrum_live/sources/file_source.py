"""Video-file source — stands in for a drone during development/demo."""
from __future__ import annotations

import logging
import time
from typing import Iterator

import cv2

from ..config import SourceConfig
from .base import FrameSource, Frame

logger = logging.getLogger(__name__)


class FileSource(FrameSource):
    def __init__(self, cfg: SourceConfig, source_id: str = "drone-file"):
        super().__init__(source_id)
        self.cfg = cfg

    def frames(self) -> Iterator[Frame]:
        self._running = True
        limit = self._fps_limiter(self.cfg.target_fps)
        idx = 0
        while self._running:
            cap = cv2.VideoCapture(self.cfg.uri)
            if not cap.isOpened():
                logger.error("Cannot open video file: %s", self.cfg.uri)
                return
            logger.info("FileSource streaming %s", self.cfg.uri)
            while self._running:
                ok, img = cap.read()
                if not ok:
                    break
                limit()
                yield Frame(image=img, timestamp=time.time(),
                            frame_index=idx, source_id=self.source_id)
                idx += 1
            cap.release()
            if not self.cfg.loop_file:
                break
            logger.info("End of file reached; looping.")
