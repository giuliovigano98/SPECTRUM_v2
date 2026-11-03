"""
Live network-stream source (RTMP / RTSP / HTTP / UDP).

THIS IS THE PRODUCTION DRONE PATH. A DJI-style drone (or its controller / a
relay phone running an RTMP app, or an on-board RTSP server) pushes a live
video stream; you point the server at that URL and nothing else changes.

Examples:
    rtmp://<server-ip>/live/drone1
    rtsp://192.168.1.10:554/stream
    udp://@:5600                     (common for DIY video-tx links)

Auto-reconnects if the link drops (jamming, range, battery swap, etc.).

Telemetry note: RTMP/RTSP carry video only. Real GPS/altitude/gimbal angles
come from the drone SDK (see dji_source stub / GeoConfig fallback in the
world model). Hook telemetry in by populating `Frame.telemetry`.
"""
from __future__ import annotations

import logging
import time
from typing import Iterator

import cv2

from ..config import SourceConfig
from .base import FrameSource, Frame

logger = logging.getLogger(__name__)


class StreamSource(FrameSource):
    def __init__(self, cfg: SourceConfig, source_id: str = "drone-stream"):
        super().__init__(source_id)
        self.cfg = cfg

    def _open(self) -> "cv2.VideoCapture":
        # FFMPEG backend handles rtmp/rtsp/udp/http robustly.
        cap = cv2.VideoCapture(self.cfg.uri, cv2.CAP_FFMPEG)
        # Keep latency low: small internal buffer where supported.
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        return cap

    def frames(self) -> Iterator[Frame]:
        self._running = True
        limit = self._fps_limiter(self.cfg.target_fps)
        idx = 0
        while self._running:
            logger.info("Connecting to stream: %s", self.cfg.uri)
            cap = self._open()
            if not cap.isOpened():
                logger.warning("Stream not available: %s", self.cfg.uri)
                if not self.cfg.reconnect:
                    return
                time.sleep(self.cfg.reconnect_delay_s)
                continue

            logger.info("Stream connected: %s", self.cfg.uri)
            while self._running:
                ok, img = cap.read()
                if not ok:
                    logger.warning("Stream read failed; will reconnect.")
                    break
                limit()
                yield Frame(image=img, timestamp=time.time(),
                            frame_index=idx, source_id=self.source_id)
                idx += 1
            cap.release()

            if not self.cfg.reconnect:
                return
            time.sleep(self.cfg.reconnect_delay_s)
