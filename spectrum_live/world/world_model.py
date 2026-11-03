"""
WorldModel — the shared situational-awareness state.

Per frame it: tracks detections into stable entities, geolocates them, and
keeps summary stats. Both outputs (operator dashboard + HUD goggles) read from
the same snapshot, so everyone sees the same "who / what / where".
"""
from __future__ import annotations

import threading
import time
from typing import Any, Dict, List

from ..config import GeoConfig, TrackerConfig
from ..inference.types import Detection
from .tracker import EntityTracker
from .geolocate import Geolocator


class WorldModel:
    def __init__(self, geo_cfg: GeoConfig, tracker_cfg: TrackerConfig):
        self._tracker = EntityTracker(tracker_cfg)
        self._geo = Geolocator(geo_cfg)
        self._lock = threading.Lock()
        self._frame_w = 0
        self._frame_h = 0
        self._last_update = 0.0
        self._stats = {
            "frames_processed": 0,
            "fps": 0.0,
            "total_entities": 0,
            "person_count": 0,
            "high_threat_count": 0,
        }
        self._fps_ts = time.time()
        self._fps_frames = 0

    def update(self, detections: List[Detection], frame_w: int, frame_h: int) -> None:
        now = time.time()
        with self._lock:
            self._frame_w, self._frame_h = frame_w, frame_h
            entities = self._tracker.update(detections, now)
            for ent in entities:
                if ent.ground_point is not None:
                    res = self._geo.locate_point(ent.ground_point[0], ent.ground_point[1],
                                                 frame_w, frame_h)
                else:
                    res = self._geo.locate(ent.bbox, frame_w, frame_h)
                ent.lat, ent.lon, ent.range_m, ent.bearing_deg = res
            self._last_update = now
            self._recompute_stats(entities, now)

    def _recompute_stats(self, entities, now: float) -> None:
        self._stats["frames_processed"] += 1
        self._stats["total_entities"] = len(entities)
        self._stats["person_count"] = sum(1 for e in entities if e.is_person)
        self._stats["high_threat_count"] = sum(
            1 for e in entities if e.threat_level in ("high", "critical")
        )
        self._fps_frames += 1
        if now - self._fps_ts >= 1.0:
            self._stats["fps"] = round(self._fps_frames / (now - self._fps_ts), 1)
            self._fps_ts = now
            self._fps_frames = 0

    def snapshot(self) -> Dict[str, Any]:
        """Thread-safe copy of current world state for broadcasting."""
        with self._lock:
            return {
                "timestamp": self._last_update,
                "frame_size": [self._frame_w, self._frame_h],
                "stats": dict(self._stats),
                "entities": [e.to_dict() for e in self._tracker.entities],
            }
