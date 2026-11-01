"""
Simple IoU-based multi-frame tracker.

Associates this frame's detections with existing entities so each
person/object keeps a stable ID across frames. Deliberately dependency-free
(no SORT/Kalman) to keep the scaffold light; swap in a stronger tracker
(ByteTrack, etc.) later behind the same interface.
"""
from __future__ import annotations

import time
import uuid
from typing import List

from ..config import TrackerConfig
from ..inference.types import Detection
from .entity import Entity


def _iou(a: List[float], b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class EntityTracker:
    def __init__(self, cfg: TrackerConfig):
        self.cfg = cfg
        self.entities: List[Entity] = []

    def update(self, detections: List[Detection], now: float | None = None) -> List[Entity]:
        now = now or time.time()
        unmatched_dets = list(range(len(detections)))
        matched_entity_ids = set()

        # Greedy IoU matching (highest IoU first).
        pairs = []
        for ei, ent in enumerate(self.entities):
            for di in unmatched_dets:
                if detections[di].class_name != ent.class_name:
                    continue
                iou = _iou(ent.bbox, detections[di].bbox)
                if iou >= self.cfg.iou_match_threshold:
                    pairs.append((iou, ei, di))
        pairs.sort(reverse=True)

        used_dets, used_ents = set(), set()
        for iou, ei, di in pairs:
            if ei in used_ents or di in used_dets:
                continue
            used_ents.add(ei)
            used_dets.add(di)
            self._update_entity(self.entities[ei], detections[di], now)
            matched_entity_ids.add(self.entities[ei].entity_id)

        # New entities for unmatched detections.
        for di in unmatched_dets:
            if di in used_dets:
                continue
            self.entities.append(self._new_entity(detections[di], now))

        # Age out / prune stale entities.
        survivors: List[Entity] = []
        for ei, ent in enumerate(self.entities):
            if ent.entity_id not in matched_entity_ids and ei not in used_ents:
                ent.misses += 1
            if ent.misses <= self.cfg.max_age_frames:
                survivors.append(ent)
        self.entities = survivors
        return self.entities

    def _new_entity(self, det: Detection, now: float) -> Entity:
        ent = Entity(
            entity_id=f"E-{uuid.uuid4().hex[:8]}",
            class_name=det.class_name,
            confidence=det.confidence,
            bbox=det.bbox,
            threat_level=det.threat_level,
            is_person=det.is_person,
            thermal_signature=det.thermal_signature,
            polygon=det.polygon,
            ground_point=det.ground_point,
            first_seen=now,
            last_seen=now,
            age_frames=1,
        )
        ent.history.append(det.center)
        return ent

    def _update_entity(self, ent: Entity, det: Detection, now: float) -> None:
        ent.bbox = det.bbox
        ent.confidence = det.confidence
        ent.threat_level = det.threat_level
        ent.thermal_signature = det.thermal_signature
        ent.polygon = det.polygon
        ent.ground_point = det.ground_point
        ent.last_seen = now
        ent.age_frames += 1
        ent.misses = 0
        ent.history.append(det.center)
        if len(ent.history) > 64:
            ent.history.pop(0)
