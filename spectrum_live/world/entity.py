"""A persistent tracked entity (a person/object that keeps a stable ID)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


@dataclass
class Entity:
    entity_id: str
    class_name: str
    confidence: float
    bbox: List[float]                       # latest pixel bbox [x1,y1,x2,y2]
    threat_level: str = "low"
    is_person: bool = False
    thermal_signature: Optional[float] = None
    polygon: Optional[List[List[int]]] = None      # simplified mask outline
    ground_point: Optional[List[float]] = None    # mask centroid (seg) or bbox center

    # Geolocation (filled by Geolocator).
    lat: Optional[float] = None
    lon: Optional[float] = None
    range_m: Optional[float] = None         # distance from operator/drone nadir
    bearing_deg: Optional[float] = None     # 0 = north, clockwise

    # Tracking bookkeeping.
    first_seen: float = 0.0
    last_seen: float = 0.0
    age_frames: int = 0
    misses: int = 0
    history: List[List[float]] = field(default_factory=list)  # bbox centers

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "class_name": self.class_name,
            "confidence": round(float(self.confidence), 4),
            "bbox": [round(float(v), 1) for v in self.bbox],
            "threat_level": self.threat_level,
            "is_person": self.is_person,
            "thermal_signature": self.thermal_signature,
            "ground_point": [round(float(v), 1) for v in self.ground_point]
                            if self.ground_point is not None
                            else [round((self.bbox[0] + self.bbox[2]) / 2, 1),
                                  round((self.bbox[1] + self.bbox[3]) / 2, 1)],
            **({"polygon": self.polygon} if self.polygon is not None else {}),
            "lat": self.lat,
            "lon": self.lon,
            "range_m": self.range_m,
            "bearing_deg": self.bearing_deg,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "age_frames": self.age_frames,
        }
