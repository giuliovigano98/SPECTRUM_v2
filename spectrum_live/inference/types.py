"""Shared detection datatypes."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


@dataclass
class Detection:
    """One detected object in a single frame (pixel space)."""
    class_id: int
    class_name: str
    confidence: float
    bbox: List[float]            # [x1, y1, x2, y2] in pixels
    threat_level: str = "low"    # low / medium / high / critical
    is_person: bool = False
    thermal_signature: Optional[float] = None  # avg temp proxy, if thermal on
    polygon: Optional[List[List[int]]] = None  # simplified outline, frame pixels
    ground_point: Optional[List[float]] = None  # mask centroid (seg), else bbox center
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def center(self) -> List[float]:
        x1, y1, x2, y2 = self.bbox
        return [(x1 + x2) / 2.0, (y1 + y2) / 2.0]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(float(self.confidence), 4),
            "bbox": [round(float(v), 1) for v in self.bbox],
            "threat_level": self.threat_level,
            "is_person": self.is_person,
            "thermal_signature": self.thermal_signature,
            "ground_point": [round(v, 1) for v in (self.ground_point or self.center)],
            **({"polygon": self.polygon} if self.polygon is not None else {}),
            **({"extra": self.extra} if self.extra else {}),
        }
