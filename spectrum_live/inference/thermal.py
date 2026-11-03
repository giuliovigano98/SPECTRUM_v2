"""
Thermal / IR fusion — STUB with a working software fallback.

Real "see people through smoke / foliage / darkness" capability needs an actual
thermal camera payload on the drone (e.g. DJI Zenmuse / FLIR). That feed would
arrive as a second video stream and be registered to the RGB frame here.

Until a real thermal feed is connected, `estimate_signature()` returns a crude
brightness-based proxy so the rest of the pipeline (HUD heat tags, threat
scoring) has a value to display. It is explicitly NOT a real temperature and
must not be presented as one in production.

IMPORTANT (honesty): thermal can sometimes reveal people behind thin cover
(smoke, foliage, light material) but does NOT see through solid walls. The
"see-through-walls" effect in the HUD is geolocated-overlay UX (see world model),
not literal wall penetration.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np


def estimate_signature(image: np.ndarray, bbox: List[float]) -> Optional[float]:
    """Return a 0..1 'heat' proxy for the bbox region (placeholder)."""
    if image is None or image.size == 0:
        return None
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    region = image[y1:y2, x1:x2]
    # Brightness as a stand-in for thermal intensity, normalized 0..1.
    return round(float(region.mean()) / 255.0, 3)
