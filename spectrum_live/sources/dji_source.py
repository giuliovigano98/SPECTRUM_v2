"""
DJI SDK telemetry hook — STUB.

The RTMP/RTSP path (rtmp_source.py) already gets you live drone *video* today.
What it cannot give you is synchronized **telemetry** (GPS lat/lon, altitude,
gimbal pitch/yaw, heading) which is what makes geolocation — and therefore the
HUD "X-ray" overlays — accurate.

To wire real telemetry you have two common options:

1. DJI Cloud API (recommended, no app build): the drone/controller posts
   telemetry to a webhook/MQTT topic. Implement `latest()` to read the most
   recent telemetry sample and merge it onto each video Frame by timestamp.

2. DJI Mobile/Onboard SDK: a companion app forwards telemetry over a socket
   to this server.

Until then, the WorldModel uses the static GeoConfig fallback. This class
exists so the integration point is explicit and typed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class DroneTelemetry:
    lat: float
    lon: float
    altitude_m: float          # above ground level
    heading_deg: float         # 0 = north, clockwise
    gimbal_pitch_deg: float    # -90 = straight down
    timestamp: float


class DJITelemetrySource:
    """Placeholder telemetry provider. Replace `latest()` with a real feed."""

    def __init__(self) -> None:
        self._last: Optional[DroneTelemetry] = None

    def update(self, telemetry: DroneTelemetry) -> None:
        """Call this from your DJI Cloud webhook / SDK bridge."""
        self._last = telemetry

    def latest(self) -> Optional[DroneTelemetry]:
        """Most recent telemetry, or None if no real feed is connected yet."""
        return self._last
