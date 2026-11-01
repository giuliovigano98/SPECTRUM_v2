"""
Geolocator — maps a detection's image position to world coordinates.

This is what enables the HUD "X-ray" overlays: once an entity has a lat/lon and
a range+bearing, the goggles can draw it as a marker/silhouette even when a wall
is between the wearer and the target (the drone saw it from above).

For segmentation models the projected image point is the entity's
``ground_point`` (the centroid of its mask polygon); for plain detectors it
is the bbox center. Neither is the true ground-contact point under an
oblique camera; telemetry mode would need a footprint model for that.

Two modes:

  * Telemetry mode (accurate): given real drone GPS/altitude/gimbal from the DJI
    SDK feed, project the image point to the ground. (Hook provided; full
    photogrammetric projection is left as a clearly-marked extension.)

  * Static fallback (demo): assume a fixed origin and a constant ground-sampling
    distance (meters-per-pixel). Good enough for a fixed-camera / fixed-altitude
    demo so the map + HUD light up without real telemetry.
"""
from __future__ import annotations

import math
from typing import List, Optional

from ..config import GeoConfig

_EARTH_R = 6_378_137.0  # meters (WGS84)


class Geolocator:
    def __init__(self, cfg: GeoConfig):
        self.cfg = cfg

    def locate(self, bbox: List[float], frame_w: int, frame_h: int):
        """Backward-compatible entry: project the bbox center."""
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        return self.locate_point(cx, cy, frame_w, frame_h)

    def locate_point(self, x: float, y: float, frame_w: int, frame_h: int):
        """
        Return (lat, lon, range_m, bearing_deg) for an image point.

        Static fallback: treat the image center as the drone's nadir (point
        directly below it), convert pixel offset -> meters -> lat/lon offset.
        """
        cx, cy = x, y

        # Pixel offset from image center.
        dx_px = cx - frame_w / 2.0
        dy_px = cy - frame_h / 2.0

        # Meters east/north (image y grows downward => north is -dy).
        east_m = dx_px * self.cfg.meters_per_pixel
        north_m = -dy_px * self.cfg.meters_per_pixel

        # Rotate by camera heading so "up in image" maps to heading direction.
        hdg = math.radians(self.cfg.heading_deg)
        east_r = east_m * math.cos(hdg) + north_m * math.sin(hdg)
        north_r = -east_m * math.sin(hdg) + north_m * math.cos(hdg)

        lat = self.cfg.origin_lat + math.degrees(north_r / _EARTH_R)
        lon = self.cfg.origin_lon + math.degrees(
            east_r / (_EARTH_R * math.cos(math.radians(self.cfg.origin_lat)))
        )

        range_m = math.hypot(east_r, north_r)
        bearing = (math.degrees(math.atan2(east_r, north_r)) + 360.0) % 360.0
        return (round(lat, 7), round(lon, 7), round(range_m, 2), round(bearing, 1))
