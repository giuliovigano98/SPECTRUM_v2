"""
Central configuration for SPECTRUM Live.

Everything is overridable via environment variables so the same code runs
locally (dev/demo on this Mac) and in the cloud / on a GPU box (production)
without edits. See `.env.example` and the README for details.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

# Repo root (the existing SPECTRUM project) so we can reuse models/pipeline.
REPO_ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _first_existing(*candidates: str) -> Optional[str]:
    for c in candidates:
        p = (REPO_ROOT / c) if not os.path.isabs(c) else Path(c)
        if p.exists():
            return str(p)
    return None


# 12-class DS2 military taxonomy (matches DS2/military_dataset.yaml).
DS2_CLASS_NAMES: Dict[int, str] = {
    0: "camouflage_soldier",
    1: "weapon",
    2: "military_tank",
    3: "military_truck",
    4: "military_vehicle",
    5: "civilian",
    6: "soldier",
    7: "civilian_vehicle",
    8: "military_artillery",
    9: "trench",
    10: "military_aircraft",
    11: "military_warship",
}

# Classes that represent *people* — what HUD users (soldiers/police/fire) most
# care about for "see-through-walls" overlays.
PERSON_CLASSES = {"camouflage_soldier", "soldier", "civilian", "person"}


@dataclass
class SourceConfig:
    """Where the video (the drone's 'eyes') comes from."""
    # "rtmp", "rtsp", "file", "webcam".  A real DJI-style drone streams to the
    # server over RTMP/RTSP, so for production just set kind=rtmp and the URL.
    kind: str = _env("SPECTRUM_SOURCE_KIND", "file")
    # For rtmp/rtsp this is the stream URL; for file the path; for webcam the index.
    uri: str = _env("SPECTRUM_SOURCE_URI", str(REPO_ROOT / "video.mp4"))
    # Cap processing FPS to keep inference real-time (0 = no cap).
    target_fps: float = _env_float("SPECTRUM_SOURCE_FPS", 15.0)
    # Reconnect automatically if a live stream drops.
    reconnect: bool = _env_bool("SPECTRUM_SOURCE_RECONNECT", True)
    reconnect_delay_s: float = _env_float("SPECTRUM_SOURCE_RECONNECT_DELAY", 3.0)
    loop_file: bool = _env_bool("SPECTRUM_SOURCE_LOOP", True)


@dataclass
class InferenceConfig:
    """The detection 'brain'."""
    # Path to YOLO weights. Prefers the DS2-trained military model, then a
    # generic yolov8 model, so the system always has something to run.
    model_path: str = field(default_factory=lambda: (
        _env("SPECTRUM_MODEL_PATH", "")
        or _first_existing(
            "runs_v2/DS2R_yolo26s_seg/weights/best.pt",
            "runs_v2/DS2R_yolo26s_det/weights/best.pt",
            "runs/DS2_Balanced_Anticamouflage_Optimized/weights/best.pt",
            "runs/DS2_ObjectDetection/weights/best.pt",
            "runs/DS2_ObjectBalanced/weights/best.pt",
            "yolov8s.pt",
            "yolov8n.pt",
        )
        or "yolov8n.pt"
    ))
    device: str = _env("SPECTRUM_DEVICE", "cpu")  # "cpu", "mps", "cuda", "0"
    confidence_threshold: float = _env_float("SPECTRUM_CONF", 0.25)
    iou_threshold: float = _env_float("SPECTRUM_IOU", 0.45)
    img_size: int = int(_env("SPECTRUM_IMGSZ", "640"))
    # Instance-segmentation outlines (YOLO26-seg): emit per-detection polygons.
    enable_masks: bool = _env_bool("SPECTRUM_MASKS", True)
    poly_eps_px: float = _env_float("SPECTRUM_POLY_EPS", 1.5)
    poly_max_vertices: int = int(_env("SPECTRUM_POLY_MAX_VERTS", "48"))
    max_det: int = int(_env("SPECTRUM_MAX_DET", "300"))
    # Apply the SPECTRUM scene-restoration (CLAHE/decamouflage) preprocessing.
    enable_enhancement: bool = _env_bool("SPECTRUM_ENHANCE", True)
    # Optional thermal/IR fusion (needs a real thermal feed; stubbed for now).
    enable_thermal: bool = _env_bool("SPECTRUM_THERMAL", False)
    class_names: Dict[int, str] = field(default_factory=lambda: dict(DS2_CLASS_NAMES))


@dataclass
class GeoConfig:
    """
    Geolocation reference for turning pixel detections into map coordinates.

    Real drones provide GPS + altitude + gimbal angles via their SDK/telemetry
    (stubbed here — RTMP carries video only). As a fallback for a fixed-area
    demo we use a static origin + an approximate ground sampling distance.
    """
    origin_lat: float = _env_float("SPECTRUM_ORIGIN_LAT", 40.7128)
    origin_lon: float = _env_float("SPECTRUM_ORIGIN_LON", -74.0060)
    # Meters of ground covered per image pixel (very rough placeholder).
    meters_per_pixel: float = _env_float("SPECTRUM_M_PER_PX", 0.05)
    # Camera heading (deg, clockwise from north) for bearing computation.
    heading_deg: float = _env_float("SPECTRUM_HEADING", 0.0)


@dataclass
class TrackerConfig:
    """Multi-frame entity association so each person/object keeps a stable ID."""
    max_age_frames: int = int(_env("SPECTRUM_TRACK_MAX_AGE", "30"))
    iou_match_threshold: float = _env_float("SPECTRUM_TRACK_IOU", 0.3)


@dataclass
class ServerConfig:
    host: str = _env("SPECTRUM_HOST", "0.0.0.0")
    port: int = int(_env("SPECTRUM_PORT", "8000"))
    # How often (Hz) to broadcast world state to dashboard + HUD clients.
    broadcast_hz: float = _env_float("SPECTRUM_BROADCAST_HZ", 10.0)
    # Send annotated JPEG frames over WebSocket for the dashboard video panel.
    stream_video: bool = _env_bool("SPECTRUM_STREAM_VIDEO", True)
    jpeg_quality: int = int(_env("SPECTRUM_JPEG_QUALITY", "70"))


@dataclass
class PalantirConfig:
    """Optional forwarding to a real Palantir Foundry instance (off by default)."""
    enabled: bool = _env_bool("SPECTRUM_PALANTIR_ENABLED", False)
    base_url: str = _env("PALANTIR_BASE_URL", "")
    api_key: str = _env("PALANTIR_API_KEY", "")


@dataclass
class AppConfig:
    source: SourceConfig = field(default_factory=SourceConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    geo: GeoConfig = field(default_factory=GeoConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    palantir: PalantirConfig = field(default_factory=PalantirConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_config() -> AppConfig:
    """Build config from environment (call once at startup)."""
    return AppConfig()
