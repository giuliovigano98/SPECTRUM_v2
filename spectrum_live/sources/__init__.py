"""Video sources — the 'eyes'. Real drones plug in here via RTMP/RTSP."""
from __future__ import annotations

from ..config import SourceConfig
from .base import FrameSource, Frame
from .file_source import FileSource
from .webcam_source import WebcamSource
from .rtmp_source import StreamSource


def create_source(cfg: SourceConfig) -> FrameSource:
    """Factory: pick the right source from config.

    A DJI-style drone is just `kind="rtmp"` (or "rtsp") with the stream URL.
    For development we fall back to a file or webcam with no code changes.
    """
    kind = (cfg.kind or "file").lower()
    if kind in {"rtmp", "rtsp", "http", "udp", "stream"}:
        return StreamSource(cfg)
    if kind == "webcam":
        return WebcamSource(cfg)
    if kind == "file":
        return FileSource(cfg)
    raise ValueError(f"Unknown source kind: {cfg.kind!r}")


__all__ = ["FrameSource", "Frame", "create_source"]
