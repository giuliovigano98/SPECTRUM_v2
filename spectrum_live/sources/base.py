"""Frame source interface shared by every drone/video input."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterator, Optional, Dict, Any

import numpy as np


@dataclass
class Frame:
    """A single captured frame plus any telemetry that came with it."""
    image: np.ndarray            # BGR HxWx3 (OpenCV convention)
    timestamp: float             # epoch seconds
    frame_index: int
    source_id: str
    # Optional per-frame drone telemetry (filled by SDK-backed sources; the
    # RTMP path leaves these None because RTMP carries video only).
    telemetry: Dict[str, Any] = field(default_factory=dict)

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    @property
    def height(self) -> int:
        return int(self.image.shape[0])


class FrameSource:
    """Base class. Subclasses implement `frames()` as a generator of `Frame`."""

    def __init__(self, source_id: str = "drone-0"):
        self.source_id = source_id
        self._running = False

    def frames(self) -> Iterator[Frame]:  # pragma: no cover - interface
        raise NotImplementedError

    def stop(self) -> None:
        self._running = False

    @staticmethod
    def _fps_limiter(target_fps: float):
        """Return a callable that sleeps to enforce a max FPS (0 = unlimited)."""
        if not target_fps or target_fps <= 0:
            return lambda: None
        min_dt = 1.0 / target_fps
        last = [0.0]

        def limit() -> None:
            now = time.monotonic()
            dt = now - last[0]
            if dt < min_dt:
                time.sleep(min_dt - dt)
            last[0] = time.monotonic()

        return limit
