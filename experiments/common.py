"""Shared constants and paths for all experiments."""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATASETS = REPO / "datasets"
WORK = REPO / "experiments" / "work"
WEIGHTS = REPO / "weights"

DS2_NAMES = [
    "camouflage_soldier",
    "weapon",
    "military_tank",
    "military_truck",
    "military_vehicle",
    "civilian",
    "soldier",
    "civilian_vehicle",
    "military_artillery",
    "trench",
    "military_aircraft",
    "military_warship",
]
NC = len(DS2_NAMES)
# VisDrone-VID test-dev (PROTOCOL.md §2): categories 1-10 of the official
# annotation format; 0 (ignored regions) and 11 (others) map to iscrowd.
VISDRONE_NAMES = [
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
]
SPLITS = ("train", "val", "test")
IMG_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def is_data_file(p: Path) -> bool:
    """True for real files; skips macOS AppleDouble (``._*``) and hidden files."""
    return p.is_file() and not p.name.startswith(".")
