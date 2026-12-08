"""
Detection Module

Provides YOLOv11-seg integration for advanced object detection
with segmentation capabilities for military object detection.
"""

from .yolo11_seg import YOLO11SegDetector
from .custom_trainer import CustomTrainer

__all__ = [
    "YOLO11SegDetector",
    "CustomTrainer"
]
