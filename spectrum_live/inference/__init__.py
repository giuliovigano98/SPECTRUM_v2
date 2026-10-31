"""Detection 'brain' — wraps the existing SPECTRUM YOLO model + enhancement."""
from .types import Detection
from .engine import InferenceEngine

__all__ = ["Detection", "InferenceEngine"]
