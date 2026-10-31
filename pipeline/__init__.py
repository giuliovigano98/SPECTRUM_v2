"""
Advanced Segmentation-Detection Pipeline for Military Object Detection

This package provides a comprehensive computer vision pipeline that combines:
- U-Net/SAM segmentation for foreground/background separation
- Spectral enhancement for improved feature extraction
- Feature fusion for multi-channel input preparation
- YOLOv11-seg for robust object detection
- Advanced post-processing for refined results

Author: Advanced Computer Vision Pipeline
License: Proprietary
"""

__version__ = "1.0.0"
__author__ = "Advanced CV Pipeline Team"

from .core.pipeline_config import PipelineConfig
from .core.complete_pipeline import SegmentationDetectionPipeline

__all__ = [
    "PipelineConfig",
    "SegmentationDetectionPipeline"
]
