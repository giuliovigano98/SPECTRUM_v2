"""
Spectral Enhancement Module

Provides advanced image enhancement techniques including:
- CLAHE (Contrast Limited Adaptive Histogram Equalization)
- Multi-scale edge detection
- Gradient magnitude boosting
- Spectral and texture enhancement
"""

from .spectral_enhancer import SpectralEnhancer
from .edge_detector import EdgeDetector
from .clahe_processor import CLAHEProcessor

__all__ = [
    "SpectralEnhancer",
    "EdgeDetector",
    "CLAHEProcessor"
]
