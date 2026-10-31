"""
Segmentation Module

Provides U-Net and SAM-based segmentation for foreground/background separation.
Designed specifically for military object detection and camouflage scenarios.
"""

from .unet_model import UNetSegmentation
from .sam_interface import SAMSegmentation
from .mask_utils import MaskProcessor

__all__ = [
    "UNetSegmentation",
    "SAMSegmentation", 
    "MaskProcessor"
]
