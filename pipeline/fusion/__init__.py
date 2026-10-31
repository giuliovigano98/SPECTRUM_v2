"""
Feature Fusion Module

Provides advanced feature fusion techniques for combining
multiple image representations into unified tensors for detection.
"""

from .feature_stacker import FeatureStacker
from .tensor_builder import TensorBuilder

__all__ = [
    "FeatureStacker",
    "TensorBuilder"
]
