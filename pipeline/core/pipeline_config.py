"""
Pipeline Configuration Module

Centralized configuration for the segmentation-detection pipeline.
Allows easy customization of models, parameters, and processing options.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from pathlib import Path


@dataclass
class SegmentationConfig:
    """Configuration for segmentation models"""
    
    # Model selection
    model_type: str = "unet"  # "unet" or "sam"
    unet_backbone: str = "resnet34"
    unet_pretrained: bool = True
    
    # SAM configuration
    sam_model_type: str = "vit_h"
    sam_checkpoint: Optional[str] = None
    
    # Segmentation parameters
    confidence_threshold: float = 0.5
    mask_threshold: float = 0.5
    min_object_size: int = 100
    
    # Post-processing
    apply_morphology: bool = True
    kernel_size: int = 5
    fill_holes: bool = True


@dataclass
class EnhancementConfig:
    """Configuration for spectral enhancement"""
    
    # CLAHE settings
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: Tuple[int, int] = (8, 8)
    
    # Edge detection
    edge_methods: List[str] = field(default_factory=lambda: ["sobel", "canny"])
    canny_low_threshold: float = 50
    canny_high_threshold: float = 150
    sobel_kernel_size: int = 3
    
    # Multi-scale enhancement
    enable_multiscale: bool = True
    scale_factors: List[float] = field(default_factory=lambda: [0.5, 1.0, 2.0])
    
    # Spectral boosting
    enable_spectral_boost: bool = True
    gradient_magnitude_boost: float = 1.5
    
    # Color space processing
    color_spaces: List[str] = field(default_factory=lambda: ["LAB", "HSV"])


@dataclass
class FusionConfig:
    """Configuration for feature fusion"""
    
    # Input channels configuration
    use_original_rgb: bool = True
    use_enhanced_rgb: bool = True
    use_edge_map: bool = True
    use_mask: bool = True
    use_gradient: bool = True
    
    # Fusion strategy
    fusion_method: str = "concatenate"  # "concatenate", "add", "attention"
    
    # Normalization
    normalize_features: bool = True
    feature_range: Tuple[float, float] = (0.0, 1.0)


@dataclass
class DetectionConfig:
    """Configuration for YOLO detection"""
    
    # YOLO model
    model_type: str = "yolov11-seg"
    model_size: str = "s"  # "n", "s", "m", "l", "x"
    pretrained_weights: Optional[str] = None
    
    # Training parameters
    epochs: int = 100
    batch_size: int = 16
    learning_rate: float = 1e-4
    image_size: int = 640
    
    # Inference parameters
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.45
    max_detections: int = 300
    
    # Class-specific settings
    class_names: Dict[int, str] = field(default_factory=lambda: {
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
        11: "military_warship"
    })


@dataclass
class PostProcessingConfig:
    """Configuration for post-processing"""
    
    # Contour refinement
    enable_contour_refinement: bool = True
    enable_smoothing: bool = True
    smoothing_kernel_size: int = 5
    
    # Adaptive NMS
    enable_adaptive_nms: bool = True
    adaptive_iou_threshold: bool = True
    min_iou_threshold: float = 0.3
    max_iou_threshold: float = 0.7
    
    # False positive filtering
    enable_fp_filter: bool = True
    min_confidence_per_class: Dict[int, float] = field(default_factory=dict)
    
    # Edge refinement
    enable_edge_refinement: bool = True
    edge_dilation_kernel: int = 3
    edge_erosion_kernel: int = 3


@dataclass
class PalantirConfig:
    """Configuration for Palantir Foundry integration"""
    
    enable_palantir: bool = True
    palantir_base_url: str = "https://palantir-military.example.com"
    api_key: str = "demo-api-key-12345"
    encryption_key: str = "demo-32-byte-encryption-key-12345"
    dataset_name: str = "SPECTRUM_Military_Detections"
    batch_size: int = 10
    upload_interval: float = 5.0
    enable_real_time: bool = True
    mock_mode: bool = True


@dataclass
class PipelineConfig:
    """Main pipeline configuration"""
    
    # Device configuration
    device: str = "auto"  # "auto", "cuda", "cpu", "mps"
    
    # Paths
    working_dir: str = "."
    models_dir: str = "models"
    outputs_dir: str = "outputs"
    logs_dir: str = "logs"
    
    # Processing options
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    enhancement: EnhancementConfig = field(default_factory=EnhancementConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    postprocessing: PostProcessingConfig = field(default_factory=PostProcessingConfig)
    palantir: PalantirConfig = field(default_factory=PalantirConfig)
    
    # General settings
    save_intermediate: bool = False
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.45
    enable_palantir: bool = True
    
    # Performance settings
    num_workers: int = 4
    pin_memory: bool = True
    mixed_precision: bool = True
    
    def __post_init__(self):
        """Post-initialization setup"""
        # Auto-detect device if set to auto
        if self.device == "auto":
            import torch
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        
        # Create directories
        for dir_name in [self.models_dir, self.outputs_dir, self.logs_dir]:
            Path(self.working_dir) / dir_name / "pipeline" / dir_name
            (Path(self.working_dir) / dir_name / "pipeline" / dir_name).mkdir(parents=True, exist_ok=True)
    
    def get_model_path(self, model_name: str) -> str:
        """Get full path for a model file"""
        return str(Path(self.working_dir) / self.models_dir / "pipeline" / model_name)
    
    def get_output_path(self, filename: str) -> str:
        """Get full path for an output file"""
        return str(Path(self.working_dir) / self.outputs_dir / "pipeline" / filename)
    
    def get_log_path(self, filename: str) -> str:
        """Get full path for a log file"""
        return str(Path(self.working_dir) / self.logs_dir / "pipeline" / filename)


# Default configuration instance
DEFAULT_CONFIG = PipelineConfig()
