"""
SAM (Segment Anything Model) Interface

Wrapper for Segment Anything Model to provide zero-shot segmentation
as fallback or complementary to U-Net segmentation.
"""

import torch
import numpy as np
import cv2
from typing import List, Tuple, Optional, Dict, Any
from pathlib import Path
import warnings

try:
    from segment_anything import sam_model_registry, SamPredictor
    SAM_AVAILABLE = True
except ImportError:
    SAM_AVAILABLE = False
    warnings.warn("SAM not available. Install with: pip install segment-anything")


class SAMSegmentation:
    """
    SAM-based segmentation wrapper for zero-shot object segmentation
    """
    
    def __init__(
        self,
        model_type: str = "vit_h",
        checkpoint_path: Optional[str] = None,
        device: str = "auto",
        confidence_threshold: float = 0.5
    ):
        """
        Initialize SAM segmentation model
        
        Args:
            model_type: SAM model type ('vit_h', 'vit_l', 'vit_b')
            checkpoint_path: Path to SAM checkpoint
            device: Device to run inference on
            confidence_threshold: Confidence threshold for mask selection
        """
        if not SAM_AVAILABLE:
            raise ImportError(
                "SAM not available. Install with: pip install segment-anything"
            )
        
        self.model_type = model_type
        self.checkpoint_path = checkpoint_path
        self.confidence_threshold = confidence_threshold
        
        # Auto-detect device
        if device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device
        
        self.predictor = None
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load SAM model and initialize predictor"""
        if self.checkpoint_path and Path(self.checkpoint_path).exists():
            self.model = sam_model_registry[self.model_type](checkpoint=self.checkpoint_path)
            self.model.to(self.device)
            self.predictor = SamPredictor(self.model)
            print(f"Loaded SAM {self.model_type} from {self.checkpoint_path}")
        else:
            # Try to download or use default checkpoint
            try:
                self.model = sam_model_registry[self.model_type]()
                self.model.to(self.device)
                self.predictor = SamPredictor(self.model)
                print(f"Loaded SAM {self.model_type} with default weights")
            except Exception as e:
                raise RuntimeError(
                    f"Could not load SAM model. Please provide checkpoint_path. Error: {e}"
                )
    
    def set_image(self, image: np.ndarray):
        """
        Set image for SAM prediction
        
        Args:
            image: Input image [H, W, C] in RGB format
        """
        # Convert BGR to RGB if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            # Assume BGR input, convert to RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image
        
        self.predictor.set_image(image_rgb)
    
    def predict_from_points(
        self,
        points: List[Tuple[int, int]],
        point_labels: List[int],
        multimask_output: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Predict masks from point prompts
        
        Args:
            points: List of (x, y) coordinates
            point_labels: List of point labels (1 for foreground, 0 for background)
            multimask_output: Whether to output multiple masks
            
        Returns:
            Tuple of (masks, scores, logits)
        """
        points_array = np.array(points)
        labels_array = np.array(point_labels)
        
        masks, scores, logits = self.predictor.predict(
            point_coords=points_array,
            point_labels=labels_array,
            multimask_output=multimask_output
        )
        
        return masks, scores, logits
    
    def predict_from_boxes(
        self,
        boxes: List[Tuple[int, int, int, int]],
        multimask_output: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Predict masks from box prompts
        
        Args:
            boxes: List of (x1, y1, x2, y2) bounding boxes
            multimask_output: Whether to output multiple masks
            
        Returns:
            Tuple of (masks, scores, logits)
        """
        boxes_array = np.array(boxes)
        
        masks, scores, logits = self.predictor.predict(
            box=boxes_array,
            multimask_output=multimask_output
        )
        
        return masks, scores, logits
    
    def predict_from_points_and_boxes(
        self,
        points: List[Tuple[int, int]],
        point_labels: List[int],
        boxes: List[Tuple[int, int, int, int]],
        multimask_output: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Predict masks from both point and box prompts
        
        Args:
            points: List of (x, y) coordinates
            point_labels: List of point labels
            boxes: List of (x1, y1, x2, y2) bounding boxes
            multimask_output: Whether to output multiple masks
            
        Returns:
            Tuple of (masks, scores, logits)
        """
        points_array = np.array(points)
        labels_array = np.array(point_labels)
        boxes_array = np.array(boxes)
        
        masks, scores, logits = self.predictor.predict(
            point_coords=points_array,
            point_labels=labels_array,
            box=boxes_array,
            multimask_output=multimask_output
        )
        
        return masks, scores, logits
    
    def automatic_mask_generation(
        self,
        image: np.ndarray,
        points_per_side: Optional[int] = 32,
        points_per_batch: int = 64,
        pred_iou_thresh: float = 0.88,
        stability_score_thresh: float = 0.95,
        stability_score_offset: float = 1.0,
        box_nms_thresh: float = 0.7,
        crop_n_layers: int = 0,
        crop_nms_thresh: float = 0.7,
        crop_overlap_ratio: float = 512 / 1500,
        crop_n_points_downscale_factor: int = 1,
        min_mask_region_area: int = 0,
        output_mode: str = "binary_mask"
    ) -> List[Dict[str, Any]]:
        """
        Generate masks automatically without prompts
        
        Args:
            image: Input image [H, W, C] in RGB format
            points_per_side: Number of points to sample on each side
            points_per_batch: Number of points to process in each batch
            pred_iou_thresh: IoU threshold for mask filtering
            stability_score_thresh: Stability score threshold
            stability_score_offset: Offset for stability score calculation
            box_nms_thresh: NMS threshold for bounding boxes
            crop_n_layers: Number of crop layers
            crop_nms_thresh: NMS threshold for cropped regions
            crop_overlap_ratio: Overlap ratio for crops
            crop_n_points_downscale_factor: Downscale factor for points in crops
            min_mask_region_area: Minimum area for mask regions
            output_mode: Output mode ('binary_mask', 'uncompressed_rle')
            
        Returns:
            List of mask dictionaries
        """
        from segment_anything.utils.amg import (
            MaskGenerator, 
            calculate_stability_score
        )
        
        mask_generator = MaskGenerator(
            model=self.model,
            points_per_side=points_per_side,
            points_per_batch=points_per_batch,
            pred_iou_thresh=pred_iou_thresh,
            stability_score_thresh=stability_score_thresh,
            stability_score_offset=stability_score_offset,
            box_nms_thresh=box_nms_thresh,
            crop_n_layers=crop_n_layers,
            crop_nms_thresh=crop_nms_thresh,
            crop_overlap_ratio=crop_overlap_ratio,
            crop_n_points_downscale_factor=crop_n_points_downscale_factor,
            min_mask_region_area=min_mask_region_area,
            output_mode=output_mode
        )
        
        # Convert BGR to RGB if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image
        
        masks = mask_generator.generate(image_rgb)
        return masks
    
    def segment_image(
        self,
        image: np.ndarray,
        mode: str = "automatic",
        prompts: Optional[Dict[str, Any]] = None
    ) -> np.ndarray:
        """
        Segment image and return binary mask
        
        Args:
            image: Input image [H, W, C] in BGR format
            mode: Segmentation mode ('automatic', 'points', 'boxes', 'points_boxes')
            prompts: Dictionary containing prompts for non-automatic modes
            
        Returns:
            Binary mask [H, W]
        """
        # Set image
        self.set_image(image)
        
        if mode == "automatic":
            masks = self.automatic_mask_generation(image)
            
            if not masks:
                return np.zeros(image.shape[:2], dtype=np.uint8)
            
            # Combine all masks
            combined_mask = np.zeros(image.shape[:2], dtype=np.uint8)
            for mask_info in masks:
                mask = mask_info['segmentation']
                combined_mask = np.logical_or(combined_mask, mask)
            
            return (combined_mask * 255).astype(np.uint8)
        
        elif mode == "points":
            if prompts is None or 'points' not in prompts:
                raise ValueError("Points prompts required for points mode")
            
            points = prompts['points']
            point_labels = prompts.get('point_labels', [1] * len(points))
            
            masks, scores, _ = self.predict_from_points(points, point_labels)
            
            # Select best mask based on scores
            if len(masks) > 0:
                best_idx = np.argmax(scores)
                return (masks[best_idx] * 255).astype(np.uint8)
            else:
                return np.zeros(image.shape[:2], dtype=np.uint8)
        
        elif mode == "boxes":
            if prompts is None or 'boxes' not in prompts:
                raise ValueError("Box prompts required for boxes mode")
            
            boxes = prompts['boxes']
            masks, scores, _ = self.predict_from_boxes(boxes)
            
            # Combine all masks above threshold
            combined_mask = np.zeros(image.shape[:2], dtype=np.uint8)
            for i, score in enumerate(scores):
                if score > self.confidence_threshold:
                    combined_mask = np.logical_or(combined_mask, masks[i])
            
            return (combined_mask * 255).astype(np.uint8)
        
        elif mode == "points_boxes":
            if prompts is None:
                raise ValueError("Prompts required for points_boxes mode")
            
            points = prompts.get('points', [])
            point_labels = prompts.get('point_labels', [1] * len(points))
            boxes = prompts.get('boxes', [])
            
            if not points and not boxes:
                return np.zeros(image.shape[:2], dtype=np.uint8)
            
            masks, scores, _ = self.predict_from_points_and_boxes(
                points, point_labels, boxes
            )
            
            # Combine all masks above threshold
            combined_mask = np.zeros(image.shape[:2], dtype=np.uint8)
            for i, score in enumerate(scores):
                if score > self.confidence_threshold:
                    combined_mask = np.logical_or(combined_mask, masks[i])
            
            return (combined_mask * 255).astype(np.uint8)
        
        else:
            raise ValueError(f"Unknown mode: {mode}")
    
    def batch_segment(
        self,
        images: List[np.ndarray],
        mode: str = "automatic",
        prompts: Optional[List[Dict[str, Any]]] = None
    ) -> List[np.ndarray]:
        """
        Segment a batch of images
        
        Args:
            images: List of input images
            mode: Segmentation mode
            prompts: List of prompts for each image (optional)
            
        Returns:
            List of binary masks
        """
        masks = []
        
        for i, image in enumerate(images):
            if prompts and i < len(prompts):
                mask = self.segment_image(image, mode, prompts[i])
            else:
                mask = self.segment_image(image, mode)
            masks.append(mask)
        
        return masks
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded SAM model
        
        Returns:
            Dictionary with model information
        """
        return {
            'model_type': self.model_type,
            'device': self.device,
            'checkpoint_path': self.checkpoint_path,
            'confidence_threshold': self.confidence_threshold,
            'model_loaded': self.model is not None,
            'predictor_ready': self.predictor is not None
        }


class SAMSegmentationWrapper:
    """
    High-level wrapper for SAM segmentation that matches the U-Net interface
    """
    
    def __init__(
        self,
        model_type: str = "vit_h",
        checkpoint_path: Optional[str] = None,
        device: str = "auto",
        confidence_threshold: float = 0.5,
        mode: str = "automatic"
    ):
        """
        Initialize SAM wrapper
        
        Args:
            model_type: SAM model type
            checkpoint_path: Path to SAM checkpoint
            device: Device to run inference on
            confidence_threshold: Confidence threshold
            mode: Default segmentation mode
        """
        self.sam = SAMSegmentation(
            model_type=model_type,
            checkpoint_path=checkpoint_path,
            device=device,
            confidence_threshold=confidence_threshold
        )
        self.mode = mode
    
    def predict(self, image: np.ndarray, prompts: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """
        Predict segmentation mask for input image
        
        Args:
            image: Input image [H, W, C] in BGR format
            prompts: Optional prompts for guided segmentation
            
        Returns:
            Binary mask [H, W]
        """
        return self.sam.segment_image(image, self.mode, prompts)
    
    def batch_predict(self, images: List[np.ndarray]) -> List[np.ndarray]:
        """
        Predict segmentation masks for batch of images
        
        Args:
            images: List of input images [H, W, C] in BGR format
            
        Returns:
            List of binary masks [H, W]
        """
        return self.sam.batch_segment(images, self.mode)


def create_sam_model(
    model_type: str = "vit_h",
    checkpoint_path: Optional[str] = None,
    device: str = "auto",
    mode: str = "automatic"
) -> SAMSegmentationWrapper:
    """
    Factory function to create SAM segmentation model
    
    Args:
        model_type: SAM model type
        checkpoint_path: Path to SAM checkpoint
        device: Device to run inference on
        mode: Segmentation mode
        
    Returns:
        SAMSegmentationWrapper instance
    """
    return SAMSegmentationWrapper(
        model_type=model_type,
        checkpoint_path=checkpoint_path,
        device=device,
        mode=mode
    )
