"""
Mask Utilities

Utilities for processing and refining segmentation masks.
Includes morphological operations, hole filling, and contour extraction.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional
from scipy import ndimage
import torch


class MaskProcessor:
    """
    Utility class for processing and refining segmentation masks
    """
    
    def __init__(
        self,
        min_object_size: int = 100,
        apply_morphology: bool = True,
        kernel_size: int = 5,
        fill_holes: bool = True
    ):
        self.min_object_size = min_object_size
        self.apply_morphology = apply_morphology
        self.kernel_size = kernel_size
        self.fill_holes = fill_holes
        
        # Create morphological kernels
        self.kernel_open = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )
        self.kernel_close = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size * 2, kernel_size * 2)
        )
    
    def clean_mask(self, mask: np.ndarray) -> np.ndarray:
        """
        Clean and refine segmentation mask
        
        Args:
            mask: Binary mask [H, W] with values 0-255
            
        Returns:
            Cleaned binary mask [H, W]
        """
        if mask.dtype != np.uint8:
            mask = mask.astype(np.uint8)
        
        # Ensure binary (0 or 255)
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        
        if self.apply_morphology:
            # Opening to remove small noise
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel_open)
            
            # Closing to fill small gaps
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel_close)
        
        if self.fill_holes:
            mask = self._fill_holes(mask)
        
        # Remove small objects
        mask = self._remove_small_objects(mask)
        
        return mask
    
    def _fill_holes(self, mask: np.ndarray) -> np.ndarray:
        """
        Fill holes in binary mask
        
        Args:
            mask: Binary mask [H, W]
            
        Returns:
            Mask with filled holes
        """
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Create filled mask
        filled_mask = np.zeros_like(mask)
        cv2.drawContours(filled_mask, contours, -1, 255, cv2.FILLED)
        
        return filled_mask
    
    def _remove_small_objects(self, mask: np.ndarray) -> np.ndarray:
        """
        Remove small objects from binary mask
        
        Args:
            mask: Binary mask [H, W]
            
        Returns:
            Mask with small objects removed
        """
        # Find connected components
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )
        
        # Create output mask
        output_mask = np.zeros_like(mask)
        
        # Keep only components larger than min_object_size
        for i in range(1, num_labels):  # Skip background (label 0)
            if stats[i, cv2.CC_STAT_AREA] >= self.min_object_size:
                output_mask[labels == i] = 255
        
        return output_mask
    
    def extract_contours(self, mask: np.ndarray) -> List[np.ndarray]:
        """
        Extract contours from binary mask
        
        Args:
            mask: Binary mask [H, W]
            
        Returns:
            List of contours
        """
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return contours
    
    def get_bounding_boxes(self, mask: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Get bounding boxes for objects in mask
        
        Args:
            mask: Binary mask [H, W]
            
        Returns:
            List of bounding boxes (x, y, w, h)
        """
        contours = self.extract_contours(mask)
        bboxes = [cv2.boundingRect(contour) for contour in contours]
        return bboxes
    
    def refine_contours(self, contours: List[np.ndarray], image: np.ndarray) -> List[np.ndarray]:
        """
        Refine contours using edge information from original image
        
        Args:
            contours: List of initial contours
            image: Original image [H, W, C]
            
        Returns:
            List of refined contours
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Apply edge detection
        edges = cv2.Canny(gray, 50, 150)
        
        refined_contours = []
        for contour in contours:
            # Create mask for this contour
            mask = np.zeros(gray.shape, dtype=np.uint8)
            cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
            
            # Dilate mask slightly to include edge information
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask = cv2.dilate(mask, kernel)
            
            # Find edges within mask region
            masked_edges = cv2.bitwise_and(edges, mask)
            
            # Find new contours from edges
            edge_contours, _ = cv2.findContours(
                masked_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            
            if edge_contours:
                # Use the largest edge contour
                refined_contour = max(edge_contours, key=cv2.contourArea)
                refined_contours.append(refined_contour)
            else:
                # Fall back to original contour
                refined_contours.append(contour)
        
        return refined_contours
    
    def smooth_contours(self, contours: List[np.ndarray], smoothing_factor: float = 0.02) -> List[np.ndarray]:
        """
        Smooth contours to reduce jaggedness
        
        Args:
            contours: List of contours
            smoothing_factor: Smoothing factor (0-1)
            
        Returns:
            List of smoothed contours
        """
        smoothed_contours = []
        
        for contour in contours:
            # Convert to numpy array of points
            points = contour.squeeze()
            
            if len(points) < 4:
                smoothed_contours.append(contour)
                continue
            
            # Apply spline smoothing
            try:
                # Create parameter t
                t = np.arange(len(points))
                t_smooth = np.linspace(0, len(points) - 1, len(points))
                
                # Smooth x and y coordinates separately
                from scipy.interpolate import splprep, splev
                
                # Ensure we have enough points for spline
                if len(points) >= 4:
                    tck, u = splprep([points[:, 0], points[:, 1]], s=smoothing_factor * len(points))
                    x_smooth, y_smooth = splev(t_smooth, tck)
                    
                    # Create smoothed contour
                    smoothed_points = np.column_stack([x_smooth, y_smooth]).astype(np.int32)
                    smoothed_contour = smoothed_points.reshape(-1, 1, 2)
                    smoothed_contours.append(smoothed_contour)
                else:
                    smoothed_contours.append(contour)
                    
            except Exception:
                # Fall back to original contour if smoothing fails
                smoothed_contours.append(contour)
        
        return smoothed_contours
    
    def mask_to_polygons(self, mask: np.ndarray) -> List[List[Tuple[float, float]]]:
        """
        Convert binary mask to polygon format
        
        Args:
            mask: Binary mask [H, W]
            
        Returns:
            List of polygons (list of (x, y) tuples)
        """
        contours = self.extract_contours(mask)
        polygons = []
        
        for contour in contours:
            # Approximate contour to reduce points
            epsilon = 0.01 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            # Convert to list of (x, y) tuples
            polygon = [(point[0][0], point[0][1]) for point in approx]
            if len(polygon) >= 3:  # Valid polygon
                polygons.append(polygon)
        
        return polygons
    
    def apply_mask_to_image(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Apply binary mask to image (set background to black)
        
        Args:
            image: Input image [H, W, C]
            mask: Binary mask [H, W]
            
        Returns:
            Masked image with black background
        """
        if len(image.shape) == 3:
            # Color image
            masked_image = image.copy()
            mask_3d = np.stack([mask/255.0] * 3, axis=-1)
            masked_image = (masked_image * mask_3d).astype(np.uint8)
        else:
            # Grayscale image
            masked_image = (image * (mask/255.0)).astype(np.uint8)
        
        return masked_image
    
    def calculate_mask_quality(self, mask: np.ndarray, ground_truth: Optional[np.ndarray] = None) -> dict:
        """
        Calculate quality metrics for segmentation mask
        
        Args:
            mask: Predicted mask [H, W]
            ground_truth: Ground truth mask [H, W] (optional)
            
        Returns:
            Dictionary of quality metrics
        """
        metrics = {}
        
        # Basic mask properties
        mask_area = np.sum(mask > 0)
        total_area = mask.shape[0] * mask.shape[1]
        metrics['coverage_ratio'] = mask_area / total_area
        
        # Contour complexity
        contours = self.extract_contours(mask)
        if contours:
            total_perimeter = sum(cv2.arcLength(contour, True) for contour in contours)
            metrics['perimeter_to_area_ratio'] = total_perimeter / mask_area if mask_area > 0 else 0
            metrics['num_objects'] = len(contours)
        else:
            metrics['perimeter_to_area_ratio'] = 0
            metrics['num_objects'] = 0
        
        # If ground truth is provided, calculate segmentation metrics
        if ground_truth is not None:
            # Convert to binary
            pred_binary = (mask > 127).astype(np.uint8)
            gt_binary = (ground_truth > 127).astype(np.uint8)
            
            # Intersection over Union
            intersection = np.logical_and(pred_binary, gt_binary)
            union = np.logical_or(pred_binary, gt_binary)
            metrics['iou'] = np.sum(intersection) / np.sum(union) if np.sum(union) > 0 else 0
            
            # Dice coefficient
            dice = 2 * np.sum(intersection) / (np.sum(pred_binary) + np.sum(gt_binary))
            metrics['dice'] = dice if (np.sum(pred_binary) + np.sum(gt_binary)) > 0 else 0
            
            # Precision and Recall
            tp = np.sum(intersection)
            fp = np.sum(pred_binary) - tp
            fn = np.sum(gt_binary) - tp
            
            metrics['precision'] = tp / (tp + fp) if (tp + fp) > 0 else 0
            metrics['recall'] = tp / (tp + fn) if (tp + fn) > 0 else 0
            metrics['f1_score'] = 2 * metrics['precision'] * metrics['recall'] / (metrics['precision'] + metrics['recall']) if (metrics['precision'] + metrics['recall']) > 0 else 0
        
        return metrics
    
    def visualize_mask(self, image: np.ndarray, mask: np.ndarray, alpha: float = 0.5) -> np.ndarray:
        """
        Create visualization of mask overlaid on image
        
        Args:
            image: Original image [H, W, C]
            mask: Binary mask [H, W]
            alpha: Transparency factor for overlay
            
        Returns:
            Visualization image
        """
        # Create colored mask
        colored_mask = np.zeros_like(image)
        colored_mask[mask > 0] = [0, 255, 0]  # Green overlay
        
        # Blend with original image
        visualization = cv2.addWeighted(image, 1 - alpha, colored_mask, alpha, 0)
        
        return visualization


# Utility functions for batch processing
def batch_process_masks(
    masks: List[np.ndarray],
    processor: MaskProcessor
) -> List[np.ndarray]:
    """
    Process a batch of masks using the same processor
    
    Args:
        masks: List of binary masks
        processor: MaskProcessor instance
        
    Returns:
        List of processed masks
    """
    return [processor.clean_mask(mask) for mask in masks]


def combine_masks(masks: List[np.ndarray], method: str = 'union') -> np.ndarray:
    """
    Combine multiple masks into one
    
    Args:
        masks: List of binary masks
        method: Combination method ('union', 'intersection', 'majority_vote')
        
    Returns:
        Combined mask
    """
    if not masks:
        return np.zeros_like(masks[0]) if masks else np.zeros((100, 100), dtype=np.uint8)
    
    if method == 'union':
        combined = np.zeros_like(masks[0])
        for mask in masks:
            combined = np.logical_or(combined, mask > 0)
        return (combined * 255).astype(np.uint8)
    
    elif method == 'intersection':
        combined = np.ones_like(masks[0], dtype=bool)
        for mask in masks:
            combined = np.logical_and(combined, mask > 0)
        return (combined * 255).astype(np.uint8)
    
    elif method == 'majority_vote':
        stacked = np.stack([mask > 0 for mask in masks], axis=0)
        majority = np.sum(stacked, axis=0) > len(masks) // 2
        return (majority * 255).astype(np.uint8)
    
    else:
        raise ValueError(f"Unknown combination method: {method}")
