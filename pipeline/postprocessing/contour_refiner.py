"""
Contour Refiner

Advanced contour refinement module for improving segmentation masks
and detection boundaries through morphological operations and edge optimization.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from scipy import ndimage, interpolate
import logging

logger = logging.getLogger(__name__)


class ContourRefiner:
    """
    Advanced contour refiner for improving segmentation masks
    and detection boundaries
    """
    
    def __init__(
        self,
        enable_smoothing: bool = True,
        smoothing_kernel_size: int = 5,
        enable_edge_refinement: bool = True,
        edge_dilation_kernel: int = 3,
        edge_erosion_kernel: int = 3,
        min_contour_area: int = 100,
        max_contour_area: Optional[int] = None,
        contour_approximation_epsilon: float = 0.02
    ):
        """
        Initialize contour refiner
        
        Args:
            enable_smoothing: Enable contour smoothing
            smoothing_kernel_size: Kernel size for smoothing operations
            enable_edge_refinement: Enable edge-based refinement
            edge_dilation_kernel: Kernel size for edge dilation
            edge_erosion_kernel: Kernel size for edge erosion
            min_contour_area: Minimum contour area to keep
            max_contour_area: Maximum contour area to keep
            contour_approximation_epsilon: Epsilon for contour approximation
        """
        self.enable_smoothing = enable_smoothing
        self.smoothing_kernel_size = smoothing_kernel_size
        self.enable_edge_refinement = enable_edge_refinement
        self.edge_dilation_kernel = edge_dilation_kernel
        self.edge_erosion_kernel = edge_erosion_kernel
        self.min_contour_area = min_contour_area
        self.max_contour_area = max_contour_area
        self.contour_approximation_epsilon = contour_approximation_epsilon
        
        # Create morphological kernels
        self.dilation_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (edge_dilation_kernel, edge_dilation_kernel)
        )
        self.erosion_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (edge_erosion_kernel, edge_erosion_kernel)
        )
        self.smoothing_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (smoothing_kernel_size, smoothing_kernel_size)
        )
    
    def refine_mask(
        self,
        mask: np.ndarray,
        original_image: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Refine segmentation mask
        
        Args:
            mask: Binary mask [H, W]
            original_image: Original image for edge-guided refinement
            
        Returns:
            Refined binary mask
        """
        if mask is None or mask.size == 0:
            return mask
        
        # Ensure binary format
        if mask.dtype != np.uint8:
            mask = (mask > 127).astype(np.uint8) * 255
        
        refined_mask = mask.copy()
        
        # Edge-guided refinement
        if self.enable_edge_refinement and original_image is not None:
            refined_mask = self._edge_guided_refinement(refined_mask, original_image)
        
        # Morphological operations
        refined_mask = self._apply_morphological_operations(refined_mask)
        
        # Contour-based refinement
        refined_mask = self._contour_based_refinement(refined_mask)
        
        # Smoothing
        if self.enable_smoothing:
            refined_mask = self._smooth_mask(refined_mask)
        
        return refined_mask
    
    def _edge_guided_refinement(self, mask: np.ndarray, image: np.ndarray) -> np.ndarray:
        """
        Refine mask using edge information from original image
        
        Args:
            mask: Binary mask
            image: Original image
            
        Returns:
            Edge-refined mask
        """
        # Convert image to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Detect edges
        edges = cv2.Canny(gray, 50, 150)
        
        # Dilate edges to create boundary regions
        edge_boundary = cv2.dilate(edges, self.dilation_kernel)
        
        # Create mask boundary
        mask_boundary = cv2.dilate(mask, self.dilation_kernel) - cv2.erode(mask, self.erosion_kernel)
        
        # Combine edge and mask boundaries
        combined_boundary = cv2.bitwise_or(edge_boundary, mask_boundary)
        
        # Refine mask using boundary information
        refined = mask.copy()
        
        # Fill gaps in mask using edge information
        gaps = cv2.bitwise_and(combined_boundary, cv2.bitwise_not(mask))
        if np.any(gaps):
            # Use morphological reconstruction to fill gaps
            refined = self._morphological_reconstruction(refined, gaps)
        
        return refined
    
    def _morphological_reconstruction(self, mask: np.ndarray, gaps: np.ndarray) -> np.ndarray:
        """
        Perform morphological reconstruction to fill gaps
        
        Args:
            mask: Binary mask
            gaps: Gap regions to fill
            
        Returns:
            Reconstructed mask
        """
        # Create marker image
        marker = cv2.erode(mask, self.smoothing_kernel)
        
        # Perform reconstruction (simplified version)
        # In practice, you might want to use more sophisticated reconstruction
        reconstructed = cv2.dilate(marker, self.smoothing_kernel)
        
        # Fill gaps where appropriate
        fill_mask = cv2.bitwise_and(gaps, reconstructed)
        result = cv2.bitwise_or(mask, fill_mask)
        
        return result
    
    def _apply_morphological_operations(self, mask: np.ndarray) -> np.ndarray:
        """
        Apply morphological operations to clean mask
        
        Args:
            mask: Binary mask
            
        Returns:
            Cleaned mask
        """
        # Remove small noise
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.smoothing_kernel)
        
        # Fill small holes
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, self.smoothing_kernel)
        
        return cleaned
    
    def _contour_based_refinement(self, mask: np.ndarray) -> np.ndarray:
        """
        Refine mask using contour analysis
        
        Args:
            mask: Binary mask
            
        Returns:
            Contour-refined mask
        """
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours by area
        filtered_contours = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area >= self.min_contour_area:
                if self.max_contour_area is None or area <= self.max_contour_area:
                    filtered_contours.append(contour)
        
        # Create refined mask
        refined_mask = np.zeros_like(mask)
        cv2.drawContours(refined_mask, filtered_contours, -1, 255, cv2.FILLED)
        
        return refined_mask
    
    def _smooth_mask(self, mask: np.ndarray) -> np.ndarray:
        """
        Smooth mask boundaries
        
        Args:
            mask: Binary mask
            
        Returns:
            Smoothed mask
        """
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(mask, (self.smoothing_kernel_size, self.smoothing_kernel_size), 0)
        
        # Threshold to maintain binary nature
        _, smoothed = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)
        
        return smoothed
    
    def refine_contours(
        self,
        contours: List[np.ndarray],
        image_shape: Tuple[int, int],
        original_image: Optional[np.ndarray] = None
    ) -> List[np.ndarray]:
        """
        Refine a list of contours
        
        Args:
            contours: List of contours
            image_shape: Shape of the image (H, W)
            original_image: Original image for edge-guided refinement
            
        Returns:
            List of refined contours
        """
        refined_contours = []
        
        for contour in contours:
            # Filter by area
            area = cv2.contourArea(contour)
            if area < self.min_contour_area:
                continue
            if self.max_contour_area is not None and area > self.max_contour_area:
                continue
            
            # Approximate contour
            epsilon = self.contour_approximation_epsilon * cv2.arcLength(contour, True)
            approximated = cv2.approxPolyDP(contour, epsilon, True)
            
            # Smooth contour
            if self.enable_smoothing:
                smoothed = self._smooth_contour(approximated)
            else:
                smoothed = approximated
            
            # Edge-guided refinement
            if self.enable_edge_refinement and original_image is not None:
                smoothed = self._edge_guided_contour_refinement(smoothed, original_image)
            
            refined_contours.append(smoothed)
        
        return refined_contours
    
    def _smooth_contour(self, contour: np.ndarray) -> np.ndarray:
        """
        Smooth contour using spline interpolation
        
        Args:
            contour: Input contour
            
        Returns:
            Smoothed contour
        """
        if len(contour) < 4:
            return contour
        
        try:
            # Extract points
            points = contour.squeeze()
            if len(points.shape) == 1:
                points = points.reshape(1, -1)
            
            # Create parameter t
            t = np.arange(len(points))
            
            # Add closing point for smooth interpolation
            if np.linalg.norm(points[0] - points[-1]) > 5:
                points = np.vstack([points, points[0]])
                t = np.append(t, t[-1] + 1)
            
            # Spline interpolation
            try:
                from scipy.interpolate import splprep, splev
                
                tck, u = splprep([points[:, 0], points[:, 1]], s=len(points) * 0.1, per=True)
                u_new = np.linspace(0, 1, len(points))
                x_new, y_new = splev(u_new, tck)
                
                smoothed_points = np.column_stack([x_new, y_new]).astype(np.int32)
                smoothed_contour = smoothed_points.reshape(-1, 1, 2)
                
                return smoothed_contour
                
            except ImportError:
                # Fallback to simple averaging if scipy not available
                return self._simple_smoothing(contour)
                
        except Exception:
            # Fallback to original contour
            return contour
    
    def _simple_smoothing(self, contour: np.ndarray) -> np.ndarray:
        """
        Simple contour smoothing using moving average
        
        Args:
            contour: Input contour
            
        Returns:
            Smoothed contour
        """
        points = contour.squeeze()
        if len(points.shape) == 1:
            points = points.reshape(1, -1)
        
        # Moving average smoothing
        window_size = min(5, len(points))
        smoothed_points = []
        
        for i in range(len(points)):
            start_idx = max(0, i - window_size // 2)
            end_idx = min(len(points), i + window_size // 2 + 1)
            
            window_points = points[start_idx:end_idx]
            smoothed_point = np.mean(window_points, axis=0)
            smoothed_points.append(smoothed_point)
        
        smoothed_points = np.array(smoothed_points).astype(np.int32)
        return smoothed_points.reshape(-1, 1, 2)
    
    def _edge_guided_contour_refinement(
        self,
        contour: np.ndarray,
        image: np.ndarray
    ) -> np.ndarray:
        """
        Refine contour using edge information
        
        Args:
            contour: Input contour
            image: Original image
            
        Returns:
            Edge-refined contour
        """
        # Convert image to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Create mask from contour
        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
        
        # Extract region of interest
        x, y, w, h = cv2.boundingRect(contour)
        roi_mask = mask[y:y+h, x:x+w]
        roi_gray = gray[y:y+h, x:x+w]
        
        # Detect edges in ROI
        edges = cv2.Canny(roi_gray, 50, 150)
        
        # Find edge contours in ROI
        edge_contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if edge_contours:
            # Select the largest edge contour
            largest_edge_contour = max(edge_contours, key=cv2.contourArea)
            
            # Offset back to original coordinates
            largest_edge_contour[:, :, 0] += x
            largest_edge_contour[:, :, 1] += y
            
            return largest_edge_contour
        else:
            return contour
    
    def refine_detections(
        self,
        detections: List[Dict[str, Any]],
        image: np.ndarray
    ) -> List[Dict[str, Any]]:
        """
        Refine detection results
        
        Args:
            detections: List of detection dictionaries
            image: Original image
            
        Returns:
            List of refined detections
        """
        refined_detections = []
        
        for detection in detections:
            refined_detection = detection.copy()
            
            # Refine mask if present
            if 'mask' in detection:
                refined_mask = self.refine_mask(detection['mask'], image)
                refined_detection['mask'] = refined_mask
                
                # Update bounding box based on refined mask
                if np.any(refined_mask):
                    y_indices, x_indices = np.where(refined_mask > 0)
                    if len(x_indices) > 0 and len(y_indices) > 0:
                        x1, y1 = np.min(x_indices), np.min(y_indices)
                        x2, y2 = np.max(x_indices), np.max(y_indices)
                        refined_detection['bbox'] = [x1, y1, x2, y2]
            
            # Refine contour if present
            if 'contour' in detection:
                refined_contours = self.refine_contours(
                    [detection['contour']], image.shape[:2], image
                )
                if refined_contours:
                    refined_detection['contour'] = refined_contours[0]
            
            refined_detections.append(refined_detection)
        
        return refined_detections
    
    def evaluate_refinement_quality(
        self,
        original_mask: np.ndarray,
        refined_mask: np.ndarray
    ) -> Dict[str, float]:
        """
        Evaluate the quality of refinement
        
        Args:
            original_mask: Original mask
            refined_mask: Refined mask
            
        Returns:
            Dictionary with quality metrics
        """
        # Convert to binary
        orig_binary = (original_mask > 127).astype(np.uint8)
        ref_binary = (refined_mask > 127).astype(np.uint8)
        
        # Calculate metrics
        intersection = np.logical_and(orig_binary, ref_binary)
        union = np.logical_or(orig_binary, ref_binary)
        
        iou = np.sum(intersection) / np.sum(union) if np.sum(union) > 0 else 0
        
        # Dice coefficient
        dice = 2 * np.sum(intersection) / (np.sum(orig_binary) + np.sum(ref_binary))
        
        # Hausdorff distance (simplified)
        orig_contours, _ = cv2.findContours(orig_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        ref_contours, _ = cv2.findContours(ref_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        hausdorff_distance = 0
        if orig_contours and ref_contours:
            # Simplified Hausdorff distance
            orig_contour = orig_contours[0]
            ref_contour = ref_contours[0]
            
            # Calculate distances between points
            distances = []
            for point in orig_contour:
                min_dist = min([np.linalg.norm(point - rp) for rp in ref_contour])
                distances.append(min_dist)
            
            if distances:
                hausdorff_distance = max(distances)
        
        return {
            'iou': float(iou),
            'dice': float(dice),
            'hausdorff_distance': float(hausdorff_distance),
            'area_change': float(np.sum(ref_binary) - np.sum(orig_binary)),
            'perimeter_smoothness': self._calculate_perimeter_smoothness(ref_binary)
        }
    
    def _calculate_perimeter_smoothness(self, mask: np.ndarray) -> float:
        """
        Calculate perimeter smoothness metric
        
        Args:
            mask: Binary mask
            
        Returns:
            Smoothness metric
        """
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return 0.0
        
        # Use the largest contour
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Calculate perimeter and area
        perimeter = cv2.arcLength(largest_contour, True)
        area = cv2.contourArea(largest_contour)
        
        if area == 0:
            return 0.0
        
        # Compactness: 4π * area / perimeter²
        # Perfect circle has compactness = 1
        compactness = 4 * np.pi * area / (perimeter ** 2)
        
        return compactness
    
    def get_info(self) -> Dict[str, Any]:
        """
        Get information about contour refiner configuration
        
        Returns:
            Dictionary with configuration info
        """
        return {
            'enable_smoothing': self.enable_smoothing,
            'smoothing_kernel_size': self.smoothing_kernel_size,
            'enable_edge_refinement': self.enable_edge_refinement,
            'edge_dilation_kernel': self.edge_dilation_kernel,
            'edge_erosion_kernel': self.edge_erosion_kernel,
            'min_contour_area': self.min_contour_area,
            'max_contour_area': self.max_contour_area,
            'contour_approximation_epsilon': self.contour_approximation_epsilon
        }


def create_contour_refiner(
    enable_smoothing: bool = True,
    smoothing_kernel_size: int = 5,
    enable_edge_refinement: bool = True,
    edge_dilation_kernel: int = 3,
    edge_erosion_kernel: int = 3,
    min_contour_area: int = 100,
    max_contour_area: Optional[int] = None,
    contour_approximation_epsilon: float = 0.02
) -> ContourRefiner:
    """
    Factory function to create contour refiner
    
    Args:
        enable_smoothing: Enable contour smoothing
        smoothing_kernel_size: Kernel size for smoothing
        enable_edge_refinement: Enable edge refinement
        edge_dilation_kernel: Kernel size for dilation
        edge_erosion_kernel: Kernel size for erosion
        min_contour_area: Minimum contour area
        max_contour_area: Maximum contour area
        contour_approximation_epsilon: Epsilon for approximation
        
    Returns:
        ContourRefiner instance
    """
    return ContourRefiner(
        enable_smoothing=enable_smoothing,
        smoothing_kernel_size=smoothing_kernel_size,
        enable_edge_refinement=enable_edge_refinement,
        edge_dilation_kernel=edge_dilation_kernel,
        edge_erosion_kernel=edge_erosion_kernel,
        min_contour_area=min_contour_area,
        max_contour_area=max_contour_area,
        contour_approximation_epsilon=contour_approximation_epsilon
    )
