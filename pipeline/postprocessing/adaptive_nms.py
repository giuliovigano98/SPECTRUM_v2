"""
Adaptive NMS

Advanced Non-Maximum Suppression with adaptive thresholds
and class-specific filtering for improved detection accuracy.
"""

import cv2
import numpy as np
from typing import List, Dict, Optional, Tuple, Any
import logging

logger = logging.getLogger(__name__)


class AdaptiveNMS:
    """
    Adaptive Non-Maximum Suppression with class-specific thresholds
    and intelligent filtering strategies
    """
    
    def __init__(
        self,
        enable_adaptive_iou: bool = True,
        min_iou_threshold: float = 0.3,
        max_iou_threshold: float = 0.7,
        enable_class_specific: bool = True,
        class_confidence_thresholds: Optional[Dict[int, float]] = None,
        enable_size_filtering: bool = True,
        min_box_size: Tuple[int, int] = (10, 10),
        max_box_size: Optional[Tuple[int, int]] = None,
        enable_aspect_ratio_filter: bool = True,
        min_aspect_ratio: float = 0.1,
        max_aspect_ratio: float = 10.0,
        enable_score_weighting: bool = True,
        score_weight_factor: float = 0.5
    ):
        """
        Initialize Adaptive NMS
        
        Args:
            enable_adaptive_iou: Enable adaptive IoU threshold
            min_iou_threshold: Minimum IoU threshold
            max_iou_threshold: Maximum IoU threshold
            enable_class_specific: Enable class-specific thresholds
            class_confidence_thresholds: Per-class confidence thresholds
            enable_size_filtering: Enable size-based filtering
            min_box_size: Minimum bounding box size (width, height)
            max_box_size: Maximum bounding box size (width, height)
            enable_aspect_ratio_filter: Enable aspect ratio filtering
            min_aspect_ratio: Minimum aspect ratio (width/height)
            max_aspect_ratio: Maximum aspect ratio (width/height)
            enable_score_weighting: Enable score-based IoU weighting
            score_weight_factor: Factor for score weighting
        """
        self.enable_adaptive_iou = enable_adaptive_iou
        self.min_iou_threshold = min_iou_threshold
        self.max_iou_threshold = max_iou_threshold
        self.enable_class_specific = enable_class_specific
        self.class_confidence_thresholds = class_confidence_thresholds or {}
        self.enable_size_filtering = enable_size_filtering
        self.min_box_size = min_box_size
        self.max_box_size = max_box_size
        self.enable_aspect_ratio_filter = enable_aspect_ratio_filter
        self.min_aspect_ratio = min_aspect_ratio
        self.max_aspect_ratio = max_aspect_ratio
        self.enable_score_weighting = enable_score_weighting
        self.score_weight_factor = score_weight_factor
    
    def apply_nms(
        self,
        detections: List[Dict[str, Any]],
        image_shape: Optional[Tuple[int, int]] = None
    ) -> List[Dict[str, Any]]:
        """
        Apply adaptive NMS to detection results
        
        Args:
            detections: List of detection dictionaries
            image_shape: Image shape (height, width) for size filtering
            
        Returns:
            Filtered list of detections
        """
        if not detections:
            return detections
        
        # Pre-filter detections
        filtered_detections = self._pre_filter_detections(detections, image_shape)
        
        if not filtered_detections:
            return filtered_detections
        
        # Group by class
        class_groups = self._group_by_class(filtered_detections)
        
        # Apply NMS within each class
        final_detections = []
        for class_id, class_detections in class_groups.items():
            nms_results = self._apply_class_nms(class_detections, class_id)
            final_detections.extend(nms_results)
        
        # Apply cross-class NMS if needed
        if self.enable_adaptive_iou:
            final_detections = self._apply_cross_class_nms(final_detections)
        
        return final_detections
    
    def _pre_filter_detections(
        self,
        detections: List[Dict[str, Any]],
        image_shape: Optional[Tuple[int, int]] = None
    ) -> List[Dict[str, Any]]:
        """
        Apply pre-filtering to detections
        
        Args:
            detections: List of detections
            image_shape: Image shape
            
        Returns:
            Pre-filtered detections
        """
        filtered = []
        
        for detection in detections:
            # Confidence filtering
            class_id = detection.get('class_id', 0)
            confidence = detection.get('confidence', 0.0)
            
            # Class-specific confidence threshold
            if self.enable_class_specific:
                min_conf = self.class_confidence_thresholds.get(class_id, 0.25)
            else:
                min_conf = 0.25
            
            if confidence < min_conf:
                continue
            
            # Size filtering
            if self.enable_size_filtering:
                bbox = detection.get('bbox', [0, 0, 0, 0])
                x1, y1, x2, y2 = bbox
                width = x2 - x1
                height = y2 - y1
                
                if width < self.min_box_size[0] or height < self.min_box_size[1]:
                    continue
                
                if self.max_box_size:
                    if width > self.max_box_size[0] or height > self.max_box_size[1]:
                        continue
                
                # Aspect ratio filtering
                if self.enable_aspect_ratio_filter:
                    aspect_ratio = width / height if height > 0 else float('inf')
                    if aspect_ratio < self.min_aspect_ratio or aspect_ratio > self.max_aspect_ratio:
                        continue
            
            # Image boundary filtering
            if image_shape:
                img_h, img_w = image_shape
                x1, y1, x2, y2 = bbox
                
                # Ensure box is within image bounds
                if x1 >= img_w or y1 >= img_h or x2 <= 0 or y2 <= 0:
                    continue
                
                # Clip to image bounds
                x1 = max(0, min(x1, img_w - 1))
                y1 = max(0, min(y1, img_h - 1))
                x2 = max(0, min(x2, img_w - 1))
                y2 = max(0, min(y2, img_h - 1))
                
                detection['bbox'] = [x1, y1, x2, y2]
            
            filtered.append(detection)
        
        return filtered
    
    def _group_by_class(self, detections: List[Dict[str, Any]]) -> Dict[int, List[Dict[str, Any]]]:
        """
        Group detections by class
        
        Args:
            detections: List of detections
            
        Returns:
            Dictionary mapping class_id to list of detections
        """
        class_groups = {}
        
        for detection in detections:
            class_id = detection.get('class_id', 0)
            if class_id not in class_groups:
                class_groups[class_id] = []
            class_groups[class_id].append(detection)
        
        return class_groups
    
    def _apply_class_nms(
        self,
        detections: List[Dict[str, Any]],
        class_id: int
    ) -> List[Dict[str, Any]]:
        """
        Apply NMS within a single class
        
        Args:
            detections: List of detections for a single class
            class_id: Class ID
            
        Returns:
            NMS-filtered detections
        """
        if len(detections) <= 1:
            return detections
        
        # Extract boxes and scores
        boxes = np.array([det['bbox'] for det in detections])
        scores = np.array([det.get('confidence', 0.0) for det in detections])
        
        # Calculate adaptive IoU threshold
        if self.enable_adaptive_iou:
            iou_threshold = self._calculate_adaptive_iou_threshold(scores, class_id)
        else:
            iou_threshold = (self.min_iou_threshold + self.max_iou_threshold) / 2
        
        # Apply NMS
        keep_indices = self._non_max_suppression(boxes, scores, iou_threshold)
        
        return [detections[i] for i in keep_indices]
    
    def _calculate_adaptive_iou_threshold(
        self,
        scores: np.ndarray,
        class_id: int
    ) -> float:
        """
        Calculate adaptive IoU threshold based on scores and class
        
        Args:
            scores: Confidence scores
            class_id: Class ID
            
        Returns:
            Adaptive IoU threshold
        """
        if len(scores) == 0:
            return self.min_iou_threshold
        
        # Calculate score statistics
        mean_score = np.mean(scores)
        std_score = np.std(scores)
        
        # Adaptive threshold based on score distribution
        if mean_score > 0.8:
            # High confidence detections - use stricter threshold
            base_threshold = self.max_iou_threshold
        elif mean_score < 0.4:
            # Low confidence detections - use more lenient threshold
            base_threshold = self.min_iou_threshold
        else:
            # Medium confidence - interpolate
            t = (mean_score - 0.4) / 0.4
            base_threshold = self.min_iou_threshold + t * (self.max_iou_threshold - self.min_iou_threshold)
        
        # Adjust based on score variance
        if std_score > 0.2:
            # High variance - be more lenient
            base_threshold *= 0.9
        elif std_score < 0.1:
            # Low variance - be stricter
            base_threshold *= 1.1
        
        # Class-specific adjustments
        class_adjustments = {
            0: 1.1,  # camouflage_soldier - more lenient
            1: 0.9,  # weapon - stricter
            2: 1.0,  # military_tank - standard
            3: 1.0,  # military_truck - standard
            4: 1.0,  # military_vehicle - standard
            5: 0.8,  # civilian - stricter
            6: 1.1,  # soldier - more lenient
            7: 0.9,  # civilian_vehicle - stricter
            8: 1.0,  # military_artillery - standard
            9: 1.2,  # trench - more lenient
            10: 1.0, # military_aircraft - standard
            11: 1.0  # military_warship - standard
        }
        
        adjustment = class_adjustments.get(class_id, 1.0)
        adaptive_threshold = base_threshold * adjustment
        
        # Clamp to valid range
        return max(self.min_iou_threshold, min(self.max_iou_threshold, adaptive_threshold))
    
    def _non_max_suppression(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        iou_threshold: float
    ) -> List[int]:
        """
        Perform non-maximum suppression
        
        Args:
            boxes: Bounding boxes [N, 4] in format [x1, y1, x2, y2]
            scores: Confidence scores [N]
            iou_threshold: IoU threshold for suppression
            
        Returns:
            List of indices to keep
        """
        if len(boxes) == 0:
            return []
        
        # Sort by score (descending)
        indices = np.argsort(scores)[::-1]
        
        keep = []
        
        while len(indices) > 0:
            # Keep the highest score box
            current = indices[0]
            keep.append(current)
            
            if len(indices) == 1:
                break
            
            # Calculate IoU with remaining boxes
            current_box = boxes[current]
            remaining_boxes = boxes[indices[1:]]
            
            ious = self._calculate_iou_batch(current_box, remaining_boxes)
            
            # Find boxes with IoU less than threshold
            if self.enable_score_weighting:
                # Score-weighted IoU threshold
                current_score = scores[current]
                weighted_threshold = iou_threshold * (1 - self.score_weight_factor * current_score)
                weighted_threshold = max(0.1, weighted_threshold)  # Minimum threshold
            else:
                weighted_threshold = iou_threshold
            
            # Keep indices with IoU less than threshold
            indices = indices[1:][ious < weighted_threshold]
        
        return keep
    
    def _calculate_iou_batch(
        self,
        box1: np.ndarray,
        boxes: np.ndarray
    ) -> np.ndarray:
        """
        Calculate IoU between one box and multiple boxes
        
        Args:
            box1: Single box [4]
            boxes: Multiple boxes [N, 4]
            
        Returns:
            IoU values [N]
        """
        # Calculate intersection
        x1 = np.maximum(box1[0], boxes[:, 0])
        y1 = np.maximum(box1[1], boxes[:, 1])
        x2 = np.minimum(box1[2], boxes[:, 2])
        y2 = np.minimum(box1[3], boxes[:, 3])
        
        intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
        
        # Calculate union
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        union = area1 + area2 - intersection
        
        # Avoid division by zero
        union = np.maximum(union, 1e-6)
        
        return intersection / union
    
    def _apply_cross_class_nms(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Apply cross-class NMS to remove overlapping detections of different classes
        
        Args:
            detections: List of detections
            
        Returns:
            Cross-class NMS filtered detections
        """
        if len(detections) <= 1:
            return detections
        
        # Sort by confidence (descending)
        sorted_detections = sorted(detections, key=lambda x: x.get('confidence', 0), reverse=True)
        
        keep = []
        
        for i, det1 in enumerate(sorted_detections):
            if i in keep:
                continue
            
            keep.append(i)
            
            # Check with remaining detections
            for j, det2 in enumerate(sorted_detections[i+1:], i+1):
                if j in keep:
                    continue
                
                # Skip if same class (already handled by class NMS)
                if det1.get('class_id') == det2.get('class_id'):
                    continue
                
                # Calculate IoU
                iou = self._calculate_iou(det1['bbox'], det2['bbox'])
                
                # Cross-class suppression logic
                if iou > self.min_iou_threshold:
                    # Decide which detection to keep based on confidence and class priority
                    conf1 = det1.get('confidence', 0)
                    conf2 = det2.get('confidence', 0)
                    
                    # Class priority (lower number = higher priority)
                    priority1 = self._get_class_priority(det1.get('class_id', 0))
                    priority2 = self._get_class_priority(det2.get('class_id', 0))
                    
                    # Keep detection with higher priority or higher confidence
                    if priority1 < priority2 or (priority1 == priority2 and conf1 >= conf2):
                        # Keep det1, suppress det2
                        pass
                    else:
                        # Keep det2, remove det1 from keep
                        keep.remove(i)
                        keep.append(j)
                        break
        
        return [sorted_detections[i] for i in sorted(keep)]
    
    def _calculate_iou(self, box1: List[float], box2: List[float]) -> float:
        """
        Calculate IoU between two bounding boxes
        
        Args:
            box1: First box [x1, y1, x2, y2]
            box2: Second box [x1, y1, x2, y2]
            
        Returns:
            IoU value
        """
        # Calculate intersection
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        
        # Calculate union
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def _get_class_priority(self, class_id: int) -> int:
        """
        Get class priority for cross-class NMS
        
        Args:
            class_id: Class ID
            
        Returns:
            Priority value (lower = higher priority)
        """
        # Define class priorities
        priorities = {
            0: 1,   # camouflage_soldier - highest priority
            6: 1,   # soldier - highest priority
            1: 2,   # weapon - high priority
            2: 3,   # military_tank - medium-high priority
            3: 3,   # military_truck - medium-high priority
            4: 3,   # military_vehicle - medium-high priority
            8: 4,   # military_artillery - medium priority
            10: 4,  # military_aircraft - medium priority
            11: 4,  # military_warship - medium priority
            9: 5,   # trench - low-medium priority
            7: 6,   # civilian_vehicle - low priority
            5: 7    # civilian - lowest priority
        }
        
        return priorities.get(class_id, 999)
    
    def update_class_thresholds(self, class_thresholds: Dict[int, float]):
        """
        Update class-specific confidence thresholds
        
        Args:
            class_thresholds: Dictionary mapping class_id to threshold
        """
        self.class_confidence_thresholds.update(class_thresholds)
    
    def get_nms_statistics(
        self,
        original_detections: List[Dict[str, Any]],
        filtered_detections: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Calculate NMS filtering statistics
        
        Args:
            original_detections: Original detections before filtering
            filtered_detections: Detections after filtering
            
        Returns:
            Dictionary with statistics
        """
        original_count = len(original_detections)
        filtered_count = len(filtered_detections)
        reduction_rate = (original_count - filtered_count) / original_count if original_count > 0 else 0
        
        # Class-wise statistics
        original_classes = {}
        filtered_classes = {}
        
        for det in original_detections:
            class_id = det.get('class_id', 0)
            original_classes[class_id] = original_classes.get(class_id, 0) + 1
        
        for det in filtered_detections:
            class_id = det.get('class_id', 0)
            filtered_classes[class_id] = filtered_classes.get(class_id, 0) + 1
        
        class_reduction_rates = {}
        for class_id in original_classes:
            orig_count = original_classes[class_id]
            filt_count = filtered_classes.get(class_id, 0)
            reduction = (orig_count - filt_count) / orig_count if orig_count > 0 else 0
            class_reduction_rates[class_id] = reduction
        
        return {
            'original_count': original_count,
            'filtered_count': filtered_count,
            'reduction_rate': reduction_rate,
            'class_reduction_rates': class_reduction_rates,
            'original_classes': original_classes,
            'filtered_classes': filtered_classes
        }
    
    def get_info(self) -> Dict[str, Any]:
        """
        Get information about Adaptive NMS configuration
        
        Returns:
            Dictionary with configuration info
        """
        return {
            'enable_adaptive_iou': self.enable_adaptive_iou,
            'min_iou_threshold': self.min_iou_threshold,
            'max_iou_threshold': self.max_iou_threshold,
            'enable_class_specific': self.enable_class_specific,
            'class_confidence_thresholds': self.class_confidence_thresholds,
            'enable_size_filtering': self.enable_size_filtering,
            'min_box_size': self.min_box_size,
            'max_box_size': self.max_box_size,
            'enable_aspect_ratio_filter': self.enable_aspect_ratio_filter,
            'min_aspect_ratio': self.min_aspect_ratio,
            'max_aspect_ratio': self.max_aspect_ratio,
            'enable_score_weighting': self.enable_score_weighting,
            'score_weight_factor': self.score_weight_factor
        }


def create_adaptive_nms(
    enable_adaptive_iou: bool = True,
    min_iou_threshold: float = 0.3,
    max_iou_threshold: float = 0.7,
    enable_class_specific: bool = True,
    class_confidence_thresholds: Optional[Dict[int, float]] = None,
    enable_size_filtering: bool = True,
    min_box_size: Tuple[int, int] = (10, 10),
    max_box_size: Optional[Tuple[int, int]] = None,
    enable_aspect_ratio_filter: bool = True,
    min_aspect_ratio: float = 0.1,
    max_aspect_ratio: float = 10.0,
    enable_score_weighting: bool = True,
    score_weight_factor: float = 0.5
) -> AdaptiveNMS:
    """
    Factory function to create Adaptive NMS
    
    Args:
        enable_adaptive_iou: Enable adaptive IoU threshold
        min_iou_threshold: Minimum IoU threshold
        max_iou_threshold: Maximum IoU threshold
        enable_class_specific: Enable class-specific thresholds
        class_confidence_thresholds: Per-class confidence thresholds
        enable_size_filtering: Enable size-based filtering
        min_box_size: Minimum bounding box size
        max_box_size: Maximum bounding box size
        enable_aspect_ratio_filter: Enable aspect ratio filtering
        min_aspect_ratio: Minimum aspect ratio
        max_aspect_ratio: Maximum aspect ratio
        enable_score_weighting: Enable score-based IoU weighting
        score_weight_factor: Factor for score weighting
        
    Returns:
        AdaptiveNMS instance
    """
    return AdaptiveNMS(
        enable_adaptive_iou=enable_adaptive_iou,
        min_iou_threshold=min_iou_threshold,
        max_iou_threshold=max_iou_threshold,
        enable_class_specific=enable_class_specific,
        class_confidence_thresholds=class_confidence_thresholds,
        enable_size_filtering=enable_size_filtering,
        min_box_size=min_box_size,
        max_box_size=max_box_size,
        enable_aspect_ratio_filter=enable_aspect_ratio_filter,
        min_aspect_ratio=min_aspect_ratio,
        max_aspect_ratio=max_aspect_ratio,
        enable_score_weighting=enable_score_weighting,
        score_weight_factor=score_weight_factor
    )
