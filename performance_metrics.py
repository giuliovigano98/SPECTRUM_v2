#!/usr/bin/env python3
"""
Real Performance Metrics Implementation for Military Computer Vision System
Replaces placeholder values with actual measurements using ground truth data
"""

import os
import cv2
import numpy as np
import time
import json
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)

@dataclass
class DetectionResult:
    """Single detection result"""
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    timestamp: float = 0.0

@dataclass
class GroundTruth:
    """Ground truth annotation"""
    class_id: int
    class_name: str
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2

@dataclass
class PerformanceMetrics:
    """Comprehensive performance metrics"""
    # Detection metrics
    precision: float
    recall: float
    f1_score: float
    accuracy: float
    
    # mAP metrics
    map_50: float  # mAP@0.5
    map_50_95: float  # mAP@0.5:0.95
    
    # Per-class metrics
    per_class_metrics: Dict[str, Dict[str, float]]
    
    # Performance metrics
    avg_processing_time: float
    fps: float
    total_images: int
    total_detections: int
    
    # Confidence metrics
    avg_confidence: float
    confidence_distribution: Dict[str, int]

class RealPerformanceEvaluator:
    """Real performance evaluator using ground truth data"""
    
    def __init__(self, class_names: List[str]):
        self.class_names = class_names
        self.iou_thresholds = [0.5 + i * 0.05 for i in range(10)]  # 0.5 to 0.95
        
    def load_yolo_labels(self, label_path: str, img_width: int, img_height: int) -> List[GroundTruth]:
        """Load YOLO format labels and convert to absolute coordinates"""
        ground_truths = []
        
        if not os.path.exists(label_path):
            return ground_truths
            
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])
                    
                    # Convert to absolute coordinates
                    x1 = (x_center - width/2) * img_width
                    y1 = (y_center - height/2) * img_height
                    x2 = (x_center + width/2) * img_width
                    y2 = (y_center + height/2) * img_height
                    
                    class_name = self.class_names[class_id] if class_id < len(self.class_names) else f"class_{class_id}"
                    
                    ground_truths.append(GroundTruth(
                        class_id=class_id,
                        class_name=class_name,
                        bbox=(x1, y1, x2, y2)
                    ))
        
        return ground_truths
    
    def calculate_iou(self, bbox1: Tuple[float, float, float, float], 
                     bbox2: Tuple[float, float, float, float]) -> float:
        """Calculate Intersection over Union (IoU)"""
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def evaluate_single_image(self, detections: List[DetectionResult], 
                         ground_truths: List[GroundTruth]) -> Dict[str, Any]:
        """Evaluate detections against ground truth for a single image"""
        if not ground_truths:
            return {
                'true_positives': 0,
                'false_positives': len(detections),
                'false_negatives': 0,
                'iou_matches': [],
                'per_class_iou': {}
            }
        
        # Match detections to ground truth
        matches = []
        used_gt = set()
        
        for det in detections:
            best_iou = 0.0
            best_gt_idx = -1
            
            for gt_idx, gt in enumerate(ground_truths):
                if gt_idx in used_gt:
                    continue
                    
                iou = self.calculate_iou(det.bbox, gt.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx
            
            if best_iou >= 0.5:  # Standard IoU threshold
                matches.append((det, ground_truths[best_gt_idx], best_iou))
                used_gt.add(best_gt_idx)
        
        true_positives = len(matches)
        false_positives = len(detections) - true_positives
        false_negatives = len(ground_truths) - true_positives
        
        return {
            'true_positives': true_positives,
            'false_positives': false_positives,
            'false_negatives': false_negatives,
            'iou_matches': matches,
            'per_class_iou': {gt.class_name: iou for _, gt, iou in matches}
        }
    
    def calculate_map(self, all_results: List[Dict[str, Any]]) -> Tuple[float, float]:
        """Calculate mAP@0.5 and mAP@0.5:0.95"""
        # Aggregate results by class
        class_results = {class_name: [] for class_name in self.class_names}
        
        for result in all_results:
            for match in result.get('iou_matches', []):
                det, gt, iou = match
                if gt.class_name in class_results:
                    class_results[gt.class_name].append(iou)
        
        # Calculate AP for each IoU threshold
        ap_50 = []
        ap_50_95 = []
        
        for threshold in self.iou_thresholds:
            class_aps = []
            
            for class_name in self.class_names:
                ious = class_results.get(class_name, [])
                if ious:
                    # Count matches above threshold
                    matches = sum(1 for iou in ious if iou >= threshold)
                    ap = matches / len(ious) if len(ious) > 0 else 0.0
                    class_aps.append(ap)
                else:
                    class_aps.append(0.0)
            
            mean_ap = np.mean(class_aps) if class_aps else 0.0
            
            if threshold == 0.5:
                ap_50.append(mean_ap)
            ap_50_95.append(mean_ap)
        
        map_50 = np.mean(ap_50) if ap_50 else 0.0
        map_50_95 = np.mean(ap_50_95) if ap_50_95 else 0.0
        
        return map_50, map_50_95
    
    def calculate_comprehensive_metrics(self, 
                                 image_results: List[Tuple[str, List[DetectionResult], List[GroundTruth]]],
                                 processing_times: List[float]) -> PerformanceMetrics:
        """Calculate comprehensive performance metrics"""
        
        # Evaluate each image
        all_evaluations = []
        total_detections = 0
        confidences = []
        
        for img_path, detections, ground_truths in image_results:
            eval_result = self.evaluate_single_image(detections, ground_truths)
            all_evaluations.append(eval_result)
            total_detections += len(detections)
            confidences.extend([det.confidence for det in detections])
        
        # Aggregate metrics
        total_tp = sum(r['true_positives'] for r in all_evaluations)
        total_fp = sum(r['false_positives'] for r in all_evaluations)
        total_fn = sum(r['false_negatives'] for r in all_evaluations)
        
        # Calculate precision, recall, F1
        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        # Calculate accuracy (simplified as correct detections / total objects)
        total_objects = total_tp + total_fn
        accuracy = total_tp / total_objects if total_objects > 0 else 0.0
        
        # Calculate mAP
        map_50, map_50_95 = self.calculate_map(all_evaluations)
        
        # Calculate per-class metrics
        per_class_metrics = {}
        for class_name in self.class_names:
            class_tp = sum(r['true_positives'] for r in all_evaluations 
                          if any(gt.class_name == class_name for _, gt, _ in r.get('iou_matches', [])))
            class_fp = sum(r['false_positives'] for r in all_evaluations 
                          if any(det.class_name == class_name for det in detections))
            class_fn = sum(r['false_negatives'] for r in all_evaluations 
                          if any(gt.class_name == class_name for gt in ground_truths))
            
            class_precision = class_tp / (class_tp + class_fp) if (class_tp + class_fp) > 0 else 0.0
            class_recall = class_tp / (class_tp + class_fn) if (class_tp + class_fn) > 0 else 0.0
            class_f1 = 2 * (class_precision * class_recall) / (class_precision + class_recall) if (class_precision + class_recall) > 0 else 0.0
            
            per_class_metrics[class_name] = {
                'precision': class_precision,
                'recall': class_recall,
                'f1_score': class_f1,
                'support': class_tp + class_fn
            }
        
        # Performance metrics
        avg_processing_time = np.mean(processing_times) if processing_times else 0.0
        fps = 1.0 / avg_processing_time if avg_processing_time > 0 else 0.0
        
        # Confidence metrics
        avg_confidence = np.mean(confidences) if confidences else 0.0
        confidence_distribution = {
            'high (>0.8)': sum(1 for c in confidences if c > 0.8),
            'medium (0.5-0.8)': sum(1 for c in confidences if 0.5 <= c <= 0.8),
            'low (<0.5)': sum(1 for c in confidences if c < 0.5)
        }
        
        return PerformanceMetrics(
            precision=precision,
            recall=recall,
            f1_score=f1_score,
            accuracy=accuracy,
            map_50=map_50,
            map_50_95=map_50_95,
            per_class_metrics=per_class_metrics,
            avg_processing_time=avg_processing_time,
            fps=fps,
            total_images=len(image_results),
            total_detections=total_detections,
            avg_confidence=avg_confidence,
            confidence_distribution=confidence_distribution
        )
    
    def generate_performance_report(self, metrics: PerformanceMetrics) -> str:
        """Generate comprehensive performance report"""
        report = []
        report.append("=" * 60)
        report.append("REAL PERFORMANCE METRICS REPORT")
        report.append("=" * 60)
        report.append("")
        
        # Detection Performance
        report.append("DETECTION PERFORMANCE:")
        report.append(f"  Precision: {metrics.precision:.4f}")
        report.append(f"  Recall: {metrics.recall:.4f}")
        report.append(f"  F1-Score: {metrics.f1_score:.4f}")
        report.append(f"  Accuracy: {metrics.accuracy:.4f}")
        report.append("")
        
        # mAP Metrics
        report.append("MEAN AVERAGE PRECISION (mAP):")
        report.append(f"  mAP@0.5: {metrics.map_50:.4f}")
        report.append(f"  mAP@0.5:0.95: {metrics.map_50_95:.4f}")
        report.append("")
        
        # Performance Metrics
        report.append("PROCESSING PERFORMANCE:")
        report.append(f"  Average Processing Time: {metrics.avg_processing_time*1000:.2f}ms")
        report.append(f"  FPS: {metrics.fps:.2f}")
        report.append(f"  Total Images Processed: {metrics.total_images}")
        report.append(f"  Total Detections: {metrics.total_detections}")
        report.append("")
        
        # Confidence Metrics
        report.append("CONFIDENCE DISTRIBUTION:")
        for level, count in metrics.confidence_distribution.items():
            report.append(f"  {level}: {count}")
        report.append(f"  Average Confidence: {metrics.avg_confidence:.4f}")
        report.append("")
        
        # Per-Class Performance
        report.append("PER-CLASS PERFORMANCE:")
        for class_name, class_metrics in metrics.per_class_metrics.items():
            report.append(f"  {class_name}:")
            report.append(f"    Precision: {class_metrics['precision']:.4f}")
            report.append(f"    Recall: {class_metrics['recall']:.4f}")
            report.append(f"    F1-Score: {class_metrics['f1_score']:.4f}")
            report.append(f"    Support: {class_metrics['support']}")
        
        report.append("")
        report.append("=" * 60)
        
        return "\n".join(report)

# Military class names (based on DS2 dataset)
MILITARY_CLASS_NAMES = [
    'military_tank', 'military_aircraft', 'military_helicopter', 'military_truck',
    'military_ship', 'military_submarine', 'military_weapon', 'military_soldier',
    'military_apc', 'military_artillery', 'military_radar', 'military_command_post'
]

def main():
    """Test the performance metrics system"""
    evaluator = RealPerformanceEvaluator(MILITARY_CLASS_NAMES)
    
    # Example usage
    print("Real Performance Metrics System Initialized")
    print(f"Supported Classes: {MILITARY_CLASS_NAMES}")
    print("Use this system to replace placeholder values in TRL-4 validator")

if __name__ == "__main__":
    main()
