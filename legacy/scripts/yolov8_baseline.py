#!/usr/bin/env python3
"""
YOLOv8 Baseline Comparison System
Implements baseline YOLOv8 model for performance comparison with SPECTRUM system
"""

import os
import cv2
import numpy as np
import time
import torch
from pathlib import Path
from typing import Dict, List, Tuple, Any
from dataclasses import dataclass
import logging
from ultralytics import YOLO

from performance_metrics import RealPerformanceEvaluator, DetectionResult, PerformanceMetrics, MILITARY_CLASS_NAMES

logger = logging.getLogger(__name__)

@dataclass
class BaselineConfig:
    """Configuration for baseline comparison"""
    model_path: str = "yolov8s.pt"
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.45
    device: str = "cpu"
    image_size: Tuple[int, int] = (640, 640)

class YOLOv8Baseline:
    """YOLOv8 baseline system for performance comparison"""
    
    def __init__(self, config: BaselineConfig = None):
        self.config = config or BaselineConfig()
        self.model = None
        self.device = self.config.device
        
    def load_model(self) -> bool:
        """Load YOLOv8 model"""
        try:
            self.model = YOLO(self.config.model_path)
            self.model.to(self.device)
            logger.info(f"Loaded YOLOv8 model: {self.config.model_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to load YOLOv8 model: {e}")
            return False
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for YOLOv8"""
        # Resize to model input size
        resized = cv2.resize(image, self.config.image_size)
        return resized
    
    def detect_objects(self, image: np.ndarray) -> Tuple[List[DetectionResult], float]:
        """Detect objects using YOLOv8"""
        if self.model is None:
            return [], 0.0
        
        # Preprocess
        processed_image = self.preprocess_image(image)
        
        # Measure processing time
        start_time = time.time()
        
        # Run inference
        results = self.model(
            processed_image,
            conf=self.config.confidence_threshold,
            iou=self.config.iou_threshold,
            device=self.device
        )
        
        processing_time = time.time() - start_time
        
        # Convert results to DetectionResult format
        detections = []
        if results and len(results[0].boxes) > 0:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            confidences = results[0].boxes.conf.cpu().numpy()
            class_ids = results[0].boxes.cls.cpu().numpy().astype(int)
            
            for i in range(len(boxes)):
                x1, y1, x2, y2 = boxes[i]
                confidence = confidences[i]
                class_id = class_ids[i]
                
                # Map class ID to military class name
                class_name = self.map_class_id(class_id)
                
                detections.append(DetectionResult(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=float(confidence),
                    bbox=(float(x1), float(y1), float(x2), float(y2)),
                    timestamp=time.time()
                ))
        
        return detections, processing_time
    
    def map_class_id(self, class_id: int) -> str:
        """Map YOLOv8 class ID to military class name"""
        # COCO to military class mapping (simplified)
        coco_to_military = {
            0: 'military_person',  # person -> soldier
            2: 'military_car',      # car -> truck
            3: 'military_motorcycle', # motorcycle -> weapon
            5: 'military_bus',      # bus -> apc
            7: 'military_truck',    # truck -> truck
            8: 'military_boat',     # boat -> ship
            9: 'military_traffic_light', # traffic light -> radar
            10: 'military_fire_hydrant', # fire hydrant -> artillery
        }
        
        return coco_to_military.get(class_id, f'unknown_class_{class_id}')
    
    def evaluate_dataset(self, images_dir: str, labels_dir: str, 
                     max_images: int = 50) -> PerformanceMetrics:
        """Evaluate YOLOv8 on dataset"""
        evaluator = RealPerformanceEvaluator(MILITARY_CLASS_NAMES)
        
        # Get image files
        image_files = list(Path(images_dir).glob("*.jpg"))
        image_files.extend(list(Path(images_dir).glob("*.png")))
        image_files = sorted(image_files)[:max_images]
        
        image_results = []
        processing_times = []
        
        logger.info(f"Evaluating {len(image_files)} images with YOLOv8 baseline")
        
        for i, image_path in enumerate(image_files):
            if i % 10 == 0:
                logger.info(f"Processing image {i+1}/{len(image_files)}")
            
            # Load image
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            
            # Get image dimensions
            height, width = image.shape[:2]
            
            # Load ground truth
            label_path = Path(labels_dir) / f"{image_path.stem}.txt"
            ground_truths = evaluator.load_yolo_labels(str(label_path), width, height)
            
            # Run detection
            detections, proc_time = self.detect_objects(image)
            processing_times.append(proc_time)
            
            image_results.append((str(image_path), detections, ground_truths))
        
        # Calculate comprehensive metrics
        metrics = evaluator.calculate_comprehensive_metrics(image_results, processing_times)
        
        return metrics
    
    def compare_with_spectrum(self, spectrum_metrics: PerformanceMetrics, 
                          baseline_metrics: PerformanceMetrics) -> Dict[str, Any]:
        """Compare YOLOv8 baseline with SPECTRUM system"""
        
        comparison = {
            'spectrum_metrics': {
                'precision': spectrum_metrics.precision,
                'recall': spectrum_metrics.recall,
                'f1_score': spectrum_metrics.f1_score,
                'map_50': spectrum_metrics.map_50,
                'map_50_95': spectrum_metrics.map_50_95,
                'fps': spectrum_metrics.fps,
                'avg_processing_time': spectrum_metrics.avg_processing_time
            },
            'yolov8_baseline': {
                'precision': baseline_metrics.precision,
                'recall': baseline_metrics.recall,
                'f1_score': baseline_metrics.f1_score,
                'map_50': baseline_metrics.map_50,
                'map_50_95': baseline_metrics.map_50_95,
                'fps': baseline_metrics.fps,
                'avg_processing_time': baseline_metrics.avg_processing_time
            },
            'improvements': {}
        }
        
        # Calculate improvements
        metrics_to_compare = ['precision', 'recall', 'f1_score', 'map_50', 'map_50_95', 'fps']
        
        for metric in metrics_to_compare:
            spectrum_val = getattr(spectrum_metrics, metric)
            baseline_val = getattr(baseline_metrics, metric)
            
            if baseline_val > 0:
                improvement = ((spectrum_val - baseline_val) / baseline_val) * 100
                comparison['improvements'][f'{metric}_improvement_pct'] = improvement
            else:
                comparison['improvements'][f'{metric}_improvement_pct'] = 0.0
        
        # Processing time improvement (lower is better)
        if baseline_metrics.avg_processing_time > 0:
            time_improvement = ((baseline_metrics.avg_processing_time - spectrum_metrics.avg_processing_time) / 
                               baseline_metrics.avg_processing_time) * 100
            comparison['improvements']['processing_time_improvement_pct'] = time_improvement
        
        return comparison
    
    def generate_comparison_report(self, comparison: Dict[str, Any]) -> str:
        """Generate comparison report"""
        report = []
        report.append("=" * 70)
        report.append("YOLOv8 BASELINE vs SPECTRUM COMPARISON REPORT")
        report.append("=" * 70)
        report.append("")
        
        # Performance comparison
        report.append("PERFORMANCE COMPARISON:")
        metrics = ['precision', 'recall', 'f1_score', 'map_50', 'map_50_95', 'fps']
        
        for metric in metrics:
            spectrum_val = comparison['spectrum_metrics'][f'{metric}']
            baseline_val = comparison['yolov8_baseline'][f'{metric}']
            improvement = comparison['improvements'][f'{metric}_improvement_pct']
            
            report.append(f"  {metric.upper()}:")
            report.append(f"    YOLOv8 Baseline: {baseline_val:.4f}")
            report.append(f"    SPECTRUM System: {spectrum_val:.4f}")
            report.append(f"    Improvement: {improvement:+.2f}%")
            report.append("")
        
        # Processing time
        spectrum_time = comparison['spectrum_metrics']['avg_processing_time']
        baseline_time = comparison['yolov8_baseline']['avg_processing_time']
        time_improvement = comparison['improvements']['processing_time_improvement_pct']
        
        report.append("PROCESSING TIME:")
        report.append(f"  YOLOv8 Baseline: {baseline_time*1000:.2f}ms")
        report.append(f"  SPECTRUM System: {spectrum_time*1000:.2f}ms")
        report.append(f"  Improvement: {time_improvement:+.2f}%")
        report.append("")
        
        # Summary
        report.append("SUMMARY:")
        avg_improvement = np.mean([
            comparison['improvements'][f'{m}_improvement_pct'] 
            for m in metrics if f'{m}_improvement_pct' in comparison['improvements']
        ])
        
        report.append(f"  Average Performance Improvement: {avg_improvement:+.2f}%")
        report.append(f"  Processing Speed Improvement: {time_improvement:+.2f}%")
        
        # Verify claims
        report.append("")
        report.append("CLAIM VERIFICATION:")
        claimed_improvement = 52.0  # Claimed in paper
        actual_improvement = avg_improvement
        
        if actual_improvement >= claimed_improvement:
            report.append(f"  ✅ CLAIM VERIFIED: {actual_improvement:.1f}% ≥ {claimed_improvement:.1f}% improvement")
        else:
            report.append(f"  ❌ CLAIM NOT VERIFIED: {actual_improvement:.1f}% < {claimed_improvement:.1f}% improvement")
            report.append(f"  Difference: {claimed_improvement - actual_improvement:.1f}%")
        
        report.append("")
        report.append("=" * 70)
        
        return "\n".join(report)

def main():
    """Run YOLOv8 baseline comparison"""
    print("YOLOv8 Baseline Comparison System")
    print("This system provides actual performance comparisons to verify claims")
    
    # Example usage
    baseline = YOLOv8Baseline()
    if baseline.load_model():
        print("YOLOv8 model loaded successfully")
        print("Use evaluate_dataset() to run performance evaluation")
    else:
        print("Failed to load YOLOv8 model")

if __name__ == "__main__":
    main()
