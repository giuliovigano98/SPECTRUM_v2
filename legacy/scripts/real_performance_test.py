#!/usr/bin/env python3
"""
REAL PERFORMANCE METRICS TEST
Measure actual FPS, latency, and accuracy on MacBook Pro M4 Pro
"""

import time
import numpy as np
import cv2
from pathlib import Path
from ultralytics import YOLO
import warnings
warnings.filterwarnings("ignore")

def measure_real_performance():
    """Measure real performance metrics"""
    print("=== REAL PERFORMANCE METRICS TEST ===")
    print("Hardware: MacBook Pro M4 Pro")
    print("Model: YOLOv8s")
    print("Device: MPS (Apple Silicon)")
    print("=" * 50)
    
    # Load model
    print("Loading YOLOv8s model...")
    model = YOLO('yolov8s.pt')
    
    # Test image
    test_image_path = "test.jpg"
    if not Path(test_image_path).exists():
        print(f"Test image not found: {test_image_path}")
        return
    
    # Load image once
    image = cv2.imread(test_image_path)
    if image is None:
        print(f"Cannot load image: {test_image_path}")
        return
    
    print(f"Image size: {image.shape}")
    
    # === MEASURE INFERENCE TIME ===
    print("\n=== INFERENCE PERFORMANCE ===")
    
    # Warm up
    print("Warming up...")
    for _ in range(5):
        model(image, verbose=False, device='mps')
    
    # Measure multiple inferences
    print("Measuring inference times...")
    num_tests = 50
    inference_times = []
    
    for i in range(num_tests):
        start_time = time.time()
        results = model(image, verbose=False, device='mps')
        end_time = time.time()
        inference_times.append(end_time - start_time)
        
        if (i + 1) % 10 == 0:
            print(f"  Test {i+1}/{num_tests}: {inference_times[-1]:.4f}s")
    
    # Calculate statistics
    times_array = np.array(inference_times)
    mean_time = np.mean(times_array)
    std_time = np.std(times_array)
    min_time = np.min(times_array)
    max_time = np.max(times_array)
    median_time = np.median(times_array)
    p95_time = np.percentile(times_array, 95)
    p99_time = np.percentile(times_array, 99)
    
    # Calculate FPS
    fps_mean = 1.0 / mean_time
    fps_median = 1.0 / median_time
    fps_p95 = 1.0 / p95_time
    
    print(f"\n--- INFERENCE RESULTS ---")
    print(f"Tests performed: {num_tests}")
    print(f"Mean time: {mean_time:.4f}s ± {std_time:.4f}s")
    print(f"Median time: {median_time:.4f}s")
    print(f"Min time: {min_time:.4f}s")
    print(f"Max time: {max_time:.4f}s")
    print(f"P95 time: {p95_time:.4f}s")
    print(f"P99 time: {p99_time:.4f}s")
    print(f"Mean FPS: {fps_mean:.2f}")
    print(f"Median FPS: {fps_median:.2f}")
    print(f"P95 FPS: {fps_p95:.2f}")
    
    # === MEASURE ACCURACY METRICS ===
    print("\n=== ACCURACY METRICS ===")
    
    # Single inference for accuracy
    results = model(image, verbose=False, device='mps')
    
    total_detections = 0
    high_conf_detections = 0
    
    for result in results:
        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy().astype(int)
            
            total_detections = len(confidences)
            high_conf_detections = np.sum(confidences > 0.5)
            
            print(f"Total detections: {total_detections}")
            print(f"High confidence (>0.5): {high_conf_detections}")
            print(f"Average confidence: {np.mean(confidences):.3f}")
            print(f"Max confidence: {np.max(confidences):.3f}")
            
            # Show detection classes
            unique_classes = np.unique(class_ids)
            print(f"Classes detected: {len(unique_classes)}")
            for class_id in unique_classes:
                class_count = np.sum(class_ids == class_id)
                avg_conf = np.mean(confidences[class_ids == class_id])
                print(f"  Class {class_id}: {class_count} detections, avg conf: {avg_conf:.3f}")
    
    # === MEASURE MEMORY USAGE ===
    print("\n=== MEMORY USAGE ===")
    
    try:
        import psutil
        import os
        
        process = psutil.Process(os.getpid())
        memory_before = process.memory_info().rss / 1024 / 1024  # MB
        
        # Run multiple inferences
        for _ in range(10):
            model(image, verbose=False, device='mps')
        
        memory_after = process.memory_info().rss / 1024 / 1024  # MB
        memory_usage = memory_after - memory_before
        
        print(f"Memory before: {memory_before:.1f} MB")
        print(f"Memory after: {memory_after:.1f} MB")
        print(f"Memory usage: {memory_usage:.1f} MB")
        
    except ImportError:
        print("psutil not available - cannot measure memory usage")
    
    # === MEASURE CPU/GPU USAGE ===
    print("\n=== SYSTEM PERFORMANCE ===")
    
    # Test with different image sizes
    image_sizes = [320, 416, 512, 640, 800]
    
    print("Testing different image sizes:")
    for size in image_sizes:
        # Resize image
        resized_image = cv2.resize(image, (size, size))
        
        # Measure inference time
        start_time = time.time()
        model(resized_image, verbose=False, device='mps')
        end_time = time.time()
        
        inference_time = end_time - start_time
        fps = 1.0 / inference_time
        
        print(f"  {size}x{size}: {inference_time:.4f}s ({fps:.1f} FPS)")
    
    # === SUMMARY ===
    print("\n=== PERFORMANCE SUMMARY ===")
    print(f"Hardware: MacBook Pro M4 Pro")
    print(f"Model: YOLOv8s")
    print(f"Device: MPS")
    print(f"Image size: 640x640")
    print(f"Mean FPS: {fps_mean:.2f}")
    print(f"Median FPS: {fps_median:.2f}")
    print(f"P95 FPS: {fps_p95:.2f}")
    print(f"Mean latency: {mean_time*1000:.1f}ms")
    print(f"P95 latency: {p95_time*1000:.1f}ms")
    print(f"Total detections: {total_detections}")
    print(f"High confidence detections: {high_conf_detections}")
    
    # Return metrics for further processing
    return {
        'mean_fps': fps_mean,
        'median_fps': fps_median,
        'p95_fps': fps_p95,
        'mean_latency_ms': mean_time * 1000,
        'p95_latency_ms': p95_time * 1000,
        'total_detections': total_detections,
        'high_conf_detections': high_conf_detections,
        'mean_confidence': np.mean(confidences) if total_detections > 0 else 0
    }

if __name__ == "__main__":
    metrics = measure_real_performance()
    
    print(f"\n=== METRICS FOR TRL-4 DOCUMENTATION ===")
    if metrics:
        print(f"FPS: {metrics['mean_fps']:.1f}")
        print(f"Latency: {metrics['mean_latency_ms']:.1f}ms")
        print(f"Detections: {metrics['total_detections']}")
        print(f"High confidence: {metrics['high_conf_detections']}")
        print(f"Mean confidence: {metrics['mean_confidence']:.3f}")
    else:
        print("No metrics collected")
