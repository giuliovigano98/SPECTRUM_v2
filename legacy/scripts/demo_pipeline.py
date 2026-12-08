#!/usr/bin/env python3
"""
Demo Script for Advanced Segmentation-Detection Pipeline

Demonstrates the complete pipeline functionality on sample images.
"""

import os
import sys
import argparse
import cv2
import numpy as np
from pathlib import Path
import time
import json

# Add pipeline to path
sys.path.append(str(Path(__file__).parent))

from pipeline.core.pipeline_config import PipelineConfig
from pipeline.core.complete_pipeline import SegmentationDetectionPipeline, create_pipeline


def load_sample_images(sample_dir: str, max_images: int = 5):
    """Load sample images from directory"""
    sample_path = Path(sample_dir)
    
    if not sample_path.exists():
        print(f"Sample directory not found: {sample_dir}")
        return []
    
    # Supported image extensions
    extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    
    # Find images
    image_files = []
    for ext in extensions:
        image_files.extend(sample_path.glob(f"*{ext}"))
        image_files.extend(sample_path.glob(f"*{ext.upper()}"))
    
    # Sort and limit
    image_files = sorted(image_files)[:max_images]
    
    # Load images
    images = []
    for img_file in image_files:
        img = cv2.imread(str(img_file))
        if img is not None:
            images.append(img)
            print(f"Loaded: {img_file.name}")
    
    return images


def demo_single_image(pipeline, image):
    """Demonstrate pipeline on a single image"""
    print("\n" + "="*60)
    print("PROCESSING SINGLE IMAGE")
    print("="*60)
    
    # Process image
    start_time = time.time()
    results = pipeline.process_image(
        image, 
        save_intermediate=True, 
        return_intermediate=True
    )
    processing_time = time.time() - start_time
    
    # Print results
    print(f"Processing time: {processing_time:.3f} seconds")
    print(f"Number of detections: {len(results['final_detections'])}")
    
    # Print detection details
    for i, detection in enumerate(results['final_detections']):
        print(f"\nDetection {i+1}:")
        print(f"  Class: {detection['class_name']} (ID: {detection['class_id']})")
        print(f"  Confidence: {detection['confidence']:.3f}")
        print(f"  Bounding Box: {detection['bbox']}")
    
    # Print timing breakdown
    timing = results['processing_time']
    print(f"\nTiming Breakdown:")
    print(f"  Segmentation: {timing['segmentation']:.3f}s")
    print(f"  Enhancement: {timing['enhancement']:.3f}s")
    print(f"  Fusion: {timing['fusion']:.3f}s")
    print(f"  Detection: {timing['detection']:.3f}s")
    print(f"  Post-processing: {timing['postprocessing']:.3f}s")
    
    return results


def demo_batch_processing(pipeline, images):
    """Demonstrate batch processing"""
    print("\n" + "="*60)
    print("BATCH PROCESSING")
    print("="*60)
    
    # Process batch
    start_time = time.time()
    batch_results = pipeline.process_batch(
        images, 
        save_intermediate=False, 
        return_intermediate=False
    )
    batch_time = time.time() - start_time
    
    print(f"Processed {len(images)} images in {batch_time:.3f} seconds")
    print(f"Average time per image: {batch_time/len(images):.3f} seconds")
    print(f"FPS: {len(images)/batch_time:.2f}")
    
    # Print summary
    total_detections = sum(len(result['final_detections']) for result in batch_results)
    print(f"Total detections across all images: {total_detections}")
    
    return batch_results


def demo_pipeline_info(pipeline):
    """Display pipeline information"""
    print("\n" + "="*60)
    print("PIPELINE INFORMATION")
    print("="*60)
    
    info = pipeline.get_pipeline_info()
    
    print("Configuration:")
    print(f"  Device: {info['components']['segmentation']['device']}")
    print(f"  Segmentation Model: {info['components']['segmentation']['model_type']}")
    print(f"  Detection Model: {info['components']['detection']['model_size']}")
    print(f"  Detection Confidence Threshold: {info['components']['detection']['confidence_threshold']}")
    
    print("\nPerformance Statistics:")
    stats = info['performance']
    if stats['total_images_processed'] > 0:
        print(f"  Images Processed: {stats['total_images_processed']}")
        print(f"  Average Total Time: {stats['average_total_time']:.3f}s")
        print(f"  Average FPS: {stats['fps']:.2f}")
        
        print("\nAverage Timing Breakdown:")
        print(f"  Segmentation: {stats['average_segmentation_time']:.3f}s")
        print(f"  Enhancement: {stats['average_enhancement_time']:.3f}s")
        print(f"  Fusion: {stats['average_fusion_time']:.3f}s")
        print(f"  Detection: {stats['average_detection_time']:.3f}s")
        print(f"  Post-processing: {stats['average_postprocessing_time']:.3f}s")
    else:
        print("  No images processed yet")


def save_demo_results(results, output_dir):
    """Save demo results"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save results as JSON
    results_file = output_path / "demo_results.json"
    
    # Convert numpy arrays to lists for JSON serialization
    json_results = []
    for result in results:
        json_result = result.copy()
        
        # Convert intermediate results to strings if they contain numpy arrays
        if 'intermediate' in json_result:
            for key, value in json_result['intermediate'].items():
                if isinstance(value, np.ndarray):
                    json_result['intermediate'][key] = f"numpy_array_{value.shape}_{value.dtype}"
        
        json_results.append(json_result)
    
    with open(results_file, 'w') as f:
        json.dump(json_results, f, indent=2, default=str)
    
    print(f"Results saved to: {results_file}")


def main():
    """Main demo function"""
    parser = argparse.ArgumentParser(description="Demo Advanced Segmentation-Detection Pipeline")
    parser.add_argument("--config", type=str, help="Path to pipeline configuration file")
    parser.add_argument("--samples", type=str, default="samples", help="Directory containing sample images")
    parser.add_argument("--max-images", type=int, default=3, help="Maximum number of images to process")
    parser.add_argument("--output", type=str, default="demo_output", help="Output directory")
    parser.add_argument("--device", type=str, default="auto", help="Device to use (auto, cpu, cuda, mps)")
    parser.add_argument("--batch-only", action="store_true", help="Only run batch processing demo")
    parser.add_argument("--single-only", action="store_true", help="Only run single image demo")
    
    args = parser.parse_args()
    
    print("Advanced Segmentation-Detection Pipeline Demo")
    print("=" * 60)
    
    # Load or create configuration
    if args.config and Path(args.config).exists():
        import yaml
        with open(args.config, 'r') as f:
            config_dict = yaml.safe_load(f)
        config = PipelineConfig(**config_dict)
        print(f"Loaded configuration from: {args.config}")
    else:
        config = PipelineConfig()
        print("Using default configuration")
    
    # Override device if specified
    if args.device != "auto":
        config.device = args.device
    
    print(f"Using device: {config.device}")
    
    # Create pipeline
    print("\nInitializing pipeline...")
    pipeline = create_pipeline(config)
    print("Pipeline initialized successfully!")
    
    # Display pipeline information
    demo_pipeline_info(pipeline)
    
    # Load sample images
    print(f"\nLoading sample images from: {args.samples}")
    images = load_sample_images(args.samples, args.max_images)
    
    if not images:
        print("No images found. Please add sample images to the samples directory.")
        return
    
    print(f"Loaded {len(images)} sample images")
    
    # Run demos
    all_results = []
    
    if not args.batch_only:
        # Single image demo
        if images:
            print(f"\nRunning single image demo on first image...")
            single_result = demo_single_image(pipeline, images[0])
            all_results.append(single_result)
    
    if not args.single_only and len(images) > 1:
        # Batch processing demo
        print(f"\nRunning batch processing demo on {len(images)} images...")
        batch_results = demo_batch_processing(pipeline, images)
        all_results.extend(batch_results)
    
    # Final pipeline statistics
    print("\n" + "="*60)
    print("FINAL PIPELINE STATISTICS")
    print("="*60)
    demo_pipeline_info(pipeline)
    
    # Save results
    save_demo_results(all_results, args.output)
    
    print(f"\nDemo completed! Results saved to: {args.output}")
    print("\nTo run the demo with your own images:")
    print("1. Place images in a directory (e.g., 'my_samples')")
    print("2. Run: python demo_pipeline.py --samples my_samples")
    print("\nTo customize the pipeline:")
    print("1. Create a configuration file (e.g., 'my_config.yaml')")
    print("2. Run: python demo_pipeline.py --config my_config.yaml")


if __name__ == "__main__":
    main()
