#!/usr/bin/env python3
"""
Evaluation and Benchmarking Script for Advanced Segmentation-Detection Pipeline

Comprehensive evaluation tools including:
- Performance benchmarking
- Accuracy metrics calculation
- Comparison with baseline methods
- Visualization of results
"""

import os
import sys
import argparse
import json
import time
import logging
from pathlib import Path
from typing import Dict, List, Any, Tuple
import numpy as np
import cv2
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

# Add pipeline to path
sys.path.append(str(Path(__file__).parent))

from pipeline.core.pipeline_config import PipelineConfig
from pipeline.core.complete_pipeline import SegmentationDetectionPipeline, create_pipeline

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PipelineEvaluator:
    """
    Comprehensive evaluator for the segmentation-detection pipeline
    """
    
    def __init__(self, pipeline: SegmentationDetectionPipeline):
        """
        Initialize evaluator
        
        Args:
            pipeline: Pipeline instance to evaluate
        """
        self.pipeline = pipeline
        self.evaluation_results = {}
        
    def evaluate_dataset(
        self,
        dataset_path: str,
        ground_truth_path: str = None,
        output_dir: str = "evaluation_results"
    ) -> Dict[str, Any]:
        """
        Evaluate pipeline on a complete dataset
        
        Args:
            dataset_path: Path to test dataset
            ground_truth_path: Path to ground truth annotations
            output_dir: Directory to save evaluation results
            
        Returns:
            Dictionary with evaluation results
        """
        logger.info(f"Evaluating pipeline on dataset: {dataset_path}")
        
        # Load test images
        test_images = self._load_test_images(dataset_path)
        
        if not test_images:
            logger.error("No test images found")
            return {}
        
        # Load ground truth if available
        ground_truth = None
        if ground_truth_path and Path(ground_truth_path).exists():
            ground_truth = self._load_ground_truth(ground_truth_path)
        
        # Run evaluation
        results = {
            'dataset_path': dataset_path,
            'num_images': len(test_images),
            'ground_truth_available': ground_truth is not None,
            'evaluation_timestamp': time.time()
        }
        
        # Performance evaluation
        performance_results = self._evaluate_performance(test_images)
        results['performance'] = performance_results
        
        # Accuracy evaluation (if ground truth available)
        if ground_truth:
            accuracy_results = self._evaluate_accuracy(test_images, ground_truth)
            results['accuracy'] = accuracy_results
        
        # Save results
        self._save_evaluation_results(results, output_dir)
        
        # Generate visualizations
        self._generate_visualizations(results, output_dir)
        
        self.evaluation_results = results
        return results
    
    def _load_test_images(self, dataset_path: str) -> List[np.ndarray]:
        """Load test images from dataset"""
        dataset_dir = Path(dataset_path)
        
        if not dataset_dir.exists():
            logger.error(f"Dataset path not found: {dataset_path}")
            return []
        
        # Look for images in test directory
        test_dir = dataset_dir / "test" / "images"
        if not test_dir.exists():
            test_dir = dataset_dir / "images"
        
        if not test_dir.exists():
            logger.error(f"No images directory found in {dataset_path}")
            return []
        
        # Load images
        extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = []
        
        for ext in extensions:
            image_files.extend(test_dir.glob(f"*{ext}"))
            image_files.extend(test_dir.glob(f"*{ext.upper()}"))
        
        images = []
        for img_file in sorted(image_files):
            img = cv2.imread(str(img_file))
            if img is not None:
                images.append(img)
        
        logger.info(f"Loaded {len(images)} test images")
        return images
    
    def _load_ground_truth(self, ground_truth_path: str) -> List[Dict[str, Any]]:
        """Load ground truth annotations"""
        # This is a placeholder - implement based on your annotation format
        # For COCO format, YOLO format, etc.
        logger.info("Loading ground truth annotations...")
        
        # Placeholder implementation
        return []
    
    def _evaluate_performance(self, test_images: List[np.ndarray]) -> Dict[str, Any]:
        """Evaluate pipeline performance metrics"""
        logger.info("Evaluating performance metrics...")
        
        # Reset pipeline stats
        self.pipeline.reset_performance_stats()
        
        # Process images
        processing_times = []
        memory_usage = []
        
        for i, image in enumerate(tqdm(test_images, desc="Performance evaluation")):
            # Process image
            start_time = time.time()
            result = self.pipeline.process_image(image, return_intermediate=False)
            processing_time = time.time() - start_time
            
            processing_times.append(processing_time)
            
            # Memory usage (simplified)
            if hasattr(result, '__sizeof__'):
                memory_usage.append(result.__sizeof__() / (1024 * 1024))  # MB
        
        # Calculate statistics
        performance_results = {
            'total_images': len(test_images),
            'processing_times': {
                'mean': np.mean(processing_times),
                'std': np.std(processing_times),
                'min': np.min(processing_times),
                'max': np.max(processing_times),
                'median': np.median(processing_times),
                'p95': np.percentile(processing_times, 95),
                'p99': np.percentile(processing_times, 99)
            },
            'throughput': {
                'fps': len(test_images) / np.sum(processing_times),
                'images_per_second': len(test_images) / np.sum(processing_times),
                'avg_time_per_image': np.mean(processing_times)
            }
        }
        
        if memory_usage:
            performance_results['memory_usage'] = {
                'mean_mb': np.mean(memory_usage),
                'max_mb': np.max(memory_usage),
                'total_mb': np.sum(memory_usage)
            }
        
        # Get detailed pipeline stats
        pipeline_stats = self.pipeline.get_performance_stats()
        performance_results['pipeline_breakdown'] = {
            'segmentation': {
                'mean_time': pipeline_stats['average_segmentation_time'],
                'percentage': (pipeline_stats['average_segmentation_time'] / pipeline_stats['average_total_time']) * 100
            },
            'enhancement': {
                'mean_time': pipeline_stats['average_enhancement_time'],
                'percentage': (pipeline_stats['average_enhancement_time'] / pipeline_stats['average_total_time']) * 100
            },
            'fusion': {
                'mean_time': pipeline_stats['average_fusion_time'],
                'percentage': (pipeline_stats['average_fusion_time'] / pipeline_stats['average_total_time']) * 100
            },
            'detection': {
                'mean_time': pipeline_stats['average_detection_time'],
                'percentage': (pipeline_stats['average_detection_time'] / pipeline_stats['average_total_time']) * 100
            },
            'postprocessing': {
                'mean_time': pipeline_stats['average_postprocessing_time'],
                'percentage': (pipeline_stats['average_postprocessing_time'] / pipeline_stats['average_total_time']) * 100
            }
        }
        
        return performance_results
    
    def _evaluate_accuracy(
        self,
        test_images: List[np.ndarray],
        ground_truth: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Evaluate pipeline accuracy metrics"""
        logger.info("Evaluating accuracy metrics...")
        
        # This is a placeholder implementation
        # In practice, you would calculate mAP, IoU, precision, recall, etc.
        
        accuracy_results = {
            'detection_metrics': {
                'precision': 0.0,  # Placeholder
                'recall': 0.0,     # Placeholder
                'f1_score': 0.0,   # Placeholder
                'map50': 0.0,      # Placeholder
                'map50_95': 0.0    # Placeholder
            },
            'segmentation_metrics': {
                'iou': 0.0,         # Placeholder
                'dice_coefficient': 0.0,  # Placeholder
                'pixel_accuracy': 0.0,   # Placeholder
                'boundary_f1': 0.0       # Placeholder
            }
        }
        
        return accuracy_results
    
    def _save_evaluation_results(self, results: Dict[str, Any], output_dir: str):
        """Save evaluation results to files"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save detailed results as JSON
        results_file = output_path / "evaluation_results.json"
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        # Save summary as text
        summary_file = output_path / "evaluation_summary.txt"
        self._write_summary(results, summary_file)
        
        logger.info(f"Evaluation results saved to {output_path}")
    
    def _write_summary(self, results: Dict[str, Any], summary_file: Path):
        """Write evaluation summary to text file"""
        with open(summary_file, 'w') as f:
            f.write("Pipeline Evaluation Summary\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Dataset: {results['dataset_path']}\n")
            f.write(f"Number of images: {results['num_images']}\n")
            f.write(f"Ground truth available: {results['ground_truth_available']}\n\n")
            
            # Performance summary
            perf = results['performance']
            f.write("Performance Metrics:\n")
            f.write("-" * 20 + "\n")
            f.write(f"Average processing time: {perf['processing_times']['mean']:.3f}s\n")
            f.write(f"FPS: {perf['throughput']['fps']:.2f}\n")
            f.write(f"P95 latency: {perf['processing_times']['p95']:.3f}s\n")
            f.write(f"P99 latency: {perf['processing_times']['p99']:.3f}s\n\n")
            
            # Pipeline breakdown
            f.write("Pipeline Time Breakdown:\n")
            f.write("-" * 25 + "\n")
            for stage, metrics in perf['pipeline_breakdown'].items():
                f.write(f"{stage.capitalize()}: {metrics['mean_time']:.3f}s ({metrics['percentage']:.1f}%)\n")
            
            # Accuracy metrics (if available)
            if 'accuracy' in results:
                f.write("\nAccuracy Metrics:\n")
                f.write("-" * 20 + "\n")
                acc = results['accuracy']
                det_metrics = acc['detection_metrics']
                f.write(f"Precision: {det_metrics['precision']:.3f}\n")
                f.write(f"Recall: {det_metrics['recall']:.3f}\n")
                f.write(f"F1 Score: {det_metrics['f1_score']:.3f}\n")
                f.write(f"mAP@0.5: {det_metrics['map50']:.3f}\n")
                f.write(f"mAP@0.5:0.95: {det_metrics['map50_95']:.3f}\n")
    
    def _generate_visualizations(self, results: Dict[str, Any], output_dir: str):
        """Generate visualization plots"""
        output_path = Path(output_dir)
        
        try:
            # Set style
            plt.style.use('seaborn-v0_8')
            
            # Processing time distribution
            self._plot_processing_times(results, output_path)
            
            # Pipeline breakdown pie chart
            self._plot_pipeline_breakdown(results, output_path)
            
            # Performance comparison
            self._plot_performance_comparison(results, output_path)
            
            logger.info("Visualizations generated successfully")
            
        except Exception as e:
            logger.error(f"Failed to generate visualizations: {e}")
    
    def _plot_processing_times(self, results: Dict[str, Any], output_path: Path):
        """Plot processing time distribution"""
        perf = results['performance']
        
        plt.figure(figsize=(10, 6))
        
        # Create histogram
        times = [perf['processing_times']['min'], 
                perf['processing_times']['mean'],
                perf['processing_times']['max']]
        labels = ['Min', 'Mean', 'Max']
        
        bars = plt.bar(labels, times, color=['green', 'blue', 'red'], alpha=0.7)
        
        # Add value labels
        for bar, value in zip(bars, times):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                    f'{value:.3f}s', ha='center', va='bottom')
        
        plt.title('Processing Time Distribution')
        plt.ylabel('Time (seconds)')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path / 'processing_times.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_pipeline_breakdown(self, results: Dict[str, Any], output_path: Path):
        """Plot pipeline time breakdown"""
        perf = results['performance']
        breakdown = perf['pipeline_breakdown']
        
        # Extract data
        stages = list(breakdown.keys())
        times = [breakdown[stage]['mean_time'] for stage in stages]
        percentages = [breakdown[stage]['percentage'] for stage in stages]
        
        # Create pie chart
        plt.figure(figsize=(10, 8))
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(stages)))
        wedges, texts, autotexts = plt.pie(
            percentages, labels=stages, autopct='%1.1f%%',
            colors=colors, startangle=90
        )
        
        # Customize text
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
        
        plt.title('Pipeline Processing Time Breakdown', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(output_path / 'pipeline_breakdown.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_performance_comparison(self, results: Dict[str, Any], output_path: Path):
        """Plot performance comparison metrics"""
        perf = results['performance']
        
        # Create comparison plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Processing time metrics
        metrics = ['Mean', 'Median', 'P95', 'P99']
        values = [perf['processing_times']['mean'],
                 perf['processing_times']['median'],
                 perf['processing_times']['p95'],
                 perf['processing_times']['p99']]
        
        bars1 = ax1.bar(metrics, values, color='skyblue', alpha=0.7)
        ax1.set_title('Processing Time Metrics')
        ax1.set_ylabel('Time (seconds)')
        ax1.grid(True, alpha=0.3)
        
        # Add value labels
        for bar, value in zip(bars1, values):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                    f'{value:.3f}', ha='center', va='bottom')
        
        # Throughput metrics
        throughput_labels = ['FPS', 'Avg Time/Image']
        throughput_values = [perf['throughput']['fps'],
                           perf['throughput']['avg_time_per_image']]
        
        bars2 = ax2.bar(throughput_labels, throughput_values, 
                       color=['lightgreen', 'orange'], alpha=0.7)
        ax2.set_title('Throughput Metrics')
        ax2.set_ylabel('Value')
        ax2.grid(True, alpha=0.3)
        
        # Add value labels
        for bar, value in zip(bars2, throughput_values):
            label = f'{value:.2f}' if throughput_labels[bars2.index(bar)] == 'FPS' else f'{value:.3f}s'
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                    label, ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(output_path / 'performance_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def compare_with_baseline(
        self,
        baseline_results: Dict[str, Any],
        output_dir: str = "evaluation_results"
    ):
        """
        Compare pipeline results with baseline
        
        Args:
            baseline_results: Baseline evaluation results
            output_dir: Output directory for comparison plots
        """
        if not self.evaluation_results:
            logger.error("No evaluation results available for comparison")
            return
        
        logger.info("Generating comparison with baseline...")
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Generate comparison plots
        self._plot_comparison(self.evaluation_results, baseline_results, output_path)
        
        # Save comparison summary
        comparison_file = output_path / "comparison_summary.txt"
        self._write_comparison_summary(
            self.evaluation_results, baseline_results, comparison_file
        )
    
    def _plot_comparison(
        self,
        pipeline_results: Dict[str, Any],
        baseline_results: Dict[str, Any],
        output_path: Path
    ):
        """Plot comparison between pipeline and baseline"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Processing time comparison
        pipeline_time = pipeline_results['performance']['processing_times']['mean']
        baseline_time = baseline_results.get('performance', {}).get('processing_times', {}).get('mean', 0)
        
        axes[0, 0].bar(['Pipeline', 'Baseline'], [pipeline_time, baseline_time],
                       color=['blue', 'red'], alpha=0.7)
        axes[0, 0].set_title('Average Processing Time Comparison')
        axes[0, 0].set_ylabel('Time (seconds)')
        
        # FPS comparison
        pipeline_fps = pipeline_results['performance']['throughput']['fps']
        baseline_fps = baseline_results.get('performance', {}).get('throughput', {}).get('fps', 0)
        
        axes[0, 1].bar(['Pipeline', 'Baseline'], [pipeline_fps, baseline_fps],
                       color=['green', 'orange'], alpha=0.7)
        axes[0, 1].set_title('FPS Comparison')
        axes[0, 1].set_ylabel('Frames Per Second')
        
        # Accuracy comparison (if available)
        if 'accuracy' in pipeline_results and 'accuracy' in baseline_results:
            pipeline_map = pipeline_results['accuracy']['detection_metrics']['map50']
            baseline_map = baseline_results['accuracy']['detection_metrics']['map50']
            
            axes[1, 0].bar(['Pipeline', 'Baseline'], [pipeline_map, baseline_map],
                           color=['purple', 'brown'], alpha=0.7)
            axes[1, 0].set_title('mAP@0.5 Comparison')
            axes[1, 0].set_ylabel('mAP@0.5')
        
        # Improvement percentage
        if baseline_time > 0:
            time_improvement = ((baseline_time - pipeline_time) / baseline_time) * 100
        else:
            time_improvement = 0
        
        if baseline_fps > 0:
            fps_improvement = ((pipeline_fps - baseline_fps) / baseline_fps) * 100
        else:
            fps_improvement = 0
        
        improvements = [time_improvement, fps_improvement]
        axes[1, 1].bar(['Time Improvement', 'FPS Improvement'], improvements,
                       color=['cyan', 'magenta'], alpha=0.7)
        axes[1, 1].set_title('Improvement Over Baseline (%)')
        axes[1, 1].set_ylabel('Improvement (%)')
        axes[1, 1].axhline(y=0, color='black', linestyle='-', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path / 'baseline_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _write_comparison_summary(
        self,
        pipeline_results: Dict[str, Any],
        baseline_results: Dict[str, Any],
        comparison_file: Path
    ):
        """Write comparison summary to file"""
        with open(comparison_file, 'w') as f:
            f.write("Pipeline vs Baseline Comparison\n")
            f.write("=" * 40 + "\n\n")
            
            # Performance comparison
            pipeline_perf = pipeline_results['performance']
            baseline_perf = baseline_results.get('performance', {})
            
            f.write("Performance Comparison:\n")
            f.write("-" * 25 + "\n")
            
            pipeline_time = pipeline_perf['processing_times']['mean']
            baseline_time = baseline_perf.get('processing_times', {}).get('mean', 0)
            
            if baseline_time > 0:
                improvement = ((baseline_time - pipeline_time) / baseline_time) * 100
                f.write(f"Processing Time:\n")
                f.write(f"  Pipeline: {pipeline_time:.3f}s\n")
                f.write(f"  Baseline: {baseline_time:.3f}s\n")
                f.write(f"  Improvement: {improvement:+.1f}%\n\n")
            
            pipeline_fps = pipeline_perf['throughput']['fps']
            baseline_fps = baseline_perf.get('throughput', {}).get('fps', 0)
            
            if baseline_fps > 0:
                improvement = ((pipeline_fps - baseline_fps) / baseline_fps) * 100
                f.write(f"FPS:\n")
                f.write(f"  Pipeline: {pipeline_fps:.2f}\n")
                f.write(f"  Baseline: {baseline_fps:.2f}\n")
                f.write(f"  Improvement: {improvement:+.1f}%\n\n")


def main():
    """Main evaluation function"""
    parser = argparse.ArgumentParser(description="Evaluate Advanced Segmentation-Detection Pipeline")
    parser.add_argument("--config", type=str, help="Path to pipeline configuration file")
    parser.add_argument("--dataset", type=str, required=True, help="Path to test dataset")
    parser.add_argument("--ground-truth", type=str, help="Path to ground truth annotations")
    parser.add_argument("--output", type=str, default="evaluation_results", help="Output directory")
    parser.add_argument("--baseline", type=str, help="Baseline results for comparison")
    parser.add_argument("--device", type=str, default="auto", help="Device to use (auto, cpu, cuda, mps)")
    
    args = parser.parse_args()
    
    print("Pipeline Evaluation and Benchmarking")
    print("=" * 50)
    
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
    
    # Create evaluator
    evaluator = PipelineEvaluator(pipeline)
    
    # Run evaluation
    print(f"\nEvaluating on dataset: {args.dataset}")
    results = evaluator.evaluate_dataset(
        dataset_path=args.dataset,
        ground_truth_path=args.ground_truth,
        output_dir=args.output
    )
    
    # Compare with baseline if provided
    if args.baseline and Path(args.baseline).exists():
        print(f"\nComparing with baseline: {args.baseline}")
        with open(args.baseline, 'r') as f:
            baseline_results = json.load(f)
        evaluator.compare_with_baseline(baseline_results, args.output)
    
    print(f"\nEvaluation completed! Results saved to: {args.output}")
    
    # Print summary
    print("\n" + "=" * 50)
    print("EVALUATION SUMMARY")
    print("=" * 50)
    
    perf = results['performance']
    print(f"Total images processed: {results['num_images']}")
    print(f"Average processing time: {perf['processing_times']['mean']:.3f}s")
    print(f"FPS: {perf['throughput']['fps']:.2f}")
    print(f"P95 latency: {perf['processing_times']['p95']:.3f}s")
    
    if 'accuracy' in results:
        acc = results['accuracy']
        print(f"mAP@0.5: {acc['detection_metrics']['map50']:.3f}")
        print(f"Precision: {acc['detection_metrics']['precision']:.3f}")
        print(f"Recall: {acc['detection_metrics']['recall']:.3f}")


if __name__ == "__main__":
    main()
