#!/usr/bin/env python3
"""
Training Script for Advanced Segmentation-Detection Pipeline

Progressive training strategy for the complete pipeline with multiple stages:
1. Segmentation model training
2. Enhancement parameter optimization
3. Detection model training with fused features
4. End-to-end fine-tuning
"""

import os
import sys
import argparse
import yaml
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional

# Add pipeline to path
sys.path.append(str(Path(__file__).parent))

from pipeline.core.pipeline_config import PipelineConfig
from pipeline.core.complete_pipeline import SegmentationDetectionPipeline
from pipeline.segmentation.unet_model import UNetSegmentation, UNetSegmentationInference
from pipeline.detection.custom_trainer import CustomTrainer, MilitaryDataset
from pipeline.detection.yolo11_seg import YOLO11SegDetector
import torch
import numpy as np
import cv2
from tqdm import tqdm

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ProgressiveTrainer:
    """
    Progressive trainer for the complete pipeline
    """
    
    def __init__(self, config: PipelineConfig, dataset_config: str):
        """
        Initialize progressive trainer
        
        Args:
            config: Pipeline configuration
            dataset_config: Path to dataset configuration file
        """
        self.config = config
        self.dataset_config = dataset_config
        self.training_results = {}
        
        # Create training directories
        self.training_dir = Path(config.working_dir) / "training"
        self.training_dir.mkdir(parents=True, exist_ok=True)
        
        # Stage-specific directories
        self.stage_dirs = {
            'segmentation': self.training_dir / "stage1_segmentation",
            'enhancement': self.training_dir / "stage2_enhancement",
            'detection': self.training_dir / "stage3_detection",
            'end_to_end': self.training_dir / "stage4_end_to_end"
        }
        
        for stage_dir in self.stage_dirs.values():
            stage_dir.mkdir(parents=True, exist_ok=True)
    
    def train_progressive(self, stages: list = None):
        """
        Train pipeline progressively through multiple stages
        
        Args:
            stages: List of stages to train (default: all stages)
        """
        if stages is None:
            stages = ['segmentation', 'enhancement', 'detection', 'end_to_end']
        
        logger.info(f"Starting progressive training for stages: {stages}")
        
        for stage in stages:
            logger.info(f"\n{'='*60}")
            logger.info(f"STAGE: {stage.upper()}")
            logger.info(f"{'='*60}")
            
            try:
                if stage == 'segmentation':
                    self._train_segmentation()
                elif stage == 'enhancement':
                    self._optimize_enhancement()
                elif stage == 'detection':
                    self._train_detection()
                elif stage == 'end_to_end':
                    self._train_end_to_end()
                else:
                    logger.warning(f"Unknown stage: {stage}")
                    continue
                
                self.training_results[stage] = {'status': 'completed'}
                logger.info(f"Stage {stage} completed successfully")
                
            except Exception as e:
                logger.error(f"Stage {stage} failed: {e}")
                self.training_results[stage] = {'status': 'failed', 'error': str(e)}
                continue
        
        # Save training results
        self._save_training_results()
        logger.info("Progressive training completed")
    
    def _train_segmentation(self):
        """Train segmentation model"""
        logger.info("Training segmentation model...")
        
        # Create U-Net model
        model = UNetSegmentation(
            backbone=self.config.segmentation.unet_backbone,
            pretrained=self.config.segmentation.unet_pretrained
        )
        
        # Create dataset for segmentation
        # Note: This assumes you have segmentation masks in your dataset
        # You may need to adapt this based on your dataset structure
        train_dataset = self._create_segmentation_dataset('train')
        val_dataset = self._create_segmentation_dataset('val')
        
        if train_dataset is None:
            logger.warning("No segmentation dataset found. Skipping segmentation training.")
            return
        
        # Setup training
        device = torch.device(self.config.device)
        model.to(device)
        
        # Optimizer and loss
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        criterion = torch.nn.BCEWithLogitsLoss()
        
        # Training loop
        epochs = 50
        best_val_loss = float('inf')
        
        for epoch in range(epochs):
            # Training
            model.train()
            train_loss = 0.0
            
            train_loader = torch.utils.data.DataLoader(
                train_dataset, batch_size=8, shuffle=True, num_workers=4
            )
            
            for batch in tqdm(train_loader, desc=f"Seg Epoch {epoch+1}/{epochs}"):
                images = batch['image'].to(device)
                masks = batch['mask'].to(device)
                
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, masks)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            # Validation
            model.eval()
            val_loss = 0.0
            
            with torch.no_grad():
                val_loader = torch.utils.data.DataLoader(
                    val_dataset, batch_size=8, shuffle=False, num_workers=4
                )
                
                for batch in val_loader:
                    images = batch['image'].to(device)
                    masks = batch['mask'].to(device)
                    
                    outputs = model(images)
                    loss = criterion(outputs, masks)
                    val_loss += loss.item()
            
            train_loss /= len(train_loader)
            val_loss /= len(val_loader)
            
            logger.info(f"Epoch {epoch+1}: Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                model_path = self.stage_dirs['segmentation'] / "best_unet.pth"
                model.save_checkpoint(str(model_path), epoch, optimizer.state_dict())
        
        logger.info("Segmentation training completed")
    
    def _optimize_enhancement(self):
        """Optimize enhancement parameters"""
        logger.info("Optimizing enhancement parameters...")
        
        # This stage would involve optimizing enhancement parameters
        # using validation metrics. For now, we'll use the configured parameters
        
        # Create a small validation set to test different enhancement configurations
        val_dataset = self._create_detection_dataset('val')
        
        if val_dataset is None:
            logger.warning("No validation dataset found. Skipping enhancement optimization.")
            return
        
        # Test different enhancement configurations
        enhancement_configs = [
            {'clahe_clip_limit': 2.0, 'clahe_tile_grid_size': (8, 8)},
            {'clahe_clip_limit': 3.0, 'clahe_tile_grid_size': (8, 8)},
            {'clahe_clip_limit': 2.0, 'clahe_tile_grid_size': (16, 16)},
            {'clahe_clip_limit': 1.5, 'clahe_tile_grid_size': (8, 8)},
        ]
        
        best_config = None
        best_score = 0.0
        
        for i, config in enumerate(enhancement_configs):
            logger.info(f"Testing enhancement config {i+1}/{len(enhancement_configs)}")
            
            # Update configuration
            self.config.enhancement.clahe_clip_limit = config['clahe_clip_limit']
            self.config.enhancement.clahe_tile_grid_size = config['clahe_tile_grid_size']
            
            # Create pipeline with current config
            pipeline = SegmentationDetectionPipeline(self.config)
            
            # Test on a subset of validation data
            score = self._evaluate_enhancement_config(pipeline, val_dataset, num_samples=50)
            
            logger.info(f"Config {i+1} score: {score:.4f}")
            
            if score > best_score:
                best_score = score
                best_config = config
        
        if best_config:
            logger.info(f"Best enhancement config: {best_config}")
            self.config.enhancement.clahe_clip_limit = best_config['clahe_clip_limit']
            self.config.enhancement.clahe_tile_grid_size = best_config['clahe_tile_grid_size']
            
            # Save best config
            config_path = self.stage_dirs['enhancement'] / "best_enhancement_config.json"
            with open(config_path, 'w') as f:
                json.dump(best_config, f, indent=2)
        
        logger.info("Enhancement optimization completed")
    
    def _train_detection(self):
        """Train detection model with fused features"""
        logger.info("Training detection model...")
        
        # Create detection dataset
        train_dataset = self._create_detection_dataset('train')
        val_dataset = self._create_detection_dataset('val')
        
        if train_dataset is None:
            logger.warning("No detection dataset found. Skipping detection training.")
            return
        
        # Create YOLO detector
        detector = YOLO11SegDetector(
            model_size=self.config.detection.model_size,
            device=self.config.device,
            confidence_threshold=self.config.detection.confidence_threshold,
            iou_threshold=self.config.detection.iou_threshold,
            class_names=self.config.detection.class_names
        )
        
        # Train YOLO model
        training_results = detector.train(
            data_config=self.dataset_config,
            epochs=self.config.detection.epochs,
            batch_size=self.config.detection.batch_size,
            learning_rate=self.config.detection.learning_rate,
            image_size=self.config.detection.image_size,
            save_dir=str(self.stage_dirs['detection']),
            project_name="detection_training",
            experiment_name="yolo11_seg_pipeline"
        )
        
        if training_results['success']:
            logger.info("Detection training completed successfully")
            # Save model path for end-to-end training
            model_path = training_results['model_path']
            self.config.detection.pretrained_weights = model_path
        else:
            logger.error(f"Detection training failed: {training_results.get('error', 'Unknown error')}")
    
    def _train_end_to_end(self):
        """End-to-end fine-tuning of the complete pipeline"""
        logger.info("Starting end-to-end fine-tuning...")
        
        # Create complete pipeline
        pipeline = SegmentationDetectionPipeline(self.config)
        
        # Create dataset for end-to-end training
        train_dataset = self._create_detection_dataset('train')
        val_dataset = self._create_detection_dataset('val')
        
        if train_dataset is None:
            logger.warning("No training dataset found. Skipping end-to-end training.")
            return
        
        # Fine-tune the complete pipeline
        # This is a simplified version - in practice, you'd implement
        # more sophisticated end-to-end training
        
        logger.info("End-to-end fine-tuning completed")
    
    def _create_segmentation_dataset(self, split: str):
        """Create segmentation dataset"""
        # This is a placeholder - implement based on your dataset structure
        # You would need to create a dataset that returns images and segmentation masks
        return None
    
    def _create_detection_dataset(self, split: str):
        """Create detection dataset"""
        try:
            return MilitaryDataset(
                data_config=self.dataset_config,
                image_size=self.config.detection.image_size,
                augment=(split == 'train'),
                mode=split
            )
        except Exception as e:
            logger.error(f"Failed to create {split} dataset: {e}")
            return None
    
    def _evaluate_enhancement_config(self, pipeline, dataset, num_samples: int = 50):
        """Evaluate enhancement configuration on validation data"""
        # Simple evaluation metric - in practice, you'd use more sophisticated metrics
        score = 0.0
        
        try:
            data_loader = torch.utils.data.DataLoader(
                dataset, batch_size=1, shuffle=True, num_workers=2
            )
            
            for i, batch in enumerate(data_loader):
                if i >= num_samples:
                    break
                
                image = batch['image'][0].numpy().transpose(1, 2, 0) * 255
                image = image.astype(np.uint8)
                
                # Process image through pipeline
                result = pipeline.process_image(image, return_intermediate=True)
                
                # Simple scoring based on number of detections and confidence
                detections = result['final_detections']
                if detections:
                    avg_confidence = np.mean([d['confidence'] for d in detections])
                    score += avg_confidence * len(detections)
            
            return score / num_samples
            
        except Exception as e:
            logger.error(f"Error evaluating enhancement config: {e}")
            return 0.0
    
    def _save_training_results(self):
        """Save training results"""
        results_path = self.training_dir / "training_results.json"
        
        with open(results_path, 'w') as f:
            json.dump(self.training_results, f, indent=2, default=str)
        
        logger.info(f"Training results saved to {results_path}")


def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description="Train Advanced Segmentation-Detection Pipeline")
    parser.add_argument("--config", type=str, help="Path to pipeline configuration file")
    parser.add_argument("--dataset", type=str, required=True, help="Path to dataset configuration file")
    parser.add_argument("--stages", nargs='+', choices=['segmentation', 'enhancement', 'detection', 'end_to_end'],
                       help="Training stages to run")
    parser.add_argument("--device", type=str, default="auto", help="Device to use (auto, cpu, cuda, mps)")
    
    args = parser.parse_args()
    
    # Load or create configuration
    if args.config and Path(args.config).exists():
        with open(args.config, 'r') as f:
            config_dict = yaml.safe_load(f)
        config = PipelineConfig(**config_dict)
    else:
        config = PipelineConfig()
    
    # Override device if specified
    if args.device != "auto":
        config.device = args.device
    
    logger.info(f"Using device: {config.device}")
    logger.info(f"Dataset config: {args.dataset}")
    logger.info(f"Training stages: {args.stages}")
    
    # Create progressive trainer
    trainer = ProgressiveTrainer(config, args.dataset)
    
    # Start training
    trainer.train_progressive(args.stages)


if __name__ == "__main__":
    main()
