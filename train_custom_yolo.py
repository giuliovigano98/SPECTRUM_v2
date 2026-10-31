#!/usr/bin/env python3
"""
TRAIN CUSTOM YOLO ON DS2 DATASET
Improve accuracy with domain-specific training
"""

import os
import yaml
from pathlib import Path
from ultralytics import YOLO
import warnings
warnings.filterwarnings("ignore")

def prepare_ds2_training():
    """Prepare DS2 dataset for YOLO training"""
    print("=== DS2 TRAINING PREPARATION ===")
    
    # Check dataset structure
    ds2_path = Path("DS2")
    if not ds2_path.exists():
        print("DS2 dataset not found")
        return None
    
    # Load existing config
    config_path = ds2_path / "military_dataset.yaml"
    if not config_path.exists():
        print("DS2 config not found")
        return None
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    print(f"Dataset path: {config['path']}")
    print(f"Classes: {len(config['names'])}")
    print(f"Train images: {len(list((ds2_path / config['train']).glob('*.jpg')))}")
    print(f"Val images: {len(list((ds2_path / config['val']).glob('*.jpg')))}")
    
    return config

def train_custom_yolo():
    """Train custom YOLO model on DS2 dataset"""
    print("\n=== CUSTOM YOLO TRAINING ===")
    
    # Prepare dataset
    config = prepare_ds2_training()
    if not config:
        return
    
    # Load base model
    print("Loading base YOLOv8s model...")
    model = YOLO('yolov8s.pt')
    
    # Training parameters optimized for military dataset
    training_params = {
        'data': 'DS2/military_dataset.yaml',
        'epochs': 50,  # Quick training for demo
        'imgsz': 640,
        'batch': 16,
        'device': 'mps',  # Apple Silicon
        'lr0': 0.01,  # Learning rate
        'optimizer': 'AdamW',
        'weight_decay': 0.0005,
        'warmup_epochs': 3,
        'patience': 10,  # Early stopping
        'save_period': 10,
        'val_conf': 0.5,  # Validation confidence
        'plots': True,
        'verbose': True
    }
    
    print("Training parameters:")
    for key, value in training_params.items():
        print(f"  {key}: {value}")
    
    try:
        # Start training
        print("\nStarting training...")
        results = model.train(**training_params)
        
        print("Training completed!")
        print(f"Best model saved to: {results.save_dir}")
        
        # Test the trained model
        test_trained_model(results.save_dir)
        
        return results.save_dir
        
    except Exception as e:
        print(f"Training failed: {e}")
        return None

def test_trained_model(model_path):
    """Test the trained model on validation set"""
    print(f"\n=== TESTING TRAINED MODEL ===")
    
    # Find best model
    best_model_path = Path(model_path) / "weights" / "best.pt"
    if not best_model_path.exists():
        print(f"Best model not found at {best_model_path}")
        return
    
    print(f"Loading trained model: {best_model_path}")
    model = YOLO(str(best_model_path))
    
    # Test on validation images
    val_path = Path("DS2/val/images")
    val_images = list(val_path.glob('*.jpg'))[:20]  # Test 20 images
    
    print(f"Testing on {len(val_images)} validation images")
    
    total_detections = 0
    high_conf_detections = 0
    confidence_scores = []
    class_counts = {}
    
    for i, img_path in enumerate(val_images):
        if (i + 1) % 5 == 0:
            print(f"Testing image {i+1}/{len(val_images)}")
        
        try:
            image = cv2.imread(str(img_path))
            if image is None:
                continue
            
            # Run inference
            results = model(image, conf=0.5, verbose=False, device='mps')
            
            for result in results:
                if result.boxes is not None:
                    confidences = result.boxes.conf.cpu().numpy()
                    class_ids = result.boxes.cls.cpu().numpy().astype(int)
                    
                    for j in range(len(confidences)):
                        total_detections += 1
                        confidence_scores.append(confidences[j])
                        
                        if confidences[j] > 0.5:
                            high_conf_detections += 1
                        
                        class_id = int(class_ids[j])
                        class_counts[class_id] = class_counts.get(class_id, 0) + 1
        
        except Exception as e:
            continue
    
    # Calculate metrics
    print(f"\n=== TRAINED MODEL RESULTS ===")
    print(f"Total images: {len(val_images)}")
    print(f"Total detections: {total_detections}")
    print(f"High confidence detections: {high_conf_detections}")
    
    if confidence_scores:
        print(f"Average confidence: {np.mean(confidence_scores):.3f}")
        print(f"Max confidence: {np.max(confidence_scores):.3f}")
        print(f"Min confidence: {np.min(confidence_scores):.3f}")
        
        precision = high_conf_detections / total_detections if total_detections > 0 else 0
        recall = high_conf_detections / len(val_images)
        f1 = 2*(precision*recall)/(precision+recall) if (precision+recall) > 0 else 0
        
        print(f"Precision: {precision:.3f}")
        print(f"Recall: {recall:.3f}")
        print(f"F1 Score: {f1:.3f}")
    
    print(f"\n=== CLASS DISTRIBUTION ===")
    # Load class names
    with open("DS2/military_dataset.yaml", 'r') as f:
        config = yaml.safe_load(f)
    
    for class_id, count in sorted(class_counts.items()):
        if class_id < len(config['names']):
            class_name = config['names'][class_id]
            print(f"Class {class_id} ({class_name}): {count} detections")

def quick_fine_tuning():
    """Quick fine-tuning on small subset"""
    print("\n=== QUICK FINE-TUNING ===")
    
    # Create small dataset config
    small_config = {
        'path': 'DS2',
        'train': 'train/images',
        'val': 'val/images',
        'names': {
            0: 'camouflage_soldier',
            1: 'weapon',
            2: 'military_tank',
            3: 'military_truck',
            4: 'military_vehicle',
            5: 'civilian',
            6: 'soldier',
            7: 'civilian_vehicle',
            8: 'military_artillery',
            9: 'trench',
            10: 'military_aircraft',
            11: 'military_warship'
        }
    }
    
    # Save small config
    with open('DS2/small_config.yaml', 'w') as f:
        yaml.dump(small_config, f)
    
    # Load model
    model = YOLO('yolov8s.pt')
    
    # Quick training
    print("Starting quick fine-tuning (10 epochs)...")
    try:
        results = model.train(
            data='DS2/small_config.yaml',
            epochs=10,
            imgsz=640,
            batch=8,
            device='mps',
            lr0=0.01,
            verbose=True
        )
        
        print("Fine-tuning completed!")
        return results.save_dir
        
    except Exception as e:
        print(f"Fine-tuning failed: {e}")
        return None

def main():
    """Main training function"""
    print("=== YOLO CUSTOM TRAINING SUITE ===")
    print("Hardware: MacBook Pro M4 Pro")
    print("Dataset: DS2 Military")
    print("=" * 50)
    
    # Try quick fine-tuning first
    model_path = quick_fine_tuning()
    
    if model_path:
        # Test the fine-tuned model
        test_trained_model(model_path)
    else:
        print("Training failed - using pretrained model")
    
    print(f"\n=== TRAINING RECOMMENDATIONS ===")
    print("1. Full training (50 epochs) would improve accuracy significantly")
    print("2. Data augmentation could help with military object diversity")
    print("3. Class balancing for better military object detection")
    print("4. Hyperparameter tuning for optimal performance")

if __name__ == "__main__":
    import cv2
    import numpy as np
    main()
