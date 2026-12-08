"""
Custom Trainer

Advanced training utilities for YOLOv11-seg with custom loss functions
and training strategies optimized for military object detection.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
import cv2
from typing import Dict, List, Optional, Tuple, Any, Callable
from pathlib import Path
import logging
from tqdm import tqdm
import yaml
import json

logger = logging.getLogger(__name__)


class MilitaryDataset(Dataset):
    """
    Custom dataset class for military object detection with segmentation
    """
    
    def __init__(
        self,
        data_config: str,
        image_size: int = 640,
        augment: bool = True,
        mode: str = "train"
    ):
        """
        Initialize military dataset
        
        Args:
            data_config: Path to dataset configuration file
            image_size: Target image size
            augment: Whether to apply data augmentation
            mode: Dataset mode ('train', 'val', 'test')
        """
        self.image_size = image_size
        self.augment = augment
        self.mode = mode
        
        # Load dataset configuration
        with open(data_config, 'r') as f:
            config = yaml.safe_load(f)
        
        self.data_root = Path(config['path'])
        self.class_names = config['names']
        
        # Get image paths
        if mode == "train":
            img_dir = self.data_root / config['train']
        elif mode == "val":
            img_dir = self.data_root / config['val']
        else:
            img_dir = self.data_root / config['test']
        
        self.image_paths = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
        self.image_paths = [p for p in self.image_paths if p.exists()]
        
        logger.info(f"Loaded {len(self.image_paths)} images for {mode} mode")
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        
        # Load image
        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load labels
        label_path = image_path.with_suffix('.txt')
        if label_path.exists():
            labels = self._load_labels(label_path)
        else:
            labels = np.array([])
        
        # Apply augmentations
        if self.augment and self.mode == "train":
            image, labels = self._augment_image(image, labels)
        
        # Resize image
        image = cv2.resize(image, (self.image_size, self.image_size))
        
        # Normalize image
        image = image.astype(np.float32) / 255.0
        image = torch.from_numpy(image.transpose(2, 0, 1))
        
        # Convert labels to tensor
        if len(labels) > 0:
            # Normalize coordinates to [0, 1]
            labels[:, 1:] = labels[:, 1:] / self.image_size
            labels = torch.from_numpy(labels)
        else:
            labels = torch.empty((0, 5), dtype=torch.float32)
        
        return {
            'image': image,
            'labels': labels,
            'image_path': str(image_path)
        }
    
    def _load_labels(self, label_path: Path) -> np.ndarray:
        """Load YOLO format labels"""
        labels = []
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = int(parts[0])
                    x_center, y_center, width, height = map(float, parts[1:5])
                    labels.append([class_id, x_center, y_center, width, height])
        
        return np.array(labels) if labels else np.array([])
    
    def _augment_image(self, image: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply data augmentation"""
        h, w = image.shape[:2]
        
        # Random horizontal flip
        if np.random.rand() > 0.5:
            image = cv2.flip(image, 1)
            if len(labels) > 0:
                labels[:, 1] = 1 - labels[:, 1]  # Flip x_center
        
        # Random brightness adjustment
        if np.random.rand() > 0.5:
            brightness_factor = np.random.uniform(0.8, 1.2)
            image = np.clip(image * brightness_factor, 0, 255)
        
        # Random contrast adjustment
        if np.random.rand() > 0.5:
            contrast_factor = np.random.uniform(0.8, 1.2)
            image = np.clip((image - 128) * contrast_factor + 128, 0, 255)
        
        # Random hue adjustment (for color images)
        if len(image.shape) == 3 and np.random.rand() > 0.5:
            hsv = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2HSV)
            hue_shift = np.random.randint(-10, 11)
            hsv[:, :, 0] = (hsv[:, :, 0] + hue_shift) % 180
            image = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        
        return image, labels


class CustomLoss(nn.Module):
    """
    Custom loss function for military object detection with segmentation
    """
    
    def __init__(
        self,
        box_loss_weight: float = 1.0,
        cls_loss_weight: float = 1.0,
        seg_loss_weight: float = 1.0,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0
    ):
        """
        Initialize custom loss
        
        Args:
            box_loss_weight: Weight for bounding box loss
            cls_loss_weight: Weight for classification loss
            seg_loss_weight: Weight for segmentation loss
            focal_alpha: Alpha parameter for focal loss
            focal_gamma: Gamma parameter for focal loss
        """
        super().__init__()
        self.box_loss_weight = box_loss_weight
        self.cls_loss_weight = cls_loss_weight
        self.seg_loss_weight = seg_loss_weight
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        
        # Loss functions
        self.box_loss_fn = nn.L1Loss()
        self.cls_loss_fn = self._focal_loss
        self.seg_loss_fn = nn.BCEWithLogitsLoss()
    
    def _focal_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Focal loss for classification"""
        ce_loss = nn.functional.cross_entropy(pred, target, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.focal_alpha * (1 - pt) ** self.focal_gamma * ce_loss
        return focal_loss.mean()
    
    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        Calculate custom loss
        
        Args:
            predictions: Model predictions
            targets: Ground truth targets
            
        Returns:
            Dictionary with loss components
        """
        losses = {}
        
        # Box loss
        if 'boxes' in predictions and 'boxes' in targets:
            box_loss = self.box_loss_fn(predictions['boxes'], targets['boxes'])
            losses['box_loss'] = box_loss * self.box_loss_weight
        
        # Classification loss
        if 'classes' in predictions and 'classes' in targets:
            cls_loss = self.cls_loss_fn(predictions['classes'], targets['classes'])
            losses['cls_loss'] = cls_loss * self.cls_loss_weight
        
        # Segmentation loss
        if 'masks' in predictions and 'masks' in targets:
            seg_loss = self.seg_loss_fn(predictions['masks'], targets['masks'])
            losses['seg_loss'] = seg_loss * self.seg_loss_weight
        
        # Total loss
        total_loss = sum(losses.values())
        losses['total_loss'] = total_loss
        
        return losses


class CustomTrainer:
    """
    Custom trainer for YOLOv11-seg with advanced training strategies
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_dataset: Dataset,
        val_dataset: Optional[Dataset] = None,
        device: str = "auto",
        learning_rate: float = 1e-4,
        batch_size: int = 16,
        num_workers: int = 4,
        save_dir: str = "runs/train",
        experiment_name: str = "custom_training"
    ):
        """
        Initialize custom trainer
        
        Args:
            model: Model to train
            train_dataset: Training dataset
            val_dataset: Validation dataset
            device: Device for training
            learning_rate: Learning rate
            batch_size: Batch size
            num_workers: Number of data loader workers
            save_dir: Directory to save results
            experiment_name: Experiment name
        """
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.save_dir = Path(save_dir)
        self.experiment_name = experiment_name
        
        # Auto-detect device
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        # Move model to device
        self.model.to(self.device)
        
        # Create data loaders
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True
        )
        
        self.val_loader = None
        if val_dataset is not None:
            self.val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True
            )
        
        # Initialize optimizer and scheduler
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=1e-4
        )
        
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=100,
            eta_min=1e-6
        )
        
        # Initialize loss function
        self.loss_fn = CustomLoss()
        
        # Create save directory
        self.save_dir = self.save_dir / self.experiment_name
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.training_history = []
    
    def train(
        self,
        epochs: int = 100,
        save_period: int = 10,
        validate_period: int = 5,
        gradient_clip_val: float = 1.0
    ) -> Dict[str, Any]:
        """
        Train the model
        
        Args:
            epochs: Number of training epochs
            save_period: Period for saving checkpoints
            validate_period: Period for validation
            gradient_clip_val: Gradient clipping value
            
        Returns:
            Dictionary with training results
        """
        logger.info(f"Starting training for {epochs} epochs")
        
        try:
            for epoch in range(epochs):
                self.current_epoch = epoch
                
                # Training phase
                train_metrics = self._train_epoch(gradient_clip_val)
                
                # Validation phase
                val_metrics = {}
                if self.val_loader is not None and epoch % validate_period == 0:
                    val_metrics = self._validate_epoch()
                
                # Update learning rate
                self.scheduler.step()
                
                # Log metrics
                epoch_metrics = {
                    'epoch': epoch,
                    'train': train_metrics,
                    'val': val_metrics,
                    'learning_rate': self.optimizer.param_groups[0]['lr']
                }
                self.training_history.append(epoch_metrics)
                
                # Save checkpoint
                if epoch % save_period == 0:
                    self._save_checkpoint(epoch, epoch_metrics)
                
                # Save best model
                if val_metrics and val_metrics.get('total_loss', float('inf')) < self.best_val_loss:
                    self.best_val_loss = val_metrics['total_loss']
                    self._save_best_model(epoch, epoch_metrics)
                
                # Log progress
                self._log_epoch_progress(epoch_metrics)
            
            # Save final model and history
            self._save_final_results()
            
            return {
                'success': True,
                'training_history': self.training_history,
                'best_val_loss': self.best_val_loss,
                'final_epoch': epochs - 1
            }
            
        except Exception as e:
            logger.error(f"Training failed: {e}")
            return {
                'success': False,
                'error': str(e),
                'current_epoch': self.current_epoch
            }
    
    def _train_epoch(self, gradient_clip_val: float) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        
        total_losses = {}
        num_batches = len(self.train_loader)
        
        progress_bar = tqdm(self.train_loader, desc=f"Training epoch {self.current_epoch}")
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move data to device
            images = batch['image'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            
            try:
                # Get model predictions (this depends on the specific model implementation)
                predictions = self.model(images)
                
                # Prepare targets (this needs to be adapted based on model output format)
                targets = self._prepare_targets(labels, predictions)
                
                # Calculate loss
                losses = self.loss_fn(predictions, targets)
                
                # Backward pass
                losses['total_loss'].backward()
                
                # Gradient clipping
                if gradient_clip_val > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), gradient_clip_val)
                
                self.optimizer.step()
                
                # Accumulate losses
                for key, value in losses.items():
                    if key not in total_losses:
                        total_losses[key] = 0
                    total_losses[key] += value.item()
                
                # Update progress bar
                progress_bar.set_postfix({
                    'loss': f"{losses['total_loss'].item():.4f}",
                    'box': f"{losses.get('box_loss', 0):.4f}",
                    'cls': f"{losses.get('cls_loss', 0):.4f}",
                    'seg': f"{losses.get('seg_loss', 0):.4f}"
                })
                
            except Exception as e:
                logger.error(f"Error in batch {batch_idx}: {e}")
                continue
        
        # Average losses
        for key in total_losses:
            total_losses[key] /= num_batches
        
        return total_losses
    
    def _validate_epoch(self) -> Dict[str, float]:
        """Validate for one epoch"""
        self.model.eval()
        
        total_losses = {}
        num_batches = len(self.val_loader)
        
        with torch.no_grad():
            progress_bar = tqdm(self.val_loader, desc=f"Validation epoch {self.current_epoch}")
            
            for batch_idx, batch in enumerate(progress_bar):
                # Move data to device
                images = batch['image'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                try:
                    # Forward pass
                    predictions = self.model(images)
                    targets = self._prepare_targets(labels, predictions)
                    
                    # Calculate loss
                    losses = self.loss_fn(predictions, targets)
                    
                    # Accumulate losses
                    for key, value in losses.items():
                        if key not in total_losses:
                            total_losses[key] = 0
                        total_losses[key] += value.item()
                    
                    # Update progress bar
                    progress_bar.set_postfix({
                        'val_loss': f"{losses['total_loss'].item():.4f}"
                    })
                    
                except Exception as e:
                    logger.error(f"Error in validation batch {batch_idx}: {e}")
                    continue
        
        # Average losses
        for key in total_losses:
            total_losses[key] /= num_batches
        
        return total_losses
    
    def _prepare_targets(self, labels: torch.Tensor, predictions: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Prepare targets for loss calculation"""
        # This is a placeholder - implementation depends on specific model output format
        # You would need to adapt this based on your actual model architecture
        
        targets = {}
        
        # For now, just return empty targets
        # In practice, you would convert YOLO format labels to the format expected by your model
        
        return targets
    
    def _save_checkpoint(self, epoch: int, metrics: Dict[str, Any]):
        """Save training checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'metrics': metrics,
            'training_history': self.training_history
        }
        
        checkpoint_path = self.save_dir / f'checkpoint_epoch_{epoch}.pth'
        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Saved checkpoint: {checkpoint_path}")
    
    def _save_best_model(self, epoch: int, metrics: Dict[str, Any]):
        """Save best model"""
        best_model_path = self.save_dir / 'best_model.pth'
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'metrics': metrics
        }, best_model_path)
        logger.info(f"Saved best model: {best_model_path}")
    
    def _save_final_results(self):
        """Save final training results"""
        # Save training history
        history_path = self.save_dir / 'training_history.json'
        with open(history_path, 'w') as f:
            json.dump(self.training_history, f, indent=2)
        
        # Save final model
        final_model_path = self.save_dir / 'final_model.pth'
        torch.save({
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'training_history': self.training_history
        }, final_model_path)
        
        logger.info(f"Saved final results to {self.save_dir}")
    
    def _log_epoch_progress(self, metrics: Dict[str, Any]):
        """Log epoch progress"""
        train_metrics = metrics['train']
        val_metrics = metrics.get('val', {})
        
        log_msg = f"Epoch {metrics['epoch']}: "
        log_msg += f"Train Loss: {train_metrics.get('total_loss', 0):.4f}"
        
        if val_metrics:
            log_msg += f", Val Loss: {val_metrics.get('total_loss', 0):.4f}"
        
        log_msg += f", LR: {metrics['learning_rate']:.6f}"
        
        logger.info(log_msg)
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load training checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        self.training_history = checkpoint.get('training_history', [])
        
        logger.info(f"Loaded checkpoint from epoch {self.current_epoch}")


def create_custom_trainer(
    model: nn.Module,
    train_dataset: Dataset,
    val_dataset: Optional[Dataset] = None,
    device: str = "auto",
    learning_rate: float = 1e-4,
    batch_size: int = 16,
    num_workers: int = 4,
    save_dir: str = "runs/train",
    experiment_name: str = "custom_training"
) -> CustomTrainer:
    """
    Factory function to create custom trainer
    
    Args:
        model: Model to train
        train_dataset: Training dataset
        val_dataset: Validation dataset
        device: Device for training
        learning_rate: Learning rate
        batch_size: Batch size
        num_workers: Number of workers
        save_dir: Save directory
        experiment_name: Experiment name
        
    Returns:
        CustomTrainer instance
    """
    return CustomTrainer(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        device=device,
        learning_rate=learning_rate,
        batch_size=batch_size,
        num_workers=num_workers,
        save_dir=save_dir,
        experiment_name=experiment_name
    )
