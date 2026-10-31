"""
U-Net Segmentation Model

Implementation of U-Net architecture for binary segmentation
with pre-trained backbones and military-specific optimizations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from typing import Dict, List, Optional, Tuple
import numpy as np
import cv2
from pathlib import Path


class DoubleConv(nn.Module):
    """Double convolution block used in U-Net"""
    
    def __init__(self, in_channels: int, out_channels: int, mid_channels: Optional[int] = None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
            
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """Downscaling with maxpool then double conv"""
    
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upscaling then double conv"""
    
    def __init__(self, in_channels: int, out_channels: int, bilinear: bool = True):
        super().__init__()
        
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        
        # Handle input size differences
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    """Final output convolution"""
    
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class UNetBackbone(nn.Module):
    """Pre-trained backbone encoder for U-Net"""
    
    def __init__(self, backbone_name: str = 'resnet34', pretrained: bool = True):
        super().__init__()
        
        self.backbone_name = backbone_name
        self.pretrained = pretrained
        
        # Load pre-trained backbone
        if backbone_name.startswith('resnet'):
            backbone = getattr(models, backbone_name)(pretrained=pretrained)
            self.encoder_layers = nn.ModuleList([
                nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu),
                nn.Sequential(backbone.maxpool, backbone.layer1),
                backbone.layer2,
                backbone.layer3,
                backbone.layer4
            ])
            self.out_channels = [64, 64, 128, 256, 512]
            
        elif backbone_name.startswith('efficientnet'):
            backbone = getattr(models, backbone_name)(pretrained=pretrained)
            # EfficientNet specific implementation
            self.encoder_layers = nn.ModuleList([
                backbone.features[:2],
                backbone.features[2:3],
                backbone.features[3:5],
                backbone.features[5:7],
                backbone.features[7:]
            ])
            self.out_channels = [40, 80, 112, 192, 1280]
            
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")
    
    def forward(self, x):
        features = []
        for layer in self.encoder_layers:
            x = layer(x)
            features.append(x)
        return features


class UNetSegmentation(nn.Module):
    """
    U-Net segmentation model with pre-trained backbone
    Optimized for military object detection and camouflage scenarios
    """
    
    def __init__(
        self,
        backbone: str = 'resnet34',
        pretrained: bool = True,
        bilinear: bool = True,
        num_classes: int = 1,  # Binary segmentation
        dropout_rate: float = 0.1
    ):
        super().__init__()
        
        self.backbone_name = backbone
        self.num_classes = num_classes
        
        # Encoder
        self.encoder = UNetBackbone(backbone, pretrained)
        
        # Decoder
        factor = 2 if bilinear else 1
        
        self.up1 = Up(self.encoder.out_channels[4], self.encoder.out_channels[3] // factor, bilinear)
        self.up2 = Up(self.encoder.out_channels[3], self.encoder.out_channels[2] // factor, bilinear)
        self.up3 = Up(self.encoder.out_channels[2], self.encoder.out_channels[1] // factor, bilinear)
        self.up4 = Up(self.encoder.out_channels[1], self.encoder.out_channels[0] // factor, bilinear)
        
        # Output
        self.outc = OutConv(self.encoder.out_channels[0], num_classes)
        
        # Dropout for regularization
        self.dropout = nn.Dropout2d(dropout_rate)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights for decoder layers"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d) and not hasattr(m, 'weight_loaded'):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # Encoder
        features = self.encoder(x)
        
        # Decoder with skip connections
        x = self.up1(features[4], features[3])
        x = self.dropout(x)
        x = self.up2(x, features[2])
        x = self.dropout(x)
        x = self.up3(x, features[1])
        x = self.dropout(x)
        x = self.up4(x, features[0])
        
        # Final output
        logits = self.outc(x)
        
        return logits
    
    def predict(self, x: torch.Tensor, apply_sigmoid: bool = True) -> torch.Tensor:
        """
        Predict segmentation mask
        
        Args:
            x: Input tensor [B, C, H, W]
            apply_sigmoid: Whether to apply sigmoid activation
            
        Returns:
            Segmentation mask [B, C, H, W]
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            if apply_sigmoid:
                return torch.sigmoid(logits)
            return logits
    
    def get_feature_maps(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Get intermediate feature maps for analysis
        
        Args:
            x: Input tensor [B, C, H, W]
            
        Returns:
            List of feature maps from encoder
        """
        return self.encoder(x)
    
    def load_pretrained(self, checkpoint_path: str, strict: bool = False) -> None:
        """
        Load pre-trained weights
        
        Args:
            checkpoint_path: Path to checkpoint file
            strict: Whether to strictly enforce that the keys match
        """
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
        
        # Remove module prefix if present (DataParallel)
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        
        self.load_state_dict(state_dict, strict=strict)
        print(f"Loaded pre-trained weights from {checkpoint_path}")
    
    def save_checkpoint(self, save_path: str, epoch: int = 0, optimizer_state: Optional[Dict] = None):
        """
        Save model checkpoint
        
        Args:
            save_path: Path to save checkpoint
            epoch: Current epoch number
            optimizer_state: Optimizer state dict
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.state_dict(),
            'backbone': self.backbone_name,
            'num_classes': self.num_classes
        }
        
        if optimizer_state is not None:
            checkpoint['optimizer_state_dict'] = optimizer_state
        
        torch.save(checkpoint, save_path)
        print(f"Saved checkpoint to {save_path}")


class UNetSegmentationInference:
    """
    Inference wrapper for U-Net segmentation model
    Handles preprocessing, inference, and post-processing
    """
    
    def __init__(
        self,
        model: UNetSegmentation,
        device: str = 'cpu',
        confidence_threshold: float = 0.5,
        mask_threshold: float = 0.5
    ):
        self.model = model.to(device)
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.mask_threshold = mask_threshold
        
        self.model.eval()
    
    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        """
        Preprocess input image
        
        Args:
            image: Input image [H, W, C] in BGR format
            
        Returns:
            Preprocessed tensor [1, C, H, W]
        """
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if len(image.shape) == 3 else image
        
        # Normalize to [0, 1]
        image_normalized = image_rgb.astype(np.float32) / 255.0
        
        # Convert to tensor
        tensor = torch.from_numpy(image_normalized.transpose(2, 0, 1)).unsqueeze(0)
        
        return tensor.to(self.device)
    
    def postprocess(self, mask_pred: torch.Tensor, original_shape: Tuple[int, int]) -> np.ndarray:
        """
        Postprocess predicted mask
        
        Args:
            mask_pred: Predicted mask tensor [1, 1, H, W]
            original_shape: Original image shape (H, W)
            
        Returns:
            Binary mask [H, W]
        """
        # Convert to numpy
        mask = mask_pred.squeeze().cpu().numpy()
        
        # Resize to original shape
        if mask.shape != original_shape:
            mask = cv2.resize(mask, (original_shape[1], original_shape[0]))
        
        # Apply threshold
        binary_mask = (mask > self.mask_threshold).astype(np.uint8) * 255
        
        return binary_mask
    
    def predict(self, image: np.ndarray) -> np.ndarray:
        """
        Predict segmentation mask for input image
        
        Args:
            image: Input image [H, W, C] in BGR format
            
        Returns:
            Binary mask [H, W]
        """
        original_shape = image.shape[:2]
        
        # Preprocess
        input_tensor = self.preprocess(image)
        
        # Inference
        with torch.no_grad():
            mask_pred = self.model.predict(input_tensor)
        
        # Postprocess
        binary_mask = self.postprocess(mask_pred, original_shape)
        
        return binary_mask
    
    def batch_predict(self, images: List[np.ndarray]) -> List[np.ndarray]:
        """
        Predict segmentation masks for batch of images
        
        Args:
            images: List of input images [H, W, C] in BGR format
            
        Returns:
            List of binary masks [H, W]
        """
        batch_size = len(images)
        original_shapes = [img.shape[:2] for img in images]
        
        # Preprocess batch
        batch_tensors = []
        for image in images:
            tensor = self.preprocess(image)
            batch_tensors.append(tensor)
        
        batch_tensor = torch.cat(batch_tensors, dim=0)
        
        # Batch inference
        with torch.no_grad():
            mask_preds = self.model.predict(batch_tensor)
        
        # Postprocess batch
        binary_masks = []
        for i, mask_pred in enumerate(mask_preds):
            binary_mask = self.postprocess(mask_pred.unsqueeze(0), original_shapes[i])
            binary_masks.append(binary_mask)
        
        return binary_masks


def create_unet_model(
    backbone: str = 'resnet34',
    pretrained: bool = True,
    checkpoint_path: Optional[str] = None,
    device: str = 'cpu'
) -> UNetSegmentationInference:
    """
    Factory function to create U-Net segmentation model
    
    Args:
        backbone: Backbone architecture name
        pretrained: Whether to use pre-trained backbone
        checkpoint_path: Path to model checkpoint
        device: Device to run inference on
        
    Returns:
        UNetSegmentationInference instance
    """
    model = UNetSegmentation(backbone=backbone, pretrained=pretrained)
    
    if checkpoint_path and Path(checkpoint_path).exists():
        model.load_pretrained(checkpoint_path)
    
    inference_wrapper = UNetSegmentationInference(model, device=device)
    
    return inference_wrapper
