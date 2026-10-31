"""
Tensor Builder

Advanced tensor building module for creating optimized tensors
for YOLO detection from multiple feature representations.
"""

import torch
import torch.nn as nn
import numpy as np
import cv2
from typing import List, Dict, Optional, Tuple, Any, Union
import logging

logger = logging.getLogger(__name__)


class TensorBuilder:
    """
    Advanced tensor builder for creating optimized input tensors
    for YOLO detection from multiple feature representations
    """
    
    def __init__(
        self,
        target_size: Tuple[int, int] = (640, 640),
        normalize_mean: Optional[List[float]] = None,
        normalize_std: Optional[List[float]] = None,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32
    ):
        """
        Initialize tensor builder
        
        Args:
            target_size: Target size for tensors (height, width)
            normalize_mean: Mean values for normalization
            normalize_std: Standard deviation values for normalization
            device: Device for tensor operations
            dtype: Data type for tensors
        """
        self.target_size = target_size
        self.device = device
        self.dtype = dtype
        
        # Default normalization values (ImageNet)
        if normalize_mean is None:
            self.normalize_mean = [0.485, 0.456, 0.406]
        else:
            self.normalize_mean = normalize_mean
        
        if normalize_std is None:
            self.normalize_std = [0.229, 0.224, 0.225]
        else:
            self.normalize_std = normalize_std
        
        # Convert to tensors
        self.normalize_mean_tensor = torch.tensor(self.normalize_mean, device=device, dtype=dtype).view(1, 3, 1, 1)
        self.normalize_std_tensor = torch.tensor(self.normalize_std, device=device, dtype=dtype).view(1, 3, 1, 1)
    
    def build_detection_tensor(
        self,
        stacked_features: np.ndarray,
        apply_normalization: bool = True
    ) -> torch.Tensor:
        """
        Build detection tensor from stacked features
        
        Args:
            stacked_features: Stacked features [H, W, C]
            apply_normalization: Whether to apply normalization
            
        Returns:
            Detection tensor [1, C, H, W]
        """
        # Ensure correct format
        if len(stacked_features.shape) == 2:
            # Single channel, convert to 3-channel
            stacked_features = np.stack([stacked_features] * 3, axis=2)
        
        # Resize to target size
        if stacked_features.shape[:2] != self.target_size:
            stacked_features = cv2.resize(
                stacked_features, 
                (self.target_size[1], self.target_size[0]),
                interpolation=cv2.INTER_LINEAR
            )
        
        # Convert to tensor
        if stacked_features.shape[2] == 3:
            # RGB format, convert to CHW
            tensor = torch.from_numpy(stacked_features.transpose(2, 0, 1)).unsqueeze(0)
        else:
            # Multi-channel, keep as is
            tensor = torch.from_numpy(stacked_features.transpose(2, 0, 1)).unsqueeze(0)
        
        # Convert to target dtype and device
        tensor = tensor.to(device=self.device, dtype=self.dtype)
        
        # Normalize if requested (only for RGB channels)
        if apply_normalization and tensor.shape[1] >= 3:
            rgb_channels = tensor[:, :3, :, :]
            rgb_normalized = (rgb_channels - self.normalize_mean_tensor) / self.normalize_std_tensor
            tensor[:, :3, :, :] = rgb_normalized
        
        return tensor
    
    def build_batch_tensor(
        self,
        batch_features: List[np.ndarray],
        apply_normalization: bool = True
    ) -> torch.Tensor:
        """
        Build batch tensor from list of stacked features
        
        Args:
            batch_features: List of stacked features [H, W, C]
            apply_normalization: Whether to apply normalization
            
        Returns:
            Batch tensor [B, C, H, W]
        """
        batch_tensors = []
        
        for features in batch_features:
            tensor = self.build_detection_tensor(features, apply_normalization)
            batch_tensors.append(tensor.squeeze(0))
        
        # Stack batch
        batch_tensor = torch.stack(batch_tensors, dim=0)
        
        return batch_tensor
    
    def build_dual_branch_tensor(
        self,
        original_image: np.ndarray,
        enhanced_features: np.ndarray,
        apply_normalization: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Build dual-branch tensors for advanced detection
        
        Args:
            original_image: Original RGB image [H, W, 3]
            enhanced_features: Enhanced features [H, W, C]
            apply_normalization: Whether to apply normalization
            
        Returns:
            Dictionary with branch tensors
        """
        # Branch A: Original image
        original_tensor = self.build_detection_tensor(original_image, apply_normalization)
        
        # Branch B: Enhanced features
        enhanced_tensor = self.build_detection_tensor(enhanced_features, apply_normalization=False)
        
        return {
            'branch_a': original_tensor,
            'branch_b': enhanced_tensor,
            'combined': torch.cat([original_tensor, enhanced_tensor], dim=1)
        }
    
    def build_multi_scale_tensor(
        self,
        features: np.ndarray,
        scales: List[float] = None,
        apply_normalization: bool = True
    ) -> torch.Tensor:
        """
        Build multi-scale tensor for pyramid detection
        
        Args:
            features: Input features [H, W, C]
            scales: List of scale factors
            apply_normalization: Whether to apply normalization
            
        Returns:
            Multi-scale tensor [1, C*len(scales), H, W]
        """
        if scales is None:
            scales = [0.5, 1.0, 2.0]
        
        scale_tensors = []
        
        for scale in scales:
            if scale == 1.0:
                scaled_features = features
            else:
                h, w = features.shape[:2]
                new_h, new_w = int(h * scale), int(w * scale)
                
                if scale < 1.0:
                    scaled_features = cv2.resize(
                        features, (new_w, new_h), interpolation=cv2.INTER_AREA
                    )
                else:
                    scaled_features = cv2.resize(
                        features, (new_w, new_h), interpolation=cv2.INTER_CUBIC
                    )
            
            # Resize to target size
            if scaled_features.shape[:2] != self.target_size:
                scaled_features = cv2.resize(
                    scaled_features,
                    (self.target_size[1], self.target_size[0]),
                    interpolation=cv2.INTER_LINEAR
                )
            
            # Convert to tensor
            tensor = self.build_detection_tensor(scaled_features, apply_normalization=False)
            scale_tensors.append(tensor.squeeze(0))
        
        # Concatenate scales
        multi_scale_tensor = torch.cat(scale_tensors, dim=0).unsqueeze(0)
        
        return multi_scale_tensor
    
    def build_attention_tensor(
        self,
        features: np.ndarray,
        attention_map: Optional[np.ndarray] = None,
        apply_normalization: bool = True
    ) -> torch.Tensor:
        """
        Build tensor with attention map
        
        Args:
            features: Input features [H, W, C]
            attention_map: Attention map [H, W] (optional)
            apply_normalization: Whether to apply normalization
            
        Returns:
            Tensor with attention [1, C+1, H, W]
        """
        # Build base tensor
        base_tensor = self.build_detection_tensor(features, apply_normalization=False)
        
        if attention_map is not None:
            # Resize attention map to target size
            if attention_map.shape[:2] != self.target_size:
                attention_map = cv2.resize(
                    attention_map,
                    (self.target_size[1], self.target_size[0]),
                    interpolation=cv2.INTER_LINEAR
                )
            
            # Convert to tensor
            attention_tensor = torch.from_numpy(attention_map).unsqueeze(0).unsqueeze(0)
            attention_tensor = attention_tensor.to(device=self.device, dtype=self.dtype)
            
            # Concatenate with base tensor
            attention_tensor = torch.cat([base_tensor, attention_tensor], dim=1)
        else:
            attention_tensor = base_tensor
        
        return attention_tensor
    
    def build_temporal_tensor(
        self,
        frame_sequence: List[np.ndarray],
        apply_normalization: bool = True
    ) -> torch.Tensor:
        """
        Build temporal tensor for video processing
        
        Args:
            frame_sequence: List of consecutive frames
            apply_normalization: Whether to apply normalization
            
        Returns:
            Temporal tensor [1, C*T, H, W]
        """
        frame_tensors = []
        
        for frame in frame_sequence:
            tensor = self.build_detection_tensor(frame, apply_normalization=False)
            frame_tensors.append(tensor.squeeze(0))
        
        # Stack temporal dimension
        temporal_tensor = torch.cat(frame_tensors, dim=0).unsqueeze(0)
        
        return temporal_tensor
    
    def apply_data_augmentation(
        self,
        tensor: torch.Tensor,
        augment_type: str = "horizontal_flip"
    ) -> torch.Tensor:
        """
        Apply data augmentation to tensor
        
        Args:
            tensor: Input tensor [1, C, H, W]
            augment_type: Type of augmentation
            
        Returns:
            Augmented tensor
        """
        if augment_type == "horizontal_flip":
            augmented = torch.flip(tensor, dims=[3])
        elif augment_type == "vertical_flip":
            augmented = torch.flip(tensor, dims=[2])
        elif augment_type == "rotate_90":
            augmented = torch.rot90(tensor, k=1, dims=[2, 3])
        elif augment_type == "rotate_180":
            augmented = torch.rot90(tensor, k=2, dims=[2, 3])
        elif augment_type == "rotate_270":
            augmented = torch.rot90(tensor, k=3, dims=[2, 3])
        elif augment_type == "brightness_adjust":
            # Random brightness adjustment
            brightness_factor = 1.0 + (torch.rand(1).item() - 0.5) * 0.4
            augmented = tensor * brightness_factor
            augmented = torch.clamp(augmented, 0, 1)
        elif augment_type == "contrast_adjust":
            # Random contrast adjustment
            contrast_factor = 1.0 + (torch.rand(1).item() - 0.5) * 0.4
            mean = tensor.mean()
            augmented = (tensor - mean) * contrast_factor + mean
            augmented = torch.clamp(augmented, 0, 1)
        else:
            augmented = tensor
        
        return augmented
    
    def create_batch_with_padding(
        self,
        batch_features: List[np.ndarray],
        max_batch_size: int = 32,
        apply_normalization: bool = True
    ) -> Tuple[torch.Tensor, int]:
        """
        Create batch with padding if necessary
        
        Args:
            batch_features: List of feature arrays
            max_batch_size: Maximum batch size
            apply_normalization: Whether to apply normalization
            
        Returns:
            Tuple of (batch_tensor, actual_batch_size)
        """
        actual_batch_size = min(len(batch_features), max_batch_size)
        
        if actual_batch_size == 0:
            return torch.empty(0, device=self.device, dtype=self.dtype), 0
        
        # Take subset if needed
        subset = batch_features[:actual_batch_size]
        
        # Build batch tensor
        batch_tensor = self.build_batch_tensor(subset, apply_normalization)
        
        return batch_tensor, actual_batch_size
    
    def tensor_to_image(
        self,
        tensor: torch.Tensor,
        denormalize: bool = True
    ) -> np.ndarray:
        """
        Convert tensor back to image format
        
        Args:
            tensor: Input tensor [1, C, H, W]
            denormalize: Whether to denormalize RGB channels
            
        Returns:
            Image array [H, W, C]
        """
        # Remove batch dimension
        tensor = tensor.squeeze(0)
        
        # Denormalize if requested
        if denormalize and tensor.shape[0] >= 3:
            rgb_channels = tensor[:3, :, :]
            rgb_denormalized = rgb_channels * self.normalize_std_tensor.squeeze() + self.normalize_mean_tensor.squeeze()
            tensor[:3, :, :] = rgb_denormalized
        
        # Convert to numpy
        numpy_array = tensor.cpu().numpy()
        
        # Transpose to HWC format
        if len(numpy_array.shape) == 3:
            numpy_array = numpy_array.transpose(1, 2, 0)
        
        # Clip and convert to uint8
        numpy_array = np.clip(numpy_array * 255, 0, 255).astype(np.uint8)
        
        return numpy_array
    
    def validate_tensor(
        self,
        tensor: torch.Tensor,
        expected_channels: Optional[int] = None
    ) -> bool:
        """
        Validate tensor format and dimensions
        
        Args:
            tensor: Input tensor
            expected_channels: Expected number of channels
            
        Returns:
            True if valid, False otherwise
        """
        try:
            # Check dimensions
            if len(tensor.shape) != 4:
                logger.error(f"Tensor should have 4 dimensions, got {len(tensor.shape)}")
                return False
            
            # Check batch size
            if tensor.shape[0] != 1:
                logger.error(f"Batch size should be 1, got {tensor.shape[0]}")
                return False
            
            # Check spatial dimensions
            if tensor.shape[2] != self.target_size[0] or tensor.shape[3] != self.target_size[1]:
                logger.error(f"Spatial dimensions should be {self.target_size}, got {(tensor.shape[2], tensor.shape[3])}")
                return False
            
            # Check channels
            if expected_channels is not None and tensor.shape[1] != expected_channels:
                logger.error(f"Expected {expected_channels} channels, got {tensor.shape[1]}")
                return False
            
            # Check for NaN or Inf values
            if torch.isnan(tensor).any():
                logger.error("Tensor contains NaN values")
                return False
            
            if torch.isinf(tensor).any():
                logger.error("Tensor contains Inf values")
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"Error validating tensor: {e}")
            return False
    
    def get_tensor_info(self, tensor: torch.Tensor) -> Dict[str, Any]:
        """
        Get information about tensor
        
        Args:
            tensor: Input tensor
            
        Returns:
            Dictionary with tensor information
        """
        return {
            'shape': tuple(tensor.shape),
            'dtype': str(tensor.dtype),
            'device': str(tensor.device),
            'min_value': tensor.min().item(),
            'max_value': tensor.max().item(),
            'mean_value': tensor.mean().item(),
            'std_value': tensor.std().item(),
            'has_nan': torch.isnan(tensor).any().item(),
            'has_inf': torch.isinf(tensor).any().item(),
            'memory_usage': tensor.numel() * tensor.element_size() / (1024 * 1024)  # MB
        }
    
    def get_info(self) -> Dict[str, Any]:
        """
        Get information about tensor builder configuration
        
        Returns:
            Dictionary with configuration info
        """
        return {
            'target_size': self.target_size,
            'normalize_mean': self.normalize_mean,
            'normalize_std': self.normalize_std,
            'device': self.device,
            'dtype': str(self.dtype)
        }


def create_tensor_builder(
    target_size: Tuple[int, int] = (640, 640),
    normalize_mean: Optional[List[float]] = None,
    normalize_std: Optional[List[float]] = None,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32
) -> TensorBuilder:
    """
    Factory function to create tensor builder
    
    Args:
        target_size: Target size for tensors
        normalize_mean: Mean values for normalization
        normalize_std: Standard deviation values for normalization
        device: Device for tensor operations
        dtype: Data type for tensors
        
    Returns:
        TensorBuilder instance
    """
    return TensorBuilder(
        target_size=target_size,
        normalize_mean=normalize_mean,
        normalize_std=normalize_std,
        device=device,
        dtype=dtype
    )
