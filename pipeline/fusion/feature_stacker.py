"""
Feature Stacker

Advanced feature stacking module for combining multiple image representations
including RGB, enhanced RGB, edge maps, masks, and gradient information.
"""

import torch
import torch.nn as nn
import numpy as np
import cv2
from typing import List, Dict, Optional, Tuple, Any
import logging

logger = logging.getLogger(__name__)


class FeatureStacker:
    """
    Advanced feature stacking for combining multiple image representations
    into unified tensors for object detection
    """
    
    def __init__(
        self,
        use_original_rgb: bool = True,
        use_enhanced_rgb: bool = True,
        use_edge_map: bool = True,
        use_mask: bool = True,
        use_gradient: bool = True,
        normalize_features: bool = True,
        feature_range: Tuple[float, float] = (0.0, 1.0),
        fusion_method: str = "concatenate"
    ):
        """
        Initialize feature stacker
        
        Args:
            use_original_rgb: Include original RGB channels
            use_enhanced_rgb: Include enhanced RGB channels
            use_edge_map: Include edge map channel
            use_mask: Include segmentation mask channel
            use_gradient: Include gradient magnitude channel
            normalize_features: Normalize features to specified range
            feature_range: Target range for normalization (min, max)
            fusion_method: Method for combining features ("concatenate", "add", "attention")
        """
        self.use_original_rgb = use_original_rgb
        self.use_enhanced_rgb = use_enhanced_rgb
        self.use_edge_map = use_edge_map
        self.use_mask = use_mask
        self.use_gradient = use_gradient
        self.normalize_features = normalize_features
        self.feature_range = feature_range
        self.fusion_method = fusion_method.lower()
        
        # Calculate expected number of channels
        self.calculate_output_channels()
        
        # Validate fusion method
        valid_methods = ["concatenate", "add", "attention"]
        if self.fusion_method not in valid_methods:
            raise ValueError(f"Invalid fusion method: {fusion_method}. Must be one of {valid_methods}")
        
        # Initialize attention mechanism if needed
        if self.fusion_method == "attention":
            self._init_attention_mechanism()
    
    def calculate_output_channels(self):
        """Calculate the expected number of output channels"""
        self.output_channels = 0
        
        if self.use_original_rgb:
            self.output_channels += 3
        if self.use_enhanced_rgb:
            self.output_channels += 3
        if self.use_edge_map:
            self.output_channels += 1
        if self.use_mask:
            self.output_channels += 1
        if self.use_gradient:
            self.output_channels += 1
    
    def _init_attention_mechanism(self):
        """Initialize attention mechanism for feature fusion"""
        # Simple self-attention mechanism
        self.attention_weights = None
        self.attention_conv = nn.Conv2d(
            self.output_channels, self.output_channels, 
            kernel_size=1, bias=False
        )
        self.attention_sigmoid = nn.Sigmoid()
    
    def stack_features(
        self,
        original_rgb: Optional[np.ndarray] = None,
        enhanced_rgb: Optional[np.ndarray] = None,
        edge_map: Optional[np.ndarray] = None,
        mask: Optional[np.ndarray] = None,
        gradient: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Stack multiple feature maps into a single tensor
        
        Args:
            original_rgb: Original RGB image [H, W, 3]
            enhanced_rgb: Enhanced RGB image [H, W, 3]
            edge_map: Edge map [H, W]
            mask: Segmentation mask [H, W]
            gradient: Gradient magnitude [H, W]
            
        Returns:
            Stacked feature tensor [H, W, C]
        """
        features = []
        
        # Collect features
        if self.use_original_rgb and original_rgb is not None:
            if len(original_rgb.shape) == 2:
                # Convert grayscale to 3-channel
                original_rgb = cv2.cvtColor(original_rgb, cv2.COLOR_GRAY2BGR)
            features.append(original_rgb)
        
        if self.use_enhanced_rgb and enhanced_rgb is not None:
            if len(enhanced_rgb.shape) == 2:
                # Convert grayscale to 3-channel
                enhanced_rgb = cv2.cvtColor(enhanced_rgb, cv2.COLOR_GRAY2BGR)
            features.append(enhanced_rgb)
        
        if self.use_edge_map and edge_map is not None:
            if len(edge_map.shape) == 3:
                edge_map = cv2.cvtColor(edge_map, cv2.COLOR_BGR2GRAY)
            features.append(edge_map[:, :, np.newaxis])
        
        if self.use_mask and mask is not None:
            if len(mask.shape) == 3:
                mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
            features.append(mask[:, :, np.newaxis])
        
        if self.use_gradient and gradient is not None:
            if len(gradient.shape) == 3:
                gradient = cv2.cvtColor(gradient, cv2.COLOR_BGR2GRAY)
            features.append(gradient[:, :, np.newaxis])
        
        if not features:
            raise ValueError("No features provided for stacking")
        
        # Ensure all features have the same spatial dimensions
        target_shape = features[0].shape[:2]
        for i, feature in enumerate(features):
            if feature.shape[:2] != target_shape:
                features[i] = cv2.resize(feature, (target_shape[1], target_shape[0]))
        
        # Stack features
        if self.fusion_method == "concatenate":
            stacked = np.concatenate(features, axis=2)
        elif self.fusion_method == "add":
            # Add features with weights
            stacked = np.zeros_like(features[0])
            for feature in features:
                if len(feature.shape) == 2:
                    feature = feature[:, :, np.newaxis]
                # Resize to match first feature if needed
                if feature.shape != stacked.shape:
                    feature = cv2.resize(feature, (stacked.shape[1], stacked.shape[0]))
                # Add with broadcasting
                if feature.shape[2] == 1:
                    feature = np.repeat(feature, stacked.shape[2], axis=2)
                stacked += feature / len(features)
        elif self.fusion_method == "attention":
            # Concatenate first, then apply attention
            concatenated = np.concatenate(features, axis=2)
            
            # Convert to tensor for attention
            tensor = torch.from_numpy(concatenated.transpose(2, 0, 1)).float().unsqueeze(0)
            
            # Apply attention
            with torch.no_grad():
                attention_scores = self.attention_conv(tensor)
                attention_weights = self.attention_sigmoid(attention_scores)
                attended = tensor * attention_weights
            
            stacked = attended.squeeze(0).numpy().transpose(1, 2, 0)
        
        # Normalize features if requested
        if self.normalize_features:
            stacked = self._normalize_features(stacked)
        
        return stacked
    
    def _normalize_features(self, features: np.ndarray) -> np.ndarray:
        """
        Normalize features to specified range
        
        Args:
            features: Input features [H, W, C]
            
        Returns:
            Normalized features
        """
        # Convert to float
        if features.dtype != np.float32 and features.dtype != np.float64:
            features = features.astype(np.float32)
        
        # Normalize to [0, 1]
        min_val, max_val = self.feature_range
        current_min = np.min(features)
        current_max = np.max(features)
        
        if current_max > current_min:
            # Normalize to [0, 1]
            normalized = (features - current_min) / (current_max - current_min)
            # Scale to target range
            normalized = normalized * (max_val - min_val) + min_val
        else:
            # All values are the same
            normalized = np.full_like(features, min_val)
        
        return normalized
    
    def stack_batch(
        self,
        batch_data: List[Dict[str, np.ndarray]]
    ) -> np.ndarray:
        """
        Stack features for a batch of images
        
        Args:
            batch_data: List of dictionaries containing feature maps
            
        Returns:
            Batched stacked features [B, H, W, C]
        """
        batch_stacked = []
        
        for data in batch_data:
            stacked = self.stack_features(
                original_rgb=data.get('original_rgb'),
                enhanced_rgb=data.get('enhanced_rgb'),
                edge_map=data.get('edge_map'),
                mask=data.get('mask'),
                gradient=data.get('gradient')
            )
            batch_stacked.append(stacked)
        
        # Stack batch
        return np.stack(batch_stacked, axis=0)
    
    def create_feature_pyramid(
        self,
        features: np.ndarray,
        scales: List[float] = None
    ) -> List[np.ndarray]:
        """
        Create feature pyramid at multiple scales
        
        Args:
            features: Input features [H, W, C]
            scales: List of scale factors
            
        Returns:
            List of feature maps at different scales
        """
        if scales is None:
            scales = [0.5, 1.0, 2.0]
        
        pyramid = []
        
        for scale in scales:
            if scale == 1.0:
                pyramid.append(features)
            else:
                h, w = features.shape[:2]
                new_h, new_w = int(h * scale), int(w * scale)
                
                if scale < 1.0:
                    scaled = cv2.resize(features, (new_w, new_h), interpolation=cv2.INTER_AREA)
                else:
                    scaled = cv2.resize(features, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
                
                pyramid.append(scaled)
        
        return pyramid
    
    def apply_feature_weights(
        self,
        features: np.ndarray,
        weights: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Apply weights to different feature channels
        
        Args:
            features: Input features [H, W, C]
            weights: Channel weights [C] or [H, W, C]
            
        Returns:
            Weighted features
        """
        if weights is None:
            # Default weights: emphasize RGB, moderate edges, lower mask/gradient
            channel_weights = []
            if self.use_original_rgb:
                channel_weights.extend([1.0, 1.0, 1.0])  # RGB
            if self.use_enhanced_rgb:
                channel_weights.extend([1.2, 1.2, 1.2])  # Enhanced RGB (higher weight)
            if self.use_edge_map:
                channel_weights.append(0.8)  # Edge map
            if self.use_mask:
                channel_weights.append(0.6)  # Mask
            if self.use_gradient:
                channel_weights.append(0.7)  # Gradient
            
            weights = np.array(channel_weights)
        
        # Apply weights
        if len(weights.shape) == 1:
            # Channel-wise weights
            weighted = features * weights[np.newaxis, np.newaxis, :]
        else:
            # Spatial-channel weights
            weighted = features * weights
        
        return weighted
    
    def extract_channel_features(self, features: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract individual channel features from stacked tensor
        
        Args:
            features: Stacked features [H, W, C]
            
        Returns:
            Dictionary with individual channel features
        """
        channel_dict = {}
        channel_idx = 0
        
        if self.use_original_rgb:
            channel_dict['original_rgb'] = features[:, :, channel_idx:channel_idx+3]
            channel_idx += 3
        
        if self.use_enhanced_rgb:
            channel_dict['enhanced_rgb'] = features[:, :, channel_idx:channel_idx+3]
            channel_idx += 3
        
        if self.use_edge_map:
            channel_dict['edge_map'] = features[:, :, channel_idx]
            channel_idx += 1
        
        if self.use_mask:
            channel_dict['mask'] = features[:, :, channel_idx]
            channel_idx += 1
        
        if self.use_gradient:
            channel_dict['gradient'] = features[:, :, channel_idx]
            channel_idx += 1
        
        return channel_dict
    
    def get_feature_statistics(self, features: np.ndarray) -> Dict[str, Any]:
        """
        Calculate statistics for stacked features
        
        Args:
            features: Stacked features [H, W, C]
            
        Returns:
            Dictionary with feature statistics
        """
        stats = {
            'shape': features.shape,
            'dtype': str(features.dtype),
            'min_value': np.min(features),
            'max_value': np.max(features),
            'mean_value': np.mean(features),
            'std_value': np.std(features),
            'num_channels': features.shape[2] if len(features.shape) == 3 else 1
        }
        
        # Channel-wise statistics
        if len(features.shape) == 3:
            channel_stats = {}
            for c in range(features.shape[2]):
                channel = features[:, :, c]
                channel_stats[f'channel_{c}'] = {
                    'min': np.min(channel),
                    'max': np.max(channel),
                    'mean': np.mean(channel),
                    'std': np.std(channel)
                }
            stats['channel_statistics'] = channel_stats
        
        return stats
    
    def visualize_features(self, features: np.ndarray, max_channels: int = 6) -> np.ndarray:
        """
        Create visualization of stacked features
        
        Args:
            features: Stacked features [H, W, C]
            max_channels: Maximum number of channels to visualize
            
        Returns:
            Visualization image
        """
        if len(features.shape) == 2:
            # Single channel
            normalized = ((features - np.min(features)) / (np.max(features) - np.min(features)) * 255).astype(np.uint8)
            return cv2.cvtColor(normalized, cv2.COLOR_GRAY2BGR)
        
        num_channels = min(features.shape[2], max_channels)
        
        # Create grid visualization
        cols = min(3, num_channels)
        rows = (num_channels + cols - 1) // cols
        
        cell_h, cell_w = 100, 100
        vis_image = np.zeros((rows * cell_h, cols * cell_w, 3), dtype=np.uint8)
        
        for c in range(num_channels):
            channel = features[:, :, c]
            
            # Normalize channel
            if np.max(channel) > np.min(channel):
                normalized = ((channel - np.min(channel)) / (np.max(channel) - np.min(channel)) * 255).astype(np.uint8)
            else:
                normalized = np.zeros_like(channel, dtype=np.uint8)
            
            # Resize to cell size
            resized = cv2.resize(normalized, (cell_w, cell_h))
            
            # Convert to BGR
            if len(resized.shape) == 2:
                resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
            
            # Place in grid
            row = c // cols
            col = c % cols
            y_start, y_end = row * cell_h, (row + 1) * cell_h
            x_start, x_end = col * cell_w, (col + 1) * cell_w
            vis_image[y_start:y_end, x_start:x_end] = resized
        
        return vis_image
    
    def get_info(self) -> Dict[str, Any]:
        """
        Get information about feature stacker configuration
        
        Returns:
            Dictionary with configuration info
        """
        return {
            'use_original_rgb': self.use_original_rgb,
            'use_enhanced_rgb': self.use_enhanced_rgb,
            'use_edge_map': self.use_edge_map,
            'use_mask': self.use_mask,
            'use_gradient': self.use_gradient,
            'normalize_features': self.normalize_features,
            'feature_range': self.feature_range,
            'fusion_method': self.fusion_method,
            'output_channels': self.output_channels
        }


def create_feature_stacker(
    use_original_rgb: bool = True,
    use_enhanced_rgb: bool = True,
    use_edge_map: bool = True,
    use_mask: bool = True,
    use_gradient: bool = True,
    normalize_features: bool = True,
    feature_range: Tuple[float, float] = (0.0, 1.0),
    fusion_method: str = "concatenate"
) -> FeatureStacker:
    """
    Factory function to create feature stacker
    
    Args:
        use_original_rgb: Include original RGB channels
        use_enhanced_rgb: Include enhanced RGB channels
        use_edge_map: Include edge map channel
        use_mask: Include segmentation mask channel
        use_gradient: Include gradient magnitude channel
        normalize_features: Normalize features to specified range
        feature_range: Target range for normalization
        fusion_method: Method for combining features
        
    Returns:
        FeatureStacker instance
    """
    return FeatureStacker(
        use_original_rgb=use_original_rgb,
        use_enhanced_rgb=use_enhanced_rgb,
        use_edge_map=use_edge_map,
        use_mask=use_mask,
        use_gradient=use_gradient,
        normalize_features=normalize_features,
        feature_range=feature_range,
        fusion_method=fusion_method
    )
