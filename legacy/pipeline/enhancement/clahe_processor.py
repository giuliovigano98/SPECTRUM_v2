"""
CLAHE Processor

Contrast Limited Adaptive Histogram Equalization processor
for enhancing local contrast in images, particularly useful for
camouflage detection and low-contrast scenarios.
"""

import cv2
import numpy as np
from typing import Tuple, Optional, Union
import logging

logger = logging.getLogger(__name__)


class CLAHEProcessor:
    """
    CLAHE (Contrast Limited Adaptive Histogram Equalization) processor
    for enhancing local contrast in images
    """
    
    def __init__(
        self,
        clip_limit: float = 2.0,
        tile_grid_size: Tuple[int, int] = (8, 8),
        color_space: str = "LAB"
    ):
        """
        Initialize CLAHE processor
        
        Args:
            clip_limit: Contrast limit for CLAHE (higher = more contrast)
            tile_grid_size: Size of the grid for histogram equalization
            color_space: Color space to process in ("LAB", "HSV", "GRAY", "RGB")
        """
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size
        self.color_space = color_space.upper()
        
        # Create CLAHE object
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        
        # Validate color space
        valid_spaces = ["LAB", "HSV", "GRAY", "RGB", "BGR"]
        if self.color_space not in valid_spaces:
            raise ValueError(f"Invalid color space: {color_space}. Must be one of {valid_spaces}")
    
    def process_image(self, image: np.ndarray) -> np.ndarray:
        """
        Apply CLAHE enhancement to image
        
        Args:
            image: Input image [H, W, C] or [H, W] for grayscale
            
        Returns:
            Enhanced image with same shape and type as input
        """
        if image is None or image.size == 0:
            raise ValueError("Input image is empty")
        
        # Handle different image types
        if len(image.shape) == 2:
            # Grayscale image
            return self._process_grayscale(image)
        elif len(image.shape) == 3:
            # Color image
            return self._process_color(image)
        else:
            raise ValueError(f"Unsupported image shape: {image.shape}")
    
    def _process_grayscale(self, image: np.ndarray) -> np.ndarray:
        """
        Process grayscale image with CLAHE
        
        Args:
            image: Grayscale image [H, W]
            
        Returns:
            Enhanced grayscale image
        """
        # Ensure image is uint8
        if image.dtype != np.uint8:
            image = np.clip(image * 255, 0, 255).astype(np.uint8)
        
        # Apply CLAHE
        enhanced = self.clahe.apply(image)
        
        return enhanced
    
    def _process_color(self, image: np.ndarray) -> np.ndarray:
        """
        Process color image with CLAHE in specified color space
        
        Args:
            image: Color image [H, W, C]
            
        Returns:
            Enhanced color image
        """
        # Ensure image is uint8
        if image.dtype != np.uint8:
            image = np.clip(image * 255, 0, 255).astype(np.uint8)
        
        if self.color_space == "GRAY":
            # Convert to grayscale and process
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            enhanced_gray = self.clahe.apply(gray)
            # Convert back to 3-channel
            enhanced = cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2BGR)
            
        elif self.color_space == "LAB":
            # Process L channel in LAB color space
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            l_enhanced = self.clahe.apply(l)
            enhanced_lab = cv2.merge([l_enhanced, a, b])
            enhanced = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
            
        elif self.color_space == "HSV":
            # Process V channel in HSV color space
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            h, s, v = cv2.split(hsv)
            v_enhanced = self.clahe.apply(v)
            enhanced_hsv = cv2.merge([h, s, v_enhanced])
            enhanced = cv2.cvtColor(enhanced_hsv, cv2.COLOR_HSV2BGR)
            
        elif self.color_space == "RGB":
            # Convert BGR to RGB, process each channel
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            r, g, b = cv2.split(rgb)
            
            r_enhanced = self.clahe.apply(r)
            g_enhanced = self.clahe.apply(g)
            b_enhanced = self.clahe.apply(b)
            
            enhanced_rgb = cv2.merge([r_enhanced, g_enhanced, b_enhanced])
            enhanced = cv2.cvtColor(enhanced_rgb, cv2.COLOR_RGB2BGR)
            
        elif self.color_space == "BGR":
            # Process each BGR channel
            b, g, r = cv2.split(image)
            
            b_enhanced = self.clahe.apply(b)
            g_enhanced = self.clahe.apply(g)
            r_enhanced = self.clahe.apply(r)
            
            enhanced = cv2.merge([b_enhanced, g_enhanced, r_enhanced])
        
        else:
            raise ValueError(f"Unsupported color space: {self.color_space}")
        
        return enhanced
    
    def adaptive_clahe(self, image: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Apply adaptive CLAHE based on local image characteristics
        
        Args:
            image: Input image
            mask: Optional mask to focus enhancement on specific regions
            
        Returns:
            Adaptively enhanced image
        """
        # Calculate local contrast to determine optimal clip limit
        if len(image.shape) == 2:
            gray = image
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Calculate local variance as contrast measure
        kernel_size = 15
        kernel = np.ones((kernel_size, kernel_size), np.float32) / (kernel_size ** 2)
        local_mean = cv2.filter2D(gray.astype(np.float32), -1, kernel)
        local_mean_sq = cv2.filter2D((gray.astype(np.float32))**2, -1, kernel)
        local_variance = local_mean_sq - local_mean**2
        avg_variance = np.mean(local_variance)
        
        # Adaptive clip limit based on contrast
        if avg_variance < 100:  # Low contrast image
            adaptive_clip_limit = self.clip_limit * 1.5
        elif avg_variance > 1000:  # High contrast image
            adaptive_clip_limit = self.clip_limit * 0.7
        else:
            adaptive_clip_limit = self.clip_limit
        
        # Create adaptive CLAHE
        adaptive_clahe = cv2.createCLAHE(
            clipLimit=adaptive_clip_limit,
            tileGridSize=self.tile_grid_size
        )
        
        # Apply adaptive CLAHE
        if len(image.shape) == 2:
            enhanced = adaptive_clahe.apply(image)
        else:
            if self.color_space == "LAB":
                lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                l_enhanced = adaptive_clahe.apply(l)
                enhanced_lab = cv2.merge([l_enhanced, a, b])
                enhanced = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
            else:
                # Fallback to standard processing
                enhanced = self.process_image(image)
        
        # Apply mask if provided
        if mask is not None:
            mask = mask.astype(np.float32) / 255.0
            if len(enhanced.shape) == 3:
                mask = np.stack([mask] * 3, axis=-1)
            enhanced = enhanced * mask + image * (1 - mask)
        
        return enhanced.astype(np.uint8)
    
    def multi_scale_clahe(self, image: np.ndarray, scales: Optional[list] = None) -> np.ndarray:
        """
        Apply CLAHE at multiple scales and combine results
        
        Args:
            image: Input image
            scales: List of scale factors (default: [0.5, 1.0, 2.0])
            
        Returns:
            Multi-scale enhanced image
        """
        if scales is None:
            scales = [0.5, 1.0, 2.0]
        
        enhanced_images = []
        
        for scale in scales:
            if scale == 1.0:
                # Original scale
                enhanced = self.process_image(image)
                enhanced_images.append(enhanced)
            else:
                # Resize, process, and resize back
                h, w = image.shape[:2]
                new_h, new_w = int(h * scale), int(w * scale)
                
                # Resize
                if scale < 1.0:
                    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
                else:
                    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
                
                # Process
                enhanced_resized = self.process_image(resized)
                
                # Resize back
                enhanced = cv2.resize(enhanced_resized, (w, h), interpolation=cv2.INTER_LINEAR)
                enhanced_images.append(enhanced)
        
        # Combine enhanced images using weighted average
        if len(enhanced_images) == 1:
            return enhanced_images[0]
        
        # Weight by scale (give more weight to original scale)
        weights = [1.0 / abs(scale - 1.0 + 0.1) for scale in scales]
        weights = np.array(weights) / np.sum(weights)
        
        combined = np.zeros_like(image, dtype=np.float32)
        for i, enhanced in enumerate(enhanced_images):
            combined += enhanced.astype(np.float32) * weights[i]
        
        return combined.astype(np.uint8)
    
    def enhance_with_edge_preservation(self, image: np.ndarray) -> np.ndarray:
        """
        Apply CLAHE while preserving edges
        
        Args:
            image: Input image
            
        Returns:
            Edge-preserved enhanced image
        """
        # Apply CLAHE
        clahe_enhanced = self.process_image(image)
        
        # Detect edges in original image
        if len(image.shape) == 2:
            edges = cv2.Canny(image, 50, 150)
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
        
        # Create edge mask
        edge_mask = edges > 0
        
        # Blend enhanced image with original at edges
        if len(image.shape) == 2:
            result = clahe_enhanced.copy()
            result[edge_mask] = image[edge_mask]
        else:
            result = clahe_enhanced.copy()
            for c in range(3):
                result[:, :, c][edge_mask] = image[:, :, c][edge_mask]
        
        return result
    
    def get_info(self) -> dict:
        """
        Get information about the CLAHE processor configuration
        
        Returns:
            Dictionary with configuration info
        """
        return {
            'clip_limit': self.clip_limit,
            'tile_grid_size': self.tile_grid_size,
            'color_space': self.color_space,
            'clahe_object': str(type(self.clahe))
        }


def create_clahe_processor(
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
    color_space: str = "LAB"
) -> CLAHEProcessor:
    """
    Factory function to create CLAHE processor
    
    Args:
        clip_limit: Contrast limit for CLAHE
        tile_grid_size: Size of the grid for histogram equalization
        color_space: Color space to process in
        
    Returns:
        CLAHEProcessor instance
    """
    return CLAHEProcessor(
        clip_limit=clip_limit,
        tile_grid_size=tile_grid_size,
        color_space=color_space
    )
