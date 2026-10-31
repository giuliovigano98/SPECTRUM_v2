"""
Spectral Enhancer

Advanced spectral enhancement module for improving image features
through multi-scale processing, gradient boosting, and texture enhancement.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from scipy import ndimage, signal
import logging

logger = logging.getLogger(__name__)


class SpectralEnhancer:
    """
    Advanced spectral enhancement for improving image features
    in military object detection scenarios
    """
    
    def __init__(
        self,
        enable_multiscale: bool = True,
        scale_factors: List[float] = None,
        gradient_magnitude_boost: float = 1.5,
        enable_texture_enhancement: bool = True,
        enable_spectral_boost: bool = True,
        color_spaces: List[str] = None
    ):
        """
        Initialize spectral enhancer
        
        Args:
            enable_multiscale: Enable multi-scale processing
            scale_factors: Scale factors for multi-scale processing
            gradient_magnitude_boost: Boost factor for gradient magnitude
            enable_texture_enhancement: Enable texture enhancement
            enable_spectral_boost: Enable spectral boosting
            color_spaces: Color spaces to process
        """
        self.enable_multiscale = enable_multiscale
        self.gradient_magnitude_boost = gradient_magnitude_boost
        self.enable_texture_enhancement = enable_texture_enhancement
        self.enable_spectral_boost = enable_spectral_boost
        
        if scale_factors is None:
            self.scale_factors = [0.5, 1.0, 2.0]
        else:
            self.scale_factors = scale_factors
        
        if color_spaces is None:
            self.color_spaces = ["LAB", "HSV"]
        else:
            self.color_spaces = [cs.upper() for cs in color_spaces]
    
    def enhance_image(self, image: np.ndarray) -> np.ndarray:
        """
        Apply comprehensive spectral enhancement to image
        
        Args:
            image: Input image [H, W, C] or [H, W]
            
        Returns:
            Enhanced image with same shape as input
        """
        if image is None or image.size == 0:
            raise ValueError("Input image is empty")
        
        # Ensure image is in proper format
        if len(image.shape) == 2:
            # Grayscale image
            enhanced = self._enhance_grayscale(image)
        elif len(image.shape) == 3:
            # Color image
            enhanced = self._enhance_color(image)
        else:
            raise ValueError(f"Unsupported image shape: {image.shape}")
        
        return enhanced
    
    def _enhance_grayscale(self, image: np.ndarray) -> np.ndarray:
        """
        Enhance grayscale image
        
        Args:
            image: Grayscale image [H, W]
            
        Returns:
            Enhanced grayscale image
        """
        if image.dtype != np.uint8:
            image = np.clip(image * 255, 0, 255).astype(np.uint8)
        
        enhanced = image.copy().astype(np.float32)
        
        # Multi-scale enhancement
        if self.enable_multiscale:
            multiscale_enhanced = self._multiscale_enhance(image)
            enhanced = 0.7 * enhanced + 0.3 * multiscale_enhanced
        
        # Gradient magnitude boosting
        if self.gradient_magnitude_boost > 1.0:
            gradient_enhanced = self._gradient_magnitude_boost(image)
            enhanced = enhanced + (gradient_enhanced - image) * (self.gradient_magnitude_boost - 1.0)
        
        # Texture enhancement
        if self.enable_texture_enhancement:
            texture_enhanced = self._texture_enhance(image)
            enhanced = 0.8 * enhanced + 0.2 * texture_enhanced
        
        # Spectral boosting
        if self.enable_spectral_boost:
            spectral_enhanced = self._spectral_boost(image)
            enhanced = 0.9 * enhanced + 0.1 * spectral_enhanced
        
        return np.clip(enhanced, 0, 255).astype(np.uint8)
    
    def _enhance_color(self, image: np.ndarray) -> np.ndarray:
        """
        Enhance color image
        
        Args:
            image: Color image [H, W, C]
            
        Returns:
            Enhanced color image
        """
        if image.dtype != np.uint8:
            image = np.clip(image * 255, 0, 255).astype(np.uint8)
        
        enhanced = image.copy().astype(np.float32)
        
        # Process in different color spaces
        for color_space in self.color_spaces:
            if color_space == "LAB":
                enhanced_lab = self._enhance_lab(image)
                enhanced = 0.8 * enhanced + 0.2 * enhanced_lab
            elif color_space == "HSV":
                enhanced_hsv = self._enhance_hsv(image)
                enhanced = 0.8 * enhanced + 0.2 * enhanced_hsv
            elif color_space == "RGB":
                enhanced_rgb = self._enhance_rgb_channels(image)
                enhanced = 0.8 * enhanced + 0.2 * enhanced_rgb
        
        # Multi-scale enhancement
        if self.enable_multiscale:
            multiscale_enhanced = self._multiscale_enhance_color(image)
            enhanced = 0.7 * enhanced + 0.3 * multiscale_enhanced
        
        # Gradient magnitude boosting
        if self.gradient_magnitude_boost > 1.0:
            gradient_enhanced = self._gradient_magnitude_boost_color(image)
            enhanced = enhanced + (gradient_enhanced - image) * (self.gradient_magnitude_boost - 1.0)
        
        # Texture enhancement
        if self.enable_texture_enhancement:
            texture_enhanced = self._texture_enhance_color(image)
            enhanced = 0.8 * enhanced + 0.2 * texture_enhanced
        
        return np.clip(enhanced, 0, 255).astype(np.uint8)
    
    def _multiscale_enhance(self, image: np.ndarray) -> np.ndarray:
        """
        Multi-scale enhancement for grayscale image
        
        Args:
            image: Grayscale image
            
        Returns:
            Multi-scale enhanced image
        """
        enhanced_images = []
        
        for scale in self.scale_factors:
            if scale == 1.0:
                # Original scale
                enhanced = self._single_scale_enhance(image)
                enhanced_images.append(enhanced)
            else:
                # Resize, enhance, resize back
                h, w = image.shape
                new_h, new_w = int(h * scale), int(w * scale)
                
                # Resize
                if scale < 1.0:
                    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
                else:
                    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
                
                # Enhance
                enhanced_resized = self._single_scale_enhance(resized)
                
                # Resize back
                enhanced = cv2.resize(enhanced_resized, (w, h), interpolation=cv2.INTER_LINEAR)
                enhanced_images.append(enhanced)
        
        # Combine enhanced images
        if len(enhanced_images) == 1:
            return enhanced_images[0]
        
        # Weighted combination
        weights = [1.0 / abs(scale - 1.0 + 0.1) for scale in self.scale_factors]
        weights = np.array(weights) / np.sum(weights)
        
        combined = np.zeros_like(image, dtype=np.float32)
        for i, enhanced in enumerate(enhanced_images):
            combined += enhanced.astype(np.float32) * weights[i]
        
        return combined
    
    def _multiscale_enhance_color(self, image: np.ndarray) -> np.ndarray:
        """
        Multi-scale enhancement for color image
        
        Args:
            image: Color image
            
        Returns:
            Multi-scale enhanced image
        """
        enhanced_images = []
        
        for scale in self.scale_factors:
            if scale == 1.0:
                # Original scale
                enhanced = self._single_scale_enhance_color(image)
                enhanced_images.append(enhanced)
            else:
                # Resize, enhance, resize back
                h, w = image.shape[:2]
                new_h, new_w = int(h * scale), int(w * scale)
                
                # Resize
                if scale < 1.0:
                    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
                else:
                    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
                
                # Enhance
                enhanced_resized = self._single_scale_enhance_color(resized)
                
                # Resize back
                enhanced = cv2.resize(enhanced_resized, (w, h), interpolation=cv2.INTER_LINEAR)
                enhanced_images.append(enhanced)
        
        # Combine enhanced images
        if len(enhanced_images) == 1:
            return enhanced_images[0]
        
        # Weighted combination
        weights = [1.0 / abs(scale - 1.0 + 0.1) for scale in self.scale_factors]
        weights = np.array(weights) / np.sum(weights)
        
        combined = np.zeros_like(image, dtype=np.float32)
        for i, enhanced in enumerate(enhanced_images):
            combined += enhanced.astype(np.float32) * weights[i]
        
        return combined
    
    def _single_scale_enhance(self, image: np.ndarray) -> np.ndarray:
        """
        Single scale enhancement for grayscale image
        
        Args:
            image: Grayscale image
            
        Returns:
            Enhanced image
        """
        # Apply Gaussian blur at different scales
        blur1 = cv2.GaussianBlur(image, (3, 3), 0)
        blur2 = cv2.GaussianBlur(image, (7, 7), 0)
        
        # Create detail layer
        detail = image.astype(np.float32) - blur1.astype(np.float32)
        
        # Enhance details
        enhanced_detail = detail * 2.0
        
        # Combine with base image
        enhanced = blur1.astype(np.float32) + enhanced_detail
        
        return enhanced
    
    def _single_scale_enhance_color(self, image: np.ndarray) -> np.ndarray:
        """
        Single scale enhancement for color image
        
        Args:
            image: Color image
            
        Returns:
            Enhanced image
        """
        enhanced = image.copy().astype(np.float32)
        
        # Process each channel
        for c in range(3):
            channel = image[:, :, c]
            blur1 = cv2.GaussianBlur(channel, (3, 3), 0)
            blur2 = cv2.GaussianBlur(channel, (7, 7), 0)
            
            # Create detail layer
            detail = channel.astype(np.float32) - blur1.astype(np.float32)
            
            # Enhance details
            enhanced_detail = detail * 2.0
            
            # Combine with base image
            enhanced[:, :, c] = blur1.astype(np.float32) + enhanced_detail
        
        return enhanced
    
    def _gradient_magnitude_boost(self, image: np.ndarray) -> np.ndarray:
        """
        Boost gradient magnitude for enhanced edges
        
        Args:
            image: Grayscale image
            
        Returns:
            Gradient-boosted image
        """
        # Calculate gradients
        grad_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
        magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        # Normalize gradient magnitude
        magnitude_norm = magnitude / (np.max(magnitude) + 1e-8)
        
        # Create gradient-enhanced image
        enhanced = image.astype(np.float32) + magnitude_norm * 50
        
        return enhanced
    
    def _gradient_magnitude_boost_color(self, image: np.ndarray) -> np.ndarray:
        """
        Boost gradient magnitude for color image
        
        Args:
            image: Color image
            
        Returns:
            Gradient-boosted image
        """
        enhanced = image.copy().astype(np.float32)
        
        # Convert to grayscale for gradient calculation
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Calculate gradients
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        # Normalize gradient magnitude
        magnitude_norm = magnitude / (np.max(magnitude) + 1e-8)
        
        # Apply gradient boost to all channels
        gradient_boost = magnitude_norm * 50
        for c in range(3):
            enhanced[:, :, c] = enhanced[:, :, c] + gradient_boost
        
        return enhanced
    
    def _texture_enhance(self, image: np.ndarray) -> np.ndarray:
        """
        Enhance texture details
        
        Args:
            image: Grayscale image
            
        Returns:
            Texture-enhanced image
        """
        # Apply Laplacian for texture extraction
        laplacian = cv2.Laplacian(image, cv2.CV_64F)
        
        # Enhance texture
        texture_enhanced = image.astype(np.float32) + laplacian * 0.5
        
        return texture_enhanced
    
    def _texture_enhance_color(self, image: np.ndarray) -> np.ndarray:
        """
        Enhance texture details for color image
        
        Args:
            image: Color image
            
        Returns:
            Texture-enhanced image
        """
        enhanced = image.copy().astype(np.float32)
        
        # Process each channel
        for c in range(3):
            channel = image[:, :, c]
            laplacian = cv2.Laplacian(channel, cv2.CV_64F)
            enhanced[:, :, c] = enhanced[:, :, c] + laplacian * 0.5
        
        return enhanced
    
    def _spectral_boost(self, image: np.ndarray) -> np.ndarray:
        """
        Apply spectral boosting
        
        Args:
            image: Grayscale image
            
        Returns:
            Spectrally boosted image
        """
        # Apply Fourier transform
        f = np.fft.fft2(image)
        fshift = np.fft.fftshift(f)
        
        # Create high-pass filter
        rows, cols = image.shape
        crow, ccol = rows // 2, cols // 2
        mask = np.ones((rows, cols), np.uint8)
        r = 30  # Radius
        cv2.circle(mask, (ccol, crow), r, 0, -1)
        
        # Apply filter
        fshift = fshift * mask
        
        # Inverse transform
        f_ishift = np.fft.ifftshift(fshift)
        img_back = np.fft.ifft2(f_ishift)
        img_back = np.real(img_back)
        
        # Combine with original
        enhanced = image.astype(np.float32) + img_back * 0.3
        
        return enhanced
    
    def _enhance_lab(self, image: np.ndarray) -> np.ndarray:
        """
        Enhance image in LAB color space
        
        Args:
            image: BGR image
            
        Returns:
            Enhanced image
        """
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Enhance L channel
        l_enhanced = self._single_scale_enhance(l)
        
        # Merge back
        enhanced_lab = cv2.merge([l_enhanced.astype(np.uint8), a, b])
        enhanced = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
        
        return enhanced.astype(np.float32)
    
    def _enhance_hsv(self, image: np.ndarray) -> np.ndarray:
        """
        Enhance image in HSV color space
        
        Args:
            image: BGR image
            
        Returns:
            Enhanced image
        """
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        
        # Enhance V channel
        v_enhanced = self._single_scale_enhance(v)
        
        # Merge back
        enhanced_hsv = cv2.merge([h, s, v_enhanced.astype(np.uint8)])
        enhanced = cv2.cvtColor(enhanced_hsv, cv2.COLOR_HSV2BGR)
        
        return enhanced.astype(np.float32)
    
    def _enhance_rgb_channels(self, image: np.ndarray) -> np.ndarray:
        """
        Enhance RGB channels individually
        
        Args:
            image: BGR image
            
        Returns:
            Enhanced image
        """
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        enhanced_rgb = self._single_scale_enhance_color(rgb)
        enhanced = cv2.cvtColor(enhanced_rgb.astype(np.uint8), cv2.COLOR_RGB2BGR)
        
        return enhanced.astype(np.float32)
    
    def get_enhancement_statistics(self, original: np.ndarray, enhanced: np.ndarray) -> Dict[str, Any]:
        """
        Calculate enhancement statistics
        
        Args:
            original: Original image
            enhanced: Enhanced image
            
        Returns:
            Dictionary with enhancement statistics
        """
        if len(original.shape) == 3:
            orig_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
            enh_gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        else:
            orig_gray = original
            enh_gray = enhanced
        
        # Calculate statistics
        orig_mean = np.mean(orig_gray)
        enh_mean = np.mean(enh_gray)
        orig_std = np.std(orig_gray)
        enh_std = np.std(enh_gray)
        
        # Contrast improvement
        contrast_improvement = (enh_std - orig_std) / orig_std if orig_std > 0 else 0
        
        # Brightness change
        brightness_change = (enh_mean - orig_mean) / orig_mean if orig_mean > 0 else 0
        
        # Edge density improvement
        orig_edges = cv2.Canny(orig_gray, 50, 150)
        enh_edges = cv2.Canny(enh_gray, 50, 150)
        orig_edge_density = np.sum(orig_edges > 0) / orig_edges.size
        enh_edge_density = np.sum(enh_edges > 0) / enh_edges.size
        edge_improvement = (enh_edge_density - orig_edge_density) / orig_edge_density if orig_edge_density > 0 else 0
        
        return {
            'contrast_improvement': contrast_improvement,
            'brightness_change': brightness_change,
            'edge_density_improvement': edge_improvement,
            'original_mean': orig_mean,
            'enhanced_mean': enh_mean,
            'original_std': orig_std,
            'enhanced_std': enh_std,
            'original_edge_density': orig_edge_density,
            'enhanced_edge_density': enh_edge_density
        }
    
    def get_info(self) -> Dict[str, Any]:
        """
        Get information about the spectral enhancer configuration
        
        Returns:
            Dictionary with configuration info
        """
        return {
            'enable_multiscale': self.enable_multiscale,
            'scale_factors': self.scale_factors,
            'gradient_magnitude_boost': self.gradient_magnitude_boost,
            'enable_texture_enhancement': self.enable_texture_enhancement,
            'enable_spectral_boost': self.enable_spectral_boost,
            'color_spaces': self.color_spaces
        }


def create_spectral_enhancer(
    enable_multiscale: bool = True,
    scale_factors: List[float] = None,
    gradient_magnitude_boost: float = 1.5,
    enable_texture_enhancement: bool = True,
    enable_spectral_boost: bool = True,
    color_spaces: List[str] = None
) -> SpectralEnhancer:
    """
    Factory function to create spectral enhancer
    
    Args:
        enable_multiscale: Enable multi-scale processing
        scale_factors: Scale factors for multi-scale processing
        gradient_magnitude_boost: Boost factor for gradient magnitude
        enable_texture_enhancement: Enable texture enhancement
        enable_spectral_boost: Enable spectral boosting
        color_spaces: Color spaces to process
        
    Returns:
        SpectralEnhancer instance
    """
    return SpectralEnhancer(
        enable_multiscale=enable_multiscale,
        scale_factors=scale_factors,
        gradient_magnitude_boost=gradient_magnitude_boost,
        enable_texture_enhancement=enable_texture_enhancement,
        enable_spectral_boost=enable_spectral_boost,
        color_spaces=color_spaces
    )
