"""
Edge Detector

Multi-scale edge detection module combining various edge detection
techniques for robust edge extraction in military object detection.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from scipy import ndimage
import logging

logger = logging.getLogger(__name__)


class EdgeDetector:
    """
    Advanced edge detector combining multiple edge detection methods
    for robust edge extraction in challenging scenarios
    """
    
    def __init__(
        self,
        methods: List[str] = None,
        canny_low_threshold: float = 50,
        canny_high_threshold: float = 150,
        sobel_kernel_size: int = 3,
        enable_multiscale: bool = True,
        scale_factors: List[float] = None
    ):
        """
        Initialize edge detector
        
        Args:
            methods: List of edge detection methods ['sobel', 'canny', 'laplacian', 'scharr']
            canny_low_threshold: Lower threshold for Canny edge detection
            canny_high_threshold: Upper threshold for Canny edge detection
            sobel_kernel_size: Kernel size for Sobel edge detection
            enable_multiscale: Enable multi-scale edge detection
            scale_factors: Scale factors for multi-scale processing
        """
        if methods is None:
            methods = ["sobel", "canny"]
        
        self.methods = [method.lower() for method in methods]
        self.canny_low_threshold = canny_low_threshold
        self.canny_high_threshold = canny_high_threshold
        self.sobel_kernel_size = sobel_kernel_size
        self.enable_multiscale = enable_multiscale
        
        if scale_factors is None:
            self.scale_factors = [0.5, 1.0, 2.0]
        else:
            self.scale_factors = scale_factors
        
        # Validate methods
        valid_methods = ["sobel", "canny", "laplacian", "scharr", "prewitt", "roberts"]
        for method in self.methods:
            if method not in valid_methods:
                raise ValueError(f"Invalid edge detection method: {method}")
    
    def detect_edges(self, image: np.ndarray) -> np.ndarray:
        """
        Detect edges using configured methods
        
        Args:
            image: Input image [H, W, C] or [H, W]
            
        Returns:
            Combined edge map [H, W]
        """
        if len(image.shape) == 3:
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Normalize to 0-255
        if gray.dtype != np.uint8:
            gray = np.clip(gray * 255, 0, 255).astype(np.uint8)
        
        edge_maps = []
        
        if self.enable_multiscale:
            # Multi-scale edge detection
            for scale in self.scale_factors:
                scaled_edges = self._detect_edges_single_scale(gray, scale)
                edge_maps.append(scaled_edges)
        else:
            # Single-scale edge detection
            single_scale_edges = self._detect_edges_single_scale(gray, 1.0)
            edge_maps.append(single_scale_edges)
        
        # Combine edge maps
        if len(edge_maps) == 1:
            combined_edges = edge_maps[0]
        else:
            # Weighted combination of multi-scale edges
            combined_edges = np.zeros_like(gray, dtype=np.float32)
            weights = [1.0 / abs(scale - 1.0 + 0.1) for scale in self.scale_factors]
            weights = np.array(weights) / np.sum(weights)
            
            for i, edge_map in enumerate(edge_maps):
                combined_edges += edge_map.astype(np.float32) * weights[i]
            
            combined_edges = np.clip(combined_edges, 0, 255).astype(np.uint8)
        
        return combined_edges
    
    def _detect_edges_single_scale(self, gray: np.ndarray, scale: float) -> np.ndarray:
        """
        Detect edges at a single scale
        
        Args:
            gray: Grayscale image
            scale: Scale factor
            
        Returns:
            Edge map at specified scale
        """
        # Resize if scale != 1.0
        if scale != 1.0:
            h, w = gray.shape
            new_h, new_w = int(h * scale), int(w * scale)
            if scale < 1.0:
                scaled = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
            else:
                scaled = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        else:
            scaled = gray.copy()
        
        edge_maps = []
        
        for method in self.methods:
            if method == "sobel":
                edges = self._sobel_edges(scaled)
            elif method == "canny":
                edges = self._canny_edges(scaled)
            elif method == "laplacian":
                edges = self._laplacian_edges(scaled)
            elif method == "scharr":
                edges = self._scharr_edges(scaled)
            elif method == "prewitt":
                edges = self._prewitt_edges(scaled)
            elif method == "roberts":
                edges = self._roberts_edges(scaled)
            else:
                continue
            
            edge_maps.append(edges)
        
        # Combine edge maps
        if len(edge_maps) == 1:
            combined = edge_maps[0]
        else:
            combined = np.maximum.reduce(edge_maps)
        
        # Resize back to original size
        if scale != 1.0:
            h, w = gray.shape
            combined = cv2.resize(combined, (w, h), interpolation=cv2.INTER_LINEAR)
        
        return combined
    
    def _sobel_edges(self, image: np.ndarray) -> np.ndarray:
        """Sobel edge detection"""
        grad_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=self.sobel_kernel_size)
        grad_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=self.sobel_kernel_size)
        magnitude = np.sqrt(grad_x**2 + grad_y**2)
        return np.clip(magnitude, 0, 255).astype(np.uint8)
    
    def _canny_edges(self, image: np.ndarray) -> np.ndarray:
        """Canny edge detection"""
        return cv2.Canny(image, self.canny_low_threshold, self.canny_high_threshold)
    
    def _laplacian_edges(self, image: np.ndarray) -> np.ndarray:
        """Laplacian edge detection"""
        laplacian = cv2.Laplacian(image, cv2.CV_64F)
        return np.clip(np.abs(laplacian), 0, 255).astype(np.uint8)
    
    def _scharr_edges(self, image: np.ndarray) -> np.ndarray:
        """Scharr edge detection"""
        grad_x = cv2.Scharr(image, cv2.CV_64F, 1, 0)
        grad_y = cv2.Scharr(image, cv2.CV_64F, 0, 1)
        magnitude = np.sqrt(grad_x**2 + grad_y**2)
        return np.clip(magnitude, 0, 255).astype(np.uint8)
    
    def _prewitt_edges(self, image: np.ndarray) -> np.ndarray:
        """Prewitt edge detection"""
        kernel_x = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
        kernel_y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]])
        
        grad_x = cv2.filter2D(image, cv2.CV_64F, kernel_x)
        grad_y = cv2.filter2D(image, cv2.CV_64F, kernel_y)
        magnitude = np.sqrt(grad_x**2 + grad_y**2)
        return np.clip(magnitude, 0, 255).astype(np.uint8)
    
    def _roberts_edges(self, image: np.ndarray) -> np.ndarray:
        """Roberts cross-gradient edge detection"""
        kernel_x = np.array([[1, 0], [0, -1]])
        kernel_y = np.array([[0, 1], [-1, 0]])
        
        grad_x = cv2.filter2D(image, cv2.CV_64F, kernel_x)
        grad_y = cv2.filter2D(image, cv2.CV_64F, kernel_y)
        magnitude = np.sqrt(grad_x**2 + grad_y**2)
        return np.clip(magnitude, 0, 255).astype(np.uint8)
    
    def detect_directional_edges(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Detect edges in different directions
        
        Args:
            image: Input image
            
        Returns:
            Dictionary with directional edge maps
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        if gray.dtype != np.uint8:
            gray = np.clip(gray * 255, 0, 255).astype(np.uint8)
        
        # Sobel operators for different directions
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        
        # Directional edges
        edges_horizontal = np.abs(grad_x)
        edges_vertical = np.abs(grad_y)
        edges_diagonal_1 = np.abs(grad_x + grad_y) / np.sqrt(2)
        edges_diagonal_2 = np.abs(grad_x - grad_y) / np.sqrt(2)
        
        return {
            'horizontal': np.clip(edges_horizontal, 0, 255).astype(np.uint8),
            'vertical': np.clip(edges_vertical, 0, 255).astype(np.uint8),
            'diagonal_1': np.clip(edges_diagonal_1, 0, 255).astype(np.uint8),
            'diagonal_2': np.clip(edges_diagonal_2, 0, 255).astype(np.uint8)
        }
    
    def enhance_edges(self, image: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Enhance edges in the original image
        
        Args:
            image: Input image
            mask: Optional mask to focus edge enhancement
            
        Returns:
            Edge-enhanced image
        """
        # Detect edges
        edges = self.detect_edges(image)
        
        # Create edge-enhanced image
        if len(image.shape) == 3:
            # Color image
            enhanced = image.copy().astype(np.float32)
            edge_boost = edges.astype(np.float32) / 255.0 * 50  # Boost factor
            
            for c in range(3):
                enhanced[:, :, c] = np.clip(
                    enhanced[:, :, c] + edge_boost, 0, 255
                )
            
            enhanced = enhanced.astype(np.uint8)
        else:
            # Grayscale image
            enhanced = np.clip(
                image.astype(np.float32) + edges.astype(np.float32) / 255.0 * 50,
                0, 255
            ).astype(np.uint8)
        
        # Apply mask if provided
        if mask is not None:
            mask = mask.astype(np.float32) / 255.0
            if len(enhanced.shape) == 3:
                mask = np.stack([mask] * 3, axis=-1)
            enhanced = enhanced * mask + image * (1 - mask)
        
        return enhanced
    
    def get_edge_statistics(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Calculate edge statistics for the image
        
        Args:
            image: Input image
            
        Returns:
            Dictionary with edge statistics
        """
        edges = self.detect_edges(image)
        
        # Basic statistics
        edge_density = np.sum(edges > 0) / edges.size
        mean_edge_strength = np.mean(edges)
        std_edge_strength = np.std(edges)
        
        # Directional statistics
        directional_edges = self.detect_directional_edges(image)
        
        stats = {
            'edge_density': edge_density,
            'mean_edge_strength': mean_edge_strength,
            'std_edge_strength': std_edge_strength,
            'max_edge_strength': np.max(edges),
            'directional_balance': {
                'horizontal': np.mean(directional_edges['horizontal']),
                'vertical': np.mean(directional_edges['vertical']),
                'diagonal_1': np.mean(directional_edges['diagonal_1']),
                'diagonal_2': np.mean(directional_edges['diagonal_2'])
            }
        }
        
        return stats
    
    def adaptive_edge_detection(self, image: np.ndarray) -> np.ndarray:
        """
        Adaptive edge detection based on local image characteristics
        
        Args:
            image: Input image
            
        Returns:
            Adaptively detected edges
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        if gray.dtype != np.uint8:
            gray = np.clip(gray * 255, 0, 255).astype(np.uint8)
        
        # Calculate local variance to determine edge detection parameters
        kernel_size = 15
        kernel = np.ones((kernel_size, kernel_size), np.float32) / (kernel_size ** 2)
        local_mean = cv2.filter2D(gray.astype(np.float32), -1, kernel)
        local_mean_sq = cv2.filter2D((gray.astype(np.float32))**2, -1, kernel)
        local_variance = local_mean_sq - local_mean**2
        
        # Adaptive thresholds based on local variance
        avg_variance = np.mean(local_variance)
        
        if avg_variance < 50:  # Low contrast
            low_thresh = 30
            high_thresh = 80
        elif avg_variance > 500:  # High contrast
            low_thresh = 80
            high_thresh = 200
        else:  # Medium contrast
            low_thresh = 50
            high_thresh = 150
        
        # Apply adaptive Canny
        adaptive_edges = cv2.Canny(gray, low_thresh, high_thresh)
        
        return adaptive_edges
    
    def get_info(self) -> Dict[str, Any]:
        """
        Get information about the edge detector configuration
        
        Returns:
            Dictionary with configuration info
        """
        return {
            'methods': self.methods,
            'canny_low_threshold': self.canny_low_threshold,
            'canny_high_threshold': self.canny_high_threshold,
            'sobel_kernel_size': self.sobel_kernel_size,
            'enable_multiscale': self.enable_multiscale,
            'scale_factors': self.scale_factors
        }


def create_edge_detector(
    methods: List[str] = None,
    canny_low_threshold: float = 50,
    canny_high_threshold: float = 150,
    sobel_kernel_size: int = 3,
    enable_multiscale: bool = True,
    scale_factors: List[float] = None
) -> EdgeDetector:
    """
    Factory function to create edge detector
    
    Args:
        methods: List of edge detection methods
        canny_low_threshold: Lower threshold for Canny
        canny_high_threshold: Upper threshold for Canny
        sobel_kernel_size: Kernel size for Sobel
        enable_multiscale: Enable multi-scale detection
        scale_factors: Scale factors for multi-scale processing
        
    Returns:
        EdgeDetector instance
    """
    return EdgeDetector(
        methods=methods,
        canny_low_threshold=canny_low_threshold,
        canny_high_threshold=canny_high_threshold,
        sobel_kernel_size=sobel_kernel_size,
        enable_multiscale=enable_multiscale,
        scale_factors=scale_factors
    )
