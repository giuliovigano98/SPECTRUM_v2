"""
Complete Pipeline

Main orchestrator for the advanced segmentation-detection pipeline.
Integrates all modules into a cohesive system for military object detection.
"""

import cv2
import numpy as np
import torch
from typing import List, Dict, Optional, Tuple, Any, Union
from pathlib import Path
import logging
import time
import asyncio
from datetime import datetime
from tqdm import tqdm

# Import pipeline modules
from ..segmentation import UNetSegmentation, SAMSegmentation, MaskProcessor
from ..enhancement import SpectralEnhancer, EdgeDetector, CLAHEProcessor
from ..fusion import FeatureStacker, TensorBuilder
from ..detection import YOLO11SegDetector
from ..postprocessing import ContourRefiner, AdaptiveNMS
from .pipeline_config import PipelineConfig

# Import Palantir integration
try:
    from spectrum_palantir_bridge import SpectrumPalantirBridge, create_spectrum_detection
    PALANTIR_AVAILABLE = True
except ImportError:
    PALANTIR_AVAILABLE = False
    logger.warning("Palantir integration not available - using mock mode")

logger = logging.getLogger(__name__)


class SegmentationDetectionPipeline:
    """
    Complete pipeline for advanced segmentation-detection system
    """
    
    def __init__(self, config: Optional[PipelineConfig] = None):
        """
        Initialize the complete pipeline
        
        Args:
            config: Pipeline configuration object
        """
        self.config = config or PipelineConfig()
        
        # Initialize components
        self.segmentation_model = None
        self.enhancement_modules = {}
        self.fusion_modules = {}
        self.detection_model = None
        self.postprocessing_modules = {}
        
        # Palantir integration
        self.palantir_bridge = None
        self.palantir_enabled = PALANTIR_AVAILABLE and self.config.enable_palantir
        
        # Performance tracking
        self.performance_stats = {
            'total_processing_time': 0,
            'segmentation_time': 0,
            'enhancement_time': 0,
            'fusion_time': 0,
            'detection_time': 0,
            'postprocessing_time': 0,
            'total_images_processed': 0
        }
        
        # Initialize all components
        self._initialize_components()
    
    def _initialize_components(self):
        """Initialize all pipeline components"""
        logger.info("Initializing pipeline components...")
        
        # Initialize segmentation
        self._initialize_segmentation()
        
        # Initialize enhancement
        self._initialize_enhancement()
        
        # Initialize fusion
        self._initialize_fusion()
        
        # Initialize detection
        self._initialize_detection()
        
        # Initialize post-processing
        self._initialize_postprocessing()
        
        # Initialize Palantir integration
        self._initialize_palantir()
        
        logger.info("Pipeline components initialized successfully")
    
    def _initialize_segmentation(self):
        """Initialize segmentation models"""
        seg_config = self.config.segmentation
        
        if seg_config.model_type.lower() == "unet":
            from ..segmentation.unet_model import create_unet_model
            self.segmentation_model = create_unet_model(
                backbone=seg_config.unet_backbone,
                pretrained=seg_config.unet_pretrained,
                device=self.config.device
            )
        elif seg_config.model_type.lower() == "sam":
            from ..segmentation.sam_interface import create_sam_model
            self.segmentation_model = create_sam_model(
                model_type=seg_config.sam_model_type,
                checkpoint_path=seg_config.sam_checkpoint,
                device=self.config.device
            )
        else:
            raise ValueError(f"Unsupported segmentation model: {seg_config.model_type}")
        
        # Initialize mask processor
        self.mask_processor = MaskProcessor(
            min_object_size=seg_config.min_object_size,
            apply_morphology=seg_config.apply_morphology,
            kernel_size=seg_config.kernel_size,
            fill_holes=seg_config.fill_holes
        )
        
        logger.info(f"Initialized {seg_config.model_type} segmentation model")
    
    def _initialize_enhancement(self):
        """Initialize enhancement modules"""
        enh_config = self.config.enhancement
        
        # Initialize CLAHE processor
        self.clahe_processor = CLAHEProcessor(
            clip_limit=enh_config.clahe_clip_limit,
            tile_grid_size=enh_config.clahe_tile_grid_size
        )
        
        # Initialize edge detector
        self.edge_detector = EdgeDetector(
            methods=enh_config.edge_methods,
            canny_low_threshold=enh_config.canny_low_threshold,
            canny_high_threshold=enh_config.canny_high_threshold,
            sobel_kernel_size=enh_config.sobel_kernel_size,
            enable_multiscale=enh_config.enable_multiscale,
            scale_factors=enh_config.scale_factors
        )
        
        # Initialize spectral enhancer
        self.spectral_enhancer = SpectralEnhancer(
            enable_multiscale=enh_config.enable_multiscale,
            scale_factors=enh_config.scale_factors,
            gradient_magnitude_boost=enh_config.gradient_magnitude_boost,
            enable_texture_enhancement=True,
            enable_spectral_boost=enh_config.enable_spectral_boost,
            color_spaces=enh_config.color_spaces
        )
        
        logger.info("Initialized enhancement modules")
    
    def _initialize_fusion(self):
        """Initialize fusion modules"""
        fusion_config = self.config.fusion
        
        # Initialize feature stacker
        self.feature_stacker = FeatureStacker(
            use_original_rgb=fusion_config.use_original_rgb,
            use_enhanced_rgb=fusion_config.use_enhanced_rgb,
            use_edge_map=fusion_config.use_edge_map,
            use_mask=fusion_config.use_mask,
            use_gradient=fusion_config.use_gradient,
            normalize_features=fusion_config.normalize_features,
            feature_range=fusion_config.feature_range,
            fusion_method=fusion_config.fusion_method
        )
        
        # Initialize tensor builder
        self.tensor_builder = TensorBuilder(
            target_size=(self.config.detection.image_size, self.config.detection.image_size),
            device=self.config.device
        )
        
        logger.info("Initialized fusion modules")
    
    def _initialize_detection(self):
        """Initialize detection model"""
        det_config = self.config.detection
        
        self.detection_model = YOLO11SegDetector(
            model_size=det_config.model_size,
            pretrained_weights=det_config.pretrained_weights,
            device=self.config.device,
            confidence_threshold=det_config.confidence_threshold,
            iou_threshold=det_config.iou_threshold,
            max_detections=det_config.max_detections,
            class_names=det_config.class_names
        )
        
        logger.info("Initialized YOLOv11-seg detection model")
    
    def _initialize_postprocessing(self):
        """Initialize post-processing modules"""
        post_config = self.config.postprocessing
        
        # Initialize contour refiner
        self.contour_refiner = ContourRefiner(
            enable_smoothing=post_config.enable_smoothing,
            smoothing_kernel_size=post_config.smoothing_kernel_size,
            enable_edge_refinement=post_config.enable_edge_refinement,
            edge_dilation_kernel=post_config.edge_dilation_kernel,
            edge_erosion_kernel=post_config.edge_erosion_kernel
        )
        
        # Initialize adaptive NMS
        self.adaptive_nms = AdaptiveNMS(
            enable_adaptive_iou=post_config.enable_adaptive_nms,
            min_iou_threshold=post_config.min_iou_threshold,
            max_iou_threshold=post_config.max_iou_threshold,
            class_confidence_thresholds=post_config.min_confidence_per_class
        )
        
        logger.info("Initialized post-processing modules")
    
    def _initialize_palantir(self):
        """Initialize Palantir Foundry integration"""
        if not self.palantir_enabled:
            logger.info("Palantir integration disabled")
            return
        
        try:
            # Create Palantir bridge configuration
            palantir_config = {
                'palantir': {
                    'base_url': self.config.palantir.palantir_base_url,
                    'auth_method': 'API_KEY',
                    'credentials': {'api_key': self.config.palantir.api_key},
                    'data_format': 'GEOJSON',
                    'encryption_key': self.config.palantir.encryption_key,
                    'verify_ssl': False
                },
                'foundry': {
                    'dataset_name': self.config.palantir.dataset_name,
                    'dataset_description': 'Real-time military detections from SPECTRUM system',
                    'batch_size': self.config.palantir.batch_size,
                    'upload_interval': self.config.palantir.upload_interval
                },
                'performance': {
                    'max_retries': 3,
                    'timeout': 30.0,
                    'enable_batching': True,
                    'compression': True
                }
            }
            
            # Create and initialize bridge
            self.palantir_bridge = SpectrumPalantirBridge(palantir_config)
            
            # Initialize asynchronously (run in background)
            if self.config.palantir.enable_real_time:
                # Start background uploader in a separate thread
                import threading
                def start_background_uploader():
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    loop.run_until_complete(self.palantir_bridge.initialize())
                    loop.run_until_complete(self.palantir_bridge.start_background_uploader())
                
                self.palantir_thread = threading.Thread(target=start_background_uploader, daemon=True)
                self.palantir_thread.start()
                logger.info("Palantir background uploader started")
            else:
                # Synchronous initialization for testing
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                loop.run_until_complete(self.palantir_bridge.initialize())
                logger.info("Palantir bridge initialized (synchronous mode)")
            
            logger.info("Palantir integration initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize Palantir integration: {e}")
            self.palantir_bridge = None
            self.palantir_enabled = False
    
    def process_image(
        self,
        image: np.ndarray,
        save_intermediate: bool = None,
        return_intermediate: bool = False
    ) -> Dict[str, Any]:
        """
        Process a single image through the complete pipeline
        
        Args:
            image: Input image [H, W, C] in BGR format
            save_intermediate: Whether to save intermediate results
            return_intermediate: Whether to return intermediate results
            
        Returns:
            Dictionary with final results and optionally intermediate results
        """
        start_time = time.time()
        
        if save_intermediate is None:
            save_intermediate = self.config.save_intermediate
        
        # Store original image
        original_image = image.copy()
        
        # Step 1: Segmentation
        seg_start = time.time()
        mask = self._segment_image(image)
        seg_time = time.time() - seg_start
        
        # Step 2: Apply mask to isolate foreground
        masked_image = self._apply_mask_to_image(image, mask)
        
        # Step 3: Enhancement
        enh_start = time.time()
        enhanced_features = self._enhance_image(image, masked_image, mask)
        enh_time = time.time() - enh_start
        
        # Step 4: Feature Fusion
        fus_start = time.time()
        fused_features = self._fuse_features(
            original_image, enhanced_features['enhanced_rgb'], 
            enhanced_features['edge_map'], mask, 
            enhanced_features.get('gradient')
        )
        fus_time = time.time() - fus_start
        
        # Step 5: Detection
        det_start = time.time()
        detection_results = self._detect_objects(fused_features)
        det_time = time.time() - det_start
        
        # Step 6: Post-processing
        post_start = time.time()
        final_results = self._postprocess_results(
            detection_results, original_image, mask
        )
        post_time = time.time() - post_start
        
        # Update performance stats
        total_time = time.time() - start_time
        self._update_performance_stats(
            seg_time, enh_time, fus_time, det_time, post_time, total_time
        )
        
        # Prepare results
        results = {
            'final_detections': final_results,
            'processing_time': {
                'total': total_time,
                'segmentation': seg_time,
                'enhancement': enh_time,
                'fusion': fus_time,
                'detection': det_time,
                'postprocessing': post_time
            },
            'image_shape': image.shape
        }
        
        # Add intermediate results if requested
        if return_intermediate:
            results.update({
                'segmentation_mask': mask,
                'masked_image': masked_image,
                'enhanced_features': enhanced_features,
                'fused_features': fused_features,
                'raw_detections': detection_results
            })
        
        # Save intermediate results if requested
        if save_intermediate:
            self._save_intermediate_results(
                original_image, mask, masked_image, 
                enhanced_features, fused_features, final_results
            )
        
        # Upload detections to Palantir if enabled
        if self.palantir_enabled and self.palantir_bridge and final_results:
            self._upload_detections_to_palantir(final_results, image.shape)
        
        return results
    
    def _segment_image(self, image: np.ndarray) -> np.ndarray:
        """Perform image segmentation"""
        try:
            mask = self.segmentation_model.predict(image)
            refined_mask = self.mask_processor.clean_mask(mask)
            return refined_mask
        except Exception as e:
            logger.error(f"Segmentation failed: {e}")
            # Return empty mask as fallback
            return np.zeros(image.shape[:2], dtype=np.uint8)
    
    def _apply_mask_to_image(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Apply segmentation mask to image"""
        return self.mask_processor.apply_mask_to_image(image, mask)
    
    def _enhance_image(
        self, 
        original_image: np.ndarray, 
        masked_image: np.ndarray, 
        mask: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """Apply image enhancement"""
        enhanced_features = {}
        
        try:
            # CLAHE enhancement
            clahe_enhanced = self.clahe_processor.process_image(masked_image)
            
            # Spectral enhancement
            spectral_enhanced = self.spectral_enhancer.enhance_image(masked_image)
            
            # Edge detection
            edge_map = self.edge_detector.detect_edges(spectral_enhanced)
            
            # Gradient calculation
            if len(spectral_enhanced.shape) == 3:
                gray = cv2.cvtColor(spectral_enhanced, cv2.COLOR_BGR2GRAY)
            else:
                gray = spectral_enhanced
            
            grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
            gradient_magnitude = np.clip(gradient_magnitude, 0, 255).astype(np.uint8)
            
            enhanced_features.update({
                'enhanced_rgb': spectral_enhanced,
                'clahe_enhanced': clahe_enhanced,
                'edge_map': edge_map,
                'gradient': gradient_magnitude
            })
            
        except Exception as e:
            logger.error(f"Enhancement failed: {e}")
            # Fallback to basic features
            enhanced_features.update({
                'enhanced_rgb': masked_image,
                'clahe_enhanced': masked_image,
                'edge_map': np.zeros(masked_image.shape[:2], dtype=np.uint8),
                'gradient': np.zeros(masked_image.shape[:2], dtype=np.uint8)
            })
        
        return enhanced_features
    
    def _fuse_features(
        self,
        original_rgb: np.ndarray,
        enhanced_rgb: np.ndarray,
        edge_map: np.ndarray,
        mask: np.ndarray,
        gradient: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Fuse multiple feature representations"""
        try:
            stacked_features = self.feature_stacker.stack_features(
                original_rgb=original_rgb,
                enhanced_rgb=enhanced_rgb,
                edge_map=edge_map,
                mask=mask,
                gradient=gradient
            )
            return stacked_features
        except Exception as e:
            logger.error(f"Feature fusion failed: {e}")
            # Fallback to original RGB
            return original_rgb
    
    def _detect_objects(self, features: np.ndarray) -> Dict[str, Any]:
        """Perform object detection"""
        try:
            # Convert features to tensor
            detection_tensor = self.tensor_builder.build_detection_tensor(features)
            
            # Run detection
            results = self.detection_model.predict(
                detection_tensor,
                return_masks=True,
                return_confidence=True
            )
            
            return results
        except Exception as e:
            logger.error(f"Detection failed: {e}")
            # Return empty results
            return {
                'detections': [],
                'num_detections': 0,
                'has_masks': False
            }
    
    def _postprocess_results(
        self,
        detection_results: Dict[str, Any],
        original_image: np.ndarray,
        segmentation_mask: np.ndarray
    ) -> List[Dict[str, Any]]:
        """Apply post-processing to detection results"""
        try:
            # Apply adaptive NMS
            filtered_detections = self.adaptive_nms.apply_nms(
                detection_results['detections'],
                original_image.shape[:2]
            )
            
            # Apply contour refinement
            refined_detections = self.contour_refiner.refine_detections(
                filtered_detections,
                original_image
            )
            
            # Add segmentation information
            for detection in refined_detections:
                detection['segmentation_mask'] = segmentation_mask
            
            return refined_detections
            
        except Exception as e:
            logger.error(f"Post-processing failed: {e}")
            return detection_results.get('detections', [])
    
    def _upload_detections_to_palantir(self, detections: List[Dict[str, Any]], image_shape: Tuple[int, int, int]):
        """Upload detection results to Palantir Foundry"""
        try:
            for i, detection in enumerate(detections):
                # Convert detection to Palantir format
                detection_data = {
                    'class_name': detection.get('class_name', 'unknown'),
                    'confidence': detection.get('confidence', 0.0),
                    'bbox': detection.get('bbox', [0, 0, 0, 0]),
                    'image_path': f"image_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{i}",
                    'uav_id': 'UAV-SPECTRUM-001',
                    'threat_level': self._determine_threat_level(detection),
                    'position': self._generate_mock_position()
                }
                
                # Create spectrum detection
                spectrum_detection = create_spectrum_detection(detection_data)
                
                # Upload to Palantir (async in background)
                if self.config.palantir.enable_real_time:
                    # Queue for background upload
                    asyncio.run_coroutine_threadsafe(
                        self.palantir_bridge.queue_detection(spectrum_detection),
                        self.palantir_bridge.upload_queue._loop
                    )
                else:
                    # Synchronous upload
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    loop.run_until_complete(self.palantir_bridge.upload_detection(spectrum_detection))
                    loop.close()
            
            logger.info(f"Queued {len(detections)} detections for Palantir upload")
            
        except Exception as e:
            logger.error(f"Failed to upload detections to Palantir: {e}")
    
    def _determine_threat_level(self, detection: Dict[str, Any]) -> str:
        """Determine threat level based on detection confidence and class"""
        confidence = detection.get('confidence', 0.0)
        class_name = detection.get('class_name', '').lower()
        
        if 'military' in class_name and confidence > 0.8:
            return 'high'
        elif 'military' in class_name and confidence > 0.6:
            return 'medium'
        elif confidence > 0.7:
            return 'medium'
        else:
            return 'low'
    
    def _generate_mock_position(self) -> Dict[str, float]:
        """Generate mock GPS coordinates for testing"""
        import random
        return {
            'lat': 40.7128 + random.uniform(-0.1, 0.1),
            'lon': -74.0060 + random.uniform(-0.1, 0.1)
        }
    
    def get_palantir_metrics(self) -> Optional[Dict[str, Any]]:
        """Get Palantir integration metrics"""
        if self.palantir_bridge:
            return self.palantir_bridge.get_metrics()
        return None
    
    def process_batch(
        self,
        images: List[np.ndarray],
        save_intermediate: bool = None,
        return_intermediate: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Process a batch of images
        
        Args:
            images: List of input images
            save_intermediate: Whether to save intermediate results
            return_intermediate: Whether to return intermediate results
            
        Returns:
            List of processing results
        """
        results = []
        
        for image in tqdm(images, desc="Processing batch"):
            result = self.process_image(
                image, save_intermediate, return_intermediate
            )
            results.append(result)
        
        return results
    
    def process_video(
        self,
        video_path: str,
        output_path: Optional[str] = None,
        save_intermediate: bool = None,
        show_progress: bool = True
    ) -> Dict[str, Any]:
        """
        Process video file
        
        Args:
            video_path: Path to input video
            output_path: Path to save output video (optional)
            save_intermediate: Whether to save intermediate results
            show_progress: Whether to show progress bar
            
        Returns:
            Dictionary with processing results
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Setup video writer
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Process frames
        frame_results = []
        frame_iterator = tqdm(range(total_frames), desc="Processing video") if show_progress else range(total_frames)
        
        for frame_idx in frame_iterator:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process frame
            result = self.process_image(frame, save_intermediate=False, return_intermediate=True)
            
            # Visualize results
            vis_frame = self.visualize_results(frame, result['final_detections'])
            
            # Save frame
            if writer:
                writer.write(vis_frame)
            
            # Store results
            result['frame_index'] = frame_idx
            frame_results.append(result)
        
        # Cleanup
        cap.release()
        if writer:
            writer.release()
        
        return {
            'frame_results': frame_results,
            'total_frames': len(frame_results),
            'video_properties': {
                'fps': fps,
                'width': width,
                'height': height,
                'total_frames': total_frames
            },
            'output_path': output_path
        }
    
    def visualize_results(
        self,
        image: np.ndarray,
        detections: List[Dict[str, Any]],
        draw_masks: bool = True,
        draw_boxes: bool = True,
        draw_labels: bool = True
    ) -> np.ndarray:
        """
        Visualize detection results on image
        
        Args:
            image: Original image
            detections: Detection results
            draw_masks: Whether to draw segmentation masks
            draw_boxes: Whether to draw bounding boxes
            draw_labels: Whether to draw class labels
            
        Returns:
            Visualization image
        """
        return self.detection_model.visualize_detections(
            image,
            {'detections': detections},
            draw_boxes=draw_boxes,
            draw_masks=draw_masks,
            draw_labels=draw_labels
        )
    
    def _update_performance_stats(
        self,
        seg_time: float,
        enh_time: float,
        fus_time: float,
        det_time: float,
        post_time: float,
        total_time: float
    ):
        """Update performance statistics"""
        self.performance_stats['segmentation_time'] += seg_time
        self.performance_stats['enhancement_time'] += enh_time
        self.performance_stats['fusion_time'] += fus_time
        self.performance_stats['detection_time'] += det_time
        self.performance_stats['postprocessing_time'] += post_time
        self.performance_stats['total_processing_time'] += total_time
        self.performance_stats['total_images_processed'] += 1
    
    def _save_intermediate_results(
        self,
        original_image: np.ndarray,
        mask: np.ndarray,
        masked_image: np.ndarray,
        enhanced_features: Dict[str, np.ndarray],
        fused_features: np.ndarray,
        final_results: List[Dict[str, Any]]
    ):
        """Save intermediate processing results"""
        output_dir = Path(self.config.outputs_dir) / "pipeline" / "intermediate"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = int(time.time())
        
        # Save original image
        cv2.imwrite(str(output_dir / f"{timestamp}_01_original.jpg"), original_image)
        
        # Save segmentation mask
        cv2.imwrite(str(output_dir / f"{timestamp}_02_mask.png"), mask)
        
        # Save masked image
        cv2.imwrite(str(output_dir / f"{timestamp}_03_masked.jpg"), masked_image)
        
        # Save enhanced features
        cv2.imwrite(str(output_dir / f"{timestamp}_04_enhanced.jpg"), 
                  enhanced_features['enhanced_rgb'])
        cv2.imwrite(str(output_dir / f"{timestamp}_05_edges.png"), 
                  enhanced_features['edge_map'])
        
        # Save fused features visualization
        fused_vis = self.feature_stacker.visualize_features(fused_features)
        cv2.imwrite(str(output_dir / f"{timestamp}_06_fused.jpg"), fused_vis)
        
        # Save final visualization
        final_vis = self.visualize_results(original_image, final_results)
        cv2.imwrite(str(output_dir / f"{timestamp}_07_final.jpg"), final_vis)
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get performance statistics"""
        stats = self.performance_stats.copy()
        
        if stats['total_images_processed'] > 0:
            total_processed = stats['total_images_processed']
            stats['average_total_time'] = stats['total_processing_time'] / total_processed
            stats['average_segmentation_time'] = stats['segmentation_time'] / total_processed
            stats['average_enhancement_time'] = stats['enhancement_time'] / total_processed
            stats['average_fusion_time'] = stats['fusion_time'] / total_processed
            stats['average_detection_time'] = stats['detection_time'] / total_processed
            stats['average_postprocessing_time'] = stats['postprocessing_time'] / total_processed
            stats['fps'] = total_processed / stats['total_processing_time'] if stats['total_processing_time'] > 0 else 0
        
        return stats
    
    def reset_performance_stats(self):
        """Reset performance statistics"""
        self.performance_stats = {
            'total_processing_time': 0,
            'segmentation_time': 0,
            'enhancement_time': 0,
            'fusion_time': 0,
            'detection_time': 0,
            'postprocessing_time': 0,
            'total_images_processed': 0
        }
    
    def save_pipeline_state(self, save_path: str):
        """Save pipeline state and configuration"""
        state = {
            'config': self.config.__dict__,
            'performance_stats': self.get_performance_stats(),
            'timestamp': time.time()
        }
        
        import json
        with open(save_path, 'w') as f:
            json.dump(state, f, indent=2, default=str)
        
        logger.info(f"Pipeline state saved to {save_path}")
    
    def get_pipeline_info(self) -> Dict[str, Any]:
        """Get comprehensive pipeline information"""
        return {
            'config': self.config.__dict__,
            'components': {
                'segmentation': {
                    'model_type': self.config.segmentation.model_type,
                    'device': self.config.device
                },
                'detection': {
                    'model_size': self.config.detection.model_size,
                    'confidence_threshold': self.config.detection.confidence_threshold
                }
            },
            'performance': self.get_performance_stats()
        }


def create_pipeline(config: Optional[PipelineConfig] = None) -> SegmentationDetectionPipeline:
    """
    Factory function to create pipeline instance
    
    Args:
        config: Pipeline configuration
        
    Returns:
        SegmentationDetectionPipeline instance
    """
    return SegmentationDetectionPipeline(config)
