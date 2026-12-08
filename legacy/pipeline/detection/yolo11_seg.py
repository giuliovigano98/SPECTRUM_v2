"""
YOLOv11-Seg Detection Module

Advanced YOLOv11-seg detector with custom training capabilities
for military object detection with segmentation support.
"""

import torch
import torch.nn as nn
import numpy as np
import cv2
from typing import List, Dict, Optional, Tuple, Any, Union
from pathlib import Path
import logging

try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False
    logging.warning("Ultralytics not available. Install with: pip install ultralytics")

logger = logging.getLogger(__name__)


class YOLO11SegDetector:
    """
    YOLOv11-seg detector with enhanced capabilities for military object detection
    """
    
    def __init__(
        self,
        model_size: str = "s",
        pretrained_weights: Optional[str] = None,
        device: str = "auto",
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        max_detections: int = 300,
        class_names: Optional[Dict[int, str]] = None
    ):
        """
        Initialize YOLOv11-seg detector
        
        Args:
            model_size: Model size ('n', 's', 'm', 'l', 'x')
            pretrained_weights: Path to pretrained weights
            device: Device to run inference on
            confidence_threshold: Confidence threshold for detections
            iou_threshold: IoU threshold for NMS
            max_detections: Maximum number of detections
            class_names: Dictionary mapping class IDs to names
        """
        if not ULTRALYTICS_AVAILABLE:
            raise ImportError(
                "Ultralytics not available. Install with: pip install ultralytics"
            )
        
        self.model_size = model_size
        self.pretrained_weights = pretrained_weights
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.max_detections = max_detections
        
        # Default class names for military objects
        if class_names is None:
            self.class_names = {
                0: "camouflage_soldier",
                1: "weapon", 
                2: "military_tank",
                3: "military_truck",
                4: "military_vehicle",
                5: "civilian",
                6: "soldier",
                7: "civilian_vehicle",
                8: "military_artillery",
                9: "trench",
                10: "military_aircraft",
                11: "military_warship"
            }
        else:
            self.class_names = class_names
        
        # Auto-detect device
        if device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device
        
        # Load model
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load YOLOv11-seg model"""
        try:
            if self.pretrained_weights and Path(self.pretrained_weights).exists():
                # Load custom weights
                self.model = YOLO(self.pretrained_weights)
                logger.info(f"Loaded YOLOv11-seg from {self.pretrained_weights}")
            else:
                # Load pretrained YOLOv11-seg
                model_name = f"yolov11{self.model_size}-seg.pt"
                self.model = YOLO(model_name)
                logger.info(f"Loaded pretrained YOLOv11-seg {self.model_size}")
            
            # Move to device
            self.model.to(self.device)
            
        except Exception as e:
            logger.error(f"Failed to load YOLOv11-seg model: {e}")
            # Fallback to YOLOv8-seg if YOLOv11 not available
            try:
                model_name = f"yolov8{self.model_size}-seg.pt"
                self.model = YOLO(model_name)
                self.model.to(self.device)
                logger.info(f"Fallback: Loaded YOLOv8-seg {self.model_size}")
            except Exception as e2:
                raise RuntimeError(f"Failed to load any YOLO model: {e2}")
    
    def predict(
        self,
        image: Union[np.ndarray, torch.Tensor],
        return_masks: bool = True,
        return_confidence: bool = True,
        verbose: bool = False
    ) -> Dict[str, Any]:
        """
        Perform object detection and segmentation
        
        Args:
            image: Input image [H, W, C] or tensor [1, C, H, W]
            return_masks: Whether to return segmentation masks
            return_confidence: Whether to return confidence scores
            verbose: Whether to print verbose output
            
        Returns:
            Dictionary with detection results
        """
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        # Convert tensor to numpy if needed
        if isinstance(image, torch.Tensor):
            if len(image.shape) == 4:
                image = image.squeeze(0)
            image = image.cpu().numpy().transpose(1, 2, 0)
            image = (image * 255).astype(np.uint8)
        
        # Perform inference
        results = self.model(
            image,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            max_det=self.max_detections,
            verbose=verbose,
            device=self.device
        )
        
        # Process results
        detections = self._process_results(results[0], return_masks, return_confidence)
        
        return detections
    
    def _process_results(
        self,
        result,
        return_masks: bool = True,
        return_confidence: bool = True
    ) -> Dict[str, Any]:
        """
        Process YOLO results into standardized format
        
        Args:
            result: YOLO result object
            return_masks: Whether to return segmentation masks
            return_confidence: Whether to return confidence scores
            
        Returns:
            Dictionary with processed results
        """
        # Extract boxes
        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()  # [N, 4]
            confidences = result.boxes.conf.cpu().numpy()  # [N]
            class_ids = result.boxes.cls.cpu().numpy().astype(int)  # [N]
        else:
            boxes = np.array([])
            confidences = np.array([])
            class_ids = np.array([])
        
        # Extract masks
        masks = None
        if return_masks and hasattr(result, 'masks') and result.masks is not None:
            masks = result.masks.data.cpu().numpy()  # [N, H, W]
        
        # Create detection list
        detections = []
        for i in range(len(boxes)):
            detection = {
                'bbox': boxes[i].tolist(),  # [x1, y1, x2, y2]
                'class_id': int(class_ids[i]),
                'class_name': self.class_names.get(int(class_ids[i]), 'unknown'),
                'confidence': float(confidences[i]) if return_confidence else None
            }
            
            if masks is not None and i < len(masks):
                detection['mask'] = masks[i]
            
            detections.append(detection)
        
        # Create results dictionary
        results_dict = {
            'detections': detections,
            'num_detections': len(detections),
            'image_shape': result.orig_shape
        }
        
        if masks is not None:
            results_dict['has_masks'] = True
        else:
            results_dict['has_masks'] = False
        
        return results_dict
    
    def predict_batch(
        self,
        images: List[Union[np.ndarray, torch.Tensor]],
        return_masks: bool = True,
        return_confidence: bool = True,
        batch_size: int = 8
    ) -> List[Dict[str, Any]]:
        """
        Perform batch inference
        
        Args:
            images: List of input images
            return_masks: Whether to return segmentation masks
            return_confidence: Whether to return confidence scores
            batch_size: Batch size for processing
            
        Returns:
            List of detection results
        """
        all_results = []
        
        # Process in batches
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            
            # Convert tensors to numpy if needed
            batch_np = []
            for img in batch:
                if isinstance(img, torch.Tensor):
                    if len(img.shape) == 4:
                        img = img.squeeze(0)
                    img = img.cpu().numpy().transpose(1, 2, 0)
                    img = (img * 255).astype(np.uint8)
                batch_np.append(img)
            
            # Perform batch inference
            results = self.model(
                batch_np,
                conf=self.confidence_threshold,
                iou=self.iou_threshold,
                max_det=self.max_detections,
                verbose=False,
                device=self.device
            )
            
            # Process results
            for result in results:
                detections = self._process_results(result, return_masks, return_confidence)
                all_results.append(detections)
        
        return all_results
    
    def train(
        self,
        data_config: str,
        epochs: int = 100,
        batch_size: int = 16,
        learning_rate: float = 1e-4,
        image_size: int = 640,
        save_dir: str = "runs/train",
        project_name: str = "military_detection",
        experiment_name: str = "yolo11_seg_custom"
    ) -> Dict[str, Any]:
        """
        Train YOLOv11-seg model on custom dataset
        
        Args:
            data_config: Path to dataset configuration file
            epochs: Number of training epochs
            batch_size: Batch size
            learning_rate: Learning rate
            image_size: Image size for training
            save_dir: Directory to save results
            project_name: Project name
            experiment_name: Experiment name
            
        Returns:
            Dictionary with training results
        """
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        # Training configuration
        training_config = {
            'data': data_config,
            'epochs': epochs,
            'batch': batch_size,
            'lr0': learning_rate,
            'imgsz': image_size,
            'device': self.device,
            'project': save_dir,
            'name': f"{project_name}/{experiment_name}",
            'exist_ok': True,
            'save': True,
            'save_period': 10,
            'cache': True,
            'workers': 4,
            'patience': 50,
            'optimizer': 'AdamW',
            'lr_scheduler': 'cosine',
            'augment': True,
            'hsv_h': 0.015,
            'hsv_s': 0.7,
            'hsv_v': 0.4,
            'degrees': 0.0,
            'translate': 0.1,
            'scale': 0.5,
            'shear': 0.0,
            'perspective': 0.0,
            'flipud': 0.0,
            'fliplr': 0.5,
            'mosaic': 1.0,
            'mixup': 0.0,
            'copy_paste': 0.0
        }
        
        # Start training
        try:
            results = self.model.train(**training_config)
            
            # Return training results
            return {
                'success': True,
                'results': results,
                'model_path': str(results.save_dir / 'weights' / 'best.pt'),
                'training_config': training_config
            }
            
        except Exception as e:
            logger.error(f"Training failed: {e}")
            return {
                'success': False,
                'error': str(e),
                'training_config': training_config
            }
    
    def validate(
        self,
        data_config: str,
        image_size: int = 640,
        batch_size: int = 16
    ) -> Dict[str, Any]:
        """
        Validate model on dataset
        
        Args:
            data_config: Path to dataset configuration file
            image_size: Image size for validation
            batch_size: Batch size
            
        Returns:
            Dictionary with validation metrics
        """
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        try:
            # Run validation
            metrics = self.model.val(
                data=data_config,
                imgsz=image_size,
                batch=batch_size,
                device=self.device,
                split='val'
            )
            
            # Extract metrics
            validation_results = {
                'success': True,
                'map50': float(metrics.box.map50),
                'map50_95': float(metrics.box.map),
                'precision': float(metrics.box.mp),
                'recall': float(metrics.box.mr),
                'f1': float(2 * metrics.box.mp * metrics.box.mr / (metrics.box.mp + metrics.box.mr)) if (metrics.box.mp + metrics.box.mr) > 0 else 0,
                'class_ap50': metrics.box.ap50.tolist() if hasattr(metrics.box.ap50, 'tolist') else [],
                'class_ap50_95': metrics.box.ap.tolist() if hasattr(metrics.box.ap, 'tolist') else [],
                'class_names': list(self.class_names.values())
            }
            
            return validation_results
            
        except Exception as e:
            logger.error(f"Validation failed: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def export_model(
        self,
        format: str = "onnx",
        output_path: Optional[str] = None,
        simplify: bool = True
    ) -> Dict[str, Any]:
        """
        Export model to different formats
        
        Args:
            format: Export format ('onnx', 'torchscript', 'coreml', 'tensorrt')
            output_path: Path to save exported model
            simplify: Whether to simplify ONNX model
            
        Returns:
            Dictionary with export results
        """
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        try:
            # Export model
            exported_path = self.model.export(
                format=format,
                imgsz=640,
                simplify=simplify,
                device=self.device
            )
            
            return {
                'success': True,
                'exported_path': str(exported_path),
                'format': format
            }
            
        except Exception as e:
            logger.error(f"Export failed: {e}")
            return {
                'success': False,
                'error': str(e),
                'format': format
            }
    
    def visualize_detections(
        self,
        image: np.ndarray,
        detections: Dict[str, Any],
        draw_boxes: bool = True,
        draw_masks: bool = True,
        draw_labels: bool = True,
        line_thickness: int = 2,
        font_scale: float = 0.5
    ) -> np.ndarray:
        """
        Visualize detection results on image
        
        Args:
            image: Input image
            detections: Detection results
            draw_boxes: Whether to draw bounding boxes
            draw_masks: Whether to draw segmentation masks
            draw_labels: Whether to draw class labels
            line_thickness: Line thickness for boxes
            font_scale: Font scale for labels
            
        Returns:
            Image with visualizations
        """
        vis_image = image.copy()
        
        for detection in detections['detections']:
            bbox = detection['bbox']
            class_id = detection['class_id']
            class_name = detection['class_name']
            confidence = detection.get('confidence', 0.0)
            
            # Draw mask
            if draw_masks and 'mask' in detection:
                mask = detection['mask']
                # Create colored overlay
                color = self._get_class_color(class_id)
                overlay = np.zeros_like(vis_image)
                overlay[mask > 0.5] = color
                vis_image = cv2.addWeighted(vis_image, 0.7, overlay, 0.3, 0)
            
            # Draw bounding box
            if draw_boxes:
                color = self._get_class_color(class_id)
                x1, y1, x2, y2 = map(int, bbox)
                cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, line_thickness)
            
            # Draw label
            if draw_labels:
                label = f"{class_name}"
                if confidence is not None:
                    label += f" {confidence:.2f}"
                
                color = self._get_class_color(class_id)
                x1, y1, x2, y2 = map(int, bbox)
                
                # Calculate text size
                (text_width, text_height), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
                )
                
                # Draw background rectangle
                cv2.rectangle(
                    vis_image,
                    (x1, y1 - text_height - baseline - 5),
                    (x1 + text_width, y1),
                    color,
                    -1
                )
                
                # Draw text
                cv2.putText(
                    vis_image,
                    label,
                    (x1, y1 - baseline - 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    (255, 255, 255),
                    1
                )
        
        return vis_image
    
    def _get_class_color(self, class_id: int) -> Tuple[int, int, int]:
        """Get color for class ID"""
        colors = [
            (255, 0, 0),    # Red
            (0, 255, 0),    # Green
            (0, 0, 255),    # Blue
            (255, 255, 0),  # Yellow
            (255, 0, 255),  # Magenta
            (0, 255, 255),  # Cyan
            (128, 0, 128),  # Purple
            (255, 165, 0),  # Orange
            (0, 128, 128),  # Teal
            (128, 128, 0),  # Olive
            (128, 0, 0),    # Maroon
            (0, 0, 128)     # Navy
        ]
        return colors[class_id % len(colors)]
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded model
        
        Returns:
            Dictionary with model information
        """
        info = {
            'model_size': self.model_size,
            'device': self.device,
            'confidence_threshold': self.confidence_threshold,
            'iou_threshold': self.iou_threshold,
            'max_detections': self.max_detections,
            'num_classes': len(self.class_names),
            'class_names': self.class_names,
            'model_loaded': self.model is not None
        }
        
        if self.model is not None:
            # Get model parameters count
            if hasattr(self.model.model, 'parameters'):
                total_params = sum(p.numel() for p in self.model.model.parameters())
                trainable_params = sum(p.numel() for p in self.model.model.parameters() if p.requires_grad)
                info['total_parameters'] = total_params
                info['trainable_parameters'] = trainable_params
        
        return info
    
    def update_thresholds(
        self,
        confidence_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None
    ):
        """
        Update detection thresholds
        
        Args:
            confidence_threshold: New confidence threshold
            iou_threshold: New IoU threshold
        """
        if confidence_threshold is not None:
            self.confidence_threshold = confidence_threshold
        
        if iou_threshold is not None:
            self.iou_threshold = iou_threshold
    
    def save_model(self, save_path: str):
        """
        Save model weights
        
        Args:
            save_path: Path to save model weights
        """
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        self.model.save(save_path)
        logger.info(f"Model saved to {save_path}")


def create_yolo11_detector(
    model_size: str = "s",
    pretrained_weights: Optional[str] = None,
    device: str = "auto",
    confidence_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    max_detections: int = 300,
    class_names: Optional[Dict[int, str]] = None
) -> YOLO11SegDetector:
    """
    Factory function to create YOLOv11-seg detector
    
    Args:
        model_size: Model size
        pretrained_weights: Path to pretrained weights
        device: Device to run inference on
        confidence_threshold: Confidence threshold
        iou_threshold: IoU threshold
        max_detections: Maximum detections
        class_names: Class name mapping
        
    Returns:
        YOLO11SegDetector instance
    """
    return YOLO11SegDetector(
        model_size=model_size,
        pretrained_weights=pretrained_weights,
        device=device,
        confidence_threshold=confidence_threshold,
        iou_threshold=iou_threshold,
        max_detections=max_detections,
        class_names=class_names
    )
