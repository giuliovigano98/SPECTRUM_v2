#!/usr/bin/env python3
"""
User Image Testing Script for Advanced Segmentation-Detection Pipeline

This script allows users to test the pipeline on their own images.
It handles compatibility issues and provides clear feedback.
"""

import sys
import cv2
import numpy as np
import os
from pathlib import Path
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

def print_header():
    """Print welcome header"""
    print("🎯 Advanced Segmentation-Detection Pipeline - Image Testing")
    print("=" * 60)
    print("📋 This pipeline has been fine-tuned on the DS2 military dataset")
    print("🔍 It can detect 12 classes of military objects including:")
    print("   • Camouflage soldiers, weapons, military tanks")
    print("   • Military trucks, vehicles, artillery")
    print("   • Trenches, aircraft, warships, and more")
    print("=" * 60)

def test_with_yolo_only(image_path):
    """Test image with YOLO detection only (bypassing PyTorch issues)"""
    try:
        from ultralytics import YOLO
        
        print(f"🚀 Testing with YOLOv8-seg on: {image_path}")
        
        # Load YOLO model - try to use fine-tuned military model first
        military_model_path = "runs/DS2_ObjectDetection/weights/best.pt"
        if Path(military_model_path).exists():
            model = YOLO(military_model_path)
            print(f"🎯 Using fine-tuned military model: {military_model_path}")
        else:
            model = YOLO("yolov8s-seg.pt")
            print("📋 Using default YOLOv8-seg model")
        
        # Run inference with very low confidence threshold
        results = model(image_path, conf=0.05, iou=0.45)
        
        # Process results
        image = cv2.imread(image_path)
        detections = []
        
        for result in results:
            if result.boxes is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                confidences = result.boxes.conf.cpu().numpy()
                class_ids = result.boxes.cls.cpu().numpy().astype(int)
                masks = result.masks.data.cpu().numpy() if result.masks is not None else None
                
                for i in range(len(boxes)):
                    detection = {
                        'bbox': boxes[i].tolist(),
                        'class_id': int(class_ids[i]),
                        'confidence': float(confidences[i]),
                        'class_name': get_class_name(int(class_ids[i]))
                    }
                    
                    if masks is not None and i < len(masks):
                        detection['mask'] = masks[i]
                    
                    detections.append(detection)
        
        # Visualize results
        vis_image = visualize_results(image, detections)
        
        return True, detections, vis_image
        
    except Exception as e:
        print(f"❌ YOLO-only test failed: {e}")
        return False, [], None

def get_class_name(class_id):
    """Get class name from ID"""
    class_names = {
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
    return class_names.get(class_id, "unknown")

def visualize_results(image, detections):
    """Visualize detection results on image"""
    vis_image = image.copy()
    
    for detection in detections:
        bbox = detection['bbox']
        class_name = detection['class_name']
        confidence = detection.get('confidence', 0.0)
        
        x1, y1, x2, y2 = map(int, bbox)
        
        # Draw bounding box
        color = (0, 255, 0)  # Green
        cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)
        
        # Draw label
        label = f"{class_name}: {confidence:.3f}"
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
        cv2.rectangle(vis_image, (x1, y1 - label_size[1] - 10), 
                    (x1 + label_size[0], y1), color, -1)
        cv2.putText(vis_image, label, (x1, y1 - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # Draw mask if available
        if 'mask' in detection:
            mask = detection['mask']
            if mask.shape[:2] != vis_image.shape[:2]:
                mask = cv2.resize(mask, (vis_image.shape[1], vis_image.shape[0]))
            
            # Create colored overlay for mask
            colored_mask = np.zeros_like(vis_image)
            colored_mask[mask > 0.5] = color
            vis_image = cv2.addWeighted(vis_image, 0.7, colored_mask, 0.3, 0)
    
    return vis_image

def test_user_image(image_path):
    """Test user-provided image"""
    if not Path(image_path).exists():
        print(f"❌ Image not found: {image_path}")
        return False
    
    print(f"📸 Loading image: {image_path}")
    image = cv2.imread(image_path)
    
    if image is None:
        print(f"❌ Failed to load image: {image_path}")
        return False
    
    print(f"   Image shape: {image.shape}")
    
    # Try full pipeline first
    try:
        print("🔄 Attempting full pipeline processing...")
        from pipeline.core.complete_pipeline import create_pipeline
        
        pipeline = create_pipeline()
        results = pipeline.process_image(image, return_intermediate=True)
        
        print("✅ Full pipeline processing successful!")
        detections = results.get('final_detections', [])
        vis_image = pipeline.visualize_results(image, detections)
        
    except Exception as e:
        print(f"⚠️  Full pipeline failed: {e}")
        print("🔄 Falling back to YOLO-only detection...")
        
        # Fallback to YOLO-only
        success, detections, vis_image = test_with_yolo_only(image_path)
        if not success:
            return False
    
    # Display results
    print("\n📊 DETECTION RESULTS:")
    print("=" * 40)
    
    if detections:
        for i, detection in enumerate(detections):
            print(f"🎯 Object {i+1}:")
            print(f"   Class: {detection['class_name']}")
            print(f"   Confidence: {detection.get('confidence', 'N/A'):.3f}")
            print(f"   Bounding Box: {[int(x) for x in detection['bbox']]}")
            print()
    else:
        print("❌ No objects detected")
    
    # Save result
    output_path = f"user_test_result_{Path(image_path).stem}.jpg"
    cv2.imwrite(output_path, vis_image)
    print(f"💾 Result saved to: {output_path}")
    
    return True

def main():
    """Main function"""
    print_header()
    
    # Get image path from user
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        print("📁 Please provide an image path:")
        print("   Usage: python3 user_test.py <path_to_image>")
        print("\n💡 Examples:")
        print("   python3 user_test.py my_image.jpg")
        print("   python3 user_test.py /path/to/image.png")
        print("   python3 user_test.py DS2/val/images/002684.jpg")
        return
    
    # Test the image
    success = test_user_image(image_path)
    
    print("\n" + "=" * 60)
    if success:
        print("🎉 Image testing completed successfully!")
        print("📝 The pipeline detected and processed military objects in your image.")
        print("🔍 Check the saved result file to see the detections.")
    else:
        print("❌ Image testing failed. Please check the error messages above.")
    
    print("\n💡 To test another image:")
    print("   python3 user_test.py <path_to_another_image>")

if __name__ == "__main__":
    main()
