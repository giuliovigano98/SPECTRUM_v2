#!/usr/bin/env python3
"""
Simple pipeline test script
"""

import sys
import cv2
import numpy as np
from pathlib import Path

def test_pipeline():
    """Test the pipeline with a sample image"""
    print("🔧 Testing Advanced Segmentation-Detection Pipeline")
    print("=" * 50)
    
    try:
        # Import pipeline
        from pipeline.core.complete_pipeline import create_pipeline
        print("✅ Pipeline imports successful")
        
        # Create pipeline
        pipeline = create_pipeline()
        print("✅ Pipeline initialization successful")
        
        # Get a test image from DS2 validation set
        test_image_path = "DS2/val/images/002684.jpg"
        if not Path(test_image_path).exists():
            print(f"❌ Test image not found: {test_image_path}")
            return False
        
        # Load image
        image = cv2.imread(test_image_path)
        if image is None:
            print(f"❌ Failed to load image: {test_image_path}")
            return False
        
        print(f"✅ Loaded test image: {test_image_path}")
        print(f"   Image shape: {image.shape}")
        
        # Process image
        print("🚀 Processing image through pipeline...")
        results = pipeline.process_image(image, return_intermediate=True)
        
        # Display results
        print("✅ Pipeline processing successful!")
        print(f"   Total detections: {len(results.get('final_detections', []))}")
        
        if results.get('final_detections'):
            for i, detection in enumerate(results['final_detections'][:5]):  # Show first 5
                print(f"   Detection {i+1}: {detection['class_name']} (confidence: {detection.get('confidence', 'N/A'):.3f})")
        
        # Save result visualization
        output_path = "test_pipeline_result.jpg"
        vis_image = pipeline.visualize_results(image, results['final_detections'])
        cv2.imwrite(output_path, vis_image)
        print(f"✅ Result saved to: {output_path}")
        
        return True
        
    except Exception as e:
        print(f"❌ Pipeline test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_pipeline()
    print("\n" + "=" * 50)
    if success:
        print("🎉 Pipeline test completed successfully!")
        print("   The pipeline is ready for user image testing.")
    else:
        print("❌ Pipeline test failed. Check the errors above.")
