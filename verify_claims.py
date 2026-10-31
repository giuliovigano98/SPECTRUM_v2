#!/usr/bin/env python3
"""
Claims Verification Script
Runs all performance verification systems to verify MILCOM paper claims
"""

import os
import sys
import logging
from pathlib import Path

# Add project paths
sys.path.append(str(Path(__file__).parent))

from comprehensive_benchmark import ComprehensiveBenchmark

def main():
    """Main verification script"""
    print("=" * 80)
    print("MILCOM PAPER CLAIMS VERIFICATION")
    print("=" * 80)
    print()
    print("This script will verify all claims made in the MILCOM paper:")
    print("1. TRL-4 laboratory validation")
    print("2. Detection performance analysis")
    print("3. Network performance analysis") 
    print("4. Palantir integration impact")
    print("5. Comparison with state-of-the-art")
    print()
    print("All placeholder values will be replaced with actual measurements.")
    print()
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # Check if test data exists
    test_images_path = Path("DS2/test/images")
    test_labels_path = Path("DS2/test/labels")
    
    if not test_images_path.exists():
        print(f"❌ ERROR: Test images not found at {test_images_path}")
        print("Please ensure DS2 test dataset is available")
        return False
    
    if not test_labels_path.exists():
        print(f"❌ ERROR: Test labels not found at {test_labels_path}")
        print("Please ensure DS2 test dataset is available")
        return False
    
    print(f"✅ Found test data: {len(list(test_images_path.glob('*.jpg')))} images")
    print()
    
    # Configure benchmark
    config = {
        'test_images_path': str(test_images_path),
        'test_labels_path': str(test_labels_path),
        'max_test_images': 100,  # Use more images for better accuracy
        'yolov8_model_path': 'yolov8s.pt',
        'confidence_threshold': 0.25,
        'iou_threshold': 0.45,
        'device': 'cpu',  # Change to 'cuda' if GPU available
        'output_dir': 'verification_results',
        'generate_reports': True
    }
    
    # Run comprehensive verification
    print("Starting comprehensive verification...")
    print("This may take several minutes...")
    print()
    
    try:
        benchmark = ComprehensiveBenchmark(config)
        results = benchmark.run_full_benchmark()
        
        print("\n" + "=" * 80)
        print("VERIFICATION COMPLETE")
        print("=" * 80)
        print()
        
        # Display summary
        print("CLAIMS VERIFICATION SUMMARY:")
        print()
        
        # TRL-4 Validation
        trl4_status = results.trl4_results.get('overall_trl4_status', 'UNKNOWN')
        trl4_verified = results.trl4_results.get('claim_verification', {}).get('trl4_validation_claim', {}).get('verified', False)
        print(f"🔬 TRL-4 Laboratory Validation: {'✅ VERIFIED' if trl4_verified else '❌ NOT VERIFIED'} ({trl4_status})")
        
        # YOLOv8 Improvement
        yolo_improvement = results.comparison_results.get('improvements', {}).get('f1_score_improvement_pct', 0.0)
        yolo_verified = results.comparison_results.get('claim_verification', {}).get('yolov8_improvement_claim', {}).get('verified', False)
        print(f"📊 YOLOv8 Improvement (52% claim): {'✅ VERIFIED' if yolo_verified else '❌ NOT VERIFIED'} ({yolo_improvement:+.1f}%)")
        
        # Processing Speed
        speed_verified = results.comparison_results.get('claim_verification', {}).get('processing_speed_claim', {}).get('verified', False)
        speedup = results.comparison_results.get('claim_verification', {}).get('processing_speed_claim', {}).get('actual_speedup', 0.0)
        print(f"⚡ Processing Speed (2-3x claim): {'✅ VERIFIED' if speed_verified else '❌ NOT VERIFIED'} ({speedup:.1f}x)")
        
        # Camouflage Detection
        soldier_recall = results.camouflage_results.get('claim_verification', {}).get('camouflaged_soldiers_claim', {}).get('actual', 0.0)
        soldier_verified = results.camouflage_results.get('claim_verification', {}).get('camouflaged_soldiers_claim', {}).get('verified', False)
        print(f"🎯 Camouflaged Soldiers (92% claim): {'✅ VERIFIED' if soldier_verified else '❌ NOT VERIFIED'} ({soldier_recall:.1f}%)")
        
        vehicle_recall = results.camouflage_results.get('claim_verification', {}).get('camouflaged_vehicles_claim', {}).get('actual', 0.0)
        vehicle_verified = results.camouflage_results.get('claim_verification', {}).get('camouflaged_vehicles_claim', {}).get('verified', False)
        print(f"🚗 Camouflaged Vehicles (89% claim): {'✅ VERIFIED' if vehicle_verified else '❌ NOT VERIFIED'} ({vehicle_recall:.1f}%)")
        
        print()
        
        # Overall status
        all_verified = all([trl4_verified, yolo_verified, speed_verified, soldier_verified, vehicle_verified])
        
        if all_verified:
            print("🎉 ALL CLAIMS VERIFIED! The MILCOM paper claims are supported by actual measurements.")
        else:
            print("⚠️  SOME CLAIMS NOT VERIFIED. Review the detailed reports for specific issues.")
        
        print()
        print("📁 Detailed reports saved to:", config['output_dir'])
        print()
        print("Key files generated:")
        print(f"  - {config['output_dir']}/comprehensive_benchmark_{results.timestamp}.md")
        print(f"  - {config['output_dir']}/benchmark_results_{results.timestamp}.json")
        print()
        
        print("Next steps:")
        if all_verified:
            print("  ✅ Use verified metrics in MILCOM paper")
            print("  ✅ Include performance comparison tables")
            print("  ✅ Add TRL-4 validation evidence")
        else:
            print("  🔧 Fix failing verification tests")
            print("  📝 Update paper claims to match actual performance")
            print("  🔄 Re-run verification after improvements")
        
        return all_verified
        
    except Exception as e:
        print(f"❌ ERROR during verification: {e}")
        logging.error(f"Verification failed: {e}", exc_info=True)
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
