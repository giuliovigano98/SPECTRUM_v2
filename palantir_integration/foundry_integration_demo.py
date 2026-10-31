#!/usr/bin/env python3
"""
Simplified Foundry Integration Demo
Uses foundry-ml SDK for direct integration with Palantir Foundry
"""

import asyncio
import json
import logging
import time
import uuid
import os
from datetime import datetime
from typing import Dict, List, Any
from dataclasses import dataclass, asdict
from enum import Enum

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ThreatLevel(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

@dataclass
class DetectionResult:
    """Simple detection result for demo"""
    detection_id: str
    timestamp: datetime
    uav_id: str
    object_class: str
    confidence: float
    threat_level: str
    position: Dict[str, float]

class FoundryIntegrationDemo:
    """Simplified Foundry integration demo"""
    
    def __init__(self):
        self.detection_count = 0
        self.processing_fps = 10
        self.running = False
        self.detections_buffer = []
        
        logger.info("Foundry Integration Demo initialized")
    
    def process_frame(self, frame_data: Any) -> List[DetectionResult]:
        """Process frame and return detections (simulated)"""
        try:
            # Simulate detection processing
            detections = []
            
            # Simulate finding different types of objects
            import random
            
            # Random number of detections (0-3)
            num_detections = random.randint(0, 3)
            
            for i in range(num_detections):
                self.detection_count += 1
                
                # Object types with different threat levels
                object_types = [
                    ("military_tank", ThreatLevel.HIGH.value),
                    ("camouflage_soldier", ThreatLevel.CRITICAL.value),
                    ("soldier", ThreatLevel.MEDIUM.value),
                    ("military_truck", ThreatLevel.MEDIUM.value),
                    ("weapon", ThreatLevel.LOW.value)
                ]
                
                obj_class, threat_level = random.choice(object_types)
                
                detection = DetectionResult(
                    detection_id=f"DET_{self.detection_count:06d}",
                    timestamp=datetime.now(),
                    uav_id="UAV_MILITARY_001",
                    object_class=obj_class,
                    confidence=random.uniform(0.7, 0.95),
                    threat_level=threat_level,
                    position={
                        "lat": 40.7128 + random.uniform(-0.01, 0.01),
                        "lon": -74.0060 + random.uniform(-0.01, 0.01)
                    }
                )
                
                detections.append(detection)
            
            logger.info(f"Processed frame: {len(detections)} detections")
            return detections
        
        except Exception as e:
            logger.error(f"Frame processing failed: {e}")
            return []
    
    def create_foundry_dataset(self, detections: List[DetectionResult]) -> Dict[str, Any]:
        """Create Foundry-compatible dataset"""
        try:
            # Convert detections to Foundry format
            features = []
            
            for detection in detections:
                feature = {
                    "type": "Feature",
                    "geometry": {
                        "type": "Point",
                        "coordinates": [
                            detection.position["lon"],
                            detection.position["lat"]
                        ]
                    },
                    "properties": {
                        "detection_id": detection.detection_id,
                        "timestamp": detection.timestamp.isoformat(),
                        "uav_id": detection.uav_id,
                        "object_class": detection.object_class,
                        "confidence": detection.confidence,
                        "threat_level": detection.threat_level,
                        "source": "military_computer_vision_v1.0",
                        "classification": "NATO_SECRET"
                    }
                }
                features.append(feature)
            
            dataset = {
                "type": "FeatureCollection",
                "features": features,
                "metadata": {
                    "generated_at": datetime.now().isoformat(),
                    "source": "military_computer_vision_system",
                    "version": "1.0",
                    "total_features": len(features)
                }
            }
            
            return dataset
        
        except Exception as e:
            logger.error(f"Dataset creation failed: {e}")
            return {}
    
    def save_dataset_locally(self, dataset: Dict[str, Any], filename: str = None):
        """Save dataset locally for manual upload to Foundry"""
        try:
            if not filename:
                filename = f"military_detections_{datetime.now().strftime('%Y%m%d_%H%M%S')}.geojson"
            
            filepath = f"/tmp/{filename}"
            
            with open(filepath, 'w') as f:
                json.dump(dataset, f, indent=2)
            
            logger.info(f"Dataset saved locally: {filepath}")
            print(f"✅ Dataset saved: {filepath}")
            print(f"📊 Total detections: {len(dataset.get('features', []))}")
            print(f"🔗 Upload this file to Palantir Foundry manually")
            
            return filepath
        
        except Exception as e:
            logger.error(f"Local save failed: {e}")
            return None
    
    async def run_demo(self):
        """Run the complete demo"""
        logger.info("Starting Foundry Integration Demo...")
        
        self.running = True
        frame_count = 0
        dataset_creation_interval = 30  # Create dataset every 30 seconds
        last_dataset_time = time.time()
        
        print("🚀 Military Computer Vision System with Foundry Integration")
        print("=" * 60)
        print("📡 Processing simulated military detections...")
        print("💾 Creating datasets for manual Foundry upload...")
        print("🔗 Dataset files will be saved in /tmp/ directory")
        print("\nPress Ctrl+C to stop demo")
        print()
        
        while self.running:
            try:
                # Simulate frame processing
                frame_data = f"simulated_frame_{frame_count}"
                detections = self.process_frame(frame_data)
                frame_count += 1
                
                # Add to buffer
                self.detections_buffer.extend(detections)
                
                # Maintain buffer size
                if len(self.detections_buffer) > 50:
                    self.detections_buffer = self.detections_buffer[-50:]
                
                # Check if it's time to create dataset
                current_time = time.time()
                if current_time - last_dataset_time >= dataset_creation_interval:
                    if len(self.detections_buffer) >= 5:
                        await self.create_and_save_dataset()
                        last_dataset_time = current_time
                
                # Status update every 10 frames
                if frame_count % 10 == 0:
                    status = {
                        "total_detections": self.detection_count,
                        "buffered_detections": len(self.detections_buffer),
                        "processing_fps": self.processing_fps
                    }
                    print(f"📊 Status: {status['total_detections']} total, {status['buffered_detections']} buffered")
                
                # Simulate processing rate
                await asyncio.sleep(0.1)  # 10 FPS
                
            except KeyboardInterrupt:
                print("\n🛑 Stopping demo...")
                self.running = False
                break
            except Exception as e:
                logger.error(f"Demo loop error: {e}")
                await asyncio.sleep(1)
        
        # Create final dataset
        if self.detections_buffer:
            print("🔄 Creating final dataset...")
            await self.create_and_save_dataset()
        
        print("✅ Demo completed successfully!")
        print("📁 Check /tmp/ directory for dataset files")
        print("🔗 Upload the .geojson files to Palantir Foundry manually")
    
    async def create_and_save_dataset(self):
        """Create and save dataset"""
        try:
            logger.info(f"Creating dataset with {len(self.detections_buffer)} detections...")
            
            # Create Foundry dataset
            dataset = self.create_foundry_dataset(self.detections_buffer[:20])
            
            if dataset:
                # Save locally
                filepath = self.save_dataset_locally(dataset)
                
                if filepath:
                    # Clear buffer after successful creation
                    self.detections_buffer = self.detections_buffer[20:]
                    
                    # Show sample detections
                    features = dataset.get('features', [])
                    if features:
                        print(f"✅ Dataset created with {len(features)} detections")
                        print(f"🎯 Sample detections:")
                        for i, feature in enumerate(features[:3]):
                            props = feature.get('properties', {})
                            print(f"   {i+1}. {props.get('object_class')} - {props.get('threat_level')} threat")
        
        except Exception as e:
            print(f"❌ Dataset creation error: {e}")
            logger.error(f"Dataset creation failed: {e}")

# Example usage
async def main():
    """Run the Foundry integration demo"""
    
    demo = FoundryIntegrationDemo()
    
    # Run demo
    await demo.run_demo()

if __name__ == "__main__":
    asyncio.run(main())
