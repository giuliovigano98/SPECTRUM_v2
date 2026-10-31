#!/usr/bin/env python3
"""
MILCOM Live Demo Script
Real-time military detection system for live demonstration
"""

import asyncio
import json
import logging
import time
import uuid
import os
from datetime import datetime
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
from enum import Enum

# HTTP client
import httpx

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
    """Military detection result for MILCOM demo"""
    detection_id: str
    timestamp: datetime
    uav_id: str
    object_class: str
    confidence: float
    threat_level: str
    position: Dict[str, float]
    image_metadata: Optional[Dict[str, Any]] = None

class MILCOMDemoSystem:
    """MILCOM Live Demo System"""
    
    def __init__(self):
        self.detection_count = 0
        self.running = False
        self.demo_mode = "live"  # live, presentation, testing
        
        # MILCOM demo settings
        self.detection_rate = 3  # detections per frame
        self.frame_rate = 5  # FPS
        self.save_interval = 10  # Save every 10 seconds for live demo
        
        # Demo scenario
        self.scenario = "urban_battlefield"
        self.uav_count = 5
        self.area_size = 0.1  # 0.1 degrees area
        
        logger.info("MILCOM Demo System initialized")
    
    def process_frame(self, frame_data: Any) -> List[DetectionResult]:
        """Process frame for MILCOM demo - high detection rate"""
        try:
            detections = []
            import random
            
            # Higher detection rate for demo
            num_detections = random.randint(2, self.detection_rate)
            
            for i in range(num_detections):
                self.detection_count += 1
                
                # Military object types for demo
                object_types = [
                    ("military_tank", ThreatLevel.HIGH.value, 0.85),
                    ("camouflage_soldier", ThreatLevel.CRITICAL.value, 0.90),
                    ("soldier", ThreatLevel.MEDIUM.value, 0.80),
                    ("military_truck", ThreatLevel.MEDIUM.value, 0.75),
                    ("weapon", ThreatLevel.LOW.value, 0.70),
                    ("military_aircraft", ThreatLevel.HIGH.value, 0.88),
                    ("military_warship", ThreatLevel.CRITICAL.value, 0.92),
                    ("military_artillery", ThreatLevel.HIGH.value, 0.83),
                    ("trench", ThreatLevel.MEDIUM.value, 0.78)
                ]
                
                obj_class, threat_level, base_confidence = random.choice(object_types)
                
                # High confidence for demo
                confidence = base_confidence + random.uniform(0, 0.15)
                confidence = min(confidence, 0.98)
                
                detection = DetectionResult(
                    detection_id=f"MILCOM_DET_{self.detection_count:06d}",
                    timestamp=datetime.now(),
                    uav_id=f"UAV_MILCOM_{random.randint(1, self.uav_count):03d}",
                    object_class=obj_class,
                    confidence=confidence,
                    threat_level=threat_level,
                    position={
                        "lat": 40.7128 + random.uniform(-self.area_size, self.area_size),
                        "lon": -74.0060 + random.uniform(-self.area_size, self.area_size)
                    },
                    image_metadata={
                        "frame_id": f"MILCOM_FRAME_{self.detection_count}",
                        "resolution": "1920x1080",
                        "weather": random.choice(["clear", "foggy", "rainy"]),
                        "terrain": random.choice(["urban", "rural", "mountain"]),
                        "scenario": self.scenario,
                        "demo_mode": self.demo_mode
                    }
                )
                
                detections.append(detection)
            
            logger.info(f"🎯 MILCOM Demo: {len(detections)} detections processed")
            return detections
        
        except Exception as e:
            logger.error(f"Frame processing failed: {e}")
            return []
    
    async def save_detections_for_palantir(self, detections: List[DetectionResult]):
        """Save detections formatted for Palantir upload"""
        try:
            # Create GeoJSON format for Palantir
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
                        "source": "MILCOM_DEMO_SYSTEM",
                        "classification": "NATO_SECRET",
                        "scenario": self.scenario,
                        "demo_mode": self.demo_mode
                    }
                }
                features.append(feature)
            
            dataset = {
                "type": "FeatureCollection",
                "features": features,
                "metadata": {
                    "generated_at": datetime.now().isoformat(),
                    "source": "MILCOM_DEMO_SYSTEM",
                    "version": "1.0",
                    "total_features": len(features),
                    "demo_scenario": self.scenario,
                    "detection_count": self.detection_count,
                    "uav_count": self.uav_count,
                    "frame_rate": self.frame_rate
                }
            }
            
            # Save with timestamp for live demo
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"MILCOM_DEMO_{timestamp}.geojson"
            filepath = f"/tmp/{filename}"
            
            with open(filepath, 'w') as f:
                json.dump(dataset, f, indent=2)
            
            logger.info(f"🚀 MILCOM Dataset saved: {filepath}")
            print(f"✅ MILCOM Dataset Ready: {filename}")
            print(f"📊 Total detections: {len(features)}")
            print(f"🎯 High confidence detections: {sum(1 for f in features if f['properties']['confidence'] > 0.85)}")
            print(f"⚠️ Critical threats: {sum(1 for f in features if f['properties']['threat_level'] == 'critical')}")
            print(f"🔗 Upload immediately to Palantir Foundry!")
            print(f"📁 File location: {filepath}")
            print()
            
            return filepath
        
        except Exception as e:
            logger.error(f"Dataset save failed: {e}")
            return None
    
    async def run_milcom_demo(self):
        """Run MILCOM live demo"""
        print("🚀 MILCOM LIVE DEMO - Military Computer Vision System")
        print("=" * 60)
        print(f"🎯 Scenario: {self.scenario}")
        print(f"🚁 UAV Count: {self.uav_count}")
        print(f"📡 Detection Rate: {self.detection_rate} detections/frame")
        print(f"⚡ Frame Rate: {self.frame_rate} FPS")
        print(f"💾 Save Interval: {self.save_interval} seconds")
        print(f"🔗 Ready for Palantir Foundry upload!")
        print()
        print("📋 INSTRUCTIONS:")
        print("1. Keep this system running")
        print("2. Every 10 seconds a new dataset will be created")
        print("3. Upload immediately to Palantir Foundry")
        print("4. Create live visualizations in Foundry")
        print("5. Show real-time military detection capabilities")
        print()
        print("Press Ctrl+C to stop demo")
        print("=" * 60)
        
        self.running = True
        frame_count = 0
        last_save_time = time.time()
        detections_buffer = []
        
        while self.running:
            try:
                # Process frame
                frame_data = f"milcom_frame_{frame_count}"
                detections = self.process_frame(frame_data)
                frame_count += 1
                
                # Add to buffer
                detections_buffer.extend(detections)
                
                # Check if it's time to save
                current_time = time.time()
                if current_time - last_save_time >= self.save_interval:
                    if len(detections_buffer) >= 5:
                        await self.save_detections_for_palantir(detections_buffer[:20])
                        detections_buffer = detections_buffer[20:]
                        last_save_time = current_time
                
                # Status update
                if frame_count % 25 == 0:  # Every 5 seconds at 5 FPS
                    print(f"📊 MILCOM Status: {self.detection_count} total detections, {len(detections_buffer)} buffered")
                
                # Processing rate
                await asyncio.sleep(1.0 / self.frame_rate)
        
            except KeyboardInterrupt:
                print("\n🛑 Stopping MILCOM demo...")
                self.running = False
                break
            except Exception as e:
                logger.error(f"Demo error: {e}")
                await asyncio.sleep(1)
        
        # Final save
        if detections_buffer:
            await self.save_detections_for_palantir(detections_buffer)
        
        print("✅ MILCOM demo completed!")
        print(f"📊 Total detections processed: {self.detection_count}")
        print("🎯 Ready for Palantir Foundry visualization!")

# Example usage
async def main():
    """Run MILCOM demo"""
    
    demo = MILCOMDemoSystem()
    
    # You can customize demo settings
    demo.scenario = "urban_battlefield"  # urban_battlefield, rural_operations, maritime_security
    demo.uav_count = 5
    demo.detection_rate = 3
    demo.frame_rate = 5
    demo.save_interval = 10  # Save every 10 seconds for live demo
    
    await demo.run_milcom_demo()

if __name__ == "__main__":
    asyncio.run(main())
