#!/usr/bin/env python3
"""
Simple Military Pipeline for Palantir Integration Demo
Lightweight version without external dependencies
"""

import asyncio
import json
import logging
import time
import uuid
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

class SimpleMilitaryPipeline:
    """Simplified military computer vision pipeline"""
    
    def __init__(self):
        self.detection_count = 0
        self.processing_fps = 10
        
        logger.info("Simple Military Pipeline initialized")
    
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
    
    def get_pipeline_status(self) -> Dict[str, Any]:
        """Get current pipeline status"""
        return {
            "status": "operational",
            "total_detections": self.detection_count,
            "processing_fps": self.processing_fps,
            "uptime_seconds": int(time.time()),
            "last_detection": datetime.now().isoformat()
        }

# Import enhanced Palantir client
try:
    from enhanced_palantir_client import EnhancedPalantirAIPClient, PalantirConfig, AuthMethod, DataFormat
except ImportError:
    logger.error("Enhanced Palantir client not available")
    EnhancedPalantirAIPClient = None
    PalantirConfig = None
    AuthMethod = None
    DataFormat = None

class MilitaryPalantirDemo:
    """Complete demo of military system with Palantir integration"""
    
    def __init__(self):
        # Palantir configuration (simplified for demo)
        self.palantir_config = None
        self.palantir_client = None
        
        # Military pipeline
        self.military_pipeline = SimpleMilitaryPipeline()
        
        # Demo state
        self.running = False
        self.detections_buffer = []
        self.last_ui_creation = None
        
        logger.info("Military Palantir Demo initialized")
    
    async def initialize_palantir(self, api_key: str):
        """Initialize Palantir connection"""
        try:
            if EnhancedPalantirAIPClient is None:
                logger.error("Enhanced Palantir client not available")
                return False
            
            # Create configuration
            self.palantir_config = PalantirConfig(
                base_url="https://your-palantir-instance.com",
                auth_method=AuthMethod.API_KEY,
                credentials={"api_key": api_key},
                data_format=DataFormat.GEOJSON,
                encryption_key="demo-encryption-key-32bytes"
            )
            
            # Create client
            self.palantir_client = EnhancedPalantirAIPClient(self.palantir_config)
            
            # Authenticate
            if await self.palantir_client.authenticate():
                logger.info("Connected to Palantir AIP")
                return True
            else:
                logger.error("Failed to authenticate with Palantir")
                return False
        
        except Exception as e:
            logger.error(f"Palantir initialization failed: {e}")
            return False
    
    async def run_demo(self):
        """Run the complete demo"""
        logger.info("Starting Military Palantir Demo...")
        
        if not self.palantir_client:
            logger.error("Palantir client not initialized")
            return
        
        self.running = True
        frame_count = 0
        ui_creation_interval = 30  # Create UI every 30 seconds
        last_ui_time = time.time()
        
        print("🚀 Military Computer Vision System with Palantir AIP Integration")
        print("=" * 60)
        print("📡 Processing simulated military detections...")
        print("🗺️ Creating Palantir UI dashboards...")
        print("🔗 Dashboard URLs will be displayed when created")
        print("\nPress Ctrl+C to stop demo")
        print()
        
        while self.running:
            try:
                # Simulate frame processing
                frame_data = f"simulated_frame_{frame_count}"
                detections = self.military_pipeline.process_frame(frame_data)
                frame_count += 1
                
                # Add to buffer
                self.detections_buffer.extend(detections)
                
                # Maintain buffer size
                if len(self.detections_buffer) > 50:
                    self.detections_buffer = self.detections_buffer[-50:]
                
                # Check if it's time to create UI
                current_time = time.time()
                if current_time - last_ui_time >= ui_creation_interval:
                    if len(self.detections_buffer) >= 5:
                        await self.create_palantir_ui()
                        last_ui_time = current_time
                
                # Status update every 10 frames
                if frame_count % 10 == 0:
                    status = self.military_pipeline.get_pipeline_status()
                    print(f"📊 Status: {status['total_detections']} detections, FPS: {status['processing_fps']}")
                
                # Simulate processing rate
                await asyncio.sleep(0.1)  # 10 FPS
                
            except KeyboardInterrupt:
                print("\n🛑 Stopping demo...")
                self.running = False
                break
            except Exception as e:
                logger.error(f"Demo loop error: {e}")
                await asyncio.sleep(1)
        
        # Create final UI
        if self.detections_buffer:
            print("🔄 Creating final Palantir UI...")
            await self.create_palantir_ui()
        
        print("✅ Demo completed successfully!")
    
    async def create_palantir_ui(self):
        """Create Palantir UI with buffered detections"""
        try:
            if not self.palantir_client:
                logger.error("Palantir client not available")
                return
            
            logger.info(f"Creating Palantir UI with {len(self.detections_buffer)} detections...")
            
            # Create UI
            ui_result = await self.palantir_client.create_palantir_ui(self.detections_buffer[:20])
            
            if ui_result.get('success'):
                self.last_ui_creation = ui_result
                urls = ui_result.get('palantir_ui_urls', {})
                
                print("✅ Palantir UI Created Successfully!")
                print(f"🔗 Dashboard URL: {urls.get('gotham_dashboard', 'N/A')}")
                print(f"📊 Dataset ID: {ui_result.get('dataset_rid', 'N/A')}")
                print(f"🗺️ Map ID: {ui_result.get('map_rid', 'N/A')}")
                print(f"🤖 AI Analyses: {len(ui_result.get('ai_analyses', []))}")
                
                # Clear buffer after successful creation
                self.detections_buffer = self.detections_buffer[20:]
                
                logger.info(f"Palantir UI created: {urls.get('gotham_dashboard')}")
            else:
                print(f"❌ Failed to create Palantir UI: {ui_result.get('error', 'Unknown error')}")
                logger.error(f"UI creation failed: {ui_result.get('error')}")
        
        except Exception as e:
            print(f"❌ UI creation error: {e}")
            logger.error(f"UI creation failed: {e}")

# Example usage
async def main():
    """Run the military Palantir demo"""
    
    demo = MilitaryPalantirDemo()
    
    # Get API key from environment or user input
    import os
    api_key = os.getenv('PALANTIR_API_KEY')
    
    if not api_key:
        print("🔑 Please provide Palantir API key:")
        api_key = input("Palantir API Key: ").strip()
    
    # Initialize Palantir
    if await demo.initialize_palantir(api_key):
        # Run demo
        await demo.run_demo()
    else:
        print("❌ Failed to initialize Palantir connection")

if __name__ == "__main__":
    asyncio.run(main())
