#!/usr/bin/env python3
"""
Complete Example: Military Computer Vision System with Full Palantir AIP Integration
Demonstrates end-to-end pipeline from UAV detection to Palantir UI
"""

import asyncio
import json
import logging
import time
from datetime import datetime
from typing import Dict, List, Any

# Import our enhanced Palantir client
from enhanced_palantir_client import (
    EnhancedPalantirAIPClient, 
    DetectionResult, 
    PalantirConfig, 
    AuthMethod, 
    DataFormat
)

# Import existing military system components
from simple_military_pipeline import SimpleMilitaryPipeline
import cv2
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MilitaryPalantirIntegration:
    """Complete military system with Palantir AIP integration"""
    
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
        
        logger.info("Military Palantir Integration initialized")
    
    async def start_integration(self, palantir_config: PalantirConfig):
        """Start complete integration pipeline"""
        try:
            logger.info("Starting military Palantir integration...")
            
            # Store configuration
            self.palantir_config = palantir_config
            
            # Create client
            self.palantir_client = EnhancedPalantirAIPClient(palantir_config)
            
            # Initialize military pipeline
            self.military_pipeline = SimpleMilitaryPipeline()
            
            # Initialize integration state
            self.detections_buffer = []
            self.running = False
            self.last_ui_creation = None
            
            # Initialize Palantir connection
            if await self.palantir_client.authenticate():
                self.integration_active = True
                logger.info("Connected to Palantir AIP")
                
                # Start background tasks
                asyncio.create_task(self.detection_processing_loop())
                asyncio.create_task(self.ui_creation_loop())
                asyncio.create_task(self.monitoring_loop())
                
                return True
            else:
                logger.error("Failed to connect to Palantir AIP")
                return False
        
        except Exception as e:
            logger.error(f"Failed to start integration: {e}")
            return False
    
    async def process_frame(self, frame) -> List[Dict[str, Any]]:
        """Process single frame through military pipeline"""
        try:
            # Step 1: Scene Restoration
            restored_frame = self.scene_restoration.process_frame(frame)
            
            # Step 2: Object Detection
            detection_results = self.object_detection.process_frame(restored_frame)
            
            # Convert to DetectionResult objects
            detection_results_converted = []
            for detection in detection_results:
                detection_result = DetectionResult(
                    detection_id=f"DET_{int(time.time() * 1000)}",
                    timestamp=datetime.now(),
                    uav_id="UAV_MILITARY_001",
                    object_class=detection.get('class_name', 'unknown'),
                    confidence=detection.get('confidence', 0.0),
                    bounding_box=detection.get('bbox', {}),
                    threat_level=self._assess_threat_level(detection),
                    position=self._extract_position(detection)
                )
                detection_results_converted.append(detection_result)
            
            return detection_results_converted
        
        except Exception as e:
            logger.error(f"Frame processing failed: {e}")
            return []
    
    def _assess_threat_level(self, detection: Dict[str, Any]) -> str:
        """Assess threat level based on detection characteristics"""
        object_class = detection.get('class_name', '').lower()
        confidence = detection.get('confidence', 0.0)
        
        # Threat assessment rules
        if object_class in ['military_tank', 'military_artillery', 'military_warship']:
            return 'high'
        elif object_class in ['military_aircraft', 'military_truck']:
            return 'medium'
        elif object_class in ['camouflage_soldier']:
            return 'critical' if confidence > 0.8 else 'high'
        elif object_class in ['soldier', 'weapon']:
            return 'medium' if confidence > 0.7 else 'low'
        else:
            return 'low'
    
    def _extract_position(self, detection: Dict[str, Any]) -> Dict[str, float]:
        """Extract position from detection (mock implementation)"""
        # In real implementation, this would come from UAV GPS
        # For demo, generate mock positions
        import random
        return {
            "lat": 40.7128 + random.uniform(-0.01, 0.01),
            "lon": -74.0060 + random.uniform(-0.01, 0.01)
        }
    
    async def detection_processing_loop(self):
        """Main detection processing loop"""
        logger.info("Starting detection processing loop...")
        
        frame_count = 0
        
        while self.integration_active:
            try:
                # Simulate frame capture (in real system, this would be from UAV camera)
                frame = self._simulate_frame_capture()
                frame_count += 1
                
                # Process frame
                detections = await self.process_frame(frame)
                
                # Add to buffer
                self.detections_buffer.extend(detections)
                
                # Maintain buffer size
                if len(self.detections_buffer) > self.max_buffer_size:
                    self.detections_buffer = self.detections_buffer[-self.max_buffer_size:]
                
                # Log progress
                if frame_count % 100 == 0:
                    logger.info(f"Processed {frame_count} frames, {len(self.detections_buffer)} detections buffered")
                
                # Control processing rate
                await asyncio.sleep(0.1)  # Simulate 10 FPS processing
                
            except Exception as e:
                logger.error(f"Detection processing error: {e}")
                await asyncio.sleep(1)
    
    async def ui_creation_loop(self):
        """Background loop for creating Palantir UI"""
        logger.info("Starting Palantir UI creation loop...")
        
        while self.integration_active:
            try:
                # Wait for sufficient detections
                await asyncio.sleep(30)  # Check every 30 seconds
                
                if len(self.detections_buffer) >= 10:  # Create UI with at least 10 detections
                    logger.info("Creating Palantir UI with buffered detections...")
                    
                    # Create UI in Palantir
                    ui_result = await self.palantir_client.create_palantir_ui(
                        self.detections_buffer[:20]  # Send last 20 detections
                    )
                    
                    if ui_result.get('success'):
                        self.last_ui_creation = ui_result
                        logger.info(f"Palantir UI created: {ui_result['palantir_ui_urls']['gotham_dashboard']}")
                        
                        # Clear buffer after successful UI creation
                        self.detections_buffer = self.detections_buffer[20:]
                        
                        # Print status
                        print(f"✅ Palantir Dashboard Created!")
                        print(f"🔗 URL: {ui_result['palantir_ui_urls']['gotham_dashboard']}")
                        print(f"📊 Dataset: {ui_result['dataset_rid']}")
                        print(f"🗺️ Map: {ui_result['map_rid']}")
                        print(f"🤖 AI Analyses: {len(ui_result.get('ai_analyses', []))}")
                    else:
                        logger.error(f"Failed to create Palantir UI: {ui_result.get('error')}")
                
            except Exception as e:
                logger.error(f"UI creation loop error: {e}")
                await asyncio.sleep(5)
    
    async def monitoring_loop(self):
        """Background monitoring and status reporting"""
        logger.info("Starting monitoring loop...")
        
        while self.integration_active:
            try:
                # Report status every 60 seconds
                await asyncio.sleep(60)
                
                status_report = {
                    "timestamp": datetime.now().isoformat(),
                    "integration_active": self.integration_active,
                    "detections_buffered": len(self.detections_buffer),
                    "last_ui_creation": self.last_ui_creation,
                    "processing_fps": 10.0,  # Simulated FPS
                    "system_status": "operational"
                }
                
                logger.info(f"Status report: {status_report}")
                
                # In real implementation, this would send to monitoring systems
                # await self.send_to_monitoring_system(status_report)
                
            except Exception as e:
                logger.error(f"Monitoring loop error: {e}")
                await asyncio.sleep(10)
    
    def _simulate_frame_capture(self) -> np.ndarray:
        """Simulate frame capture for demo purposes"""
        # Create a test frame (in real system, this would be from UAV camera)
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # Add some "objects" for detection (in real system, these would be real military objects)
        # This is just for simulation - real system uses actual camera feeds
        return frame
    
    async def stop_integration(self):
        """Stop the integration gracefully"""
        logger.info("Stopping military Palantir integration...")
        self.integration_active = False
        
        # Create final UI with all remaining detections
        if self.detections_buffer:
            logger.info("Creating final Palantir UI with remaining detections...")
            final_ui = await self.palantir_client.create_palantir_ui(self.detections_buffer)
            
            if final_ui.get('success'):
                logger.info(f"Final Palantir UI created: {final_ui['palantir_ui_urls']['gotham_dashboard']}")
        
        logger.info("Military Palantir integration stopped")

# Example usage
async def main():
    """Complete example of military system with Palantir integration"""
    
    print("🚀 Military Computer Vision System with Palantir AIP Integration")
    print("=" * 60)
    
    # Configuration
    palantir_config = PalantirConfig(
        base_url="https://your-palantir-instance.com",
        auth_method=AuthMethod.API_KEY,
        credentials={
            "api_key": "your-palantir-api-key",
            "openai_key": "your-openai-api-key"
        },
        data_format=DataFormat.GEOJSON,
        encryption_key="your-32-byte-encryption-key-here"
    )
    
    # Create integration system
    integration_system = MilitaryPalantirIntegration()
    
    try:
        # Start integration
        if await integration_system.start_integration(palantir_config):
            print("✅ Integration started successfully!")
            print("📡 Processing simulated military detections...")
            print("🗺️ Creating Palantir UI dashboards...")
            print("🔗 Dashboard URLs will be displayed when created")
            print("\nPress Ctrl+C to stop integration")
            
            # Run for specified duration or until interrupted
            try:
                # Run for 5 minutes for demo
                await asyncio.sleep(300)
            except KeyboardInterrupt:
                print("\n🛑 Interrupted by user")
            
            # Stop integration
            await integration_system.stop_integration()
            print("✅ Integration completed successfully!")
        else:
            print("❌ Failed to start integration")
    
    except Exception as e:
        print(f"❌ Integration failed: {e}")

if __name__ == "__main__":
    asyncio.run(main())
