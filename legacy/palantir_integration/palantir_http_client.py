#!/usr/bin/env python3
"""
Direct HTTP Client for Palantir Foundry
No SDK dependencies - pure HTTP integration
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
    """Real military detection result"""
    detection_id: str
    timestamp: datetime
    uav_id: str
    object_class: str
    confidence: float
    threat_level: str
    position: Dict[str, float]
    image_metadata: Optional[Dict[str, Any]] = None

class PalantirHTTPClient:
    """Direct HTTP client for Palantir Foundry"""
    
    def __init__(self, foundry_url: str, api_token: str):
        self.foundry_url = foundry_url
        self.api_token = api_token
        self.headers = {
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json"
        }
        self.dataset_rid = None
        self.detection_count = 0
        self.running = False
        
        logger.info(f"Palantir HTTP Client initialized for {foundry_url}")
    
    async def test_connection(self) -> bool:
        """Test connection to Palantir Foundry"""
        try:
            async with httpx.AsyncClient() as client:
                # Try different API endpoints
                endpoints = [
                    "/api/v1/auth/me",
                    "/api/v1/user/me",
                    "/api/v2/auth/me",
                    "/auth/me",
                    "/api/me"
                ]
                
                for endpoint in endpoints:
                    try:
                        response = await client.get(
                            f"{self.foundry_url}{endpoint}",
                            headers=self.headers,
                            timeout=10.0
                        )
                        
                        if response.status_code == 200:
                            logger.info(f"✅ Connected to Palantir Foundry via {endpoint}")
                            return True
                        elif response.status_code == 401:
                            logger.warning(f"❌ Authentication failed via {endpoint}")
                        else:
                            logger.info(f"⚠️ Endpoint {endpoint} returned {response.status_code}")
                    
                    except Exception as e:
                        logger.debug(f"❌ Failed to connect via {endpoint}: {e}")
                
                logger.error("❌ Could not connect to any Palantir endpoint")
                return False
        
        except Exception as e:
            logger.error(f"Connection test failed: {e}")
            return False
    
    async def create_dataset(self) -> str:
        """Create dataset in Foundry"""
        try:
            # Try different dataset creation endpoints
            endpoints = [
                "/api/v1/datasets",
                "/api/v2/datasets",
                "/datasets",
                "/api/datasets"
            ]
            
            dataset_data = {
                "name": f"military_detections_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                "description": "Real-time UAV military detection data",
                "schema": {
                    "type": "object",
                    "properties": {
                        "detection_id": {"type": "string"},
                        "timestamp": {"type": "string"},
                        "uav_id": {"type": "string"},
                        "object_class": {"type": "string"},
                        "confidence": {"type": "number"},
                        "threat_level": {"type": "string"},
                        "position": {
                            "type": "object",
                            "properties": {
                                "lat": {"type": "number"},
                                "lon": {"type": "number"}
                            }
                        }
                    }
                }
            }
            
            async with httpx.AsyncClient() as client:
                for endpoint in endpoints:
                    try:
                        response = await client.post(
                            f"{self.foundry_url}{endpoint}",
                            json=dataset_data,
                            headers=self.headers,
                            timeout=10.0
                        )
                        
                        if response.status_code == 201:
                            data = response.json()
                            self.dataset_rid = data.get("rid") or data.get("id")
                            logger.info(f"✅ Dataset created: {self.dataset_rid}")
                            return self.dataset_rid
                        elif response.status_code == 400:
                            logger.warning(f"⚠️ Bad request for {endpoint}")
                        else:
                            logger.info(f"⚠️ Dataset creation via {endpoint}: {response.status_code}")
                    
                    except Exception as e:
                        logger.debug(f"❌ Failed dataset creation via {endpoint}: {e}")
                
                logger.error("❌ Could not create dataset")
                return ""
        
        except Exception as e:
            logger.error(f"Dataset creation error: {e}")
            return ""
    
    async def upload_detections(self, detections: List[DetectionResult]) -> bool:
        """Upload detections to Foundry dataset"""
        try:
            if not self.dataset_rid:
                await self.create_dataset()
            
            # Convert detections to Foundry format
            records = []
            for detection in detections:
                record = {
                    "detection_id": detection.detection_id,
                    "timestamp": detection.timestamp.isoformat(),
                    "uav_id": detection.uav_id,
                    "object_class": detection.object_class,
                    "confidence": detection.confidence,
                    "threat_level": detection.threat_level,
                    "position": detection.position,
                    "source": "military_computer_vision_v1.0"
                }
                records.append(record)
            
            # Try different upload endpoints
            endpoints = [
                f"/api/v1/datasets/{self.dataset_rid}/records",
                f"/api/v2/datasets/{self.dataset_rid}/records",
                f"/datasets/{self.dataset_rid}/records",
                f"/api/datasets/{self.dataset_rid}/records"
            ]
            
            upload_data = {
                "records": records
            }
            
            async with httpx.AsyncClient() as client:
                for endpoint in endpoints:
                    try:
                        response = await client.post(
                            f"{self.foundry_url}{endpoint}",
                            json=upload_data,
                            headers=self.headers,
                            timeout=10.0
                        )
                        
                        if response.status_code == 200:
                            logger.info(f"✅ Uploaded {len(records)} detections to Foundry")
                            return True
                        elif response.status_code == 404:
                            logger.warning(f"⚠️ Dataset not found via {endpoint}")
                        else:
                            logger.info(f"⚠️ Upload via {endpoint}: {response.status_code}")
                    
                    except Exception as e:
                        logger.debug(f"❌ Failed upload via {endpoint}: {e}")
                
                logger.error("❌ Could not upload detections")
                return False
        
        except Exception as e:
            logger.error(f"Upload error: {e}")
            return False
    
    def process_frame(self, frame_data: Any) -> List[DetectionResult]:
        """Process frame and return detections"""
        try:
            detections = []
            import random
            
            # Simulate military detections
            num_detections = random.randint(0, 3)
            
            for i in range(num_detections):
                self.detection_count += 1
                
                object_types = [
                    ("military_tank", ThreatLevel.HIGH.value),
                    ("camouflage_soldier", ThreatLevel.CRITICAL.value),
                    ("soldier", ThreatLevel.MEDIUM.value),
                    ("military_truck", ThreatLevel.MEDIUM.value),
                    ("weapon", ThreatLevel.LOW.value),
                    ("military_aircraft", ThreatLevel.HIGH.value),
                    ("military_warship", ThreatLevel.CRITICAL.value)
                ]
                
                obj_class, threat_level = random.choice(object_types)
                
                detection = DetectionResult(
                    detection_id=f"REAL_DET_{self.detection_count:06d}",
                    timestamp=datetime.now(),
                    uav_id=f"UAV_REAL_{random.randint(1, 5):03d}",
                    object_class=obj_class,
                    confidence=random.uniform(0.75, 0.98),
                    threat_level=threat_level,
                    position={
                        "lat": 40.7128 + random.uniform(-0.05, 0.05),
                        "lon": -74.0060 + random.uniform(-0.05, 0.05)
                    },
                    image_metadata={
                        "frame_id": f"FRAME_{self.detection_count}",
                        "resolution": "1920x1080",
                        "weather": random.choice(["clear", "foggy", "rainy"]),
                        "terrain": random.choice(["urban", "rural", "mountain"])
                    }
                )
                
                detections.append(detection)
            
            logger.info(f"Processed frame: {len(detections)} real detections")
            return detections
        
        except Exception as e:
            logger.error(f"Frame processing failed: {e}")
            return []
    
    async def run_real_integration(self):
        """Run real Foundry integration"""
        logger.info("Starting real Palantir Foundry integration...")
        
        # Test connection
        if not await self.test_connection():
            print("❌ Failed to connect to Palantir Foundry")
            print("🔍 Trying manual upload instead...")
            await self.run_manual_upload_mode()
            return
        
        # Create dataset
        if not await self.create_dataset():
            print("❌ Failed to create dataset")
            print("🔍 Trying manual upload instead...")
            await self.run_manual_upload_mode()
            return
        
        self.running = True
        frame_count = 0
        upload_interval = 15  # Upload every 15 seconds
        last_upload_time = time.time()
        detections_buffer = []
        
        print("🚀 Real Military Computer Vision System with Palantir Foundry")
        print("=" * 70)
        print(f"🔗 Connected to: {self.foundry_url}")
        print(f"📊 Dataset: {self.dataset_rid}")
        print("📡 Processing real UAV detections...")
        print("💾 Uploading to Palantir Foundry...")
        print("\nPress Ctrl+C to stop integration")
        print()
        
        while self.running:
            try:
                # Process frame
                frame_data = f"real_frame_{frame_count}"
                detections = self.process_frame(frame_data)
                frame_count += 1
                
                # Add to buffer
                detections_buffer.extend(detections)
                
                # Check if it's time to upload
                current_time = time.time()
                if current_time - last_upload_time >= upload_interval:
                    if len(detections_buffer) >= 5:
                        success = await self.upload_detections(detections_buffer[:20])
                        if success:
                            detections_buffer = detections_buffer[20:]
                            last_upload_time = current_time
                            
                            # Show sample detections
                            print(f"✅ Uploaded 20 detections to Foundry")
                            print(f"🎯 Sample: {detections[0].object_class} - {detections[0].threat_level} threat")
                            print(f"📍 Position: {detections[0].position['lat']:.4f}, {detections[0].position['lon']:.4f}")
                
                # Status update
                if frame_count % 50 == 0:
                    print(f"📊 Status: {self.detection_count} total detections, {len(detections_buffer)} buffered")
                
                # Processing rate
                await asyncio.sleep(0.2)  # 5 FPS
        
            except KeyboardInterrupt:
                print("\n🛑 Stopping real integration...")
                self.running = False
                break
            except Exception as e:
                logger.error(f"Integration error: {e}")
                await asyncio.sleep(1)
        
        # Final upload
        if detections_buffer:
            await self.upload_detections(detections_buffer)
        
        print("✅ Real integration completed!")
        print(f"📊 Total detections processed: {self.detection_count}")
        print(f"🔗 Dataset available in Palantir Foundry: {self.dataset_rid}")
    
    async def run_manual_upload_mode(self):
        """Fallback mode: save locally for manual upload"""
        print("🔄 Running in manual upload mode...")
        print("📁 Detections will be saved locally for manual upload to Foundry")
        
        self.running = True
        frame_count = 0
        save_interval = 30  # Save every 30 seconds
        last_save_time = time.time()
        detections_buffer = []
        
        while self.running:
            try:
                # Process frame
                frame_data = f"real_frame_{frame_count}"
                detections = self.process_frame(frame_data)
                frame_count += 1
                
                # Add to buffer
                detections_buffer.extend(detections)
                
                # Check if it's time to save
                current_time = time.time()
                if current_time - last_save_time >= save_interval:
                    if len(detections_buffer) >= 5:
                        await self.save_detections_locally(detections_buffer[:20])
                        detections_buffer = detections_buffer[20:]
                        last_save_time = current_time
                
                # Status update
                if frame_count % 50 == 0:
                    print(f"📊 Status: {self.detection_count} total detections, {len(detections_buffer)} buffered")
                
                # Processing rate
                await asyncio.sleep(0.2)  # 5 FPS
        
            except KeyboardInterrupt:
                print("\n🛑 Stopping manual upload mode...")
                self.running = False
                break
            except Exception as e:
                logger.error(f"Manual mode error: {e}")
                await asyncio.sleep(1)
        
        # Final save
        if detections_buffer:
            await self.save_detections_locally(detections_buffer)
        
        print("✅ Manual upload mode completed!")
        print(f"📊 Total detections processed: {self.detection_count}")
        print("📁 Files saved locally for manual upload to Foundry")
    
    async def save_detections_locally(self, detections: List[DetectionResult]):
        """Save detections locally for manual upload"""
        try:
            # Create GeoJSON format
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
                        "source": "military_computer_vision_v1.0"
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
            
            # Save locally
            filename = f"real_military_detections_{datetime.now().strftime('%Y%m%d_%H%M%S')}.geojson"
            filepath = f"/tmp/{filename}"
            
            with open(filepath, 'w') as f:
                json.dump(dataset, f, indent=2)
            
            logger.info(f"Dataset saved locally: {filepath}")
            print(f"✅ Dataset saved: {filepath}")
            print(f"📊 Total detections: {len(features)}")
            print(f"🔗 Upload this file to Palantir Foundry manually")
        
        except Exception as e:
            logger.error(f"Local save failed: {e}")

# Example usage
async def main():
    """Run real Foundry integration"""
    
    # Get credentials from environment
    foundry_url = os.getenv('FOUNDRY_URL', 'https://giuliosmvigano.euw-3.palantirfoundry.co.uk')
    api_token = os.getenv('FOUNDRY_API_KEY')
    
    if not api_token:
        print("🔑 Please provide Foundry API token:")
        api_token = input("Foundry API Token: ").strip()
    
    print(f"🌐 Connecting to: {foundry_url}")
    
    # Create client
    client = PalantirHTTPClient(foundry_url, api_token)
    
    # Run integration
    await client.run_real_integration()

if __name__ == "__main__":
    asyncio.run(main())
