#!/usr/bin/env python3
"""
SPECTRUM-Palantir Integration Bridge
Connects SPECTRUM detection results to Palantir Foundry for real-time C2 operations
"""

import asyncio
import json
import logging
import time
import uuid
from datetime import datetime
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
from pathlib import Path
import sys

# Add project paths
sys.path.append(str(Path(__file__).parent / "palantir_integration"))

# Import Palantir clients
from enhanced_palantir_client import FoundryClient
from palantir_aip_client import PalantirAIPClient, DetectionResult, PalantirConfig, AuthMethod, DataFormat

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class SpectrumDetection:
    """SPECTRUM detection result format"""
    detection_id: str
    timestamp: datetime
    uav_id: str
    object_class: str
    confidence: float
    bbox: List[float]  # [x1, y1, x2, y2]
    image_path: str
    threat_level: str = "medium"
    position: Optional[Dict[str, float]] = None

class SpectrumPalantirBridge:
    """Bridge between SPECTRUM pipeline and Palantir Foundry"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or self._get_default_config()
        self.palantir_client = None
        self.foundry_client = None
        self.is_connected = False
        self.upload_queue = asyncio.Queue()
        self.metrics = {
            'total_uploads': 0,
            'successful_uploads': 0,
            'failed_uploads': 0,
            'avg_upload_time': 0.0,
            'last_upload_time': None
        }
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Default configuration for Palantir integration"""
        return {
            'palantir': {
                'base_url': 'https://palantir-military.example.com',
                'auth_method': 'API_KEY',
                'credentials': {
                    'api_key': 'demo-api-key-12345'
                },
                'data_format': 'GEOJSON',
                'encryption_key': 'demo-32-byte-encryption-key-12345',
                'verify_ssl': False  # For demo/testing
            },
            'foundry': {
                'dataset_name': 'SPECTRUM_Military_Detections',
                'dataset_description': 'Real-time military detections from SPECTRUM system',
                'batch_size': 10,
                'upload_interval': 5.0  # seconds
            },
            'performance': {
                'max_retries': 3,
                'timeout': 30.0,
                'enable_batching': True,
                'compression': True
            }
        }
    
    async def initialize(self) -> bool:
        """Initialize Palantir connections"""
        try:
            logger.info("Initializing SPECTRUM-Palantir bridge...")
            
            # Create Palantir AIP client
            palantir_config = PalantirConfig(
                base_url=self.config['palantir']['base_url'],
                auth_method=AuthMethod[self.config['palantir']['auth_method']],
                credentials=self.config['palantir']['credentials'],
                data_format=DataFormat[self.config['palantir']['data_format']],
                encryption_key=self.config['palantir']['encryption_key'].encode(),
                verify_ssl=self.config['palantir']['verify_ssl']
            )
            
            self.palantir_client = PalantirAIPClient(palantir_config)
            
            # Create Foundry client
            self.foundry_client = FoundryClient(palantir_config)
            
            # Authenticate
            auth_success = await self.palantir_client.authenticate()
            if auth_success:
                foundry_auth = await self.foundry_client.authenticate()
                self.is_connected = auth_success and foundry_auth
                logger.info(f"Palantir connection established: {self.is_connected}")
            else:
                logger.warning("Palantir authentication failed - using mock mode")
                self.is_connected = False
            
            return self.is_connected
            
        except Exception as e:
            logger.error(f"Failed to initialize Palantir bridge: {e}")
            self.is_connected = False
            return False
    
    def _convert_spectrum_to_palantir(self, spectrum_detection: SpectrumDetection) -> DetectionResult:
        """Convert SPECTRUM detection to Palantir format"""
        # Determine threat level based on confidence and class
        if spectrum_detection.confidence > 0.8 and 'military' in spectrum_detection.object_class:
            threat_level = "high"
        elif spectrum_detection.confidence > 0.6:
            threat_level = "medium"
        else:
            threat_level = "low"
        
        # Generate position if not provided (mock coordinates for demo)
        if not spectrum_detection.position:
            import random
            spectrum_detection.position = {
                'lat': 40.7128 + random.uniform(-0.1, 0.1),
                'lon': -74.0060 + random.uniform(-0.1, 0.1)
            }
        
        return DetectionResult(
            detection_id=spectrum_detection.detection_id,
            timestamp=spectrum_detection.timestamp,
            uav_id=spectrum_detection.uav_id,
            object_class=spectrum_detection.object_class,
            confidence=spectrum_detection.confidence,
            threat_level=threat_level,
            position=spectrum_detection.position,
            image_metadata={
                'bbox': spectrum_detection.bbox,
                'image_path': spectrum_detection.image_path,
                'system': 'SPECTRUM'
            }
        )
    
    async def upload_detection(self, spectrum_detection: SpectrumDetection) -> bool:
        """Upload single detection to Palantir"""
        try:
            start_time = time.time()
            
            # Convert to Palantir format
            palantir_detection = self._convert_spectrum_to_palantir(spectrum_detection)
            
            # Upload to Palantir
            if self.is_connected:
                success = await self.palantir_client.send_detection(palantir_detection)
            else:
                # Mock upload for testing
                success = await self._mock_upload(palantir_detection)
            
            # Update metrics
            upload_time = time.time() - start_time
            self._update_metrics(success, upload_time)
            
            if success:
                logger.info(f"Successfully uploaded detection {spectrum_detection.detection_id}")
            else:
                logger.warning(f"Failed to upload detection {spectrum_detection.detection_id}")
            
            return success
            
        except Exception as e:
            logger.error(f"Error uploading detection: {e}")
            self.metrics['failed_uploads'] += 1
            return False
    
    async def upload_detections_batch(self, spectrum_detections: List[SpectrumDetection]) -> bool:
        """Upload multiple detections in batch"""
        try:
            if not self.config['performance']['enable_batching']:
                # Upload individually if batching disabled
                results = []
                for detection in spectrum_detections:
                    result = await self.upload_detection(detection)
                    results.append(result)
                return all(results)
            
            # Convert all detections
            palantir_detections = [
                self._convert_spectrum_to_palantir(detection) 
                for detection in spectrum_detections
            ]
            
            # Batch upload
            if self.is_connected:
                success = await self._batch_upload_to_palantir(palantir_detections)
            else:
                # Mock batch upload
                success = await self._mock_batch_upload(palantir_detections)
            
            # Update metrics
            for detection in spectrum_detections:
                self.metrics['total_uploads'] += 1
                if success:
                    self.metrics['successful_uploads'] += 1
                else:
                    self.metrics['failed_uploads'] += 1
            
            return success
            
        except Exception as e:
            logger.error(f"Error in batch upload: {e}")
            return False
    
    async def _mock_upload(self, detection: DetectionResult) -> bool:
        """Mock upload for testing without real Palantir connection"""
        try:
            # Simulate network latency
            await asyncio.sleep(0.05)  # 50ms mock latency
            
            # Log mock upload
            logger.info(f"MOCK UPLOAD: {detection.detection_id} - {detection.object_class} ({detection.confidence:.2f})")
            
            # Save to local file for verification
            mock_file = Path("mock_palantir_uploads.json")
            mock_data = {
                'detection_id': detection.detection_id,
                'timestamp': detection.timestamp.isoformat(),
                'object_class': detection.object_class,
                'confidence': detection.confidence,
                'threat_level': detection.threat_level,
                'position': detection.position,
                'upload_time': datetime.now().isoformat()
            }
            
            # Append to mock file
            if mock_file.exists():
                with open(mock_file, 'r') as f:
                    existing_data = json.load(f)
                existing_data.append(mock_data)
            else:
                existing_data = [mock_data]
            
            with open(mock_file, 'w') as f:
                json.dump(existing_data, f, indent=2)
            
            return True
            
        except Exception as e:
            logger.error(f"Mock upload failed: {e}")
            return False
    
    async def _mock_batch_upload(self, detections: List[DetectionResult]) -> bool:
        """Mock batch upload"""
        try:
            await asyncio.sleep(0.1)  # 100ms mock batch latency
            
            logger.info(f"MOCK BATCH UPLOAD: {len(detections)} detections")
            
            # Save batch to mock file
            mock_file = Path("mock_palantir_batch_uploads.json")
            batch_data = {
                'batch_id': str(uuid.uuid4()),
                'timestamp': datetime.now().isoformat(),
                'detections': [
                    {
                        'detection_id': d.detection_id,
                        'object_class': d.object_class,
                        'confidence': d.confidence,
                        'threat_level': d.threat_level
                    }
                    for d in detections
                ]
            }
            
            if mock_file.exists():
                with open(mock_file, 'r') as f:
                    existing_batches = json.load(f)
                existing_batches.append(batch_data)
            else:
                existing_batches = [batch_data]
            
            with open(mock_file, 'w') as f:
                json.dump(existing_batches, f, indent=2)
            
            return True
            
        except Exception as e:
            logger.error(f"Mock batch upload failed: {e}")
            return False
    
    async def _batch_upload_to_palantir(self, detections: List[DetectionResult]) -> bool:
        """Real batch upload to Palantir"""
        try:
            # Create dataset in Foundry
            dataset_rid = await self.foundry_client.create_dataset(detections)
            
            # Upload to Palantir AIP
            for detection in detections:
                await self.palantir_client.send_detection(detection)
            
            logger.info(f"Batch uploaded to dataset: {dataset_rid}")
            return True
            
        except Exception as e:
            logger.error(f"Real batch upload failed: {e}")
            return False
    
    def _update_metrics(self, success: bool, upload_time: float):
        """Update upload metrics"""
        self.metrics['total_uploads'] += 1
        if success:
            self.metrics['successful_uploads'] += 1
        else:
            self.metrics['failed_uploads'] += 1
        
        # Update average upload time
        if self.metrics['total_uploads'] > 0:
            current_avg = self.metrics['avg_upload_time']
            self.metrics['avg_upload_time'] = (
                (current_avg * (self.metrics['total_uploads'] - 1) + upload_time) / 
                self.metrics['total_uploads']
            )
        
        self.metrics['last_upload_time'] = datetime.now().isoformat()
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get current metrics"""
        success_rate = (
            self.metrics['successful_uploads'] / max(self.metrics['total_uploads'], 1) * 100
        )
        
        return {
            **self.metrics,
            'success_rate_percent': success_rate,
            'is_connected': self.is_connected
        }
    
    async def start_background_uploader(self):
        """Start background uploader for queued detections"""
        logger.info("Starting background Palantir uploader...")
        
        while True:
            try:
                # Wait for detections or timeout
                try:
                    detection = await asyncio.wait_for(
                        self.upload_queue.get(), 
                        timeout=self.config['foundry']['upload_interval']
                    )
                    
                    # Upload single detection
                    await self.upload_detection(detection)
                    
                except asyncio.TimeoutError:
                    # No individual detections, check for batch
                    if self.config['performance']['enable_batching']:
                        batch = []
                        while not self.upload_queue.empty() and len(batch) < self.config['foundry']['batch_size']:
                            batch.append(self.upload_queue.get_nowait())
                        
                        if batch:
                            await self.upload_detections_batch(batch)
                
            except Exception as e:
                logger.error(f"Background uploader error: {e}")
                await asyncio.sleep(1.0)  # Brief pause before retry
    
    async def queue_detection(self, spectrum_detection: SpectrumDetection):
        """Queue detection for background upload"""
        await self.upload_queue.put(spectrum_detection)
    
    async def close(self):
        """Close connections and cleanup"""
        try:
            if self.palantir_client:
                await self.palantir_client.close()
            logger.info("SPECTRUM-Palantir bridge closed")
        except Exception as e:
            logger.error(f"Error closing bridge: {e}")

# Utility functions for SPECTRUM pipeline integration
def create_spectrum_detection(detection_data: Dict[str, Any]) -> SpectrumDetection:
    """Create SpectrumDetection from pipeline detection data"""
    return SpectrumDetection(
        detection_id=str(uuid.uuid4()),
        timestamp=datetime.now(),
        uav_id=detection_data.get('uav_id', 'UAV-001'),
        object_class=detection_data.get('class_name', 'unknown'),
        confidence=float(detection_data.get('confidence', 0.0)),
        bbox=detection_data.get('bbox', [0, 0, 0, 0]),
        image_path=detection_data.get('image_path', ''),
        threat_level=detection_data.get('threat_level', 'medium'),
        position=detection_data.get('position')
    )

# Example usage
async def main():
    """Example usage of SPECTRUM-Palantir bridge"""
    
    # Create bridge
    bridge = SpectrumPalantirBridge()
    
    # Initialize
    if await bridge.initialize():
        print("Bridge initialized successfully")
        
        # Create sample detection
        sample_detection = create_spectrum_detection({
            'class_name': 'military_tank',
            'confidence': 0.95,
            'bbox': [100, 100, 200, 200],
            'image_path': '/path/to/image.jpg'
        })
        
        # Upload detection
        success = await bridge.upload_detection(sample_detection)
        print(f"Upload successful: {success}")
        
        # Show metrics
        metrics = bridge.get_metrics()
        print(f"Metrics: {metrics}")
        
    else:
        print("Failed to initialize bridge")
    
    await bridge.close()

if __name__ == "__main__":
    asyncio.run(main())
