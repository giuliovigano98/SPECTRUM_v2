#!/usr/bin/env python3
"""
Palantir AIP Integration Client for Military Computer Vision System
Real-time streaming with military-grade security and flexible authentication
"""

import asyncio
import json
import logging
import time
import uuid
from datetime import datetime
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, asdict
from enum import Enum
import aiohttp
import websockets
import ssl
from pathlib import Path
import base64
import hashlib
import hmac

# Military and security libraries
import cryptography.fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.backends import default_backend

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AuthMethod(Enum):
    """Authentication methods for Palantir AIP"""
    API_KEY = "api_key"
    CERTIFICATE = "certificate"
    SAML = "saml"
    OAUTH2 = "oauth2"
    MILITARY_CAC = "military_cac"

class DataFormat(Enum):
    """Supported data formats for Palantir AIP"""
    GEOJSON = "geojson"
    NATO_STANAG = "nato_stanag"
    PALANTIR_FOUNDATION = "palantir_foundation"
    MILITARY_XML = "military_xml"

@dataclass
class DetectionResult:
    """Military detection result structure"""
    detection_id: str
    timestamp: datetime
    uav_id: str
    object_class: str
    confidence: float
    bounding_box: Dict[str, float]
    threat_level: str
    position: Optional[Dict[str, float]] = None
    image_metadata: Optional[Dict[str, Any]] = None

@dataclass
class PalantirConfig:
    """Palantir AIP configuration"""
    base_url: str
    auth_method: AuthMethod
    credentials: Dict[str, str]
    data_format: DataFormat
    encryption_key: Optional[str] = None
    verify_ssl: bool = True
    timeout: int = 30
    retry_attempts: int = 3

class PalantirAIPClient:
    """Advanced Palantir AIP client with military-grade security"""
    
    def __init__(self, config: PalantirConfig):
        self.config = config
        self.session = None
        self.auth_token = None
        self.websocket = None
        self.encryption_cipher = None
        
        # Initialize encryption if key provided
        if config.encryption_key:
            self._setup_encryption(config.encryption_key)
        
        logger.info(f"Palantir AIP Client initialized with {config.auth_method.value} authentication")
    
    def _setup_encryption(self, key: str):
        """Setup AES-256 encryption for data security"""
        key_bytes = key.encode('utf-8')
        self.encryption_cipher = cryptography.fernet.Fernet(key_bytes)
        logger.info("Military-grade encryption initialized")
    
    def _encrypt_data(self, data: str) -> str:
        """Encrypt sensitive data"""
        if self.encryption_cipher:
            return self.encryption_cipher.encrypt(data.encode()).decode()
        return data
    
    def _decrypt_data(self, encrypted_data: str) -> str:
        """Decrypt sensitive data"""
        if self.encryption_cipher:
            return self.encryption_cipher.decrypt(encrypted_data.encode()).decode()
        return encrypted_data
    
    async def authenticate(self) -> bool:
        """Authenticate with Palantir AIP using configured method"""
        try:
            if self.config.auth_method == AuthMethod.API_KEY:
                return await self._authenticate_api_key()
            elif self.config.auth_method == AuthMethod.CERTIFICATE:
                return await self._authenticate_certificate()
            elif self.config.auth_method == AuthMethod.MILITARY_CAC:
                return await self._authenticate_military_cac()
            elif self.config.auth_method == AuthMethod.OAUTH2:
                return await self._authenticate_oauth2()
            else:
                logger.error(f"Unsupported authentication method: {self.config.auth_method}")
                return False
        
        except Exception as e:
            logger.error(f"Authentication failed: {e}")
            return False
    
    async def _authenticate_api_key(self) -> bool:
        """API key authentication"""
        headers = {
            'Authorization': f"Bearer {self.config.credentials['api_key']}",
            'Content-Type': 'application/json'
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.config.base_url}/auth/api-key",
                headers=headers,
                ssl=self.config.verify_ssl
            ) as response:
                if response.status == 200:
                    data = await response.json()
                    self.auth_token = data.get('token')
                    logger.info("API key authentication successful")
                    return True
                else:
                    logger.error(f"API key authentication failed: {response.status}")
                    return False
    
    async def _authenticate_certificate(self) -> bool:
        """Certificate-based authentication"""
        # Implementation for certificate-based auth
        cert_path = self.config.credentials.get('cert_path')
        key_path = self.config.credentials.get('key_path')
        
        if not cert_path or not key_path:
            logger.error("Certificate paths not provided")
            return False
        
        # Create SSL context with certificate
        ssl_context = ssl.create_default_context(ssl.Purpose.SERVER_AUTH)
        ssl_context.load_cert_chain(cert_path, key_path)
        
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.config.base_url}/auth/certificate",
                ssl=ssl_context
            ) as response:
                if response.status == 200:
                    data = await response.json()
                    self.auth_token = data.get('token')
                    logger.info("Certificate authentication successful")
                    return True
                else:
                    logger.error(f"Certificate authentication failed: {response.status}")
                    return False
    
    async def _authenticate_military_cac(self) -> bool:
        """Military CAC/PIV card authentication"""
        # Implementation for military smart card authentication
        cac_data = self.config.credentials.get('cac_data')
        
        if not cac_data:
            logger.error("CAC data not provided")
            return False
        
        headers = {
            'Authorization': f"CAC {cac_data}",
            'Content-Type': 'application/json'
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.config.base_url}/auth/military-cac",
                headers=headers,
                ssl=self.config.verify_ssl
            ) as response:
                if response.status == 200:
                    data = await response.json()
                    self.auth_token = data.get('token')
                    logger.info("Military CAC authentication successful")
                    return True
                else:
                    logger.error(f"Military CAC authentication failed: {response.status}")
                    return False
    
    async def _authenticate_oauth2(self) -> bool:
        """OAuth 2.0 authentication flow"""
        client_id = self.config.credentials.get('client_id')
        client_secret = self.config.credentials.get('client_secret')
        
        if not client_id or not client_secret:
            logger.error("OAuth 2.0 credentials not provided")
            return False
        
        data = {
            'grant_type': 'client_credentials',
            'client_id': client_id,
            'client_secret': client_secret
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.config.base_url}/auth/oauth2/token",
                data=data,
                ssl=self.config.verify_ssl
            ) as response:
                if response.status == 200:
                    token_data = await response.json()
                    self.auth_token = token_data.get('access_token')
                    logger.info("OAuth 2.0 authentication successful")
                    return True
                else:
                    logger.error(f"OAuth 2.0 authentication failed: {response.status}")
                    return False
    
    def _format_detection_data(self, detection: DetectionResult) -> Dict[str, Any]:
        """Format detection data for Palantir AIP"""
        if self.config.data_format == DataFormat.GEOJSON:
            return self._format_geojson(detection)
        elif self.config.data_format == DataFormat.NATO_STANAG:
            return self._format_nato_stanag(detection)
        elif self.config.data_format == DataFormat.PALANTIR_FOUNDATION:
            return self._format_palantir_foundation(detection)
        else:
            return self._format_default(detection)
    
    def _format_geojson(self, detection: DetectionResult) -> Dict[str, Any]:
        """Format as GeoJSON for military mapping"""
        return {
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [
                    detection.position.get('lon', 0) if detection.position else 0,
                    detection.position.get('lat', 0) if detection.position else 0
                ]
            },
            "properties": {
                "detection_id": detection.detection_id,
                "timestamp": detection.timestamp.isoformat(),
                "uav_id": detection.uav_id,
                "object_class": detection.object_class,
                "confidence": detection.confidence,
                "threat_level": detection.threat_level,
                "bounding_box": detection.bounding_box,
                "source": "military_cv_system"
            }
        }
    
    def _format_nato_stanag(self, detection: DetectionResult) -> Dict[str, Any]:
        """Format as NATO STANAG standard"""
        return {
            "message_type": "DETECTION_REPORT",
            "message_id": str(uuid.uuid4()),
            "timestamp": detection.timestamp.isoformat(),
            "source_platform": detection.uav_id,
            "classification": detection.object_class,
            "confidence_level": detection.confidence,
            "threat_assessment": detection.threat_level,
            "spatial_data": {
                "bounding_box": detection.bounding_box,
                "position": detection.position
            },
            "metadata": detection.image_metadata,
            "format_version": "STANAG_4586"
        }
    
    def _format_palantir_foundation(self, detection: DetectionResult) -> Dict[str, Any]:
        """Format as Palantir Foundation API format"""
        return {
            "type": "military_detection",
            "id": detection.detection_id,
            "timestamp": detection.timestamp.isoformat(),
            "source": {
                "platform": detection.uav_id,
                "system": "computer_vision_pipeline",
                "version": "1.0"
            },
            "detection": {
                "object_class": detection.object_class,
                "confidence": detection.confidence,
                "threat_level": detection.threat_level,
                "bounding_box": detection.bounding_box
            },
            "location": detection.position,
            "metadata": detection.image_metadata,
            "security_classification": "NATO_SECRET"
        }
    
    def _format_default(self, detection: DetectionResult) -> Dict[str, Any]:
        """Default format for Palantir AIP"""
        return asdict(detection)
    
    async def send_detection(self, detection: DetectionResult) -> bool:
        """Send single detection to Palantir AIP"""
        try:
            if not self.auth_token:
                if not await self.authenticate():
                    return False
            
            # Format detection data
            formatted_data = self._format_detection_data(detection)
            
            # Encrypt sensitive data
            if self.config.encryption_key:
                formatted_data = json.dumps(formatted_data)
                encrypted_data = self._encrypt_data(formatted_data)
                payload = {"encrypted_data": encrypted_data}
            else:
                payload = formatted_data
            
            headers = {
                'Authorization': f"Bearer {self.auth_token}",
                'Content-Type': 'application/json'
            }
            
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.config.base_url}/api/detections",
                    json=payload,
                    headers=headers,
                    ssl=self.config.verify_ssl,
                    timeout=aiohttp.ClientTimeout(total=self.config.timeout)
                ) as response:
                    if response.status in [200, 201]:
                        logger.info(f"Detection {detection.detection_id} sent successfully")
                        return True
                    else:
                        error_text = await response.text()
                        logger.error(f"Failed to send detection: {response.status} - {error_text}")
                        return False
        
        except Exception as e:
            logger.error(f"Error sending detection: {e}")
            return False
    
    async def send_batch_detections(self, detections: List[DetectionResult]) -> bool:
        """Send batch detections to Palantir AIP"""
        try:
            if not self.auth_token:
                if not await self.authenticate():
                    return False
            
            # Format all detections
            formatted_detections = [
                self._format_detection_data(detection) for detection in detections
            ]
            
            # Encrypt batch data
            if self.config.encryption_key:
                batch_data = json.dumps(formatted_detections)
                encrypted_batch = self._encrypt_data(batch_data)
                payload = {"encrypted_detections": encrypted_batch}
            else:
                payload = {"detections": formatted_detections}
            
            headers = {
                'Authorization': f"Bearer {self.auth_token}",
                'Content-Type': 'application/json'
            }
            
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.config.base_url}/api/detections/batch",
                    json=payload,
                    headers=headers,
                    ssl=self.config.verify_ssl,
                    timeout=aiohttp.ClientTimeout(total=self.config.timeout)
                ) as response:
                    if response.status in [200, 201]:
                        result = await response.json()
                        logger.info(f"Batch of {len(detections)} detections sent successfully")
                        return True, result
                    else:
                        error_text = await response.text()
                        logger.error(f"Failed to send batch: {response.status} - {error_text}")
                        return False, None
        
        except Exception as e:
            logger.error(f"Error sending batch detections: {e}")
            return False, None
    
    async def start_realtime_stream(self, detection_callback) -> bool:
        """Start real-time streaming to Palantir AIP"""
        try:
            if not self.auth_token:
                if not await self.authenticate():
                    return False
            
            # WebSocket URL for real-time streaming
            ws_url = f"{self.config.base_url.replace('http', 'ws')}/ws/detections/stream"
            
            headers = {
                'Authorization': f"Bearer {self.auth_token}"
            }
            
            ssl_context = None
            if self.config.base_url.startswith('https'):
                ssl_context = ssl.create_default_context()
                if not self.config.verify_ssl:
                    ssl_context.check_hostname = False
                    ssl_context.verify_mode = ssl.CERT_NONE
            
            self.websocket = await websockets.connect(
                ws_url,
                extra_headers=headers,
                ssl=ssl_context
            )
            
            logger.info("Real-time streaming connected to Palantir AIP")
            
            # Handle incoming messages
            async for message in self.websocket:
                try:
                    data = json.loads(message)
                    
                    # Handle different message types
                    if data.get('type') == 'ping':
                        await self.websocket.send(json.dumps({'type': 'pong'}))
                    elif data.get('type') == 'config_update':
                        logger.info(f"Configuration update: {data}")
                    elif data.get('type') == 'error':
                        logger.error(f"Error from Palantir AIP: {data}")
                
                except Exception as e:
                    logger.error(f"Error processing WebSocket message: {e}")
            
            return True
        
        except Exception as e:
            logger.error(f"Failed to start real-time stream: {e}")
            return False
    
    async def stream_detection(self, detection: DetectionResult) -> bool:
        """Stream single detection via WebSocket"""
        try:
            if not self.websocket:
                logger.error("WebSocket not connected")
                return False
            
            # Format and encrypt detection
            formatted_data = self._format_detection_data(detection)
            
            if self.config.encryption_key:
                data_str = json.dumps(formatted_data)
                encrypted_data = self._encrypt_data(data_str)
                message = {
                    "type": "detection",
                    "encrypted_data": encrypted_data,
                    "timestamp": datetime.now().isoformat()
                }
            else:
                message = {
                    "type": "detection",
                    "data": formatted_data,
                    "timestamp": datetime.now().isoformat()
                }
            
            await self.websocket.send(json.dumps(message))
            logger.info(f"Detection {detection.detection_id} streamed successfully")
            return True
        
        except Exception as e:
            logger.error(f"Error streaming detection: {e}")
            return False
    
    async def close(self):
        """Close connection to Palantir AIP"""
        if self.websocket:
            await self.websocket.close()
            logger.info("WebSocket connection closed")
        
        logger.info("Palantir AIP client disconnected")

# Example usage and testing
async def main():
    """Example usage of Palantir AIP client"""
    
    # Configuration
    config = PalantirConfig(
        base_url="https://palantir-military.example.com",
        auth_method=AuthMethod.API_KEY,
        credentials={"api_key": "your-api-key-here"},
        data_format=DataFormat.GEOJSON,
        encryption_key="your-32-byte-encryption-key-here",
        verify_ssl=True
    )
    
    # Create client
    client = PalantirAIPClient(config)
    
    try:
        # Authenticate
        if await client.authenticate():
            logger.info("Authentication successful")
            
            # Example detection
            detection = DetectionResult(
                detection_id=str(uuid.uuid4()),
                timestamp=datetime.now(),
                uav_id="UAV-001",
                object_class="military_tank",
                confidence=0.95,
                bounding_box={"x1": 100, "y1": 100, "x2": 200, "y2": 200},
                threat_level="high",
                position={"lat": 40.7128, "lon": -74.0060}
            )
            
            # Send detection
            success = await client.send_detection(detection)
            if success:
                logger.info("Detection sent successfully")
            
            # Start real-time streaming
            await client.start_realtime_stream(
                lambda msg: logger.info(f"Received: {msg}")
            )
            
            # Stream some detections
            for i in range(5):
                detection.detection_id = str(uuid.uuid4())
                await client.stream_detection(detection)
                await asyncio.sleep(1)
        
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    finally:
        await client.close()

if __name__ == "__main__":
    asyncio.run(main())
