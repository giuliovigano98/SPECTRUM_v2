#!/usr/bin/env python3
"""
Mock Palantir Foundry Server
Simulates Palantir Foundry API endpoints for testing and development
"""

import asyncio
import json
import logging
import time
import uuid
from datetime import datetime
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
import aiohttp
from aiohttp import web, ClientSession
import pathlib

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class MockDetection:
    """Mock detection data structure"""
    detection_id: str
    timestamp: str
    object_class: str
    confidence: float
    threat_level: str
    position: Dict[str, float]
    uav_id: str

class MockPalantirServer:
    """Mock Palantir Foundry API server"""
    
    def __init__(self, host: str = "localhost", port: int = 8080):
        self.host = host
        self.port = port
        self.app = web.Application()
        self.detections: List[MockDetection] = []
        self.datasets: Dict[str, List[Dict]] = {}
        self.auth_tokens: Dict[str, Dict] = {}
        self.setup_routes()
    
    def setup_routes(self):
        """Setup API routes"""
        # Authentication endpoints
        self.app.router.add_post('/api/foundry/v1/auth', self.authenticate)
        self.app.router.add_post('/api/auth', self.authenticate)
        
        # Dataset endpoints
        self.app.router.add_post('/api/foundry/v1/datasets', self.create_dataset)
        self.app.router.add_get('/api/foundry/v1/datasets', self.list_datasets)
        self.app.router.add_post('/api/foundry/v1/datasets/{dataset_id}/data', self.upload_data)
        
        # Detection endpoints
        self.app.router.add_post('/api/detections', self.upload_detection)
        self.app.router.add_get('/api/detections', self.get_detections)
        self.app.router.add_get('/api/detections/{detection_id}', self.get_detection)
        
        # Streaming endpoints
        self.app.router.add_get('/api/stream/detections', self.stream_detections)
        self.app.router.add_ws('/ws/detections', self.websocket_detections)
        
        # Health check
        self.app.router.add_get('/health', self.health_check)
        self.app.router.add_get('/api/health', self.health_check)
    
    async def authenticate(self, request):
        """Mock authentication endpoint"""
        try:
            data = await request.json()
            api_key = data.get('api_key') or request.headers.get('Authorization', '').replace('Bearer ', '')
            
            if not api_key:
                return web.json_response(
                    {'error': 'API key required'}, 
                    status=401
                )
            
            # Generate mock token
            token = f"mock_token_{uuid.uuid4().hex[:16]}"
            self.auth_tokens[token] = {
                'api_key': api_key,
                'created_at': datetime.now().isoformat(),
                'expires_at': (datetime.now().timestamp() + 3600)
            }
            
            return web.json_response({
                'token': token,
                'expires_in': 3600,
                'user': {
                    'id': 'mock_user_001',
                    'name': 'SPECTRUM Test User',
                    'role': 'military_analyst'
                }
            })
            
        except Exception as e:
            logger.error(f"Auth error: {e}")
            return web.json_response(
                {'error': 'Authentication failed'}, 
                status=500
            )
    
    async def create_dataset(self, request):
        """Mock dataset creation endpoint"""
        try:
            # Verify authentication
            auth_result = await self._verify_auth(request)
            if not auth_result:
                return web.json_response(
                    {'error': 'Unauthorized'}, 
                    status=401
                )
            
            data = await request.json()
            dataset_id = f"dataset_{uuid.uuid4().hex[:12]}"
            
            dataset_info = {
                'id': dataset_id,
                'name': data.get('name', 'Untitled Dataset'),
                'description': data.get('description', ''),
                'created_at': datetime.now().isoformat(),
                'created_by': auth_result['user']['id'],
                'record_count': 0,
                'status': 'active'
            }
            
            self.datasets[dataset_id] = []
            
            return web.json_response({
                'dataset_rid': dataset_id,
                'dataset_info': dataset_info
            })
            
        except Exception as e:
            logger.error(f"Dataset creation error: {e}")
            return web.json_response(
                {'error': 'Dataset creation failed'}, 
                status=500
            )
    
    async def list_datasets(self, request):
        """Mock dataset listing endpoint"""
        try:
            auth_result = await self._verify_auth(request)
            if not auth_result:
                return web.json_response(
                    {'error': 'Unauthorized'}, 
                    status=401
                )
            
            datasets = []
            for dataset_id, records in self.datasets.items():
                datasets.append({
                    'id': dataset_id,
                    'name': f"Dataset {dataset_id}",
                    'record_count': len(records),
                    'created_at': datetime.now().isoformat()
                })
            
            return web.json_response({
                'datasets': datasets,
                'total_count': len(datasets)
            })
            
        except Exception as e:
            logger.error(f"Dataset listing error: {e}")
            return web.json_response(
                {'error': 'Failed to list datasets'}, 
                status=500
            )
    
    async def upload_data(self, request):
        """Mock data upload to dataset endpoint"""
        try:
            auth_result = await self._verify_auth(request)
            if not auth_result:
                return web.json_response(
                    {'error': 'Unauthorized'}, 
                    status=401
                )
            
            dataset_id = request.match_info['dataset_id']
            if dataset_id not in self.datasets:
                return web.json_response(
                    {'error': 'Dataset not found'}, 
                    status=404
                )
            
            data = await request.json()
            
            # Add records to dataset
            if isinstance(data, list):
                self.datasets[dataset_id].extend(data)
            else:
                self.datasets[dataset_id].append(data)
            
            return web.json_response({
                'success': True,
                'records_added': len(data) if isinstance(data, list) else 1,
                'total_records': len(self.datasets[dataset_id])
            })
            
        except Exception as e:
            logger.error(f"Data upload error: {e}")
            return web.json_response(
                {'error': 'Data upload failed'}, 
                status=500
            )
    
    async def upload_detection(self, request):
        """Mock detection upload endpoint"""
        try:
            auth_result = await self._verify_auth(request)
            if not auth_result:
                return web.json_response(
                    {'error': 'Unauthorized'}, 
                    status=401
                )
            
            data = await request.json()
            
            # Create mock detection
            detection = MockDetection(
                detection_id=data.get('detection_id', str(uuid.uuid4())),
                timestamp=data.get('timestamp', datetime.now().isoformat()),
                object_class=data.get('object_class', 'unknown'),
                confidence=data.get('confidence', 0.0),
                threat_level=data.get('threat_level', 'medium'),
                position=data.get('position', {'lat': 0.0, 'lon': 0.0}),
                uav_id=data.get('uav_id', 'UAV-001')
            )
            
            self.detections.append(detection)
            
            logger.info(f"Mock detection uploaded: {detection.detection_id} - {detection.object_class}")
            
            return web.json_response({
                'success': True,
                'detection_id': detection.detection_id,
                'uploaded_at': datetime.now().isoformat()
            })
            
        except Exception as e:
            logger.error(f"Detection upload error: {e}")
            return web.json_response(
                {'error': 'Detection upload failed'}, 
                status=500
            )
    
    async def get_detections(self, request):
        """Mock get detections endpoint"""
        try:
            auth_result = await self._verify_auth(request)
            if not auth_result:
                return web.json_response(
                    {'error': 'Unauthorized'}, 
                    status=401
                )
            
            # Parse query parameters
            limit = int(request.query.get('limit', 100))
            offset = int(request.query.get('offset', 0))
            threat_level = request.query.get('threat_level')
            
            # Filter detections
            filtered_detections = self.detections
            if threat_level:
                filtered_detections = [d for d in filtered_detections if d.threat_level == threat_level]
            
            # Paginate
            paginated_detections = filtered_detections[offset:offset + limit]
            
            return web.json_response({
                'detections': [asdict(d) for d in paginated_detections],
                'total_count': len(filtered_detections),
                'offset': offset,
                'limit': limit
            })
            
        except Exception as e:
            logger.error(f"Get detections error: {e}")
            return web.json_response(
                {'error': 'Failed to get detections'}, 
                status=500
            )
    
    async def get_detection(self, request):
        """Mock get single detection endpoint"""
        try:
            auth_result = await self._verify_auth(request)
            if not auth_result:
                return web.json_response(
                    {'error': 'Unauthorized'}, 
                    status=401
                )
            
            detection_id = request.match_info['detection_id']
            
            for detection in self.detections:
                if detection.detection_id == detection_id:
                    return web.json_response(asdict(detection))
            
            return web.json_response(
                {'error': 'Detection not found'}, 
                status=404
            )
            
        except Exception as e:
            logger.error(f"Get detection error: {e}")
            return web.json_response(
                {'error': 'Failed to get detection'}, 
                status=500
            )
    
    async def stream_detections(self, request):
        """Mock Server-Sent Events stream endpoint"""
        try:
            auth_result = await self._verify_auth(request)
            if not auth_result:
                return web.Response(
                    text='data: {"error": "Unauthorized"}\n\n',
                    content_type='text/event-stream',
                    status=401
                )
            
            response = web.StreamResponse()
            response.content_type = 'text/event-stream'
            await response.prepare(request)
            
            # Stream existing detections
            for detection in self.detections[-10:]:  # Last 10 detections
                data = json.dumps(asdict(detection))
                await response.write(f'data: {data}\n\n'.encode())
                await asyncio.sleep(0.1)
            
            # Keep connection alive and stream new detections
            last_count = len(self.detections)
            while True:
                if len(self.detections) > last_count:
                    for detection in self.detections[last_count:]:
                        data = json.dumps(asdict(detection))
                        await response.write(f'data: {data}\n\n'.encode())
                    last_count = len(self.detections)
                
                await response.write(': keepalive\n\n'.encode())
                await asyncio.sleep(5)
                
        except Exception as e:
            logger.error(f"Stream error: {e}")
        finally:
            if not response.prepared:
                await response.prepare(request)
            await response.write_eof()
    
    async def websocket_detections(self, request):
        """Mock WebSocket endpoint for real-time detections"""
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        
        logger.info("WebSocket connection established")
        
        try:
            # Send existing detections
            for detection in self.detections[-5:]:  # Last 5 detections
                await ws.send_str(json.dumps(asdict(detection)))
                await asyncio.sleep(0.1)
            
            # Stream new detections
            last_count = len(self.detections)
            while not ws.closed:
                if len(self.detections) > last_count:
                    for detection in self.detections[last_count:]:
                        await ws.send_str(json.dumps(asdict(detection)))
                    last_count = len(self.detections)
                
                await asyncio.sleep(1)
                
        except Exception as e:
            logger.error(f"WebSocket error: {e}")
        finally:
            await ws.close()
            logger.info("WebSocket connection closed")
        
        return ws
    
    async def health_check(self, request):
        """Health check endpoint"""
        return web.json_response({
            'status': 'healthy',
            'timestamp': datetime.now().isoformat(),
            'version': 'mock-palantir-1.0.0',
            'statistics': {
                'total_detections': len(self.detections),
                'total_datasets': len(self.datasets),
                'active_tokens': len(self.auth_tokens)
            }
        })
    
    async def _verify_auth(self, request) -> Optional[Dict]:
        """Verify authentication token"""
        auth_header = request.headers.get('Authorization', '')
        if auth_header.startswith('Bearer '):
            token = auth_header[7:]
            if token in self.auth_tokens:
                # Check if token expired
                token_data = self.auth_tokens[token]
                if datetime.now().timestamp() < token_data['expires_at']:
                    return {'user': {'id': 'mock_user_001'}}
        
        return None
    
    async def start(self):
        """Start the mock server"""
        runner = web.AppRunner(self.app)
        await runner.setup()
        site = web.TCPSite(runner, self.host, self.port)
        await site.start()
        
        logger.info(f"Mock Palantir server started at http://{self.host}:{self.port}")
        logger.info("Available endpoints:")
        logger.info("  POST /api/foundry/v1/auth - Authentication")
        logger.info("  POST /api/foundry/v1/datasets - Create dataset")
        logger.info("  POST /api/detections - Upload detection")
        logger.info("  GET  /api/detections - Get detections")
        logger.info("  GET  /api/stream/detections - SSE stream")
        logger.info("  WS   /ws/detections - WebSocket stream")
        logger.info("  GET  /health - Health check")
        
        return runner

# Client for testing the mock server
class MockPalantirClient:
    """Client for testing mock Palantir server"""
    
    def __init__(self, base_url: str = "http://localhost:8080"):
        self.base_url = base_url
        self.session = None
        self.auth_token = None
    
    async def connect(self):
        """Connect to mock server"""
        self.session = ClientSession()
        
        # Authenticate
        auth_data = {'api_key': 'demo-api-key-12345'}
        async with self.session.post(f"{self.base_url}/api/foundry/v1/auth", json=auth_data) as resp:
            if resp.status == 200:
                data = await resp.json()
                self.auth_token = data['token']
                logger.info("Authenticated with mock Palantir server")
                return True
            else:
                logger.error("Authentication failed")
                return False
    
    async def upload_detection(self, detection_data: Dict[str, Any]) -> bool:
        """Upload detection to mock server"""
        if not self.session or not self.auth_token:
            return False
        
        headers = {'Authorization': f'Bearer {self.auth_token}'}
        async with self.session.post(
            f"{self.base_url}/api/detections", 
            json=detection_data, 
            headers=headers
        ) as resp:
            return resp.status == 200
    
    async def get_detections(self, limit: int = 10) -> List[Dict]:
        """Get detections from mock server"""
        if not self.session or not self.auth_token:
            return []
        
        headers = {'Authorization': f'Bearer {self.auth_token}'}
        async with self.session.get(
            f"{self.base_url}/api/detections?limit={limit}", 
            headers=headers
        ) as resp:
            if resp.status == 200:
                data = await resp.json()
                return data.get('detections', [])
            return []
    
    async def close(self):
        """Close client connection"""
        if self.session:
            await self.session.close()

# Example usage
async def main():
    """Run mock Palantir server example"""
    
    # Start mock server
    server = MockPalantirServer()
    runner = await server.start()
    
    try:
        # Test client
        client = MockPalantirClient()
        if await client.connect():
            # Upload test detection
            test_detection = {
                'detection_id': str(uuid.uuid4()),
                'object_class': 'military_tank',
                'confidence': 0.95,
                'threat_level': 'high',
                'position': {'lat': 40.7128, 'lon': -74.0060},
                'uav_id': 'UAV-001'
            }
            
            success = await client.upload_detection(test_detection)
            print(f"Upload successful: {success}")
            
            # Get detections
            detections = await client.get_detections()
            print(f"Retrieved {len(detections)} detections")
            
        await client.close()
        
        # Keep server running
        print("Mock Palantir server running. Press Ctrl+C to stop...")
        while True:
            await asyncio.sleep(1)
            
    except KeyboardInterrupt:
        print("\nShutting down mock server...")
    finally:
        await runner.cleanup()

if __name__ == "__main__":
    asyncio.run(main())
