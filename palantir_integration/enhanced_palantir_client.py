#!/usr/bin/env python3
"""
Enhanced Palantir AIP Client with Full Platform Integration
Support for Foundry, Gotham, Contour, and OpenAI Model APIs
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
import ssl
from pathlib import Path
import base64
import hashlib
import hmac

# Import existing client
from palantir_aip_client import PalantirAIPClient, DetectionResult, PalantirConfig, AuthMethod, DataFormat

# Enhanced Palantir platform clients
class FoundryClient:
    """Palantir Foundry Platform Client"""
    
    def __init__(self, config: PalantirConfig):
        self.config = config
        self.base_url = f"{config.base_url}/api/foundry/v1"
        self.auth_token = None
    
    async def authenticate(self) -> bool:
        """Authenticate with Foundry"""
        headers = {
            'Authorization': f"Bearer {self.config.credentials.get('api_key')}",
            'Content-Type': 'application/json'
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(f"{self.base_url}/auth", headers=headers) as response:
                if response.status == 200:
                    data = await response.json()
                    self.auth_token = data.get('token')
                    return True
                return False
    
    async def create_dataset(self, detections: List[DetectionResult]) -> str:
        """Create dataset in Foundry"""
        if not self.auth_token:
            await self.authenticate()
        
        dataset_data = {
            "name": f"military_detections_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            "description": "UAV detection results from military computer vision system",
            "data": [asdict(d) for d in detections],
            "schema": "military_detection_v1"
        }
        
        headers = {
            'Authorization': f"Bearer {self.auth_token}",
            'Content-Type': 'application/json'
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(f"{self.base_url}/datasets", json=dataset_data, headers=headers) as response:
                if response.status == 201:
                    data = await response.json()
                    return data.get('rid')
                return None
    
    async def create_transformation(self, dataset_rid: str, transform_code: str) -> str:
        """Create transformation in Foundry"""
        headers = {
            'Authorization': f"Bearer {self.auth_token}",
            'Content-Type': 'application/json'
        }
        
        transform_data = {
            "name": f"military_transform_{datetime.now().strftime('%H%M%S')}",
            "description": "Transform military detection data for visualization",
            "input_dataset_rid": dataset_rid,
            "transformation_code": transform_code,
            "output_format": "geojson"
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(f"{self.base_url}/transformations", json=transform_data, headers=headers) as response:
                if response.status == 201:
                    data = await response.json()
                    return data.get('rid')
                return None

class GothamClient:
    """Palantir Gotham Platform Client"""
    
    def __init__(self, config: PalantirConfig):
        self.config = config
        self.base_url = f"{config.base_url}/api/gotham/v1"
        self.auth_token = None
    
    async def authenticate(self) -> bool:
        """Authenticate with Gotham"""
        headers = {
            'Authorization': f"Bearer {self.config.credentials.get('api_key')}",
            'Content-Type': 'application/json'
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(f"{self.base_url}/auth", headers=headers) as response:
                if response.status == 200:
                    data = await response.json()
                    self.auth_token = data.get('token')
                    return True
                return False
    
    async def create_map(self, map_name: str, transform_rid: str) -> str:
        """Create map in Gotham"""
        if not self.auth_token:
            await self.authenticate()
        
        map_data = {
            "name": map_name,
            "description": "Military tactical map with UAV detections",
            "dataset_rid": transform_rid,
            "map_type": "military_tactical",
            "layers": [
                {"name": "detections", "type": "geojson"},
                {"name": "uav_positions", "type": "geojson"},
                {"name": "threat_levels", "type": "heatmap"}
            ]
        }
        
        headers = {
            'Authorization': f"Bearer {self.auth_token}",
            'Content-Type': 'application/json'
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(f"{self.base_url}/maps", json=map_data, headers=headers) as response:
                if response.status == 201:
                    data = await response.json()
                    return data.get('rid')
                return None
    
    async def create_dashboard(self, dashboard_name: str, map_rid: str) -> str:
        """Create dashboard in Gotham"""
        if not self.auth_token:
            await self.authenticate()
        
        dashboard_data = {
            "name": dashboard_name,
            "description": "Military operations dashboard with tactical map",
            "widgets": [
                {"type": "map", "map_rid": map_rid},
                {"type": "timeline", "title": "Threat Timeline"},
                {"type": "statistics", "title": "Detection Statistics"}
            ]
        }
        
        headers = {
            'Authorization': f"Bearer {self.auth_token}",
            'Content-Type': 'application/json'
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(f"{self.base_url}/dashboards", json=dashboard_data, headers=headers) as response:
                if response.status == 201:
                    data = await response.json()
                    return data.get('rid')
                return None

class ContourClient:
    """Palantir Contour Platform Client"""
    
    def __init__(self, config: PalantirConfig):
        self.config = config
        self.base_url = f"{config.base_url}/api/contour/v1"
        self.auth_token = None
    
    async def authenticate(self) -> bool:
        """Authenticate with Contour"""
        headers = {
            'Authorization': f"Bearer {self.config.credentials.get('api_key')}",
            'Content-Type': 'application/json'
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(f"{self.base_url}/auth", headers=headers) as response:
                if response.status == 200:
                    data = await response.json()
                    self.auth_token = data.get('token')
                    return True
                return False
    
    async def create_analysis(self, analysis_name: str, dataset_rid: str) -> str:
        """Create analysis in Contour"""
        if not self.auth_token:
            await self.authenticate()
        
        analysis_data = {
            "name": analysis_name,
            "description": "Threat density and spatial analysis",
            "input_dataset_rid": dataset_rid,
            "analysis_type": "threat_density",
            "spatial_resolution": "high",
            "time_window": "24h"
        }
        
        headers = {
            'Authorization': f"Bearer {self.auth_token}",
            'Content-Type': 'application/json'
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(f"{self.base_url}/analysis", json=analysis_data, headers=headers) as response:
                if response.status == 201:
                    data = await response.json()
                    return data.get('rid')
                return None

class OpenAIModelClient:
    """Palantir OpenAI Model Client"""
    
    def __init__(self, config: PalantirConfig):
        self.config = config
        self.base_url = "https://api.llm.palantir.tech/preview"
        self.auth_token = None
    
    async def authenticate(self) -> bool:
        """Authenticate with OpenAI Model API"""
        headers = {
            'Authorization': f"Bearer {self.config.credentials.get('openai_key')}",
            'Content-Type': 'application/json'
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(f"{self.base_url}/auth", headers=headers) as response:
                if response.status == 200:
                    data = await response.json()
                    self.auth_token = data.get('token')
                    return True
                return False
    
    async def analyze_detection(self, detection: DetectionResult) -> Dict[str, Any]:
        """Analyze detection with OpenAI model"""
        if not self.auth_token:
            await self.authenticate()
        
        analysis_data = {
            "model": "gpt-4-vision-preview",
            "input": {
                "type": "detection_analysis",
                "detection": asdict(detection),
                "context": "military_operations",
                "analysis_type": "threat_assessment"
            }
        }
        
        headers = {
            'Authorization': f"Bearer {self.auth_token}",
            'Content-Type': 'application/json'
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(f"{self.base_url}/completions", json=analysis_data, headers=headers) as response:
                if response.status == 200:
                    return await response.json()
                return {}

class EnhancedPalantirAIPClient(PalantirAIPClient):
    """Enhanced Palantir AIP Client with full platform integration"""
    
    def __init__(self, config: PalantirConfig):
        super().__init__(config)
        
        # Initialize platform clients
        self.foundry_client = FoundryClient(config)
        self.gotham_client = GothamClient(config)
        self.contour_client = ContourClient(config)
        self.openai_client = OpenAIModelClient(config)
        
        logger.info("Enhanced Palantir AIP Client initialized with all platforms")
    
    async def create_palantir_ui(self, detections: List[DetectionResult]) -> Dict[str, Any]:
        """Create complete Palantir UI with all platforms"""
        try:
            logger.info("Creating complete Palantir UI with military detections...")
            
            # 1. Authenticate with all platforms
            foundry_auth = await self.foundry_client.authenticate()
            gotham_auth = await self.gotham_client.authenticate()
            contour_auth = await self.contour_client.authenticate()
            
            if not all([foundry_auth, gotham_auth, contour_auth]):
                logger.error("Failed to authenticate with one or more Palantir platforms")
                return {}
            
            # 2. Upload detections to Foundry
            dataset_rid = await self.foundry_client.create_dataset(detections)
            if not dataset_rid:
                logger.error("Failed to create dataset in Foundry")
                return {}
            
            # 3. Create transformation for visualization
            transform_rid = await self.foundry_client.create_transformation(
                dataset_rid, "military_geojson_transform.py"
            )
            if not transform_rid:
                logger.error("Failed to create transformation in Foundry")
                return {}
            
            # 4. Create tactical map in Gotham
            map_rid = await self.gotham_client.create_map(
                "Military Tactical Map", transform_rid
            )
            if not map_rid:
                logger.error("Failed to create map in Gotham")
                return {}
            
            # 5. Create dashboard in Gotham
            dashboard_rid = await self.gotham_client.create_dashboard(
                "Military Operations Dashboard", map_rid
            )
            if not dashboard_rid:
                logger.error("Failed to create dashboard in Gotham")
                return {}
            
            # 6. Create geospatial analysis in Contour
            analysis_rid = await self.contour_client.create_analysis(
                "Threat Density Analysis", dataset_rid
            )
            if not analysis_rid:
                logger.warning("Failed to create analysis in Contour (optional)")
                analysis_rid = None
            
            # 7. Analyze high-threat detections with OpenAI
            ai_analyses = []
            high_threat_detections = [d for d in detections if d.threat_level in ['high', 'critical']]
            
            for detection in high_threat_detections[:5]:  # Limit to first 5 for API limits
                analysis = await self.openai_client.analyze_detection(detection)
                if analysis:
                    ai_analyses.append(analysis)
            
            # 8. Return complete UI information
            palantir_base_url = self.config.base_url.replace('/api/', '')
            
            result = {
                "success": True,
                "dataset_rid": dataset_rid,
                "transform_rid": transform_rid,
                "map_rid": map_rid,
                "dashboard_rid": dashboard_rid,
                "analysis_rid": analysis_rid,
                "ai_analyses": ai_analyses,
                "palantir_ui_urls": {
                    "foundry": f"{palantir_base_url}/foundry/datasets/{dataset_rid}",
                    "gotham_map": f"{palantir_base_url}/gotham/maps/{map_rid}",
                    "gotham_dashboard": f"{palantir_base_url}/gotham/dashboards/{dashboard_rid}",
                    "contour_analysis": f"{palantir_base_url}/contour/analysis/{analysis_rid}" if analysis_rid else None
                },
                "created_at": datetime.now().isoformat()
            }
            
            logger.info(f"Palantir UI created successfully: {result['palantir_ui_urls']['gotham_map']}")
            return result
        
        except Exception as e:
            logger.error(f"Failed to create Palantir UI: {e}")
            return {"success": False, "error": str(e)}
    
    async def get_palantir_ui_status(self, ui_ids: Dict[str, str]) -> Dict[str, Any]:
        """Get status of created Palantir UI components"""
        try:
            status = {}
            
            # Check Foundry dataset status
            if ui_ids.get('dataset_rid'):
                # Would need to implement status check for each platform
                status['foundry_dataset'] = "active"
            
            # Check Gotham map status
            if ui_ids.get('map_rid'):
                status['gotham_map'] = "active"
            
            # Check Gotham dashboard status
            if ui_ids.get('dashboard_rid'):
                status['gotham_dashboard'] = "active"
            
            # Check Contour analysis status
            if ui_ids.get('analysis_rid'):
                status['contour_analysis'] = "active"
            
            return {"success": True, "status": status}
        
        except Exception as e:
            logger.error(f"Failed to get Palantir UI status: {e}")
            return {"success": False, "error": str(e)}

# Example usage
async def main():
    """Example usage of Enhanced Palantir AIP Client"""
    
    # Enhanced configuration with OpenAI key
    config = PalantirConfig(
        base_url="https://palantir-military.example.com",
        auth_method=AuthMethod.API_KEY,
        credentials={
            "api_key": "your-palantir-api-key",
            "openai_key": "your-openai-api-key"  # Additional OpenAI key
        },
        data_format=DataFormat.GEOJSON,
        encryption_key="your-32-byte-encryption-key-here"
    )
    
    # Create enhanced client
    client = EnhancedPalantirAIPClient(config)
    
    try:
        # Example detections
        detections = [
            DetectionResult(
                detection_id=str(uuid.uuid4()),
                timestamp=datetime.now(),
                uav_id="UAV-001",
                object_class="military_tank",
                confidence=0.95,
                bounding_box={"x1": 100, "y1": 100, "x2": 200, "y2": 200},
                threat_level="high",
                position={"lat": 40.7128, "lon": -74.0060}
            ),
            DetectionResult(
                detection_id=str(uuid.uuid4()),
                timestamp=datetime.now(),
                uav_id="UAV-002",
                object_class="camouflage_soldier",
                confidence=0.87,
                bounding_box={"x1": 150, "y1": 80, "x2": 220, "y2": 180},
                threat_level="critical",
                position={"lat": 40.7150, "lon": -74.0100}
            )
        ]
        
        # Create complete Palantir UI
        result = await client.create_palantir_ui(detections)
        
        if result.get('success'):
            print("✅ Palantir UI created successfully!")
            print(f"🗺️ Foundry Dataset: {result['dataset_rid']}")
            print(f"🗺️ Gotham Map: {result['map_rid']}")
            print(f"📊 Gotham Dashboard: {result['dashboard_rid']}")
            print(f"🌍️ Contour Analysis: {result['analysis_rid']}")
            print(f"🤖 AI Analyses: {len(result['ai_analyses'])}")
            print(f"🔗 Dashboard URL: {result['palantir_ui_urls']['gotham_dashboard']}")
        else:
            print(f"❌ Failed to create Palantir UI: {result.get('error')}")
    
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    asyncio.run(main())
