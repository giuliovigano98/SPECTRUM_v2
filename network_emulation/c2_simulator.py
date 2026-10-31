#!/usr/bin/env python3
"""
Command and Control (C2) Simulator for Military Computer Vision System
REST API and MQTT-based C2 environment simulation with 6G integration
"""

import asyncio
import json
import logging
import time
import uuid
from datetime import datetime
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
from enum import Enum
import threading
import queue

import paho.mqtt.client as mqtt
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import uvicorn

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ThreatLevel(Enum):
    """Threat classification levels"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

class DetectionStatus(Enum):
    """Detection processing status"""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"

@dataclass
class DetectionResult:
    """Detection result structure"""
    detection_id: str
    timestamp: datetime
    object_class: str
    confidence: float
    bounding_box: Dict[str, float]  # x1, y1, x2, y2
    threat_level: ThreatLevel
    uav_id: str
    frame_id: str
    processing_time: float
    network_latency: float

@dataclass
class UAVStatus:
    """UAV status information"""
    uav_id: str
    timestamp: datetime
    position: Dict[str, float]  # lat, lon, alt
    battery_level: float
    connection_status: str
    network_quality: float
    active_detections: int

class C2Message(BaseModel):
    """C2 message structure"""
    message_id: str
    timestamp: datetime
    message_type: str
    source: str
    destination: str
    payload: Dict[str, Any]

class C2Simulator:
    """Advanced C2 Simulator with REST API and MQTT support"""
    
    def __init__(self, mqtt_broker: str = "localhost", mqtt_port: int = 1883,
                 rest_port: int = 8000, ws_port: int = 8001):
        self.mqtt_broker = mqtt_broker
        self.mqtt_port = mqtt_port
        self.rest_port = rest_port
        self.ws_port = ws_port
        
        # Data storage
        self.detections: Dict[str, DetectionResult] = {}
        self.uav_status: Dict[str, UAVStatus] = {}
        self.c2_messages: queue.Queue = queue.Queue()
        self.active_websockets: List[WebSocket] = []
        
        # Performance metrics
        self.metrics = {
            'total_detections': 0,
            'processed_detections': 0,
            'failed_detections': 0,
            'avg_processing_time': 0.0,
            'avg_network_latency': 0.0,
            'system_uptime': time.time()
        }
        
        # Initialize FastAPI
        self.app = FastAPI(title="Military C2 Simulator", version="1.0.0")
        self._setup_routes()
        
        # Initialize MQTT client
        self.mqtt_client = mqtt.Client()
        self._setup_mqtt()
        
        logger.info("C2 Simulator initialized")
    
    def _setup_routes(self):
        """Setup FastAPI routes"""
        
        @self.app.get("/api/status")
        async def get_status():
            """Get C2 system status"""
            return {
                "status": "operational",
                "uptime": time.time() - self.metrics['system_uptime'],
                "active_uavs": len(self.uav_status),
                "total_detections": self.metrics['total_detections'],
                "metrics": self.metrics
            }
        
        @self.app.post("/api/detection")
        async def receive_detection(detection: dict):
            """Receive detection from UAV"""
            try:
                detection_id = str(uuid.uuid4())
                
                # Create detection result
                result = DetectionResult(
                    detection_id=detection_id,
                    timestamp=datetime.now(),
                    object_class=detection.get('object_class', 'unknown'),
                    confidence=detection.get('confidence', 0.0),
                    bounding_box=detection.get('bounding_box', {}),
                    threat_level=ThreatLevel(detection.get('threat_level', 'low')),
                    uav_id=detection.get('uav_id', 'unknown'),
                    frame_id=detection.get('frame_id', 'unknown'),
                    processing_time=detection.get('processing_time', 0.0),
                    network_latency=detection.get('network_latency', 0.0)
                )
                
                # Store detection
                self.detections[detection_id] = result
                
                # Update metrics
                self.metrics['total_detections'] += 1
                self.metrics['processed_detections'] += 1
                
                # Broadcast to WebSocket clients
                await self._broadcast_detection(result)
                
                # Publish to MQTT
                self._publish_detection(result)
                
                logger.info(f"Received detection: {detection_id}")
                return {"detection_id": detection_id, "status": "received"}
                
            except Exception as e:
                logger.error(f"Error processing detection: {e}")
                self.metrics['failed_detections'] += 1
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.get("/api/detections")
        async def get_detections(limit: int = 100, threat_level: Optional[str] = None):
            """Get recent detections"""
            detections = list(self.detections.values())
            
            # Filter by threat level
            if threat_level:
                detections = [d for d in detections if d.threat_level.value == threat_level]
            
            # Sort by timestamp and limit
            detections.sort(key=lambda x: x.timestamp, reverse=True)
            detections = detections[:limit]
            
            return [asdict(d) for d in detections]
        
        @self.app.post("/api/uav/status")
        async def update_uav_status(status: dict):
            """Update UAV status"""
            try:
                uav_status = UAVStatus(
                    uav_id=status.get('uav_id', 'unknown'),
                    timestamp=datetime.now(),
                    position=status.get('position', {}),
                    battery_level=status.get('battery_level', 100.0),
                    connection_status=status.get('connection_status', 'connected'),
                    network_quality=status.get('network_quality', 1.0),
                    active_detections=status.get('active_detections', 0)
                )
                
                self.uav_status[uav_status.uav_id] = uav_status
                self._publish_uav_status(uav_status)
                
                logger.info(f"Updated UAV status: {uav_status.uav_id}")
                return {"status": "updated"}
                
            except Exception as e:
                logger.error(f"Error updating UAV status: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.get("/api/uavs")
        async def get_uav_status():
            """Get all UAV status"""
            return {uav_id: asdict(status) for uav_id, status in self.uav_status.items()}
        
        @self.app.websocket("/ws")
        async def websocket_endpoint(websocket: WebSocket):
            """WebSocket endpoint for real-time updates"""
            await websocket.accept()
            self.active_websockets.append(websocket)
            
            try:
                while True:
                    await websocket.receive_text()  # Keep connection alive
            except WebSocketDisconnect:
                self.active_websockets.remove(websocket)
                logger.info("WebSocket client disconnected")
        
        @self.app.post("/api/command")
        async def send_command(command: dict):
            """Send command to UAV"""
            try:
                command_id = str(uuid.uuid4())
                
                # Create C2 message
                message = C2Message(
                    message_id=command_id,
                    timestamp=datetime.now(),
                    message_type="command",
                    source="c2",
                    destination=command.get('uav_id', 'all'),
                    payload=command
                )
                
                # Send via MQTT
                self._publish_message(message)
                
                logger.info(f"Sent command: {command_id}")
                return {"command_id": command_id, "status": "sent"}
                
            except Exception as e:
                logger.error(f"Error sending command: {e}")
                raise HTTPException(status_code=500, detail=str(e))
    
    def _setup_mqtt(self):
        """Setup MQTT client"""
        def on_connect(client, userdata, flags, rc):
            if rc == 0:
                logger.info("Connected to MQTT broker")
                # Subscribe to topics
                client.subscribe("military/uav/+")
                client.subscribe("military/detection/+")
                client.subscribe("military/command/+")
            else:
                logger.error(f"Failed to connect to MQTT broker: {rc}")
        
        def on_message(client, userdata, msg):
            try:
                topic = msg.topic
                payload = json.loads(msg.payload.decode())
                
                logger.info(f"Received MQTT message: {topic}")
                
                # Route message based on topic
                if "uav" in topic:
                    self._handle_uav_message(payload)
                elif "detection" in topic:
                    self._handle_detection_message(payload)
                elif "command" in topic:
                    self._handle_command_message(payload)
                    
            except Exception as e:
                logger.error(f"Error handling MQTT message: {e}")
        
        self.mqtt_client.on_connect = on_connect
        self.mqtt_client.on_message = on_message
        
        # Connect to broker
        try:
            self.mqtt_client.connect(self.mqtt_broker, self.mqtt_port, 60)
            self.mqtt_client.loop_start()
        except Exception as e:
            logger.warning(f"Failed to connect to MQTT broker: {e}")
    
    def _publish_detection(self, detection: DetectionResult):
        """Publish detection to MQTT"""
        try:
            topic = f"military/detection/{detection.uav_id}"
            payload = asdict(detection)
            payload['timestamp'] = detection.timestamp.isoformat()
            payload['threat_level'] = detection.threat_level.value
            
            self.mqtt_client.publish(topic, json.dumps(payload))
        except Exception as e:
            logger.error(f"Error publishing detection: {e}")
    
    def _publish_uav_status(self, status: UAVStatus):
        """Publish UAV status to MQTT"""
        try:
            topic = f"military/uav/{status.uav_id}"
            payload = asdict(status)
            payload['timestamp'] = status.timestamp.isoformat()
            
            self.mqtt_client.publish(topic, json.dumps(payload))
        except Exception as e:
            logger.error(f"Error publishing UAV status: {e}")
    
    def _publish_message(self, message: C2Message):
        """Publish C2 message to MQTT"""
        try:
            topic = f"military/command/{message.destination}"
            payload = asdict(message)
            payload['timestamp'] = message.timestamp.isoformat()
            
            self.mqtt_client.publish(topic, json.dumps(payload))
        except Exception as e:
            logger.error(f"Error publishing message: {e}")
    
    async def _broadcast_detection(self, detection: DetectionResult):
        """Broadcast detection to WebSocket clients"""
        if not self.active_websockets:
            return
        
        message = {
            "type": "detection",
            "data": asdict(detection),
            "timestamp": detection.timestamp.isoformat()
        }
        
        disconnected = []
        for ws in self.active_websockets:
            try:
                await ws.send_text(json.dumps(message))
            except:
                disconnected.append(ws)
        
        # Remove disconnected clients
        for ws in disconnected:
            self.active_websockets.remove(ws)
    
    def _handle_uav_message(self, payload: dict):
        """Handle UAV message from MQTT"""
        # Process UAV status update or other UAV messages
        logger.info(f"Handling UAV message: {payload}")
    
    def _handle_detection_message(self, payload: dict):
        """Handle detection message from MQTT"""
        # Process detection result
        logger.info(f"Handling detection message: {payload}")
    
    def _handle_command_message(self, payload: dict):
        """Handle command message from MQTT"""
        # Process command acknowledgment
        logger.info(f"Handling command message: {payload}")
    
    def run_rest_server(self):
        """Run REST API server"""
        uvicorn.run(self.app, host="0.0.0.0", port=self.rest_port)
    
    def start(self):
        """Start C2 simulator"""
        logger.info("Starting C2 Simulator")
        
        # Start REST server in separate thread
        rest_thread = threading.Thread(target=self.run_rest_server)
        rest_thread.daemon = True
        rest_thread.start()
        
        logger.info(f"C2 Simulator running on ports {self.rest_port} (REST) and {self.ws_port} (WebSocket)")
        logger.info(f"MQTT broker: {self.mqtt_broker}:{self.mqtt_port}")

def main():
    """Example usage of C2 Simulator"""
    logger.info("Starting C2 Simulator Test")
    
    # Initialize simulator
    simulator = C2Simulator()
    
    try:
        # Start simulator
        simulator.start()
        
        # Keep running
        while True:
            time.sleep(1)
            
    except KeyboardInterrupt:
        logger.info("Shutting down C2 Simulator")
    except Exception as e:
        logger.error(f"C2 Simulator error: {e}")

if __name__ == "__main__":
    main()
