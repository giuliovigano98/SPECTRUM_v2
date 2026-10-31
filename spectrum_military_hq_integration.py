#!/usr/bin/env python3
"""
SPECTRUM Military HQ Integration
Connects SPECTRUM pipeline with Military HQ Interface for real-time C2 operations
"""

import asyncio
import json
import logging
import time
import threading
from datetime import datetime
from typing import Dict, List, Any, Optional
from pathlib import Path
import sys

# Add project paths
sys.path.append(str(Path(__file__).parent / "palantir_integration"))

# Import Military HQ Interface
try:
    from military_hq_interface import MilitaryHQInterface, PalantirConfig, AuthMethod, DataFormat
    MILITARY_HQ_AVAILABLE = True
except ImportError:
    MILITARY_HQ_AVAILABLE = False
    logging.warning("Military HQ Interface not available")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SpectrumMilitaryHQIntegration:
    """Integration between SPECTRUM pipeline and Military HQ Interface"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or self._get_default_config()
        self.hq_interface = None
        self.is_running = False
        self.detection_history: List[Dict[str, Any]] = []
        self.alert_threshold = 0.8
        self.max_history = 1000
        
        # Statistics
        self.stats = {
            'total_detections': 0,
            'high_threat_detections': 0,
            'alerts_triggered': 0,
            'last_detection_time': None,
            'avg_confidence': 0.0
        }
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Default configuration for Military HQ integration"""
        return {
            'hq_interface': {
                'host': '0.0.0.0',
                'port': 8050,
                'debug': False
            },
            'palantir': {
                'base_url': 'https://palantir-military.example.com',
                'auth_method': 'API_KEY',
                'credentials': {'api_key': 'demo-api-key-12345'},
                'data_format': 'GEOJSON',
                'encryption_key': 'demo-32-byte-encryption-key-12345',
                'verify_ssl': False
            },
            'alerts': {
                'enable_alerts': True,
                'high_threat_threshold': 0.8,
                'medium_threat_threshold': 0.6,
                'alert_sound': True,
                'email_notifications': False
            },
            'dashboard': {
                'update_interval': 5.0,  # seconds
                'max_detections_display': 50,
                'auto_refresh': True,
                'show_statistics': True
            }
        }
    
    async def initialize(self) -> bool:
        """Initialize Military HQ Interface"""
        if not MILITARY_HQ_AVAILABLE:
            logger.error("Military HQ Interface not available")
            return False
        
        try:
            logger.info("Initializing SPECTRUM Military HQ integration...")
            
            # Create Palantir configuration
            palantir_config = PalantirConfig(
                base_url=self.config['palantir']['base_url'],
                auth_method=AuthMethod[self.config['palantir']['auth_method']],
                credentials=self.config['palantir']['credentials'],
                data_format=DataFormat[self.config['palantir']['data_format']],
                encryption_key=self.config['palantir']['encryption_key'].encode(),
                verify_ssl=self.config['palantir']['verify_ssl']
            )
            
            # Create and initialize HQ Interface
            self.hq_interface = MilitaryHQInterface(palantir_config)
            
            # Initialize the interface
            success = await self.hq_interface.initialize()
            
            if success:
                logger.info("Military HQ Interface initialized successfully")
                return True
            else:
                logger.error("Failed to initialize Military HQ Interface")
                return False
                
        except Exception as e:
            logger.error(f"Error initializing Military HQ integration: {e}")
            return False
    
    def process_spectrum_detection(self, detection_data: Dict[str, Any]) -> bool:
        """Process a detection from SPECTRUM pipeline"""
        try:
            # Convert to HQ format
            hq_detection = self._convert_to_hq_format(detection_data)
            
            # Add to history
            self.detection_history.append(hq_detection)
            if len(self.detection_history) > self.max_history:
                self.detection_history.pop(0)
            
            # Update statistics
            self._update_statistics(hq_detection)
            
            # Check for alerts
            if self.config['alerts']['enable_alerts']:
                self._check_alerts(hq_detection)
            
            # Send to HQ interface if available
            if self.hq_interface:
                # Send asynchronously without blocking
                threading.Thread(
                    target=self._send_to_hq_async,
                    args=(hq_detection,),
                    daemon=True
                ).start()
            
            logger.info(f"Processed SPECTRUM detection: {hq_detection['object_class']} ({hq_detection['confidence']:.2f})")
            return True
            
        except Exception as e:
            logger.error(f"Error processing SPECTRUM detection: {e}")
            return False
    
    def _convert_to_hq_format(self, detection_data: Dict[str, Any]) -> Dict[str, Any]:
        """Convert SPECTRUM detection to HQ format"""
        return {
            'detection_id': detection_data.get('detection_id', f"spec_{int(time.time())}"),
            'timestamp': detection_data.get('timestamp', datetime.now().isoformat()),
            'uav_id': detection_data.get('uav_id', 'UAV-SPECTRUM-001'),
            'object_class': detection_data.get('class_name', 'unknown'),
            'confidence': float(detection_data.get('confidence', 0.0)),
            'bbox': detection_data.get('bbox', [0, 0, 0, 0]),
            'threat_level': self._determine_threat_level(detection_data),
            'position': detection_data.get('position', {'lat': 40.7128, 'lon': -74.0060}),
            'image_path': detection_data.get('image_path', ''),
            'source_system': 'SPECTRUM',
            'processing_time': detection_data.get('processing_time', 0.0)
        }
    
    def _determine_threat_level(self, detection_data: Dict[str, Any]) -> str:
        """Determine threat level based on detection data"""
        confidence = detection_data.get('confidence', 0.0)
        class_name = detection_data.get('class_name', '').lower()
        
        if 'military' in class_name and confidence > self.config['alerts']['high_threat_threshold']:
            return 'high'
        elif 'military' in class_name and confidence > self.config['alerts']['medium_threat_threshold']:
            return 'medium'
        elif confidence > self.config['alerts']['high_threat_threshold']:
            return 'medium'
        else:
            return 'low'
    
    def _update_statistics(self, detection: Dict[str, Any]):
        """Update detection statistics"""
        self.stats['total_detections'] += 1
        
        if detection['threat_level'] == 'high':
            self.stats['high_threat_detections'] += 1
        
        self.stats['last_detection_time'] = detection['timestamp']
        
        # Update average confidence
        total_conf = self.stats['avg_confidence'] * (self.stats['total_detections'] - 1)
        self.stats['avg_confidence'] = (total_conf + detection['confidence']) / self.stats['total_detections']
    
    def _check_alerts(self, detection: Dict[str, Any]):
        """Check if detection should trigger alert"""
        if detection['threat_level'] == 'high':
            self.stats['alerts_triggered'] += 1
            
            alert_data = {
                'alert_type': 'high_threat_detection',
                'detection': detection,
                'timestamp': datetime.now().isoformat(),
                'message': f"High threat {detection['object_class']} detected with {detection['confidence']:.2f} confidence"
            }
            
            logger.warning(f"ALERT: {alert_data['message']}")
            
            # Send alert to HQ interface
            if self.hq_interface:
                threading.Thread(
                    target=self._send_alert_async,
                    args=(alert_data,),
                    daemon=True
                ).start()
    
    def _send_to_hq_async(self, detection: Dict[str, Any]):
        """Send detection to HQ interface asynchronously"""
        try:
            # This would send to the actual HQ interface
            # For now, we'll just log it
            logger.info(f"Sent to HQ: {detection['detection_id']} - {detection['object_class']}")
            
            # In a real implementation, this would call:
            # await self.hq_interface.process_detection(detection)
            
        except Exception as e:
            logger.error(f"Error sending to HQ: {e}")
    
    def _send_alert_async(self, alert_data: Dict[str, Any]):
        """Send alert to HQ interface asynchronously"""
        try:
            logger.warning(f"Alert sent to HQ: {alert_data['message']}")
            
            # In a real implementation, this would call:
            # await self.hq_interface.process_alert(alert_data)
            
        except Exception as e:
            logger.error(f"Error sending alert to HQ: {e}")
    
    async def start_dashboard(self):
        """Start the Military HQ dashboard"""
        if not self.hq_interface:
            logger.error("HQ Interface not initialized")
            return False
        
        try:
            logger.info("Starting Military HQ dashboard...")
            
            # Start dashboard in separate thread to avoid blocking
            def run_dashboard():
                self.hq_interface.run_dashboard(
                    host=self.config['hq_interface']['host'],
                    port=self.config['hq_interface']['port'],
                    debug=self.config['hq_interface']['debug']
                )
            
            dashboard_thread = threading.Thread(target=run_dashboard, daemon=True)
            dashboard_thread.start()
            
            self.is_running = True
            logger.info(f"Dashboard started at http://{self.config['hq_interface']['host']}:{self.config['hq_interface']['port']}")
            
            return True
            
        except Exception as e:
            logger.error(f"Error starting dashboard: {e}")
            return False
    
    def get_dashboard_data(self) -> Dict[str, Any]:
        """Get data for dashboard display"""
        recent_detections = self.detection_history[-self.config['dashboard']['max_detections_display']:]
        
        # Threat distribution
        threat_counts = {'low': 0, 'medium': 0, 'high': 0}
        class_counts = {}
        
        for detection in recent_detections:
            threat_counts[detection['threat_level']] += 1
            class_name = detection['object_class']
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        return {
            'recent_detections': recent_detections,
            'statistics': self.stats,
            'threat_distribution': threat_counts,
            'class_distribution': class_counts,
            'last_update': datetime.now().isoformat(),
            'system_status': 'active' if self.is_running else 'inactive'
        }
    
    def get_alerts(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get recent alerts"""
        alerts = []
        for detection in self.detection_history:
            if detection['threat_level'] == 'high':
                alerts.append({
                    'alert_type': 'high_threat_detection',
                    'detection': detection,
                    'timestamp': detection['timestamp'],
                    'message': f"High threat {detection['object_class']} detected"
                })
        
        return alerts[-limit:]
    
    async def run_integration(self):
        """Run the complete integration"""
        try:
            # Initialize
            if not await self.initialize():
                return False
            
            # Start dashboard
            if not await self.start_dashboard():
                return False
            
            logger.info("SPECTRUM Military HQ integration running...")
            
            # Keep running
            while self.is_running:
                await asyncio.sleep(1)
            
            return True
            
        except Exception as e:
            logger.error(f"Error running integration: {e}")
            return False
    
    def stop(self):
        """Stop the integration"""
        self.is_running = False
        logger.info("SPECTRUM Military HQ integration stopped")

# Integration with SPECTRUM pipeline
class SpectrumPipelineHQConnector:
    """Connector between SPECTRUM pipeline and Military HQ"""
    
    def __init__(self, hq_integration: SpectrumMilitaryHQIntegration):
        self.hq_integration = hq_integration
    
    def on_detection(self, detection_results: List[Dict[str, Any]], image_metadata: Dict[str, Any]):
        """Callback for SPECTRUM pipeline detections"""
        for i, detection in enumerate(detection_results):
            # Convert to HQ format
            detection_data = {
                'detection_id': f"spec_{int(time.time())}_{i}",
                'class_name': detection.get('class_name', 'unknown'),
                'confidence': detection.get('confidence', 0.0),
                'bbox': detection.get('bbox', [0, 0, 0, 0]),
                'image_path': image_metadata.get('path', ''),
                'uav_id': 'UAV-SPECTRUM-001',
                'processing_time': image_metadata.get('processing_time', 0.0),
                'position': image_metadata.get('position', {'lat': 40.7128, 'lon': -74.0060})
            }
            
            # Send to HQ
            self.hq_integration.process_spectrum_detection(detection_data)

# Example usage
async def main():
    """Example usage of SPECTRUM Military HQ integration"""
    
    # Create integration
    integration = SpectrumMilitaryHQIntegration()
    
    try:
        # Run integration
        success = await integration.run_integration()
        
        if success:
            print("SPECTRUM Military HQ integration running successfully")
            print(f"Dashboard available at: http://localhost:8050")
            
            # Simulate some detections
            for i in range(5):
                detection_data = {
                    'class_name': 'military_tank' if i % 2 == 0 else 'military_truck',
                    'confidence': 0.9 - (i * 0.1),
                    'bbox': [100 + i*10, 100 + i*10, 200 + i*10, 200 + i*10],
                    'image_path': f'/path/to/image_{i}.jpg'
                }
                
                integration.process_spectrum_detection(detection_data)
                await asyncio.sleep(2)
            
            # Keep running
            while True:
                await asyncio.sleep(10)
                
                # Show statistics
                stats = integration.get_dashboard_data()['statistics']
                print(f"Statistics: {stats}")
        
        else:
            print("Failed to start SPECTRUM Military HQ integration")
            
    except KeyboardInterrupt:
        print("\nShutting down integration...")
    finally:
        integration.stop()

if __name__ == "__main__":
    asyncio.run(main())
