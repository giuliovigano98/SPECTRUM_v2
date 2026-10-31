#!/usr/bin/env python3
"""
Military GeoJSON Transformation for Palantir Foundry
Transforms military detection data into Palantir-compatible GeoJSON format
"""

import json
import logging
from datetime import datetime
from typing import Dict, List, Any
from dataclasses import asdict

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MilitaryGeoJSONTransformer:
    """Transforms military detection data to Palantir GeoJSON format"""
    
    def __init__(self):
        self.transformation_id = None
        self.input_dataset = None
        self.output_features = []
        
        logger.info("Military GeoJSON Transformer initialized")
    
    def transform_detections(self, detections: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Transform detection data to military GeoJSON features"""
        try:
            logger.info(f"Transforming {len(detections)} military detections...")
            
            features = []
            for detection in detections:
                # Create GeoJSON feature for each detection
                feature = {
                    "type": "Feature",
                    "geometry": {
                        "type": "Point",
                        "coordinates": [
                            detection.get('position', {}).get('lon', 0),
                            detection.get('position', {}).get('lat', 0)
                        ]
                    },
                    "properties": {
                        # Basic detection information
                        "detection_id": detection.get('detection_id', ''),
                        "timestamp": detection.get('timestamp', datetime.now().isoformat()),
                        "uav_id": detection.get('uav_id', ''),
                        "object_class": detection.get('object_class', ''),
                        "confidence": detection.get('confidence', 0.0),
                        "threat_level": detection.get('threat_level', 'low'),
                        
                        # Military-specific properties
                        "military_classification": self._classify_military_object(detection.get('object_class', '')),
                        "nato_standard": self._get_nato_classification(detection.get('object_class', '')),
                        
                        # Bounding box information
                        "bounding_box": detection.get('bounding_box', {}),
                        
                        # Additional military metadata
                        "detection_source": "computer_vision_pipeline",
                        "sensor_type": "electro_optical",
                        "processing_confidence": "high",
                        "verification_status": "automated",
                        
                        # Operational context
                        "mission_context": "reconnaissance",
                        "operational_area": self._determine_operational_area(detection.get('position', {})),
                        "engagement_range": self._estimate_engagement_range(detection.get('object_class', '')),
                        
                        # Security classification
                        "security_classification": "NATO_SECRET",
                        "handling_instructions": "EYES_ONLY",
                        
                        # Technical metadata
                        "image_quality": "high",
                        "weather_conditions": "unknown",
                        "terrain_type": self._classify_terrain(detection.get('position', {})),
                        
                        # Palantir-specific fields
                        "source_system": "military_computer_vision_v1.0",
                        "data_freshness": "real_time",
                        "correlation_id": self._generate_correlation_id(detection),
                        "analysis_priority": "high"
                    }
                }
                
                features.append(feature)
            
            # Create complete GeoJSON structure
            geojson_output = {
                "type": "FeatureCollection",
                "features": features,
                "crs": {
                    "type": "name",
                    "properties": {
                        "name": "WGS84"
                    }
                },
                "metadata": {
                    "generated_at": datetime.now().isoformat(),
                    "source": "military_computer_vision_system",
                    "version": "1.0",
                    "transformation_type": "military_detection_to_geojson",
                    "total_features": len(features),
                    "threat_distribution": self._calculate_threat_distribution(features),
                    "object_class_distribution": self._calculate_class_distribution(features)
                }
            }
            
            logger.info(f"Transformation completed: {len(features)} features created")
            return geojson_output
        
        except Exception as e:
            logger.error(f"Transformation failed: {e}")
            raise
    
    def _classify_military_object(self, object_class: str) -> str:
        """Classify object into military categories"""
        military_classifications = {
            # Vehicles
            'military_tank': 'armored_combat_vehicle',
            'military_truck': 'logistics_vehicle',
            'military_vehicle': 'general_purpose_vehicle',
            'military_artillery': 'indirect_fire_system',
            'military_aircraft': 'fixed_wing_aircraft',
            'military_warship': 'naval_surface_combatant',
            
            # Personnel
            'soldier': 'military_personnel',
            'camouflage_soldier': 'special_operations_personnel',
            
            # Civilians
            'civilian': 'non_combatant',
            'civilian_vehicle': 'civilian_vehicle',
            
            # Infrastructure
            'trench': 'defensive_position',
            'weapon': 'individual_weapon'
        }
        
        return military_classifications.get(object_class, 'unknown_military_object')
    
    def _get_nato_classification(self, object_class: str) -> str:
        """Get NATO STANAG classification for object"""
        nato_classifications = {
            'military_tank': 'APC',
            'military_truck': 'TRUCK',
            'military_vehicle': 'UTILITY_VEHICLE',
            'military_artillery': 'ARTILLERY',
            'military_aircraft': 'AIRCRAFT',
            'military_warship': 'SURFACE_COMBATANT',
            'soldier': 'PERSONNEL',
            'camouflage_soldier': 'SPECIAL_FORCES',
            'civilian': 'CIVILIAN',
            'civilian_vehicle': 'CIVILIAN_VEHICLE',
            'trench': 'FORTIFICATION',
            'weapon': 'WEAPON'
        }
        
        return nato_classifications.get(object_class, 'UNKNOWN')
    
    def _determine_operational_area(self, position: Dict[str, float]) -> str:
        """Determine operational area based on position"""
        if not position:
            return "unknown"
        
        lat, lon = position.get('lat', 0), position.get('lon', 0)
        
        # Simple geographic area determination (would use real military boundaries)
        if 40.0 <= lat <= 42.0 and -75.0 <= lon <= -73.0:
            return "area_of_operations_alpha"
        elif 38.0 <= lat <= 41.0 and -74.0 <= lon <= -72.0:
            return "area_of_operations_bravo"
        elif 36.0 <= lat <= 40.0 and -73.0 <= lon <= -71.0:
            return "area_of_operations_charlie"
        else:
            return "area_of_operations_delta"
    
    def _estimate_engagement_range(self, object_class: str) -> str:
        """Estimate engagement range for object type"""
        engagement_ranges = {
            'military_tank': 'direct_fire_3000m',
            'military_truck': 'direct_fire_1500m',
            'military_vehicle': 'direct_fire_1000m',
            'military_artillery': 'indirect_fire_15000m',
            'military_aircraft': 'bvr_50000m',
            'military_warship': 'naval_gun_20000m',
            'soldier': 'small_arms_500m',
            'camouflage_soldier': 'stealth_detection_200m',
            'civilian': 'observation_2000m',
            'civilian_vehicle': 'observation_1500m',
            'trench': 'direct_fire_500m',
            'weapon': 'small_arms_100m'
        }
        
        return engagement_ranges.get(object_class, 'unknown_range')
    
    def _classify_terrain(self, position: Dict[str, float]) -> str:
        """Classify terrain type based on position (simplified)"""
        lat = position.get('lat', 0)
        
        # Simplified terrain classification
        if lat > 45.0:
            return 'mountainous'
        elif 30.0 <= lat <= 45.0:
            return 'hilly'
        elif 15.0 <= lat <= 30.0:
            return 'plains'
        else:
            return 'coastal'
    
    def _generate_correlation_id(self, detection: Dict[str, Any]) -> str:
        """Generate correlation ID for tracking detections across systems"""
        uav_id = detection.get('uav_id', 'unknown')
        timestamp = detection.get('timestamp', datetime.now().isoformat())
        object_class = detection.get('object_class', 'unknown')
        
        # Create deterministic correlation ID
        correlation_data = f"{uav_id}_{timestamp}_{object_class}"
        correlation_hash = hashlib.sha256(correlation_data.encode()).hexdigest()[:16]
        
        return f"CORR_{correlation_hash.upper()}"
    
    def _calculate_threat_distribution(self, features: List[Dict[str, Any]]) -> Dict[str, int]:
        """Calculate threat level distribution"""
        threat_counts = {'low': 0, 'medium': 0, 'high': 0, 'critical': 0}
        
        for feature in features:
            threat_level = feature.get('properties', {}).get('threat_level', 'low')
            if threat_level in threat_counts:
                threat_counts[threat_level] += 1
        
        return threat_counts
    
    def _calculate_class_distribution(self, features: List[Dict[str, Any]]) -> Dict[str, int]:
        """Calculate object class distribution"""
        class_counts = {}
        
        for feature in features:
            object_class = feature.get('properties', {}).get('object_class', 'unknown')
            class_counts[object_class] = class_counts.get(object_class, 0) + 1
        
        return class_counts
    
    def execute_transformation(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the transformation process"""
        try:
            logger.info("Executing military GeoJSON transformation...")
            
            # Extract detection data
            detections = input_data.get('data', [])
            
            # Transform detections
            geojson_result = self.transform_detections(detections)
            
            # Return transformation result
            result = {
                "success": True,
                "output_data": geojson_result,
                "output_format": "geojson",
                "total_features": len(geojson_result.get('features', [])),
                "transformation_metadata": {
                    "execution_time": datetime.now().isoformat(),
                    "input_records": len(detections),
                    "output_records": len(geojson_result.get('features', [])),
                    "threat_levels": list(set(d.get('properties', {}).get('threat_level', 'low') for d in detections)),
                    "object_classes": list(set(d.get('properties', {}).get('object_class', 'unknown') for d in detections))
                }
            }
            
            logger.info(f"Transformation executed successfully: {result['transformation_metadata']}")
            return result
        
        except Exception as e:
            logger.error(f"Transformation execution failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "execution_time": datetime.now().isoformat()
            }

# Example usage for testing
def main():
    """Example usage of Military GeoJSON Transformer"""
    
    transformer = MilitaryGeoJSONTransformer()
    
    # Example input data
    example_detections = [
        {
            "detection_id": "DET_001",
            "timestamp": "2024-04-04T10:30:00Z",
            "uav_id": "UAV_ALPHA_1",
            "object_class": "military_tank",
            "confidence": 0.92,
            "threat_level": "high",
            "position": {"lat": 40.7128, "lon": -74.0060},
            "bounding_box": {"x1": 100, "y1": 100, "x2": 200, "y2": 200}
        },
        {
            "detection_id": "DET_002",
            "timestamp": "2024-04-04T10:31:00Z",
            "uav_id": "UAV_ALPHA_1",
            "object_class": "camouflage_soldier",
            "confidence": 0.87,
            "threat_level": "critical",
            "position": {"lat": 40.7150, "lon": -74.0100},
            "bounding_box": {"x1": 150, "y1": 80, "x2": 220, "y2": 180}
        }
    ]
    
    # Execute transformation
    input_data = {"data": example_detections}
    result = transformer.execute_transformation(input_data)
    
    if result['success']:
        print("✅ Military GeoJSON transformation completed!")
        print(f"📊 Total features: {result['total_features']}")
        print(f"🎯 Threat levels: {result['transformation_metadata']['threat_levels']}")
        print(f"📋 Object classes: {result['transformation_metadata']['object_classes']}")
        
        # Save output
        output_file = "military_detections_transformed.geojson"
        with open(output_file, 'w') as f:
            json.dump(result['output_data'], f, indent=2)
        
        print(f"💾 Output saved to: {output_file}")
    else:
        print(f"❌ Transformation failed: {result['error']}")

if __name__ == "__main__":
    main()
