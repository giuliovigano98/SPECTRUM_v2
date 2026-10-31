#!/usr/bin/env python3
"""
Military HQ Interface for Palantir AIP Integration
Advanced command center interface with real-time mapping and military features
"""

import asyncio
import json
import logging
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict
from enum import Enum
import aiohttp
import websockets
import folium
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from dash import Dash, dcc, html, Input, Output, State
import dash_bootstrap_components as dbc

# Import our Palantir client
from palantir_aip_client import PalantirAIPClient, DetectionResult, PalantirConfig, AuthMethod, DataFormat

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MapLayer(Enum):
    """Map layer types for military visualization"""
    DETECTIONS = "detections"
    UAV_POSITIONS = "uav_positions"
    THREAT_LEVELS = "threat_levels"
    INTELLIGENCE = "intelligence"
    SITUATIONAL_AWARENESS = "situational_awareness"

class FilterLevel(Enum):
    """Filter levels for military operations"""
    ALL = "all"
    HIGH_THREAT = "high_threat"
    MEDIUM_THREAT = "medium_threat"
    LOW_THREAT = "low_threat"
    CRITICAL_ASSETS = "critical_assets"

@dataclass
class MilitaryAsset:
    """Military asset tracking"""
    asset_id: str
    asset_type: str
    position: Dict[str, float]
    status: str
    last_update: datetime
    threat_level: str
    metadata: Dict[str, Any]

@dataclass
class OperationArea:
    """Military operational area definition"""
    area_id: str
    name: str
    coordinates: List[List[float]]  # [[lat, lon], ...]
    classification: str
    access_level: str

class MilitaryHQInterface:
    """Advanced Military HQ Interface with Palantir AIP integration"""
    
    def __init__(self, palantir_config: PalantirConfig):
        self.palantir_config = palantir_config
        self.palantir_client = None
        self.detections: List[DetectionResult] = []
        self.assets: Dict[str, MilitaryAsset] = {}
        self.operation_areas: Dict[str, OperationArea] = []
        self.active_filters: List[FilterLevel] = [FilterLevel.ALL]
        
        # Real-time updates
        self.last_update = datetime.now()
        self.update_interval = 5  # seconds
        
        # Dashboard setup
        self.app = Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
        self.setup_dashboard()
        
        logger.info("Military HQ Interface initialized")
    
    async def initialize(self):
        """Initialize the interface and connect to Palantir AIP"""
        try:
            # Initialize Palantir client
            self.palantir_client = PalantirAIPClient(self.palantir_config)
            
            # Authenticate
            if await self.palantir_client.authenticate():
                logger.info("Connected to Palantir AIP")
                
                # Start real-time streaming
                await self.palantir_client.start_realtime_stream(
                    self.handle_palantir_message
                )
                
                # Start background update tasks
                asyncio.create_task(self.background_updates())
                
                return True
            else:
                logger.error("Failed to authenticate with Palantir AIP")
                return False
        
        except Exception as e:
            logger.error(f"Initialization failed: {e}")
            return False
    
    async def handle_palantir_message(self, message: Dict[str, Any]):
        """Handle incoming messages from Palantir AIP"""
        try:
            msg_type = message.get('type')
            
            if msg_type == 'detection':
                await self.process_detection(message.get('data'))
            elif msg_type == 'intelligence_update':
                await self.process_intelligence_update(message.get('data'))
            elif msg_type == 'asset_update':
                await self.process_asset_update(message.get('data'))
            elif msg_type == 'threat_alert':
                await self.process_threat_alert(message.get('data'))
            else:
                logger.info(f"Unknown message type: {msg_type}")
        
        except Exception as e:
            logger.error(f"Error handling Palantir message: {e}")
    
    async def process_detection(self, detection_data: Dict[str, Any]):
        """Process incoming detection data"""
        try:
            # Convert to DetectionResult
            detection = DetectionResult(
                detection_id=detection_data.get('detection_id', ''),
                timestamp=datetime.fromisoformat(detection_data.get('timestamp', datetime.now().isoformat())),
                uav_id=detection_data.get('uav_id', ''),
                object_class=detection_data.get('object_class', ''),
                confidence=detection_data.get('confidence', 0.0),
                bounding_box=detection_data.get('bounding_box', {}),
                threat_level=detection_data.get('threat_level', 'low'),
                position=detection_data.get('position'),
                image_metadata=detection_data.get('image_metadata')
            )
            
            # Add to detections list
            self.detections.append(detection)
            
            # Update last update time
            self.last_update = datetime.now()
            
            # Trigger alerts for high-threat detections
            if detection.threat_level in ['high', 'critical']:
                await self.trigger_alert(detection)
            
            logger.info(f"Processed detection: {detection.object_class} at {detection.position}")
        
        except Exception as e:
            logger.error(f"Error processing detection: {e}")
    
    async def process_intelligence_update(self, intel_data: Dict[str, Any]):
        """Process intelligence updates from Palantir"""
        try:
            # Update operation areas or asset information
            if intel_data.get('type') == 'area_update':
                area = OperationArea(
                    area_id=intel_data.get('area_id', ''),
                    name=intel_data.get('name', ''),
                    coordinates=intel_data.get('coordinates', []),
                    classification=intel_data.get('classification', ''),
                    access_level=intel_data.get('access_level', '')
                )
                self.operation_areas[area.area_id] = area
            
            logger.info(f"Intelligence update processed: {intel_data.get('type')}")
        
        except Exception as e:
            logger.error(f"Error processing intelligence update: {e}")
    
    async def process_asset_update(self, asset_data: Dict[str, Any]):
        """Process asset updates"""
        try:
            asset = MilitaryAsset(
                asset_id=asset_data.get('asset_id', ''),
                asset_type=asset_data.get('asset_type', ''),
                position=asset_data.get('position', {}),
                status=asset_data.get('status', ''),
                last_update=datetime.fromisoformat(asset_data.get('last_update', datetime.now().isoformat())),
                threat_level=asset_data.get('threat_level', 'low'),
                metadata=asset_data.get('metadata', {})
            )
            
            self.assets[asset.asset_id] = asset
            logger.info(f"Asset updated: {asset.asset_id}")
        
        except Exception as e:
            logger.error(f"Error processing asset update: {e}")
    
    async def process_threat_alert(self, threat_data: Dict[str, Any]):
        """Process threat alerts"""
        try:
            threat_level = threat_data.get('threat_level', 'medium')
            message = threat_data.get('message', '')
            location = threat_data.get('location', {})
            
            # Log threat alert
            logger.warning(f"THREAT ALERT: {threat_level.upper()} - {message}")
            
            # Could trigger additional responses here
            # - Send notifications to commanders
            # - Update tactical displays
            # - Record in operational logs
        
        except Exception as e:
            logger.error(f"Error processing threat alert: {e}")
    
    async def trigger_alert(self, detection: DetectionResult):
        """Trigger alert for high-threat detection"""
        try:
            alert_message = {
                'type': 'threat_alert',
                'timestamp': datetime.now().isoformat(),
                'threat_level': detection.threat_level,
                'object_class': detection.object_class,
                'position': detection.position,
                'uav_id': detection.uav_id,
                'confidence': detection.confidence,
                'message': f"High-threat {detection.object_class} detected by {detection.uav_id}"
            }
            
            # Send to all connected clients
            # This would integrate with military notification systems
            logger.warning(f"ALERT TRIGGERED: {alert_message['message']}")
        
        except Exception as e:
            logger.error(f"Error triggering alert: {e}")
    
    def setup_dashboard(self):
        """Setup the Dash dashboard"""
        self.app.layout = dbc.Container([
            dbc.Row([
                # Left column - Map and controls
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4("Tactical Map", className="card-title"),
                            dcc.Graph(id='tactical-map', style={'height': '600px'}),
                            html.Div(id='map-controls', children=[
                                dbc.Row([
                                    dbc.Col([
                                        html.Label("Filter by Threat Level:"),
                                        dcc.Dropdown(
                                            id='threat-filter',
                                            options=[
                                                {'label': 'All Detections', 'value': 'all'},
                                                {'label': 'High Threat Only', 'value': 'high_threat'},
                                                {'label': 'Medium Threat Only', 'value': 'medium_threat'},
                                                {'label': 'Low Threat Only', 'value': 'low_threat'}
                                            ],
                                            value='all',
                                            className="mb-3"
                                        )
                                    ], width=6),
                                    dbc.Col([
                                        html.Label("Time Range:"),
                                        dcc.Dropdown(
                                            id='time-filter',
                                            options=[
                                                {'label': 'Last Hour', 'value': 1},
                                                {'label': 'Last 6 Hours', 'value': 6},
                                                {'label': 'Last 24 Hours', 'value': 24},
                                                {'label': 'Last Week', 'value': 168}
                                            ],
                                            value=6,
                                            className="mb-3"
                                        )
                                    ], width=6)
                                ]),
                                html.Div(id='layer-controls', children=[
                                    dbc.Checklist(
                                        id='layer-controls',
                                        options=[
                                            {'label': 'Show Detections', 'value': 'detections'},
                                            {'label': 'Show UAV Positions', 'value': 'uav_positions'},
                                            {'label': 'Show Threat Levels', 'value': 'threat_levels'},
                                            {'label': 'Show Intelligence', 'value': 'intelligence'}
                                        ],
                                        value=['detections', 'uav_positions'],
                                        className="mb-3"
                                    )
                                ])
                            ])
                        ])
                    ], className="mb-4")
                ], width=8),
                
                # Right column - Statistics and controls
                dbc.Col([
                    dbc.Row([
                        # Detection Statistics
                        dbc.Col([
                            dbc.Card([
                                dbc.CardBody([
                                    html.H5("Detection Statistics", className="card-title"),
                                    html.Div(id='detection-stats')
                                ])
                            ])
                        ], width=12),
                        
                        # Threat Level Distribution
                        dbc.Col([
                            dbc.Card([
                                dbc.CardBody([
                                    html.H5("Threat Distribution", className="card-title"),
                                    dcc.Graph(id='threat-distribution', style={'height': '300px'})
                                ])
                            ])
                        ], width=12),
                        
                        # Recent Alerts
                        dbc.Col([
                            dbc.Card([
                                dbc.CardBody([
                                    html.H5("Recent Alerts", className="card-title"),
                                    html.Div(id='recent-alerts', style={'max-height': '300px', 'overflow-y': 'auto'})
                                ])
                            ])
                        ], width=12)
                    ])
                ], width=4)
            ])
        ], fluid=True)
        
        # Setup callbacks
        self.setup_callbacks()
    
    def setup_callbacks(self):
        """Setup Dash callbacks"""
        @self.app.callback(
            [Output('tactical-map', 'figure'),
             Output('detection-stats', 'children'),
             Output('threat-distribution', 'figure'),
             Output('recent-alerts', 'children')],
            [Input('threat-filter', 'value'),
             Input('time-filter', 'value'),
             Input('layer-controls', 'value')]
        )
        def update_dashboard(threat_filter, time_filter, active_layers):
            # Filter detections based on criteria
            filtered_detections = self.filter_detections(threat_filter, time_filter)
            
            # Update map
            map_fig = self.create_tactical_map(filtered_detections, active_layers)
            
            # Update statistics
            stats_html = self.create_detection_stats(filtered_detections)
            
            # Update threat distribution
            threat_fig = self.create_threat_distribution(filtered_detections)
            
            # Update recent alerts
            alerts_html = self.create_recent_alerts(filtered_detections)
            
            return map_fig, stats_html, threat_fig, alerts_html
    
    def filter_detections(self, threat_filter: str, time_hours: int) -> List[DetectionResult]:
        """Filter detections based on threat level and time"""
        cutoff_time = datetime.now() - timedelta(hours=time_hours)
        
        filtered = []
        for detection in self.detections:
            # Time filter
            if detection.timestamp < cutoff_time:
                continue
            
            # Threat filter
            if threat_filter == 'high_threat' and detection.threat_level not in ['high', 'critical']:
                continue
            elif threat_filter == 'medium_threat' and detection.threat_level not in ['medium']:
                continue
            elif threat_filter == 'low_threat' and detection.threat_level not in ['low']:
                continue
            
            filtered.append(detection)
        
        return filtered
    
    def create_tactical_map(self, detections: List[DetectionResult], active_layers: List[str]) -> go.Figure:
        """Create tactical map with detections and assets"""
        # Create base map
        center_lat = 40.7128  # Default to NYC area
        center_lon = -74.0060
        
        fig = go.Figure()
        
        # Add base map layer
        fig.add_trace(go.Scattermapbox(
            lat=[center_lat],
            lon=[center_lon],
            mode='markers',
            marker=dict(size=1, color='white'),
            showlegend=False
        ))
        
        # Add detection markers if layer is active
        if 'detections' in active_layers:
            for detection in detections:
                if detection.position:
                    fig.add_trace(go.Scattermapbox(
                        lat=[detection.position['lat']],
                        lon=[detection.position['lon']],
                        mode='markers',
                        marker=dict(
                            size=8,
                            color=self.get_threat_color(detection.threat_level),
                            symbol='diamond'
                        ),
                        text=f"{detection.object_class}<br>Confidence: {detection.confidence:.2f}",
                        name='Detections'
                    ))
        
        # Add UAV positions if layer is active
        if 'uav_positions' in active_layers:
            uav_positions = self.get_uav_positions()
            for uav_id, position in uav_positions.items():
                fig.add_trace(go.Scattermapbox(
                    lat=[position['lat']],
                    lon=[position['lon']],
                    mode='markers',
                    marker=dict(
                        size=12,
                        color='blue',
                        symbol='triangle-up'
                    ),
                    text=f"UAV: {uav_id}",
                    name='UAV Positions'
                ))
        
        # Update layout
        fig.update_layout(
            mapbox=dict(
                style='open-street-map',
                center=dict(lat=center_lat, lon=center_lon),
                zoom=10
            ),
            showlegend=True,
            height=600,
            title="Military Tactical Map"
        )
        
        return fig
    
    def get_threat_color(self, threat_level: str) -> str:
        """Get color for threat level"""
        colors = {
            'low': 'green',
            'medium': 'yellow',
            'high': 'orange',
            'critical': 'red'
        }
        return colors.get(threat_level, 'gray')
    
    def get_uav_positions(self) -> Dict[str, Dict[str, float]]:
        """Get current UAV positions from detections"""
        positions = {}
        for detection in self.detections:
            if detection.uav_id not in positions:
                positions[detection.uav_id] = detection.position or {}
        return positions
    
    def create_detection_stats(self, detections: List[DetectionResult]) -> html.Div:
        """Create detection statistics HTML"""
        total_detections = len(detections)
        high_threat = sum(1 for d in detections if d.threat_level in ['high', 'critical'])
        medium_threat = sum(1 for d in detections if d.threat_level == 'medium')
        low_threat = sum(1 for d in detections if d.threat_level == 'low')
        
        # Object class distribution
        class_counts = {}
        for detection in detections:
            class_counts[detection.object_class] = class_counts.get(detection.object_class, 0) + 1
        
        top_classes = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)[:5]
        
        return html.Div([
            html.P(f"Total Detections: {total_detections}"),
            html.P(f"High Threat: {high_threat}", style={'color': 'red'}),
            html.P(f"Medium Threat: {medium_threat}", style={'color': 'orange'}),
            html.P(f"Low Threat: {low_threat}", style={'color': 'green'}),
            html.Hr(),
            html.H6("Top Detected Classes:"),
            html.Ul([
                html.Li(f"{cls}: {count}") for cls, count in top_classes
            ])
        ])
    
    def create_threat_distribution(self, detections: List[DetectionResult]) -> go.Figure:
        """Create threat level distribution chart"""
        threat_counts = {'low': 0, 'medium': 0, 'high': 0, 'critical': 0}
        for detection in detections:
            threat_counts[detection.threat_level] = threat_counts.get(detection.threat_level, 0) + 1
        
        fig = go.Figure(data=[
            go.Bar(
                x=list(threat_counts.keys()),
                y=list(threat_counts.values()),
                marker_color=['green', 'yellow', 'orange', 'red']
            )
        ])
        
        fig.update_layout(
            title="Threat Level Distribution",
            xaxis_title="Threat Level",
            yaxis_title="Count",
            height=300
        )
        
        return fig
    
    def create_recent_alerts(self, detections: List[DetectionResult]) -> html.Div:
        """Create recent alerts HTML"""
        # Get high/critical threat detections
        alerts = [d for d in detections if d.threat_level in ['high', 'critical']]
        alerts.sort(key=lambda x: x.timestamp, reverse=True)
        
        alert_items = []
        for alert in alerts[:10]:  # Show last 10 alerts
            alert_items.append(
                html.Div([
                    html.Strong(f"{alert.object_class}"),
                    html.Br(),
                    html.Small(f"Threat: {alert.threat_level.upper()}"),
                    html.Br(),
                    html.Small(f"Time: {alert.timestamp.strftime('%H:%M:%S')}"),
                    html.Hr()
                ], className="mb-2 p-2 border")
            )
        
        return html.Div(alert_items if alert_items else [html.P("No recent alerts")])
    
    async def background_updates(self):
        """Background task for periodic updates"""
        while True:
            try:
                await asyncio.sleep(self.update_interval)
                
                # Update last update time
                self.last_update = datetime.now()
                
                # Clean old detections (older than 24 hours)
                cutoff = datetime.now() - timedelta(hours=24)
                self.detections = [d for d in self.detections if d.timestamp > cutoff]
                
                logger.debug(f"Background update completed. Active detections: {len(self.detections)}")
            
            except Exception as e:
                logger.error(f"Background update error: {e}")
    
    def run_dashboard(self, host='0.0.0.0', port=8050):
        """Run the dashboard"""
        logger.info(f"Starting Military HQ Dashboard on http://{host}:{port}")
        self.app.run_server(host=host, port=port, debug=False)

# Example usage
async def main():
    """Example usage of Military HQ Interface"""
    
    # Palantir configuration
    palantir_config = PalantirConfig(
        base_url="https://palantir-military.example.com",
        auth_method=AuthMethod.API_KEY,
        credentials={"api_key": "your-api-key-here"},
        data_format=DataFormat.GEOJSON,
        encryption_key="your-32-byte-encryption-key-here"
    )
    
    # Create and initialize interface
    hq_interface = MilitaryHQInterface(palantir_config)
    
    if await hq_interface.initialize():
        logger.info("Military HQ Interface initialized successfully")
        
        # Run dashboard
        hq_interface.run_dashboard()
    else:
        logger.error("Failed to initialize Military HQ Interface")

if __name__ == "__main__":
    asyncio.run(main())
