"""
SPECTRUM Live — real-time drone-to-HUD situational awareness layer.

Turns the SPECTRUM detection research codebase into a deployable system:

    [Drone RTMP/RTSP]  ->  ingest  ->  InferenceEngine  ->  WorldModel
                                                              |
                          +-----------------------------------+
                          v                                   v
                Operator Dashboard (PC)              HUD goggles feed (WebSocket)
                "who / what / where"                 geolocated "X-ray" overlays

The "brain" is a single server; the "eyes" are drone cameras streamed in;
the "vision" is delivered to both an operator command dashboard and to
head-up-display goggles.
"""

__version__ = "0.1.0"
