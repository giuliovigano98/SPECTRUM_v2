#!/usr/bin/env python3
"""
SPECTRUM Live — single entry point.

Starts the brain (drone ingest -> detection -> world model) and serves the
operator dashboard + HUD over HTTP/WebSocket.

Examples
--------
    # Demo with the bundled video standing in for a drone:
    python -m spectrum_live.run_server --source video.mp4

    # A real DJI-style drone streaming over RTMP/RTSP:
    python -m spectrum_live.run_server --source rtmp --uri rtmp://0.0.0.0/live/drone1
    python -m spectrum_live.run_server --source rtsp --uri rtsp://192.168.1.10:554/stream

    # Local webcam:
    python -m spectrum_live.run_server --source webcam --uri 0

Then open:
    http://localhost:8000/        (operator command dashboard — your PC)
    http://localhost:8000/hud     (HUD reference client — goggles)
"""
from __future__ import annotations

import argparse
import logging
import os


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SPECTRUM Live server")
    p.add_argument("--source", default=None,
                   help="source kind: file | rtmp | rtsp | webcam")
    p.add_argument("--uri", default=None,
                   help="stream URL / file path / webcam index")
    p.add_argument("--model", default=None, help="path to YOLO weights")
    p.add_argument("--device", default=None, help="cpu | mps | cuda | 0")
    p.add_argument("--host", default=None)
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--thermal", action="store_true", help="enable thermal stub")
    p.add_argument("--no-enhance", action="store_true",
                   help="disable scene-restoration preprocessing")
    return p.parse_args()


def apply_overrides(args: argparse.Namespace) -> None:
    """CLI args -> env so config.load_config() picks them up uniformly."""
    if args.source:
        os.environ["SPECTRUM_SOURCE_KIND"] = (
            "file" if args.source.endswith((".mp4", ".mov", ".avi", ".mkv"))
            else args.source)
        # allow `--source video.mp4` shorthand
        if args.source.endswith((".mp4", ".mov", ".avi", ".mkv")):
            os.environ["SPECTRUM_SOURCE_URI"] = args.source
    if args.uri:
        os.environ["SPECTRUM_SOURCE_URI"] = args.uri
    if args.model:
        os.environ["SPECTRUM_MODEL_PATH"] = args.model
    if args.device:
        os.environ["SPECTRUM_DEVICE"] = args.device
    if args.host:
        os.environ["SPECTRUM_HOST"] = args.host
    if args.port:
        os.environ["SPECTRUM_PORT"] = str(args.port)
    if args.thermal:
        os.environ["SPECTRUM_THERMAL"] = "1"
    if args.no_enhance:
        os.environ["SPECTRUM_ENHANCE"] = "0"


def main() -> None:
    logging.basicConfig(
        level=os.environ.get("SPECTRUM_LOG", "INFO"),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    args = parse_args()
    apply_overrides(args)

    import uvicorn
    from .config import load_config
    from .server.app import create_app

    cfg = load_config()
    app = create_app(cfg)

    print("=" * 64)
    print(" SPECTRUM LIVE")
    print(f"  source : {cfg.source.kind} -> {cfg.source.uri}")
    print(f"  model  : {cfg.inference.model_path} ({cfg.inference.device})")
    print(f"  dashboard : http://{cfg.server.host}:{cfg.server.port}/")
    print(f"  HUD       : http://{cfg.server.host}:{cfg.server.port}/hud")
    print("=" * 64)

    uvicorn.run(app, host=cfg.server.host, port=cfg.server.port, log_level="info")


if __name__ == "__main__":
    main()
