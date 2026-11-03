"""
FastAPI server — the single endpoint everything connects to.

Serves:
  GET  /                      -> operator dashboard (Palantir-style, your PC)
  GET  /hud                   -> reference HUD client (goggles)
  GET  /api/status            -> pipeline + config status (JSON)
  GET  /api/world             -> current world snapshot (JSON)
  GET  /video.mjpeg           -> annotated MJPEG stream (dashboard video panel)
  WS   /ws/world              -> live world-state stream (dashboard + HUD)

Both the dashboard and the HUD goggles consume /ws/world, so they always show
the same situational picture. The WebSocket schema is documented in the README
so any native headset client can be built against it later.
"""
from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import (HTMLResponse, JSONResponse, StreamingResponse,
                               FileResponse)
from fastapi.staticfiles import StaticFiles

from ..config import AppConfig, load_config
from .pipeline_runner import PipelineRunner

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"


def create_app(cfg: AppConfig | None = None) -> FastAPI:
    cfg = cfg or load_config()
    app = FastAPI(title="SPECTRUM Live", version="0.1.0")
    runner = PipelineRunner(cfg)
    app.state.cfg = cfg
    app.state.runner = runner

    @app.on_event("startup")
    async def _startup() -> None:
        runner.start()

    @app.on_event("shutdown")
    async def _shutdown() -> None:
        runner.stop()

    # -- pages -------------------------------------------------------------
    @app.get("/", response_class=HTMLResponse)
    async def dashboard() -> HTMLResponse:
        return HTMLResponse((STATIC_DIR / "dashboard" / "index.html").read_text())

    @app.get("/hud", response_class=HTMLResponse)
    async def hud() -> HTMLResponse:
        return HTMLResponse((STATIC_DIR / "hud" / "index.html").read_text())

    # -- REST --------------------------------------------------------------
    @app.get("/api/status")
    async def status() -> JSONResponse:
        engine = runner._engine
        return JSONResponse({
            "status": runner.status,
            "perf": runner.perf_summary(),
            "config": {
                "source": cfg.source.kind + ":" + str(cfg.source.uri),
                "model": cfg.inference.model_path,
                "model_task": getattr(engine, "task", None),
                "end2end": getattr(engine, "end2end", None),
                "device": cfg.inference.device,
                "thermal": cfg.inference.enable_thermal,
                "masks": cfg.inference.enable_masks,
                "stream_video": cfg.server.stream_video,
                "broadcast_hz": cfg.server.broadcast_hz,
            },
        })

    @app.get("/api/world")
    async def world() -> JSONResponse:
        return JSONResponse(runner.world.snapshot())

    # -- annotated MJPEG video --------------------------------------------
    @app.get("/video.mjpeg")
    async def video_feed() -> StreamingResponse:
        async def gen():
            boundary = b"--frame"
            while True:
                jpeg = runner.latest_jpeg()
                if jpeg:
                    yield (boundary + b"\r\nContent-Type: image/jpeg\r\n"
                           b"Content-Length: " + str(len(jpeg)).encode()
                           + b"\r\n\r\n" + jpeg + b"\r\n")
                await asyncio.sleep(max(0.02, 1.0 / max(1.0, cfg.source.target_fps)))
        return StreamingResponse(
            gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    # -- world-state WebSocket (dashboard + HUD) ---------------------------
    @app.websocket("/ws/world")
    async def ws_world(ws: WebSocket) -> None:
        await ws.accept()
        interval = 1.0 / max(1.0, cfg.server.broadcast_hz)
        try:
            while True:
                await ws.send_text(json.dumps(runner.world_payload()))
                await asyncio.sleep(interval)
        except WebSocketDisconnect:
            return
        except Exception as e:  # client closed abruptly
            logger.debug("ws_world closed: %s", e)

    # static assets (js/css) for both clients
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    return app
