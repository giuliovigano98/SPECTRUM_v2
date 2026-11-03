# SPECTRUM Live

Real-time layer that turns the SPECTRUM detection research code into a
deployable system:

```
  [ Drone camera ]            the "eyes"
        │  RTMP / RTSP
        ▼
  [ SPECTRUM Live server ]    the "brain"  (this package)
        │  ingest → detect (YOLO) → enhance → geolocate → track
        ├──────────────► Operator Dashboard   (your company PC, Palantir-style)
        └──────────────► HUD goggles feed       (soldiers / police / firefighters)
```

You connect **two things**: a small DJI-style drone (streams video to the
server) and head-up-display goggles (open the HUD page). Everything in between
is built.

---

## What you get

| Endpoint | Who | What |
|----------|-----|------|
| `http://<server>:8000/`       | Operator (company PC) | Palantir-style command UI: live map, entity list, threat levels, drone video with detections |
| `http://<server>:8000/hud`    | HUD goggles | AR overlays of detected people/objects, incl. ones hidden behind walls (see "see-through" note) |
| `ws://<server>:8000/ws/world` | Any client | Live JSON world-state feed (build native headset clients against this) |
| `http://<server>:8000/video.mjpeg` | — | Annotated MJPEG video |
| `http://<server>:8000/api/world`, `/api/status` | — | REST snapshots |

---

## Quick start (local demo, this Mac)

```bash
# from the project root, with the existing .venv active
pip install -r spectrum_live/requirements.txt

# run with the bundled video standing in for a drone
python -m spectrum_live.run_server --source video.mp4

# open the two clients
#   dashboard : http://localhost:8000/
#   HUD       : http://localhost:8000/hud
```

The server auto-selects the DS2-R-trained **YOLO26s-seg** model
(`runs_v2/DS2R_yolo26s_seg/weights/best.pt`), then the detection variant, then
legacy weights. That model is specialized for military imagery; on ordinary
test footage use a generic COCO model so you can see the full pipeline
light up:

```bash
python -m spectrum_live.run_server --source video.mp4 --model weights/yolo26s-seg.pt
```

Apple-Silicon GPU: add `--device mps`.

Segmentation models add per-entity `polygon` outlines and a `ground_point`
(mask centroid) to the world feed, and the annotated JPEG draws filled
outlines instead of boxes. Set `SPECTRUM_STREAM_VIDEO=0` to run **outline
mode**: no video is encoded or streamed; the dashboard draws threat-coloured
entity outlines client-side from the world feed alone (a much smaller
payload — compare `world_json_bytes` vs `jpeg_bytes` under `/api/status.perf`).

---

## Connecting a real drone (the only hardware step #1)

DJI-style drones (or their controller, a relay phone app, or an on-board RTSP
server) push a live **RTMP/RTSP** stream. Point the server at that URL — no
code change:

```bash
# drone/controller pushes to your server, server reads it back:
python -m spectrum_live.run_server --source rtmp --uri rtmp://0.0.0.0/live/drone1
# or a drone exposing RTSP directly:
python -m spectrum_live.run_server --source rtsp --uri rtsp://192.168.1.10:554/stream
```

For drones to *push* RTMP to your host you need an RTMP ingest endpoint
(e.g. the commented `nginx-rtmp` service in `docker-compose.yml`).

**Telemetry (GPS/altitude/gimbal):** RTMP/RTSP carry video only. Accurate map
positions and HUD ranges need the drone's telemetry, wired via
`sources/dji_source.py` (DJI Cloud API / SDK — stubbed). Until then the server
uses the static-geo fallback in `config.GeoConfig` (set `SPECTRUM_ORIGIN_LAT/LON`
and `SPECTRUM_M_PER_PX` for a fixed-area demo).

## Connecting goggles (the only hardware step #2)

The HUD is a portable web client (`/hud`) that runs on browser/WebXR headsets
and phones — open it on the goggles. To target a specific headset later, build
a native client against the `/ws/world` JSON schema (below) and reuse the
overlay logic in `static/hud/hud.js`.

---

## ⚠️ "See through walls" — what is real

Optical drone cameras **cannot** see through walls. The deliverable
"see-through" effect is **geolocated AR overlay UX**: the drone detects a
person from above, the server geolocates them, and the HUD renders that person
as a marker/silhouette **even when a wall is between the wearer and the
target** (shown dashed / "⟂WALL"). An optional **thermal** payload
(`--thermal`, real camera required) can additionally reveal people behind thin
cover (smoke, foliage) — but not solid walls. Keep this honest in any product
claims.

---

## WebSocket schema (`/ws/world`)

```jsonc
{
  "timestamp": 1718459772.5,
  "frame_size": [1280, 720],
  "pipeline_state": "running",
  "stats": { "fps": 9.6, "total_entities": 2, "person_count": 1, "high_threat_count": 0 },
  "entities": [
    {
      "entity_id": "E-af271aa6",      // stable across frames
      "class_name": "person",
      "confidence": 0.37,
      "bbox": [x1, y1, x2, y2],         // pixels in the drone frame
      "threat_level": "low",            // low | medium | high | critical
      "is_person": true,
      "thermal_signature": null,        // 0..1 proxy when --thermal on
      "polygon": [[x, y], ...],         // simplified mask outline (seg models only)
      "ground_point": [x, y],           // mask centroid for seg, else bbox center
      "lat": 40.7127855, "lon": -74.0061047,
      "range_m": 8.98, "bearing_deg": 259.7,
      "first_seen": 1718459770.1, "last_seen": 1718459772.5, "age_frames": 23
    }
  ]
}
```

---

## Deploy (cloud / GPU)

```bash
docker compose -f spectrum_live/docker-compose.yml up --build
```

Local-now / cloud-ready: same code, configured entirely via env vars
(`.env.example`). For NVIDIA GPUs use a CUDA base image + `SPECTRUM_DEVICE=cuda`
(see comments in `Dockerfile` / `docker-compose.yml`).

Relevant env vars: `SPECTRUM_MODEL_PATH`, `SPECTRUM_DEVICE`, `SPECTRUM_CONF`
(default 0.25), `SPECTRUM_MASKS` (0 disables polygon output),
`SPECTRUM_POLY_EPS` / `SPECTRUM_POLY_MAX_VERTS` (outline simplification),
`SPECTRUM_MAX_DET`, `SPECTRUM_STREAM_VIDEO` (0 = outline mode),
`SPECTRUM_JPEG_QUALITY`.

`/api/status` additionally reports `perf`: rolling mean/p50/p95 over the last
300 frames for `enhance_ms`, `model_ms`, `outline_ms`, `ul_pre/inf/post_ms`
(Ultralytics-internal timings), `world_ms`, `render_ms`, `total_ms`, and the
payload sizes `jpeg_bytes`, `world_json_bytes`, `world_deflate_bytes`,
`n_polygon_vertices`.

---

## Layout

```
spectrum_live/
├── config.py              # all config, env-overridable
├── run_server.py          # entry point  (python -m spectrum_live.run_server)
├── sources/               # drone inputs: rtmp/rtsp, file, webcam (+ DJI telemetry stub)
├── inference/             # YOLO engine, scene-restoration enhancement, thermal stub
├── world/                 # geolocation + entity tracking → shared world model
└── server/                # FastAPI app, pipeline runner, dashboard + HUD web clients
```

## Not yet wired (clearly-marked extension points)
- DJI SDK/Cloud telemetry → `sources/dji_source.py`
- Real thermal camera feed → `inference/thermal.py`
- Real Palantir Foundry forwarding → reuse `../spectrum_palantir_bridge.py`
  (toggle `SPECTRUM_PALANTIR_ENABLED`)
- Head-pose-corrected HUD projection for a specific headset → `static/hud/hud.js`
```
