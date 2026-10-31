# Project notes for agents

## Environment
- Python 3.11 venv at `.venv/` (`source .venv/bin/activate`).
- Base deps in `requirements.txt` (torch, ultralytics, opencv-python-headless).
- Real-time server deps in `spectrum_live/requirements.txt` (fastapi, uvicorn, websockets).

## SPECTRUM Live (real-time drone → dashboard + HUD)
The deployable layer lives in `spectrum_live/`. See `spectrum_live/README.md`.

Run locally:
```bash
source .venv/bin/activate
pip install -r spectrum_live/requirements.txt
python -m spectrum_live.run_server --source video.mp4            # demo
python -m spectrum_live.run_server --source video.mp4 --model yolov8s.pt   # generic model (fires on non-military footage)
python -m spectrum_live.run_server --source rtmp --uri rtmp://0.0.0.0/live/drone1  # real drone
```
- Dashboard: `http://localhost:8000/`  · HUD: `http://localhost:8000/hud`
- Auto-selects the DS2-trained military model under `runs/.../weights/best.pt`.
- The DS2 model is specialized; on ordinary test video use `--model yolov8s.pt`.
- Apple GPU: `--device mps`. Config is fully env-overridable (`spectrum_live/.env.example`).

## Verify the server quickly
```bash
python -c "from spectrum_live.server.app import create_app; create_app(); print('ok')"
curl -s http://localhost:8000/api/world   # live tracked + geolocated entities
```

## Key facts
- DS2 dataset: 12 military classes (see `DS2/military_dataset.yaml`).
- "See-through-walls" = geolocated AR overlay UX, NOT literal X-ray. Keep claims honest.
- Existing Palantir bridge (mock/real) is in `spectrum_palantir_bridge.py`.
