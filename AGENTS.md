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
python -m spectrum_live.run_server --source video.mp4 --model weights/yolo26s-seg.pt   # generic COCO seg model (fires on non-military footage)
python -m spectrum_live.run_server --source rtmp --uri rtmp://0.0.0.0/live/drone1  # real drone
```
- Dashboard: `http://localhost:8000/`  · HUD: `http://localhost:8000/hud`
- Auto-selects the DS2-R YOLO26s-seg model under `runs_v2/DS2R_yolo26s_seg/weights/best.pt`.
- The DS2 model is specialized; on ordinary test video use `--model weights/yolo26s-seg.pt` (COCO).
- Segmentation entities carry `polygon` outlines + `ground_point` (mask centroid); `SPECTRUM_STREAM_VIDEO=0` runs outline mode (no video stream, client-side outlines).
- Apple GPU: `--device mps`. Config is fully env-overridable (`spectrum_live/.env.example`).
- Tests: `python -m spectrum_live.tests.test_seg_pipeline`. While the training queue runs, ALL tests/smoke must use CPU (`--device cpu`, `SPECTRUM_DEVICE=cpu`) — MPS is busy for days.

## Verify the server quickly
```bash
python -c "from spectrum_live.server.app import create_app; create_app(); print('ok')"
curl -s http://localhost:8000/api/world   # live tracked + geolocated entities
```

## Key facts
- DS2 dataset: 12 military classes (see `DS2/military_dataset.yaml`).
- "See-through-walls" = geolocated AR overlay UX, NOT literal X-ray. Keep claims honest.
- Existing Palantir bridge (mock/real) is in `legacy/scripts/spectrum_palantir_bridge.py`.

## Git
- Commit messages: no "Generated with Devin" line and no `Co-Authored-By` trailer (user preference).
