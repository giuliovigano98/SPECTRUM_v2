# SPECTRUM Live — deployable server image.
# Local dev runs fine on the Mac without Docker; this image is for the
# cloud / GPU box. For NVIDIA GPUs, swap the base for an nvidia/cuda runtime
# image and install the matching torch build, then run with `--gpus all` and
# SPECTRUM_DEVICE=cuda.
FROM python:3.11-slim

# OpenCV + ffmpeg (for RTMP/RTSP ingest) runtime libs.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Base project deps (torch/ultralytics/opencv) + live-server deps.
COPY requirements.txt /app/requirements.txt
COPY spectrum_live/requirements.txt /app/spectrum_live/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir -r spectrum_live/requirements.txt

# App code + models. (Mount large model weights at runtime in production
# instead of baking them into the image if you prefer.)
COPY spectrum_live /app/spectrum_live
COPY pipeline /app/pipeline
COPY runs /app/runs
COPY yolov8n.pt yolov8s.pt /app/

ENV SPECTRUM_HOST=0.0.0.0 SPECTRUM_PORT=8000 SPECTRUM_DEVICE=cpu
EXPOSE 8000

CMD ["python", "-m", "spectrum_live.run_server"]
