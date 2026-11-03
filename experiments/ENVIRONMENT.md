# Environment

## Hardware / OS

- Machine: Apple M4 Pro
- macOS: 27.0.1 (build 26A434)
- RAM: 51,539,607,552 bytes (48 GiB) — `sysctl hw.memsize`
- GPU: MPS available (`torch.backends.mps.is_available() == True`)

## Python environment

Virtualenv: `.venv/` (Python 3.11)

| Package | Version |
| --- | --- |
| Python | 3.11 (.venv) |
| torch | 2.9.1 (MPS-enabled build) |
| torchvision | 0.24.1 |
| numpy | 2.3.5 |
| ultralytics | 8.4.183 (+ ultralytics-platform 0.1.102, ultralytics-thop 2.2.3) |
| opencv-python | 4.13.0.92 |
| opencv-python-headless | 4.13.0.92 |
| pycocotools | 2.0.11 |
| tidecv | 1.0.1 |
| onnx | 1.23.2 |
| onnxruntime | 1.31.0 |
| coremltools | 9.0 |

Version-selection constraints: torch pinned at 2.9.1; all other pinned
versions are the newest PyPI releases published on or before 2026-10-24 that
satisfy dependency metadata. numpy is pinned at 2.3.5 specifically: it is
the newest release that satisfies BOTH ultralytics 8.4.183's Darwin
constraint (`numpy!=2.0.*,!=2.1.*,!=2.2.*,!=2.3.0-2.3.4,>=1.23.0`) AND the
`ultralytics[export-coreml]` extra's `numpy<=2.3.5`, which is required for
CoreML export (verified working: onnx 41.9 MB, coreml fp16 21.1 MB,
coreml int8 10.8 MB for yolo26s-seg).

## Media / document tooling

- ffmpeg: 8.1_1 (Homebrew, `/opt/homebrew`), libavutil 60.26.100, libavcodec 62.28.100
- Encoders (`ffmpeg -hide_banner -buildconf`): `--enable-libx264 --enable-libx265 --enable-libsvtav1`
  - libx264 → x264 0.165.3222 b35605a (brew `x264 r3222`)
  - libx265 → x265 HEVC encoder version 4.2+1-e444744, 8bit+10bit+12bit (brew `x265 4.2`)
  - libsvtav1 → SVT-AV1 4.1.0 (brew `svt-av1 4.1.0`)
- tectonic: 0.17.0

## Known quirks

- The external drive (exFAT-style semantics) regenerates macOS `._*`
  AppleDouble files inside `.venv/` on every write. These break
  `matplotlib.pyplot` (unreadable `._*.mplstyle`) and spam pip with
  "invalid distribution" warnings. Fix: `find .venv -name "._*" -delete`.
- RT-DETR training on MPS requires `PYTORCH_ENABLE_MPS_FALLBACK=1`
  (`aten::grid_sampler_2d_backward` lacks a native MPS kernel in torch
  2.9.1 and falls back to CPU). With fallback, coco128 1-epoch timings:
  rtdetr-l ~2.6 s/iter (batch 8, imgsz 640); yolo26s ~1.4 s/iter steady
  (batch 16, imgsz 640; ~4.2 s/iter including first-iter warmup).
- `.venv` was created under a different absolute path, so console-script
  shebangs (e.g. `.venv/bin/pip`) are stale — invoke as
  `.venv/bin/python -m pip`.

## How to recreate

```bash
cd "/Volumes/T7/Conference/NEW/1 copy"
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r spectrum_live/requirements.txt
pip install "ultralytics==8.4.183" "numpy==2.3.5" \
    "opencv-python==4.13.0.92" "opencv-python-headless==4.13.0.92" \
    "onnx==1.23.2" "onnxruntime==1.31.0" "coremltools==9.0"
# optional: pip install tidecv
```

Model weights go in `weights/` (see `weights/SHA256SUMS` for checksums);
Zero-DCE++ code/weights go in `third_party/zero_dce_pp/` (see LICENSE_NOTE.md,
CC BY-NC 4.0, academic use only).
