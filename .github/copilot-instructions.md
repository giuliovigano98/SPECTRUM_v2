## Copilot / AI assistant instructions for this repo

This project contains image restoration, object detection, and dataset utilities implemented primarily in notebooks and a small set of Python helpers. The goal of these notes is to help an AI coding agent be productive quickly and avoid wrong assumptions.

- Where to start:
  - `SceneRestorationModule.ipynb` — primary working notebook. It contains device setup (MPS/CPU), model loading (YOLO, EfficientNet, timm), and several functions used by the pipelines: `dcp_defog_bgr_fast`, `sinet_infer_mask`, `process_video`, `fine_tune_sinet`.
  - The `DS2/` and `COBA/` directories contain datasets and label conventions. Look for `data.yaml`, `pairs_*.csv`, `_bad_labels/` and `_orphan_trash/` folders which signal noisy or invalid items.

- Important runtime & dependencies:
  - Use Python 3.10+ with the project's `requirements.txt` (install into a virtualenv). Notebooks assume installed packages: `torch`, `ultralytics` (YOLOv8), `timm`, `efficientnet_pytorch`, `opencv-python`, `tqdm`.
  - Many cells detect Apple GPU via `torch.backends.mps.is_available()` and set `device = torch.device('mps')` — keep this check to maintain compatibility with M-series Macs.
  - Pretrained model files in the repo root (e.g., `yolov8n.pt`, `battlefield_object_detector.pt`) are referenced directly by code. Do not remove or rename them without updating references.

- Dataset and label conventions (observed patterns):
  - Image/label structure follows common YOLO format: `images/` and `labels/` subfolders under `train/`, `valid/`, or `val/`.
  - Non-standard folders: `_bad_labels/` contains problem label files (suffix `__invalid.txt`). `_orphan_trash/` contains items to ignore.
  - Pairing helpers: `pairs_*.csv` list matched image/annotation pairs — useful when building dataset splits or doing audits.

- Integration points and external repos:
  - SINet-V2: code uses a helper `load_sinet(repo_path="SINet-V2", checkpoint="Net_epoch_best.pth")` which inserts `repo_path` into `sys.path` and imports `lib.Network_Res2Net_GRA_NCD`. Ensure the SINet repo and checkpoint are present when running these cells.
  - YOLOv8 from `ultralytics`: models are created via `YOLO("yolov8n.pt")`. Confirm compatible `ultralytics` version when updating detection code.

- Patterns & conventions to preserve (examples):
  - Notebook-first development: production logic lives in notebook cells (functions are top-level Python in the notebook). When refactoring, prefer extracting functions into a Python module and keeping notebooks as demos/runners.
  - Device selection: always use the pattern in `SceneRestorationModule.ipynb`:
    - `device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")`
  - External model loading often wrapped in try/except and fallbacks to `None`. Preserve that when adding new model-loading code.

- How to run a quick check (examples):
  - Install deps: `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
  - Run a notebook cell that loads models (in Jupyter or VSCode): open `SceneRestorationModule.ipynb` and run the top cells that set device and load models.
  - Run `process_video(input.mp4, output.mp4, sinet_model)` from the notebook after providing a valid SINet checkpoint and an input video.

- When making changes, prefer these small-scope rules:
  - If changing a model filename, update both the notebook and any scripts that reference it (search `yolov8n.pt`, `Net_epoch_best.pth`, `SINet_finetuned.pth`).
  - Preserve dataset ignore lists (`_orphan_trash/`, `_bad_labels/`) and update `pairs_*.csv` only with verification.
  - Add unit tests only after extracting pure-Python functions into modules (not notebook cells). Tests should mock heavy model loads or run with a small subset of data.

If anything here is unclear or you want more detailed examples (for example: which cells to extract first into a module, or a sample test for `dcp_defog_bgr_fast`) tell me which area to expand and I will iterate.

