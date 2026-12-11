# AUSTERE AUSTERE — Adversarial Uplink Stress-Test for Encoding and Resilience Evaluation

> **Renamed from SPECTRUM.** The study is now **AUSTERE — Adversarial Uplink
> Stress-Test for Encoding and Resilience Evaluation**: the name reflects what
> the work actually is, an adversarial-conditions stress test of a tactical
> uplink ("austere communications" is the doctrinal term for contested,
> bandwidth-limited links). Artifact names created under the old name stay
> unchanged so the paper↔registry mapping remains intact: the
> `SPECTRUM-video` dataset, the `spectrum_enh` enhancement arm, the
> `spectrum_live` package, and earlier `runs_v2/` training runs.

Reproducible evaluation of YOLO26 detection and instance segmentation for
military reconnaissance imagery, and the SPECTRUM Live deployment pipeline.
This repository holds the code, protocol and metrics registry for the journal
version of the AUSTERE paper.

The study measures:

- **Robustness to lighting conditions**: physically parameterised under/over
  exposure, low light with sensor noise, non-uniform shadows, colour
  temperature and haze, with and without enhancement (CLAHE, Zero-DCE++) and an
  illumination-augmented fine-tune against a matched control fine-tune.
- **Accuracy vs. compression ratio**: JPEG, H.264, H.265 and AV1 on stills, and
  low-latency live video coding.
- **Packet loss**: MPEG-TS transmission over Gilbert–Elliott loss channels and
  link profiles.
- **Deployment with segmentation**: ONNX and Core ML exports, export accuracy,
  latency on Apple silicon, outline (polygon) transmission vs. mask accuracy,
  and the live pipeline.

> **Status:** evaluation campaign complete (E0--E4). The full metrics registry
> ships as `experiments/registry/evaluations.csv.gz` (the raw CSV exceeds the
> GitHub file limit); per-image predictions and resample curves live outside git
> under `experiments/registry/predictions/` and `curves/`. Every number in the
> manuscript comes from the registry and can be recomputed with
> `experiments/run/recompute_gt.py` and `experiments/paper/make_figures.py`.
> The IEEEtran manuscript is in `paper/`; compiled figures and tables in
> `paper/figures/`. Reported metrics use the post-audit ground truth
> (`audit_v2` rows); see `experiments/DEVIATIONS.md` for the full change log.

## Repository layout

| Path | Contents |
|---|---|
| `experiments/PROTOCOL.md` | Pre-registered evaluation protocol, frozen at tag `protocol-v1` before any test-set access |
| `experiments/DEVIATIONS.md` | Every departure from the protocol, with date, reason and impact |
| `experiments/ENVIRONMENT.md`, `experiments/requirements-lock.txt` | Hardware, software versions and the exact package lock |
| `experiments/data/` | DS2-R leakage-controlled re-split and DS3-ext external set (scripts + manifests) |
| `experiments/eval/` | COCO evaluation with bootstrap CIs, operating points, D-ECE, TIDE, registry writer |
| `experiments/lighting/`, `experiments/compression/`, `experiments/network/` | Lighting corruptions and enhancers, codecs, packet-loss channel |
| `experiments/deploy/` | Outline compression and latency measurement |
| `experiments/run/` | Experiment runners E0 (clean), E1 (lighting), E2 (stills/video compression), E3 (network), E4 (deployment) |
| `experiments/train/`, `experiments/configs/` | Training queue and model catalog |
| `experiments/annotation/` | Human verification protocol and CVAT tooling |
| `experiments/registry/REGISTRY_SCHEMA.md` | Schema of every registry file |
| `experiments/paper/` | Figure/table generation from the registry (`make_figures.py`) |
| `experiments/run/recompute_gt.py` | Re-scores frozen predictions against rebuilt GT (used for the `audit_v2` rows) |
| `paper/` | IEEEtran manuscript (`main.tex`, `references.bib`) and generated figures |
| `spectrum_live/` | Real-time server: ingest, detection/segmentation, geolocation, tracking, dashboard and HUD |
| `third_party/zero_dce_pp/` | Zero-DCE++ model definition (see its licence note) |
| `legacy/` | Conference-version artefacts kept for provenance (`scripts/`, `docs/`, `results/`, `pipeline/`, `palantir_integration/`, `network_emulation/`, `materiale_commerciale/`, notebooks) |

## Data and weights

Datasets are not redistributed. Place them under `datasets/`:

- **DS2**: 12 military classes. `experiments/data/make_ds2r.py` rebuilds the
  DS2-R split deterministically; `experiments/data/ds2r_manifest.csv` lists the
  exact assignment of every image.
- **DS3-ext**: external test pool derived from DS3, with near-duplicates of DS2
  removed (`experiments/data/make_ds3_ext.py`, `ds3_ext_manifest.csv`).
- **VisDrone**: public drone benchmark, used as a reference task.

Trained weights are available from the authors on request.

## Setup

Python 3.11. The experiments were run on an Apple M4 Pro (macOS, PyTorch MPS).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r experiments/requirements-lock.txt
```

FFmpeg with libx264, libx265 and SVT-AV1 is required for the compression and
network experiments.

## Reproducing

```bash
python -m experiments.train.queue                 # trains every model in experiments/configs/train_queue.yaml
python -m experiments.run.e0_clean                # clean DS2-R / DS3-ext evaluation
python -m experiments.run.e1_lighting             # lighting robustness
python -m experiments.run.e2_stills               # still-image compression
python -m experiments.run.e2_video                # live video coding
python -m experiments.run.e3_network              # packet loss and link profiles
python -m experiments.run.e4_deploy               # exports, latency, outlines, live pipeline
```

Each runner accepts `--help`. For a quick smoke test use `--limit N --scratch
DIR`: `--limit` is only accepted together with `--scratch`, so smoke runs never
write to the real registry. Every test-set evaluation is recorded in
`experiments/registry/test_access_log.csv`.

## Verifying the numbers

Every figure and table in `paper/` regenerates from the shipped registry:

```bash
python -m experiments.paper.make_figures   # writes paper/figures/*
```

`make_figures.py` reads `experiments/registry/evaluations.csv` if present,
otherwise falls back to the shipped `evaluations.csv.gz` --- no manual
decompression needed. To audit a specific metric, unzip the registry
(`gunzip -k experiments/registry/evaluations.csv.gz`) and filter rows by
`eval_id`, `condition_family` and `metric`; pre-audit and `audit_v2` rows are
both present. Model weights for re-running inference are attached to the
GitHub release `v1.0-artifacts`; per-image predictions and bootstrap curves
(21 GB) are available on request pending a public archive.

## SPECTRUM Live

See `spectrum_live/README.md` (the package keeps the pre-rename name). The
"see-through-walls" view is a geolocated AR
overlay of tracked objects on the HUD; it is not imaging through walls.

## Project Diagram
[![Architecture diagram of giuliovigano98/spectrum_v2](https://gitdiagram.com/giuliovigano98/spectrum_v2/diagram.png)](https://gitdiagram.com/giuliovigano98/spectrum_v2?utm_source=readme&utm_medium=picture)

[![Architecture diagram](https://gitdiagram.com/diagram-badge.svg)](https://gitdiagram.com/giuliovigano98/spectrum_v2?utm_source=readme&utm_medium=badge)
