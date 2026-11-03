# Metrics registry: schema and data dictionary

The registry is the single source of truth for every number in the paper and supplement.
It is written only through `experiments/eval/registry.py` (called by
`experiments/eval/evaluate.py` and the deployment/latency runners).

## Files
| Path | Content |
|---|---|
| `evaluations.csv` | One row per metric value (long format), see below |
| `models.csv` | One row per model or exported variant |
| `test_access_log.csv` | Every evaluation on a test split (timestamp, commit, eval_id, model, dataset, condition, purpose) |
| `predictions/<eval_id>.json.gz` | `{"images": [{id, stem, width, height}], "results": [COCO results]}`; coordinates in canonical-image pixels; `category_id = class + 1` |
| `curves/<eval_id>.npz` | `precision` (T,R,K,A,M) and `recall` (T,K,A,M) from COCOeval; `boot_AP`, `boot_AP50`, `boot_AP75`, `boot_AR100` (B,), `boot_per_class_AP`, `boot_per_class_AP50` (B,K); `confusion` ((K+1)², rows = GT, cols = prediction, last = background); D-ECE bins; `image_ids_sha` (paired tests require equality) |
| `training/<model_id>/` | Copy of the run's `results.csv`, `args.yaml` and training log |

## `evaluations.csv`
| Column | Meaning |
|---|---|
| `eval_id` | sha1(model_id, dataset, split, iou_type, condition)[:16] |
| `model_id` | key into `models.csv` |
| `dataset`, `split` | e.g. `DS2R`/`test`, `DS2R-human`/`test`, `DS3-ext`/`test`, `SPECTRUM-video`/`test`, `VisDrone-VID`/`test-dev` |
| `iou_type` | `bbox` or `segm` |
| `condition_family`, `condition_level`, `arm` | e.g. `exposure`/`ev-2`/`spectrum_enh`; `jpeg`/`q30`/`none`; `clean`/`none`/`none` |
| `condition_json` | full condition dict (codec settings, loss p, burst b, seed, resolution, …) |
| `class` | class name or `all` |
| `metric` | see below |
| `value`, `ci_low`, `ci_high` | point estimate and 95% bootstrap percentile CI (empty if not bootstrapped) |
| `n_images`, `n_instances` | evaluated images; non-ignored GT instances (per class or total) |
| `predictions_sha256` | sha256 of the uncompressed predictions payload |
| `git_commit`, `env_hash`, `protocol_version`, `timestamp` | provenance |

### Metric names
- COCO: `AP`, `AP50`, `AP75`, `AP_S`, `AP_M`, `AP_L`, `AR1`, `AR10`, `AR100`, `AR_S`, `AR_M`, `AR_L` (class `all`); per class: `AP`, `AP50`, `AR100`.
- Operating points: `P@0.25`, `R@0.25`, `F1@0.25`, `TP@0.25`, `FP@0.25`, `FN@0.25`, `conf_threshold@0.25`; the same with suffix `@valF1` at the val-selected F1-optimal threshold (also per class).
- Calibration: `D_ECE`.
- TIDE: `TIDE_Cls`, `TIDE_Loc`, `TIDE_Both`, `TIDE_Dupe`, `TIDE_Bkg`, `TIDE_Miss`, `TIDE_FalsePos`, `TIDE_FalseNeg`.
- Runtime: `infer_wall_s` (whole evaluation; *not* a latency metric, see latency rows).
- Condition-specific rows written by the runners: `bpp`, `CR`, `kbps_achieved`, `psnr_y`, `psnr_rgb`, `ssim_y`, `encode_fps`, `loss_realised`, `burst_realised`, `frozen_frac`, `payload_bytes_per_frame`, `payload_gzip_bytes_per_frame`.
- Latency rows (`condition_family = latency`, `iou_type = latency`, `condition_level` = backend): `latency_ms_median`, `latency_ms_p95`, `latency_ms_p99`, `latency_ms_mean`, `throughput_fps`, `peak_mem_mb`, `mps_driver_peak_mb` (MPS only), `detections_per_frame`, `load1_before/after`, `cpu_speed_limit_before/after`, `n_warmup`, `n_timed`.
- Outline compression rows (`condition_family = outline`, E4): `payload_bytes_per_frame`, `payload_deflate_bytes_per_frame`, `vertices_per_instance`, `instances_per_frame@0.25`, `jpeg_q70_bytes_per_frame`, `outline_CR_vs_jpeg_q70`.
- Live pipeline rows (`condition_family = live`, E4): `<stage>_{mean,p50,p95}` for each key of `PipelineRunner.perf_summary()`.
- Exported models use `model_id = <base id>@<format>-<precision>` (e.g. `DS2R_yolo26s_seg@coreml-w8a16`) and get their own `models.csv` row.

## Validation
`python -m experiments.eval.validate_registry` checks the schema, that every planned
(model × dataset × condition) cell from `PROTOCOL.md` is present or explained in
`DEVIATIONS.md`, that every `predictions_sha256` matches its file, and that every test
evaluation appears in `test_access_log.csv`.
