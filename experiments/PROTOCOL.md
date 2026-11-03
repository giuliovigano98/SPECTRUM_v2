# SPECTRUM evaluation protocol (pre-registration)

Version: `protocol-v1`. This document fixes the data, models, conditions, metrics and
statistical analysis **before any evaluation on a test split**. It is frozen by the git tag
`protocol-v1`; every later change is recorded in `experiments/DEVIATIONS.md` with date and
reason. All results, including negative ones, are reported; nothing is selected post hoc.

## 1. Questions and pre-stated hypotheses
| ID | Question | Hypothesis (direction stated in advance) |
|---|---|---|
| Q1 | Clean accuracy and cost of the detectors/segmenters on DS2-R | H1: YOLO26 and YOLO11 at equal size are within ±2 AP50:95; segmentation variants lose ≤1 box AP50:95 vs. their detection counterparts. |
| Q2 | Robustness to lighting | H2a: all models lose accuracy monotonically with |EV| and with photon starvation. H2b: CLAHE+saturation enhancement helps under low light/haze but costs accuracy on clean images. H2c: FT-illum has higher mPC than FT-control. |
| Q3 | Accuracy vs. compression | H3a: AP decreases monotonically with compression. H3b: at equal AP, H.265 and AV1 need fewer bits than H.264, which needs fewer than JPEG. |
| Q4 | Accuracy under packet loss | H4: AP decreases with loss; burstier loss and longer GOPs are worse at equal mean loss. |
| Q5 | Deployment with segmentation | H5: YOLO26s-seg runs in real time (≥15 FPS at 640 px) on the M4 Pro on at least one backend; INT8 costs ≤1 AP50:95. |

## 2. Data
- **DS2-R** (`experiments/data/make_ds2r.py`, manifest `experiments/data/ds2r_manifest.csv`):
  - 80/10/10 group-stratified re-split of DS2 (21,051 / 2,631 / 2,632 images).
  - Near-duplicate grouping: pHash Hamming ≤ 8 (with mirror), SSCD cosine ≥ 0.60, or identical MD5.
  - Seed 20261031.
  - Report: `experiments/data/ds2r_report.json`.
- **DS2-R-seg** (`experiments/segmentation/make_sam_masks.py`): SAM 2.1-B box-prompted pseudo-masks; QC in `experiments/data/sam_qc.csv`.
- **DS2-R-human** (test subset, 150 images):
  - Selection: classes in ascending order of test-image count; for each class, up to 13 not-yet-selected test images containing it, drawn with seed 0; then filled to 150 with random labelled test images.
  - Masks are corrected by a human annotator in CVAT (protocol: `experiments/annotation/ANNOTATION_PROTOCOL.md`).
  - The same pass audits the 48 background (empty-label) images of the test split for missing objects. Val is not audited: it is used for checkpoint selection and must stay identical across models.
- **DS3-ext**: external test set. DS3 `test_labels.csv` images minus near-duplicates of DS2-R train (same thresholds as DS2-R).
  - Class mapping: military tank→2, military truck→3, military aircraft→10, military helicopter→10, civilian car→7.
  - Civilian aircraft is kept as an un-evaluated category (predictions on it count as false positives of the predicted class).
- **SPECTRUM-video**: `video.mp4` (1280×720, 30 fps, 2,482 frames, H.264 2.4 Mbps source with a burned-in watermark). Ground truth on every 10th frame (0, 10, …, 2480) annotated by a human; ambiguous objects are marked `ignore`.
- **VisDrone-VID test-dev** (Zhu et al., TPAMI 2021): official annotations; ignored regions and class "others" treated as `iscrowd`.
  - Detector M12 trained on VisDrone-DET train and validated on VisDrone-DET val.
- **Low-support classes**: classes with < 30 test instances are flagged in every per-class table; they are not excluded from AP averages.

## 3. Models and training
- Models M1–M12 as in `experiments/configs/train_queue.yaml` (exact arguments).
- Common settings: COCO-pretrained init, imgsz 640, 20 epochs, batch 16, seed 0, `deterministic=True`, Ultralytics 8.4.183 defaults otherwise. `optimizer=auto` resolves to MuSGD (lr0 0.01) for >10k iterations.
- **Checkpoint**: the one with the best val fitness (`best.pt`) is evaluated.
- **Hardware**: one training run per model on Apple M4 Pro (MPS). RT-DETR uses `PYTORCH_ENABLE_MPS_FALLBACK=1`.
- **Training seeds**: one per model. Bootstrap CIs therefore cover test-sample variability only; this is stated as a limitation.

## 4. Inference
- **Input**: images are resized to long side ≤ 1280 px (INTER_AREA, never upscaled) before any corruption or coding ("canonical input"). The network input is 640 px letterbox.
- **Thresholds**: conf 0.001 and max_det 300 for AP. Operating points: conf 0.25, and the F1-optimal threshold chosen on **val**.
- **Post-processing per architecture**:
  - YOLO26: end-to-end one-to-one head (`nms=False`) for all experiments.
  - YOLO11: NMS, IoU 0.7.
  - RT-DETR: native (NMS-free).
  - A YOLO26 NMS-mode (`nms=None`) clean-test result is also reported in the model table.

## 5. Conditions
### 5.1 Lighting (E1)
All operations are in linear light: sRGB → linear (IEC 61966-2-1) → operation → sRGB → 8-bit rounding. Randomness is seeded per image: `seed = crc32(stem) ^ crc32(condition_id)`.

| Family | ID | Definition |
|---|---|---|
| Exposure | `ev{−4,−3,−2,−1,0,+1,+2}` | L' = clip(L · 2^EV, 0, 1) |
| Low light, sensor noise, auto-gain | `lowlight_k{8,32,128}` | electrons e ~ Poisson(L · Q0/k), plus read noise n ~ N(0, σr²); L' = clip((e + n) · k / Q0, 0, 1); Q0 = 10,000 e⁻, σr = 3 e⁻; independent per pixel and channel |
| Shadow gradient | `shadow4` | L' = L · 2^(−4t), where t ∈ [0, 1] is the normalised projection of the pixel position on a direction θ ~ U[0, 2π) |
| Vignetting | `vignette` | L' = L · cos⁴(atan(r/f)), with f such that the corner factor is 0.2 |
| Colour temperature | `cct2850`, `cct7500` | per-channel von Kries gains = linear-sRGB of the CIE A (x=0.44757, y=0.40745) or D75 (x=0.29902, y=0.31485) white point, normalised to unit luminance; clip |
| Haze | `haze_b{1,2,3}` | I = J·t + A(1 − t), A = 0.85, t = exp(−β·d), d = 0.2 + 0.8·(1 − y/H) |

- **Preprocessing arms**:
  - `none`.
  - `spectrum_enh`: exactly `spectrum_live/inference/enhancement.py` (CLAHE on LAB-L, clip 3.0, 8×8 tiles, then HSV-S ×1.25).
  - `clahe_only` and `sat_only` (ablation).
  - `zerodce_pp`: official Zero-DCE++ `Epoch99.pth`, scale_factor 1.
  - `dcp`: He et al. 2011; patch 15, ω 0.95, t0 0.1, A from the brightest 0.1% of the dark channel; guided-filter refinement r = 60, ε = 1e-3. Haze family only.
- **Model coverage**:
  - Arms on M2 and M5.
  - M1–M9 and M10/M11 with `none`.
  - All conditions on DS2-R test.
- **Adaptive enhancement (E1b)**:
  - Apply `spectrum_enh` iff the frame's mean luma (BT.601 Y, 8-bit) < τ.
  - τ ∈ {0, 10, 20, …, 255} is chosen on DS2-R **val** to maximise the mean AP50:95 over {clean} ∪ lighting conditions; then evaluated once on test.
- **Real luminance**: test images are binned by mean CIELAB L* into tertiles using boundaries computed on **val**.

### 5.2 Compression (E2)
- **Stills (E2a)**, applied to the canonical input:

  | Codec | Settings |
  |---|---|
  | JPEG | OpenCV libjpeg; q ∈ {95, 90, 80, 70, 60, 50, 40, 30, 20, 10, 5} |
  | H.264 intra | libx264 preset medium, keyint 1, CRF ∈ {18, 23, 28, 33, 38, 43, 48, 51} |
  | H.265 intra | libx265 preset medium, keyint 1, same CRF set |
  | AV1 intra | libsvtav1 preset 8, keyint 1, CRF ∈ {20, 28, 36, 44, 52, 60, 63} |

  - Video codecs use yuv420p, BT.709 limited range in both directions; odd sizes are padded by edge replication to even and cropped after decoding.
  - Rate is measured from elementary-stream bytes (JPEG: file bytes): bpp = 8·bytes/(W·H); CR = 24/bpp.
- **Video (E2b/E2c)**:
  - Live, low-latency encoding; no B-frames; GOP 2 s; CBR with a 1 s VBV:
    - x264 `veryfast` + `zerolatency`;
    - x265 `veryfast` + `zerolatency`;
    - SVT-AV1 preset 10, low-delay prediction structure.
  - Targets {4000, 2000, 1000, 500, 250, 125, 64} kbps at native resolution, plus {500, 250, 125, 64} kbps at 540p and 360p (downscaled before encoding; the detector receives the decoded frame).
  - Report the **achieved** bitrate (stream bytes / duration) and encoder speed.
  - All encoders run single-threaded (x264 `threads=1`, x265 `pools=1:frame-threads=1`, SVT-AV1 `lp=1`), so bitstreams are bit-exact across runs. Encode speeds are therefore single-core figures.
  - Frames coded at 540p/360p are decoded and resized back to the source resolution (bicubic), so the ground truth is unchanged.
  - VisDrone-VID: every 5th frame of every test-dev sequence is evaluated (all frames are encoded); the frame rate is taken as 30 fps for bitrate computation.
  - E2b/E2c encode the elementary stream (no container). E3 uses MPEG-TS.
- **Semantic payload (E2d)**: bytes per frame of a compact JSON entity list (class, conf with 2 decimals, box, polygon simplified at ε = 1.5 px, ≤ 64 vertices, integer pixel coordinates), raw and gzip-compressed.

### 5.3 Packet loss (E3)
- **Packetisation**: MPEG-TS, 7 × 188-byte packets per 1,316-byte UDP datagram.
- **Loss** at datagram level:
  - Bernoulli for b = 1.
  - Gilbert–Elliott for b = 5: P(G→B) = p/(b(1 − p)), P(B→G) = 1/b; all packets in state B are lost.
- **Grid**: p ∈ {0, 0.1, 0.5, 1, 2, 5, 10, 20}%; seeds 0–4 (`video.mp4`) and 0–2 (VisDrone).
- **Decoding**: FFmpeg with default error concealment. Decoded frames are mapped to source frames by PTS (relative to the first PTS of the loss-free stream). A source frame that was not decoded is replaced by the last decoded frame (freeze), or by a mid-grey frame if none was decoded before it.
- **Ablations**: H.264 vs. H.265; GOP 0.5 s vs. 2 s; x264 periodic intra refresh.
- **Link profiles**: the parameters below are fixed here. Capacity and delay come from the cited sources; loss is cited for P3 and assumed elsewhere. P5 is an explicitly synthetic stress test.

| ID | Link | Uplink capacity | One-way delay | Loss (p, b) | Jitter buffer | Source (capacity/delay; loss) |
|---|---|---|---|---|---|---|
| P1 | Private 5G SA, good coverage | 40 Mbps | 10 ms | 0.1%, 1 | 20 ms | 5G drone UL ≈ 39 Mbps (Muzaffar et al., DroNet 2020); loss assumed |
| P2 | 5G cell edge / contested | 4 Mbps | 25 ms | 1%, 5 | 50 ms | 3GPP TS 22.125 Table 7.1-1 (720p streaming 4 Mbps as minimum service); loss assumed |
| P3 | LEO SATCOM (Starlink-class) | 7 Mbps | 30 ms | 2%, 1 | 80 ms | UL 6.6–11.3 Mbps median (Kassem et al., IMC 2022); ≈2% upload loss, mostly single-packet (Michel et al., IMC 2022) |
| P4 | Tactical UHF subnet relay (DIL) | 1 Mbps | 1000 ms | 2%, 5 | 200 ms | UHF relay bursts up to 1.92 Mbps, >1 s delay (DoD CCRP, 18th ICCRTS 2013); loss assumed |
| P5 | Jammed / EW stress test | 0.25 Mbps | 100 ms | 10% and 20%, 5 | 200 ms | synthetic stress test (no field source) |

Loss parameters marked "assumed" are chosen to bracket conditions typical of each link class. The paper states this explicitly, and the full loss sweep (§5.3 grid) is reported independently of the profiles.

- Per profile: select the highest ladder rung ≤ 80% of capacity; apply the loss.
- **Latency** = measured encode + serialisation (mean frame bits / capacity) + one-way delay + jitter buffer + measured decode + measured inference + measured server overhead. Measured and modelled terms are reported separately.

### 5.4 Deployment (E4)
- **Backends**: PyTorch MPS, PyTorch CPU, ONNX Runtime CPU, CoreML FP16, CoreML INT8 (weight palettisation).
- **Timing**: batch 1, 640×640, 50 warm-up and 500 timed iterations, including pre- and post-processing. Report median, p95, p99 and throughput.
- **Exports**: AP of each exported model on DS2-R test.

## 6. Metrics (recorded for every evaluation; schema: `experiments/registry/REGISTRY_SCHEMA.md`)
1. **COCO**: pycocotools COCOeval, 12 standard stats, box (and mask for segmentation models). Default COCO params (maxDets 1/10/100, COCO area ranges). Bootstrap 95% CIs for AP, AP50, AP75 and AR100 (area all, maxDets 100) and for per-class AP and AP50; the size-specific stats are point estimates.
2. **Per class**: AP50, AP50:95, AR100 and instance count.
3. **Operating points**: P, R, F1, TP, FP and FN at conf 0.25 and at the val-F1-optimal threshold (greedy matching at IoU 0.5, per class, by descending confidence). Confusion matrix with a background row/column at IoU 0.5 and conf 0.25.
4. **TIDE**: Bolya et al., ECCV 2020; dAP for Cls, Loc, Both, Dupe, Bkg, Miss, plus FP/FN dAP.
5. **Calibration**: D-ECE (Küppers et al., CVPRW 2020), 10 equal-width confidence bins, matches at IoU 0.5, conf ≥ 0.25; reliability diagram stored.
6. **Robustness**: rPC = AP_c/AP_clean; mPC = mean AP over the conditions of a family and over all lighting conditions.
7. **Rate**: bpp, CR, achieved kbps, PSNR (Y and RGB), SSIM (Y), encoder fps. BD-rate (Bjøntegaard, cubic fit of log-rate vs. AP50:95, over the overlapping AP range) between codecs.
8. **Network**: realised loss rate and mean burst length, fraction of frozen frames, AP mean ± std over seeds.
9. **Efficiency**: params, GFLOPs (640), file MB, latency statistics, peak memory.
10. **Masks**: COCO segm stats against SAM pseudo-GT (full test) and against human GT (DS2-R-human). SAM vs. human mIoU and boundary F-score (tolerance 2 px).

**Primary endpoints** (all others are secondary):
- Q1: box AP50:95 on DS2-R test.
- Q2: mPC over all lighting conditions and paired ΔmPC between arms.
- Q3: AP50:95 vs. bpp and the BD-rates.
- Q4: AP50 vs. p for P1–P5.
- Q5: latency and AP of the exported models.

## 7. Statistics
- **Bootstrap**: 1,000 image-level resamples, seed 0; percentile 95% CIs. Per-image COCO evaluations are computed once and re-accumulated on the resampled image multiset. This must reproduce `COCOeval.stats` exactly without resampling (unit test).
- **Paired comparisons**: the same resamples for both arms. Two-sided p = 2·min(P(Δ ≤ 0), P(Δ ≥ 0)).
- **Multiple comparisons**: Holm correction within each comparison family (E1 arms vs. `none` per model; E2 codec pairs; E1 models).
- Video results use frame-level bootstrap. Packet-loss results additionally report the across-seed std.

## 8. Test-set discipline
- Thresholds τ and the F1-optimal conf come only from val. No hyperparameter is chosen on a test split.
- Every evaluation on a test split is appended automatically to `experiments/registry/test_access_log.csv` (timestamp, git commit, model, condition, purpose).

## 9. Reporting
- **Registry**: every metric of every evaluation goes to `experiments/registry/evaluations.csv` with provenance hashes. Raw predictions are kept.
- **Paper**: all tables in the paper and supplement are generated from the registry. `verify_paper_numbers.py` must pass before submission.
- **Release**: public Zenodo record with code, registry, predictions, split manifests, configs, human annotations and the annotation protocol. Trained weights are available on request (dual-use mitigation).
