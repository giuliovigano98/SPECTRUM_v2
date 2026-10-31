# Human annotation protocol

Three annotation tasks provide human ground truth where the dataset has none or is
unreliable. All are done in CVAT (https://app.cvat.ai or a local CVAT), by one annotator,
following the rules below. Annotation is completed **before** any model is evaluated on
the corresponding split, and the annotator does not see model predictions, except for the
video pre-labels in Task C (which come from a detector trained only on DS2-R train).

## Task A: mask verification (DS2-R-human, 150 test images)
- **Input**: SAM 2.1-B pseudo-mask polygons (one per existing GT box) and the original images.
- **Selection** (deterministic, seed 0): classes in ascending order of DS2-R test-image count; for each class, up to 13 not-yet-selected labelled test images containing it, drawn at random; then filled with random labelled test images to 150. Selection file: `experiments/annotation/ds2r_human_stems.txt`.
- **Rules**:
  1. Edit each polygon so that it covers the **visible** pixels of the object. Occluded parts are not included, and holes are not drawn.
  2. Carried equipment (rifle, backpack) belongs to the person, unless it has its own GT box (class `weapon`).
  3. For camouflaged soldiers, include the ghillie/camouflage covering that is part of the person's outline.
  4. Do **not** add or delete instances, and do not change classes: there is exactly one polygon per existing GT box. If the polygon cannot be drawn (object invisible), draw the GT box as a rectangle and tick the attribute `unresolvable`.
  5. Tick the image tag `missing_objects` if the image contains a clearly visible object of the 12 classes without a GT box. This is used to estimate the dataset's missing-label rate; no box is added.
- Tolerance: about 2 px on object boundaries. Spend at most about 1 minute per image.

## Task B: background audit (DS2-R test empty-label images: 48)
- **Input**: images whose DS2-R label file is empty.
- **Rule**: add a tight box for every **clearly visible** object of the 12 DS2 classes (definitions in `DS2/dataset.md`). Objects that are ambiguous, or smaller than about 8 px, get the label `ignore` (treated as a crowd region in evaluation).
- **Output**: corrected labels are applied to DS2-R test before any evaluation. The list of changed files is recorded in `experiments/annotation/background_audit_changes.csv` and in `DEVIATIONS.md`.

## Task C: video ground truth (`video.mp4`, frames 0, 10, …, 2480 → 249 frames)
- **Input**: frames extracted losslessly (PNG) from the decoded source video, with pre-labels from YOLO26s-det (conf ≥ 0.10).
- **Rules**:
  1. Correct, add or delete boxes so that every **visible** object of the 12 classes has one tight box around its visible extent, with the correct class.
  2. Objects you cannot identify with confidence (class unclear, heavy blur, < 8 px) get the label `ignore`.
  3. The burned-in watermark text is not an object.
  4. Frames with no objects remain empty.
- **Output**: YOLO-format labels in `datasets/SPECTRUM_video/labels/`, frozen and released.

## Tooling
- **Exports** for CVAT import: "Ultralytics YOLO Segmentation 1.0" for Task A and "Ultralytics YOLO Detection 1.0" for Tasks B and C. Packages are produced by `experiments/annotation/make_cvat_packages.py`.
- **Re-import**: `experiments/annotation/import_cvat.py` re-imports the CVAT export. It checks the instance count (Task A), class validity and coordinate bounds.

Val labels are deliberately not audited: val is used for checkpoint selection by every training run, so it must stay identical across models.
