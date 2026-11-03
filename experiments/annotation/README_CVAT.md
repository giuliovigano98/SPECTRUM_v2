# CVAT annotation — annotator instructions

Three tasks follow `ANNOTATION_PROTOCOL.md`. Packages are in `experiments/work/cvat/` (`A.zip`, `B.zip`, later `C.zip`).

## 0. One-time project setup

1. In CVAT (app.cvat.ai or local), create a **Project**, e.g. `SPECTRUM-annotation`.
2. Add labels via the project's **Raw** label editor — paste the contents of
   `experiments/annotation/cvat_labels.json`. It defines the 12 DS2 classes
   (each with a per-shape `unresolvable` checkbox), `ignore`, and the image-tag
   label `missing_objects`.
3. Create one **Task** per job inside the project.

## 1. Uploading a package

For each task: **Task → Actions → Upload annotations** (or upload data during
task creation) → format **"Ultralytics YOLO Segmentation 1.0"** for `A.zip`,
**"Ultralytics YOLO Detection 1.0"** for `B.zip`/`C.zip` → choose the zip.
Images arrive pre-annotated (Task A polygons / Task C pre-labels; Task B is empty).

## 2. Annotate

Follow `ANNOTATION_PROTOCOL.md` exactly:

- **Task A (150 images, polygons):** fix each polygon to the *visible* object
  pixels (±2 px, ≤1 min/img). Do not add/delete instances or change classes.
  If the object is unresolvable, draw its GT box as a rectangle and tick the
  shape attribute `unresolvable`. Tag the whole image `missing_objects` if it
  shows a clearly visible 12-class object with no polygon.
- **Task B (48 images, boxes):** draw a tight box per clearly visible 12-class
  object; ambiguous or <8 px → label `ignore`.
- **Task C (249 frames, boxes):** correct/add/delete so every visible 12-class
  object has one tight box; unidentifiable → `ignore`; the watermark is not an
  object; empty frames stay empty.

## 3. Export

Ultralytics YOLO does **not** carry attributes or tags. Export **twice**:

1. **Task → Export dataset → "Ultralytics YOLO Segmentation 1.0"** (A) /
   **"Ultralytics YOLO Detection 1.0"** (B, C) → geometry.
2. **"CVAT for images 1.1"** (A only) → carries `unresolvable` / `missing_objects`.

Put the zips in `experiments/work/cvat/exports/` as `A_export.zip`,
`A_export_xml.zip`, `B_export.zip`, `C_export.zip`.

## 4. Re-import (run by the pipeline owner)

```bash
source .venv/bin/activate
python -m experiments.annotation.import_cvat A experiments/work/cvat/exports/A_export.zip \
    --cvat-xml experiments/work/cvat/exports/A_export_xml.zip
python -m experiments.annotation.import_cvat B experiments/work/cvat/exports/B_export.zip
python -m experiments.annotation.import_cvat C experiments/work/cvat/exports/C_export.zip
```

Import A verifies instance counts, class-vs-GT-box IoU matching, coordinate
bounds and polygon arity, and fails loudly on violations — do not hand-edit
label files to bypass it.
