# Deviations from the plan / protocol

Every departure from `PROTOCOL.md` (after the `protocol-v1` tag) or from the training
queue specification is recorded here with date and reason. Entries made before the tag
document data-preparation incidents.

| Date | Item | Deviation | Reason | Impact |
|---|---|---|---|---|
| 2026-10-31 | SAM pseudo-masks | The first 397 DS2-R test images were processed on MPS, all remaining images on CPU. Those 397 label files are regenerated on CPU so that every mask comes from the same device. | `F.grid_sample(padding_mode="border")` is unsupported on MPS (ultralytics `ops.scale_masks`); the run crashed at test image ~398. | None after regeneration (same weights and prompts). |
| 2026-10-31 | DS3-ext (§2) | All 6,702 annotated DS3 images (from `train_labels.csv`) are the external pool instead of the 496 in `test_labels.csv`. | `test_labels.csv` turned out to be an exact subset of `train_labels.csv` (718/718 rows identical), so DS3's split is meaningless. DS3 is never used for training, so its full annotated set is a valid and larger external sample. | Larger external test set. Near-duplicate removal against DS2 is unchanged (1,603 pHash + 30 SSCD exclusions; 5,069 images kept). 3 annotated files have no image; 36 exact duplicate CSV rows removed. |
| 2026-10-31 | E3 unspecified details (§5.3) | Clarification (no change of any stated parameter): the loss-grid sweep and its ablations use the 1000 kbps native-resolution rung; E3 models are M2 and M5 (`experiments/configs/models.yaml` coverage). Profile runs use H.264 and H.265 at the profile-selected rung. | `protocol-v1` did not state the sweep bitrate or the E3 model set. Both are fixed here before any E3 evaluation. | None (fixed before evaluation). |
