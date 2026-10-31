# Deviations from the plan / protocol

Every departure from `PROTOCOL.md` (after the `protocol-v1` tag) or from the training
queue specification is recorded here with date and reason. Entries made before the tag
document data-preparation incidents.

| Date | Item | Deviation | Reason | Impact |
|---|---|---|---|---|
| 2026-10-31 | SAM pseudo-masks | The first 397 DS2-R test images were processed on MPS, all remaining images on CPU. Those 397 label files are regenerated on CPU so that every mask comes from the same device. | `F.grid_sample(padding_mode="border")` is unsupported on MPS (ultralytics `ops.scale_masks`); the run crashed at test image ~398. | None after regeneration (same weights and prompts). |
