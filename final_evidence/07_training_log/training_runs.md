# Training log (reconstructed from run artefacts and session dates)

Every run found in the repo/notes. Unknown fields are marked `unknown` — nothing invented.
"Best epoch" is the EMA checkpoint selected on validation.

| Date | Sport | Model | Resolution | Epochs (req/actual) | Data version | Val mAP50:95 / metric | Test metric | Outcome |
|---|---|---|---|---|---|---|---|---|
| 2026-11-13 | wall | RFDETRNano | 576 | 40 / unknown (early) | original single-video set (train 734 / valid 180) | see docs/TEST_RAPORU.md legacy valid table | NOT MEASURED then | first working model; kept as baseline (wall-nano) |
| 2026-12-07 | table | RFDETRNano | 640 | 40 / ~19 (early stop) | batch1 (train 405 / valid 127 labelled) | mAP50:95 0.2334, best EMA 0.2510 @ep11 | ball AP50 0.4091, racket 0.7548 | kept as fallback (table-nano_batch1) |
| 2026-12-09 | table | RFDETRNano | 640 | 40 / ~13 (early stop) | batch12 merged (train 803 / valid 127) | mAP50:95 0.2134, mAP50 0.6757, best EMA 0.2167 @ep5 | ball AP50 0.4814, racket 0.7394 | **final table model** (default) |
| 2026-12-11 | wall | RFDETRNano | 640 | 40 / ~13 (early stop) | batch123 merged (train 2230 / valid 350, incl. own footage) | mAP50:95 0.3264, mAP50 0.8293, best EMA 0.3489 @ep5 | NOT MEASURED (test unlabelled) | **final wall model** (default) |

Notes:
- All training ran on Google Colab T4 GPU (rfdetr==1.11.0); local machine has no CUDA PyTorch build.
- Batch size 2 with grad_accum_steps 8 (effective 16), lr 1e-4 in every run (notebook defaults).
- No failed training runs were found in the repo (no run folders/logs kept locally); Colab session logs were not preserved except the numbers transcribed during the sessions. Mark: further history unknown.
- Wall augmentation: library defaults via RF-DETR train (multi-scale [800], square resize); exact albumentations config not recorded locally — listed as unknown here, see `scripts/train_detector.py` for the reproducible local equivalent.
