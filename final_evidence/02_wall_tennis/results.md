# Wall tennis — results summary

## TEST split (166 images, single old recording — measured after manual labelling)

| Class | AP50 | Precision | Recall | F1 | TP/FP/FN |
|---|---|---|---|---|---|
| ball | 0.6789 | 0.8611 | 0.6414 | 0.7352 | 93/15/52 |
| racket | 0.8073 | 0.8878 | 0.7632 | 0.8208 | 87/11/27 |
| overall | 0.7431 | — | — | — | — |

Source note: one older recording where only about half the wall is in frame;
ball/racket are clearly visible in most frames. Threshold 0.30 frozen from
validation (never tuned on test). Artefacts in `test_rfdetr_03/`
(metrics, PR curve, worst frames); HSV on the same images in `test_hsv_03/`
(ball AP50 0.2411 — colour baseline is stronger here than on valid, still far below RF-DETR).

## VALIDATION split (for reference only — optimistic, used for model selection)

The table below is on **valid** (350 images), which drove early stopping.
Do not present it as the test result.

Final weights: `models/wall-batch123.pth` (sha256 in `../01_system/versions.json`).
Operating threshold **0.30**, frozen from validation sweeps.

## Validation split (350 images, marked `metrics_VALID_not_test.json`)

| Class | AP50 | Precision | Recall | F1 | TP/FP/FN |
|---|---|---|---|---|---|
| ball | 0.7503 | 0.7331 | 0.8224 | 0.7752 | 250/91/54 |
| racket | 0.9438 | 0.9169 | 0.9613 | 0.9386 | 298/27/12 |
| overall | 0.8470 | 0.8228 | 0.8925 | 0.8563 | 548/118/66 |

## Training config

- Model: RFDETRNano (rfdetr==1.11.0), resolution 640, epochs 40 requested / ~13 actual
  (early stopping, patience 8; best EMA 0.3489 @ epoch 5 on valid; val mAP50:95 0.3264).
- Batch 2, grad_accum 8 (effective 16), lr 1e-4. Augmentations: RF-DETR defaults.
- Data: batch123 merged — original clips + batch2 internet (train) + Target (valid)
  + batch3 own footage (train, plus …3171 in valid).
- Inference threshold frozen at 0.30.

Artefacts: `valid_rfdetr_03/` (metrics, PR, errors), `metrics_VALID_not_test.json` (copy),
`valid_hsv_03/` (colour baseline), `pipeline_runs/` (full-pipeline runs on own videos).
