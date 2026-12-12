# Baseline comparison — HSV/colour vs trained RF-DETR (same frozen images)

All numbers below were **re-run for this pack** with `scripts/eval/eval_detector.py`
on identical image sets. Old `docs/TEST_RAPORU.md` numbers were NOT reused.

- Table tennis: **test split** (206 images, videos #13+#14), IoU 0.5.
  RF-DETR at confidence 0.30 (frozen from validation); HSV (`TableBallDetector` white)
  at 0.35 (its native confidence scale; the gap is orders of magnitude, threshold
  choice does not affect the conclusion). Temporal filter = `TemporalBallFilter`
  streak rejection applied on top of RF-DETR.
- Wall tennis: **test split** (166 images, single older recording, labelled
  manually for this pack) and **valid split** (350 images, optimistic — used
  for model selection). HSV = `ColorDetector` (ball only; racket recall 0 by construction).
- Audio cue: the wall pipeline can use audio onsets to refine contact timestamps
  (`video.audio_onsets`); it does not change box detection, so it is not part of
  these box-level AP numbers (event-level effect listed as NOT MEASURED here;
  see `02_wall_tennis/RERUN_AFTER_LABELING.md` for the contact-event evaluation).

| Sport / split | Detector | Class | AP50 | Precision | Recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|---|---|---|
| table / test | RF-DETR | ball | 0.4814 | 0.3938 | 0.5352 | 0.4537 | 76 | 117 | 66 |
| table / test | RF-DETR | racket | 0.7394 | 0.8436 | 0.6268 | 0.7192 | 178 | 33 | 106 |
| table / test | RF-DETR+temporal | ball | 0.4859 | 0.4153 | 0.5352 | 0.4677 | 76 | 107 | 66 |
| table / test | RF-DETR+temporal | racket | 0.7394 | 0.8436 | 0.6268 | 0.7192 | 178 | 33 | 106 |
| table / test | HSV | ball | 0.0009 | 0.0005 | 0.0493 | 0.0009 | 7 | 15151 | 135 |
| table / test | HSV | racket | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 284 |
| wall / valid* | RF-DETR | ball | 0.7503 | 0.7331 | 0.8224 | 0.7752 | 250 | 91 | 54 |
| wall / valid* | RF-DETR | racket | 0.9438 | 0.9169 | 0.9613 | 0.9386 | 298 | 27 | 12 |
| wall / valid* | HSV | ball | 0.0300 | 0.0453 | 0.1809 | 0.0724 | 55 | 1160 | 249 |
| wall / valid* | HSV | racket | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 310 |
| wall / test | RF-DETR | ball | 0.6789 | 0.8611 | 0.6414 | 0.7352 | 93 | 15 | 52 |
| wall / test | RF-DETR | racket | 0.8073 | 0.8878 | 0.7632 | 0.8208 | 87 | 11 | 27 |
| wall / test | HSV | ball | 0.2411 | 0.2985 | 0.4138 | 0.3468 | 60 | 141 | 85 |
| wall / test | HSV | racket | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 114 |

\* valid, optimistic (model selection). Machine-readable copy: `baseline_comparison.csv`.

**Reading:** the colour baseline is effectively unusable for scoring on these sets
(table ball: 15,151 false positives vs 7 true positives; wall ball precision 4.5%).
The trained RF-DETR is required for any credible measurement. The temporal filter
gives a small, free precision gain on table ball (+0.02 P, recall unchanged).
