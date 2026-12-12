# Table tennis — results summary

Final weights: `models/masa_tenisi_modeli/table-nano.pth` (sha256 in `../01_system/versions.json`).
Operating threshold **0.30**, frozen from validation sweeps; never tuned on test.

## Test split (206 images, videos #13 + #14) — the headline numbers

| Class | AP50 | Precision | Recall | F1 | TP/FP/FN |
|---|---|---|---|---|---|
| ball | 0.4814 | 0.3938 | 0.5352 | 0.4537 | 76/117/66 |
| racket | 0.7394 | 0.8436 | 0.6268 | 0.7192 | 178/33/106 |
| overall | 0.6104 | 0.6287 | 0.5962 | 0.6120 | 254/150/172 |

With temporal filter: ball AP 0.4859, P 0.4153 (recall unchanged) — see `04_baseline_comparison`.
Per-video breakdowns, PR data, and worst frames are in `test_rfdetr_03/`.

## Training config

- Model: RFDETRNano (rfdetr==1.11.0), resolution 640, epochs 40 requested / ~13 actual (early stopping, patience 8; best EMA 0.2167 @ epoch 5 on valid).
- Batch 2, grad_accum 8 (effective 16), lr 1e-4. Augmentations: RF-DETR defaults (multi-scale [800]).
- Data: batch12 merged (train 803 labelled incl. 212 empty, valid 127); test frozen throughout.
- Inference threshold frozen at 0.30 (chosen on valid; see racket sweep 0.2/0.3/0.4 in TEST_RAPORU).

Full artefacts: `test_rfdetr_03/metrics.json|csv`, `pr_curve.csv`, `error_frames/`, `error_analysis.md`;
validation reference in `valid_rfdetr_03/`; HSV baseline in `../04_baseline_comparison/`.
