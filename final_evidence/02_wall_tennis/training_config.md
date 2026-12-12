# Training configuration — wall tennis (final)

- Model: RFDETRNano (`rfdetr==1.11.0`), resolution **640**.
- Epochs: 40 requested, early stopping (patience 8) stopped ~13; best EMA **0.3489 @ epoch 5** kept.
- Batch 2, grad_accum 8 (effective 16), lr 1e-4. Augmentations: RF-DETR defaults (unknown exact config, see MISSING).
- Data: batch123 merged — original clips + batch2 internet + batch3 own footage.
  Train 2230 labelled (137 empty), valid 350 labelled (7 empty). Test 166 unlabelled (NOT MEASURED).
- Inference confidence: **0.30** (frozen from valid sweeps; racket sweep 0.2/0.3/0.4 in TEST_RAPORU).
- Weights: `models/wall-batch123.pth` (sha256 in `../01_system/versions.json`).
