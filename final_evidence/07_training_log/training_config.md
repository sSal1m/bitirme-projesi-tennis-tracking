# Training configuration (final models)

Both final models: RFDETRNano (`rfdetr==1.11.0`), resolution **640**,
epochs 40 requested (early stopping patience 8; actual ~13, best EMA kept),
batch_size 2, grad_accum_steps 8 (effective 16), lr 1e-4, device cuda (Colab T4),
augmentation: RF-DETR defaults (multi-scale [800], square resize) — exact
albumentations config not recorded locally (unknown, see MISSING.md).
Inference confidence threshold frozen at **0.30** from validation sweeps.

| | Wall (final) | Table (final) |
|---|---|---|
| Weights | `models/wall-batch123.pth` | `models/masa_tenisi_modeli/table-nano.pth` |
| Data | batch123 merged: train 2230 / valid 350 labelled | batch12 merged: train 803 / valid 127 labelled |
| Best valid point | EMA 0.3489 @ epoch 5 (mAP50 0.8293) | EMA 0.2167 @ epoch 5 (mAP50 0.6757) |
| Test | NOT MEASURED (166 unlabelled) | measured once, frozen 0.30 |

Reproducible local equivalent: `scripts/train_detector.py`
(--dataset, --epochs; validates split leakage before training).
