# Training configuration — table tennis (final)

- Model: RFDETRNano (`rfdetr==1.11.0`), resolution **640**.
- Epochs: 40 requested, early stopping (patience 8) stopped ~13; best EMA **0.2167 @ epoch 5** kept.
- Batch 2, grad_accum 8 (effective 16), lr 1e-4. Augmentations: RF-DETR defaults (unknown exact config, see MISSING).
- Data: batch12 merged (internet videos; train 803 labelled incl. 212 empty, valid 127).
  Test frozen throughout (206 labelled, measured once at the end).
- Inference confidence: **0.30** (frozen from valid sweeps, incl. racket 0.2/0.3/0.4).
- Weights: `models/masa_tenisi_modeli/table-nano.pth` (sha256 in `../01_system/versions.json`);
  batch1 weights kept as `table-nano_batch1.pth`.
