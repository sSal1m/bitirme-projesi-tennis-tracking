#!/usr/bin/env bash
# Exact commands used to produce this evidence pack (run from repo root).
# Threshold 0.30 was frozen from validation BEFORE any test run; test never tuned.

# --- Table tennis: validation reference, then frozen TEST evaluation ---
python scripts/eval/eval_detector.py --sport table --split valid --weights models/masa_tenisi_modeli/table-nano.pth --dataset "$TABLE_DATASET" --out final_evidence/03_table_tennis/valid_rfdetr_03 --detector rfdetr --conf-threshold 0.30
python scripts/eval/eval_detector.py --sport table --split test --weights models/masa_tenisi_modeli/table-nano.pth --dataset "$TABLE_DATASET" --out final_evidence/03_table_tennis/test_rfdetr_03 --detector rfdetr --conf-threshold 0.30
python scripts/eval/eval_detector.py --sport table --split test --weights models/masa_tenisi_modeli/table-nano.pth --dataset "$TABLE_DATASET" --out final_evidence/03_table_tennis/test_rfdetr_temporal_03 --detector rfdetr --temporal on --conf-threshold 0.30
python scripts/eval/eval_detector.py --sport table --split test --dataset "$TABLE_DATASET" --out final_evidence/03_table_tennis/test_hsv_03 --detector hsv --conf-threshold 0.35

# --- Wall tennis: VALID (labelled by design; test has no annotations yet) ---
python scripts/eval/eval_detector.py --sport wall --split valid --weights models/wall-batch123.pth --dataset datasets/wall --out final_evidence/02_wall_tennis/valid_rfdetr_03 --detector rfdetr --conf-threshold 0.30
python scripts/eval/eval_detector.py --sport wall --split valid --dataset datasets/wall --out final_evidence/02_wall_tennis/valid_hsv_03 --detector hsv --conf-threshold 0.35
# NOTE: wall --split test currently writes metrics.json with status NOT MEASURED
# (datasets/wall/test/_annotations.coco.json does not exist). After labelling, rerun:
# python scripts/eval/eval_detector.py --sport wall --split test --weights models/wall-batch123.pth --dataset datasets/wall --out final_evidence/02_wall_tennis/test_rfdetr_03 --detector rfdetr --conf-threshold 0.30

# --- Wall contact-event evaluation (synthetic sanity only until reference is filled) ---
python scripts/eval/eval_events.py --synthetic --out final_evidence/02_wall_tennis/eval_events_synthetic_check.json
# After filling contact_reference_template.csv and exporting predictions CSV:
# python scripts/eval/eval_events.py --reference final_evidence/02_wall_tennis/contact_reference_filled.csv --predicted <predicted.csv> --tolerance 0.08

# --- Full pipeline on own wall videos ---
python scripts/eval/run_wall_pipeline.py --video "<own_video.mp4>" --out final_evidence/02_wall_tennis/pipeline_runs --max-seconds 30
python scripts/eval/run_wall_pipeline.py --video "<own_video_3173.mp4>" --out final_evidence/02_wall_tennis/pipeline_runs --export-video

# --- Software tests ---
python -m pytest -q
python -m ruff check tennis_tracking scripts

# --- Screenshots (headless) ---
python scripts/eval/capture_screenshots.py --wall-session "<wall session.json>" --table-session "<table session.json>" --out final_evidence/06_visuals
