# Rerun wall test evaluation after labelling the 166 test images

Once `datasets/wall/test/_annotations.coco.json` exists (manual labelling by the team),
rerun everything for the wall test split with these exact commands (from repo root):

```powershell
# 1) RF-DETR on wall TEST (final numbers for the report)
.\.venv\Scripts\python.exe scripts\eval\eval_detector.py --sport wall --split test --weights models\wall-batch123.pth --dataset datasets\wall --out final_evidence\02_wall_tennis\test_rfdetr_03 --detector rfdetr --conf-threshold 0.30

# 2) HSV baseline on the same wall TEST images
.\.venv\Scripts\python.exe scripts\eval\eval_detector.py --sport wall --split test --dataset datasets\wall --out final_evidence\02_wall_tennis\test_hsv_03 --detector hsv --conf-threshold 0.35
```

Then update `04_baseline_comparison/baseline_comparison.md|.csv` with the new test rows
and replace the VALID-labelled wall rows in `02_wall_tennis/results.md`.
Do not change the 0.30 threshold: it was frozen from validation before any test run.
