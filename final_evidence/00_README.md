# Evidence pack — index (read this first)

Generated read-only from the repo state at git `c900c5bcd3c310e0d165a8f27813368da6610a35`
(branch `main`, uncommitted working-tree changes present — nothing was committed,
pushed, or modified in source/models/data). Exact reproduction commands: `commands.sh`.

| File | Contains | Supports slide / report section |
|---|---|---|
| `00_README.md` | this index | front page |
| `MISSING.md` | everything NOT measured + your manual checklist | limitations / future work |
| `commands.sh` | exact commands used | reproducibility appendix |
| `01_system/project_tree.txt` | repo tree (depth 3, data excluded) | system overview |
| `01_system/modules.md` | one-line responsibility per module (from code) | architecture slide |
| `01_system/environment.txt` + `pip_freeze.txt` | Python 3.12.10, OS, CPU, GPU note, full freeze | experimental setup |
| `01_system/versions.json` | git hash/branch, model hashes/sizes, config versions | reproducibility |
| `01_system/block_diagram.md` | Mermaid data-flow (both sports, no ESP32) | methodology slide |
| `01_system/leakage_check.md` | whole-video split audit (0 overlaps, both sports) | validity of splits |
| `02_wall_tennis/dataset_summary.*` | wall counts per split/class; internet vs own | dataset slide |
| `02_wall_tennis/results.md` | VALID headline (optimistic) + config | wall results (labelled valid) |
| `02_wall_tennis/metrics_VALID_not_test.json` | wall valid metrics (NOT test) | appendix |
| `02_wall_tennis/valid_rfdetr_03/` | metrics json/csv, PR data, worst frames, error md | wall appendix |
| `02_wall_tennis/valid_hsv_03/` | colour baseline on same valid images | baseline slide |
| `02_wall_tennis/contact_reference_template.csv` | blank manual-labelling template | future/manual work |
| `02_wall_tennis/eval_events_synthetic_check.json` | synthetic sanity only (NOT a result) | tooling proof |
| `02_wall_tennis/pipeline_runs/` | full-pipeline runs on own videos (summary/CSV/JSON; MP4 for the full video) | live-demo evidence |
| `02_wall_tennis/RERUN_AFTER_LABELING.md` | one-command wall test rerun after you label test | reproducibility |
| `03_table_tennis/dataset_summary.*` | table counts per split/class | dataset slide |
| `03_table_tennis/results.md` | TEST headline + config | table results slide |
| `03_table_tennis/test_rfdetr_03/` | test metrics/PR/errors at frozen 0.30 | table appendix |
| `03_table_tennis/test_rfdetr_temporal_03/` | same + temporal filter | ablation |
| `03_table_tennis/test_hsv_03/` | colour baseline on same test | baseline slide |
| `03_table_tennis/valid_rfdetr_03/` | validation reference (threshold source) | methodology |
| `04_baseline_comparison/*` | HSV vs RF-DETR tables (md+csv), settings stated | comparison slide |
| `05_software_tests/` | pytest + ruff raw output, performance, scenario checklist | software-quality slide |
| `06_visuals/` | 10 frames/sport (6 good + 4 failures) with captions, UI screenshots, demo MP4s | visuals throughout |
| `07_training_log/training_runs.*` | every run found: dates, configs, metrics, keep/drop reasons | training-history slide |

Headline (measured) numbers:
- Table TEST: ball AP50 **0.4814** (P 0.3938 / R 0.5352), racket AP50 **0.7394** (P 0.8436 / R 0.6268); temporal filter: ball P 0.4153, AP 0.4859.
- Wall TEST (166, single older recording, now labelled): ball AP50 **0.6789** (P 0.8611 / R 0.6414), racket AP50 **0.8073** (P 0.8878 / R 0.7632); wall VALID (optimistic, model selection): ball 0.7503, racket 0.9438. HSV: table-test ball ≈0.0009, wall-test ball 0.2411, wall-valid ball 0.0300.
- Software: pytest 177 passed (see `05_software_tests/pytest_raw.txt`); performance in `05_software_tests/performance.json` (wall 20 s clip: mean 658.7 s on CPU).
