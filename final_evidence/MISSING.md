# Missing / not measured — read this first

Everything NOT measured below is stated honestly. Nothing was invented.

## Not measured (needs your manual action or more data)

1. **Wall-tennis TEST metrics — MEASURED (2026-12-12, after manual labelling).**
   The 166 test images were labelled by the team and evaluated once at the
   frozen 0.30 threshold: ball AP50 0.6789 (P 0.8611 / R 0.6414), racket AP50
   0.8073 (P 0.8878 / R 0.7632), overall AP50 0.7431
   (`02_wall_tennis/test_rfdetr_03/`). Source caveat: a single older recording
   with only part of the wall in frame — a harder, different-condition test.
   Valid numbers (`metrics_VALID_not_test.json`) remain labelled optimistic
   and must not be presented as test results. For an even cleaner final test,
   film one new own video reserved for test only (never trained on).

2. **Wall contact-event accuracy (F1 ±0.08 s, FH/BH, wall-position error) — NOT MEASURED.**
   No filled manual contact reference exists yet.
   - **You must do:** fill `02_wall_tennis/contact_reference_template.csv`
     (one row per racket/wall contact on your own wall videos), export the
     app's predictions to the same CSV shape, then run
     `scripts/eval/eval_events.py` (see `commands.sh`). The synthetic sanity
     check in `02_wall_tennis/eval_events_synthetic_check.json` proves only
     that the script runs — it is **not** a result.

3. **Full-length pipeline runs for own wall videos — PARTIAL.**
   CPU-only PyTorch (`torch 2.15.0+cpu`) makes full-length analysis+rendering
   of all seven videos (785 s total) take hours (measured: ~659 s for a 20 s
   wall clip incl. pose). What actually completed (see
   `02_wall_tennis/pipeline_runs/README.md`):

   - …3168/…3170/…3171/…3172/…3174: 30 s clips fully analysed
     (summary + shots CSV + session JSON each; 11/24/16/10/7 strokes).
   - …3165: 20 s clip analysed (11 strokes, in `clips20s_results.json`); its
     30 s analysis did not complete in this session.
   - …3173: 20 s clip session analysed earlier; annotated MP4 rendered from it
     (`06_visuals/demo_wall_annotated.mp4`). Full-length …3173 NOT completed
     (background run died during export with no output files in pipeline_runs).
     **You may do:** rerun `scripts/eval/run_wall_pipeline.py` per video
     overnight, or install a CUDA PyTorch build to use the RTX 4050 present.

3b. **Performance timing (30 s, 3 runs) — PARTIAL.** Wall 20 s clip measured
   twice (677.4 s, 640.0 s; mean 658.7 s — the third run hit the session
   timeout). Table timing NOT MEASURED (no completed timed run). See
   `05_software_tests/performance.json`.

4. **Annotated demo MP4 for table tennis in 06_visuals — from the app export.**
   A 20 s clip was analysed; a rendered demo MP4 for slides should be exported
   from the app UI (table tab → export) on a prepared session, or taken from
   `pipeline_runs` wall output. If missing in `06_visuals/`, export manually:
   open the table session with a confirmed calibration and use the app's
   silent-MP4 export (30–60 s). Marked here rather than silently omitted.

5. **Training loss/mAP curves — PARTIAL.** Colab training logs were not
   preserved as files in the repo. What exists: final valid metrics in the
   session transcripts (transcribed in `07_training_log/`) and PR curves
   recomputed for this pack. Loss curves per epoch: NOT MEASURED (unavailable).

6. **Augmentation details — unknown.** RF-DETR library defaults were used
   (multi-scale [800]); the exact albumentations config was not recorded.
   The reproducible equivalent is `scripts/train_detector.py`.

7. **Screenshots:** captured headlessly into `06_visuals/` (wall calibration,
   wall analysis, wall review, table tab). If any is outdated vs your final
   UI state, retake manually: open the app, load a session with calibration,
   press PrintScreen on each tab. The sidebar history switch (wall ⇄ table)
   is visible in `screenshot_table_tab.png`.

## Manual checklist for the final presentation

- [x] Wall test (166) labelled and evaluated — see `02_wall_tennis/test_rfdetr_03/`.
- [ ] Fill contact reference on ≥2 own wall videos → run `eval_events.py`.
- [ ] Export table-tennis demo MP4 from the app (30–60 s) if not present.
- [ ] Confirm headline test numbers on slides match `metrics.json` files
      (table ball AP50 0.4814 / racket 0.7394; wall ball 0.6789 / racket 0.8073).
- [ ] On the wall slide, state the test source honestly: one older recording
      with partial wall visibility (harder conditions), not your own footage.
