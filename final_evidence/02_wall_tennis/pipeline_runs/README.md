# Pipeline runs — own wall videos (honest scope)

What was actually run through the app's own `analyze()` pipeline
(`scripts/eval/run_wall_pipeline.py`, model `wall-batch123.pth`):

| Source video | Mode | Strokes found | Notes |
|---|---|---|---|
| own …3168 | 30 s clip, full pipeline | 11 | summary + shots CSV + session JSON in this folder |
| own …3170 | 30 s clip, full pipeline | 24 | summary + shots CSV + session JSON in this folder |
| own …3171 | 30 s clip, full pipeline | 16 | summary + shots CSV + session JSON in this folder |
| own …3172 | 30 s clip, full pipeline | 10 | summary + shots CSV + session JSON in this folder |
| own …3174 | 30 s clip, full pipeline | 7 | summary + shots CSV + session JSON in this folder |
| own …3165 | 20 s clip analysed earlier (11 strokes in `clips20s_results.json`); 30 s analysis did not complete here | 11 | `wall_own_165_sheet.jpg`; `...3165_first30s.mp4` trimmed only |
| own …3173 | full-length NOT completed (background run died during export; no files here) | 16 in 20 s clip | annotated MP4 of the 20 s clip in `../06_visuals/demo_wall_annotated.mp4` |
| internet TENİS DUVAR | 20 s clip (for reference) | 18 | `wall_internet_sheet.jpg` |

Why partial: local PyTorch is a **CPU-only build** (`torch 2.15.0+cpu`) despite a
physical RTX 4050 being present; measured ~659 s for a 20 s clip (incl. pose).
Full-length runs for …3173/…3165 and full-length exports remain NOT MEASURED
(see `../../MISSING.md`) with the exact rerun command in `../../commands.sh`.
