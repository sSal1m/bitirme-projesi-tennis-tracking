# Error analysis — table / test / hsv

Threshold 0.35, IoU 0.5. Green=GT, red/orange=predictions (see frames).

| Class | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|
| ball | 7 | 15151 | 135 | 0.0005 | 0.0493 |
| racket | 0 | 0 | 284 | 0.0 | 0.0 |

Per video:

- `this_rally_didn_t_want_to_end_shorts-88b701` (92 img): ball P=0.0008 R=0.0152; racket P=0.0 R=0.0
- `very_effective_backhand_serve_tactic-a9e256` (114 img): ball P=0.0004 R=0.0789; racket P=0.0 R=0.0

Worst frames saved in `error_frames/` (up to 10). Patterns (from inspection): small/distant ball, motion blur, occlusions by racket/body, background logos/lights mistaken for ball. See frames.
