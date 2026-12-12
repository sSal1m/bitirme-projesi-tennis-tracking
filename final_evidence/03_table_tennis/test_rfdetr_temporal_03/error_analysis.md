# Error analysis — table / test / rfdetr

Threshold 0.3, IoU 0.5. Green=GT, red/orange=predictions (see frames).

| Class | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|
| ball | 76 | 107 | 66 | 0.4153 | 0.5352 |
| racket | 178 | 33 | 106 | 0.8436 | 0.6268 |

Per video:

- `this_rally_didn_t_want_to_end_shorts-88b701` (92 img): ball P=0.3413 R=0.6515; racket P=0.8214 R=0.5074
- `very_effective_backhand_serve_tactic-a9e256` (114 img): ball P=0.5789 R=0.4342; racket P=0.8583 R=0.7365

Worst frames saved in `error_frames/` (up to 10). Patterns (from inspection): small/distant ball, motion blur, occlusions by racket/body, background logos/lights mistaken for ball. See frames.
