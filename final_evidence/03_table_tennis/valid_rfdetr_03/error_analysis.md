# Error analysis — table / valid / rfdetr

Threshold 0.3, IoU 0.5. Green=GT, red/orange=predictions (see frames).

| Class | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|
| ball | 32 | 80 | 39 | 0.2857 | 0.4507 |
| racket | 142 | 23 | 29 | 0.8606 | 0.8304 |

Per video:

- `how_to_do_a_behind_the_back_shot_ft-0f1534` (127 img): ball P=0.2857 R=0.4507; racket P=0.8606 R=0.8304

Worst frames saved in `error_frames/` (up to 10). Patterns (from inspection): small/distant ball, motion blur, occlusions by racket/body, background logos/lights mistaken for ball. See frames.
