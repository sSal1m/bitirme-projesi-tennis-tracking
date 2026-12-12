# Visual evidence captions (06_visuals)

## Table tennis — TEST (206 labelled images)

Good (both classes in GT; green=ball prediction, orange=racket):
- `good_table_test/this_rally_didn_t_want_to_end_shorts-88b701_000_00624_t10p4s.jpg` — both classes present and detected (IoU>=0.5 match).
- `good_table_test/this_rally_didn_t_want_to_end_shorts-88b701_000_01128_t18p8s.jpg` — both classes present and detected (IoU>=0.5 match).
- `good_table_test/this_rally_didn_t_want_to_end_shorts-88b701_000_01320_t22p0s.jpg` — both classes present and detected (IoU>=0.5 match).
- `good_table_test/this_rally_didn_t_want_to_end_shorts-88b701_000_01464_t24p4s.jpg` — both classes present and detected (IoU>=0.5 match).
- `good_table_test/this_rally_didn_t_want_to_end_shorts-88b701_000_01776_t29p7s.jpg` — both classes present and detected (IoU>=0.5 match).
- `good_table_test/very_effective_backhand_serve_tactic-a9e256_009_01660_t66p4s.jpg` — both classes present and detected (IoU>=0.5 match).

Failures (worst test frames; red=false positive, green=GT):
- `failures_table/this_rally_didn_t_want_to_end_shorts-88b701_000_00060_t1p0s.jpg` — error frame (FP and/or FN at threshold 0.30).
- `failures_table/this_rally_didn_t_want_to_end_shorts-88b701_000_00108_t1p8s.jpg` — error frame (FP and/or FN at threshold 0.30).
- `failures_table/this_rally_didn_t_want_to_end_shorts-88b701_000_00132_t2p2s.jpg` — error frame (FP and/or FN at threshold 0.30).
- `failures_table/this_rally_didn_t_want_to_end_shorts-88b701_000_00288_t4p8s.jpg` — error frame (FP and/or FN at threshold 0.30).

## Wall tennis — VALID (350 labelled images; test split is unlabelled)

Good:
- `good_wall_valid/5e7829fa281c8b5a_0000024.jpg` — both classes present and detected (IoU>=0.5 match).
- `good_wall_valid/5e7829fa281c8b5a_0000048.jpg` — both classes present and detected (IoU>=0.5 match).
- `good_wall_valid/5e7829fa281c8b5a_0000060.jpg` — both classes present and detected (IoU>=0.5 match).
- `good_wall_valid/5e7829fa281c8b5a_0000072.jpg` — both classes present and detected (IoU>=0.5 match).
- `good_wall_valid/5e7829fa281c8b5a_0000084.jpg` — both classes present and detected (IoU>=0.5 match).
- `good_wall_valid/5e7829fa281c8b5a_0000096.jpg` — both classes present and detected (IoU>=0.5 match).

Failures (worst valid frames):
- `failures_wall_valid/5e7829fa281c8b5a_0000012.jpg` — error frame (FP and/or FN at threshold 0.30).
- `failures_wall_valid/5e7829fa281c8b5a_0000360.jpg` — error frame (FP and/or FN at threshold 0.30).
- `failures_wall_valid/6f4714a74dd8cf08_0000036.jpg` — error frame (FP and/or FN at threshold 0.30).
- `failures_wall_valid/6f4714a74dd8cf08_0000516.jpg` — error frame (FP and/or FN at threshold 0.30).

Screenshots: `screenshot_wall_calibration.png` (wall training tab),
`screenshot_wall_review.png` (wall review tab), `screenshot_wall_analysis.png` (wall analysis state),
`screenshot_table_tab.png` (table-tennis tab; sidebar switches to table history).
