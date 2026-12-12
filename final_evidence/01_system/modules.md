# System modules (derived from code headers/classes, not guessed)

Package: `tennis_tracking` (Python 3.12, PySide6 desktop app, local/offline).

| File | Responsibility |
|---|---|
| `app.py` | Main window: sidebar + tabs (training, review, history, device, table tennis), video playback, calibration UI, analysis worker thread, session persistence hooks. |
| `analysis.py` | Wall-tennis pipeline: `analyze()` runs detection over frames in a worker, `detect_shots()` builds racket/wall contact candidates, `CameraMonitor` tracks drift. |
| `detection.py` | Detectors and tracking: `ColorDetector` (HSV/motion baseline), `RFDETRDetector` (trained weights), `PoseDetector` (MediaPipe), `BallTracker` (nearest-to-prediction selection). |
| `domain.py` | Core dataclasses: `Calibration` (wall corners/target), `Sample` (per-frame ball/pose), `Shot` (contact candidate), `Session` (stored record + summary). |
| `video.py` | Video I/O via PyAV: `probe()` (size/fps/duration), `frames()` iterator, `frame_at()` seek, `audio_onsets()` (energy peaks). |
| `storage.py` | `SessionStore`: SQLite + JSON session persistence, CSV/JSON export. |
| `rendering.py` | Annotated-video rendering/export (`Overlay`, silent marked MP4). |
| `table_tennis.py` | Table-tennis domain: calibration, bounce/shot candidates, RF-DETR + colour-fallback detectors, temporal filter, CSV export, store. Independent of wall sessions. |
| `table_tennis_ui.py` | Table-tennis tab: video canvas, corner calibration, table map, bounce/shot review tables, settings (confidence, temporal filter), CSV export. |
| `widgets.py` | Shared widgets: `VideoCanvas` (playback + corner handles), `MetricCard`/`LiveMetric`, `WallChart`, `SpeedChart`. |
| `labeler.py` | Offline COCO box annotator (ball/racket only), resume-from-first-unlabelled, exclusion-file aware (`tt_exclude.txt` + `wall_exclude.txt`). |
| `modelinfo.py` | Default-model resolution (`wall-batch123.pth`), SHA256 fingerprinting, startup state message. |
| `evaluation.py` | Held-out session evaluation helpers (reviewed sessions only, never synthetic UI labels). |
| `demo.py` | Synthetic showcase session generator (explicitly NOT model output). |
| `hardware.py` | ESP32 OLED serial summary sender. **Cancelled**: not part of the final product flow (kept in tree only). |
| `scripts/eval/` | This evidence pack's evaluation helpers (new, read-only): `eval_detector.py`, `eval_events.py`. |

Data flow (both sports): video -> manual calibration (corners + target) -> per-frame detection (RF-DETR, colour fallback) -> tracking -> contact candidates (wall impacts / ball bounces; racket-side turns / racket-proximate reversals) -> manual review UI (confirm/exclude/add/type) -> local storage (JSON/SQLite) -> CSV/JSON/MP4 export.
