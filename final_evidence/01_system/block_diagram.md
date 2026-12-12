# Data flow — both sports (ESP32/OLED hardware CANCELLED, excluded)

```mermaid
flowchart TD
    V[Phone video upload] --> CAL[Manual calibration<br/>4 corners + target rectangle]
    CAL --> DET{Detector<br/>RF-DETR primary<br/>colour fallback}
    DET --> TRK[Ball tracking<br/>nearest candidate to prediction]
    TRK --> WALL[Wall tennis:<br/>detect_shots<br/>racket turns + wall impacts]
    TRK --> TABLE[Table tennis:<br/>detect_bounces + detect_shots<br/>table reversals + racket-proximate reversals]
    WALL --> REV[Review UI<br/>confirm / exclude / add / set FH-BH-serve]
    TABLE --> REV
    REV --> STORE[(Local storage<br/>JSON + SQLite)]
    STORE --> EXP[Export<br/>CSV / JSON / annotated MP4]
```

Notes:
- Wall tennis: `analysis.analyze()` (worker thread) → `detection` → `BallTracker` → `detect_shots()` attaches wall impacts to racket contacts; FH/BH is classified from pose but final labels are user-confirmed in review.
- Table tennis: `table_tennis.analyze_table()` → single RF-DETR pass (ball+racket boxes) → temporal filter → `detect_bounces()` (downward→upward inside table polygon) and `detect_shots()` (sharp reversal near confirmed racket box, bounce-like excluded). Shot/bounce **types are never auto-classified**; the user assigns FH/BH/serve in review.
- No cloud, no video upload; everything runs locally. The former ESP32 OLED device tab exists in code (`hardware.py`, firmware/) but the hardware was cancelled and is not part of the demonstrated flow.
