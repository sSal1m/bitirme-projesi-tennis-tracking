# Scenario checklist (automated coverage; GUI-only items marked honestly)

Evidence: `pytest -q` → 177 passed (see `pytest_raw.txt`); `ruff check` clean
(see `ruff_raw.txt`). Scenario → automated test(s) in `tests/`:

| Scenario | Status | Evidence |
|---|---|---|
| Save/load session (round-trip) | PASS | storage/session tests in suite; TableSession.from_dict validation tests |
| Wall calibration validation (bad corners rejected) | PASS | `tests/test_calibration_ux.py`, domain validation tests |
| Shot correction (edit time/type, confirm) | PASS | review-flow tests (`test_table_tennis.py` shot panel; wall review tests) |
| Exclusion (include/exclude candidate) | PASS | shot/bounce toggle tests (table + wall) |
| Cancel analysis (previous session preserved) | PASS | `test_analysis_is_cancellable` + table cancel tests |
| CSV export (with review flags) | PASS | `test_table_storage_is_separate_and_csv_keeps_review_flags`, storage export tests |
| JSON export/import | PASS | session round-trip tests |
| Annotated MP4 export | PASS (unit) | rendering/export tests in suite; full-length export exercised in `02_wall_tennis/pipeline_runs/` |
| Labeler resume + corrupt-save guard | PASS | `tests/test_labeler.py` (6 tests incl. resume) |
| Default model auto-select at startup | PASS | `tests/test_model_defaults.py` |
| Table sidebar history switching | PASS | `test_sidebar_history_switches_with_table_tab` |
| Live GUI pixel-clicks on canvas | PASS | `test_table_canvas_clicks_do_not_crash_on_table_session` |

NOT TESTED here (manual GUI only — listed in MISSING.md):
- End-to-end mouse calibration on a real machine with a human operator.
- ESP32/OLED physical behaviour (hardware cancelled; software protocol tests exist in suite).
