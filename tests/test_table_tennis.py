import csv
import hashlib
import json
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMessageBox

from tennis_tracking.analysis import AnalysisCancelled
from tennis_tracking.app import MainWindow
from tennis_tracking.detection import Candidate
from tennis_tracking.domain import Sample
from tennis_tracking.table_tennis import (
    RacketDetection,
    RacketTracker,
    TableBallDetector,
    TableBounce,
    TableCalibration,
    TableRFDETRDetector,
    TableSession,
    TableShot,
    TableStore,
    TemporalBallFilter,
    analyze_table,
    create_table_demo,
    detect_bounces,
    detect_shots,
    export_table_csv,
    verify_model_files,
)


@pytest.fixture
def table_calibration():
    return TableCalibration([[0.2, 0.2], [0.8, 0.2], [0.9, 0.9], [0.1, 0.9]])


@pytest.fixture(scope="module")
def table_demo(tmp_path_factory):
    return create_table_demo(tmp_path_factory.mktemp("table-demo"))


def test_table_perspective_roundtrip(table_calibration):
    for xy in ([0, 0], [1, 1], [0.4, 0.7], [0.1, 0.5]):
        image = table_calibration.project(xy, inverse=True)
        assert table_calibration.project(image) == pytest.approx(xy, abs=1e-6)


@pytest.mark.parametrize("corners", [[], [[0, 0], [1, 1], [1, 0], [0, 1]],
                                     [[0, 0], [0.001, 0], [0.001, 0.001], [0, 0.001]]])
def test_bad_table_geometry_rejected(corners):
    with pytest.raises(ValueError):
        TableCalibration(corners).validate()


def test_bounce_requires_observed_direction_reversal_on_table(table_calibration):
    samples = [Sample(0, [0.5, 0.4], confidence=0.7, observed=True),
               Sample(0.04, [0.52, 0.5], confidence=0.7, observed=True),
               Sample(0.08, [0.54, 0.4], confidence=0.7, observed=True)]
    bounces = detect_bounces(samples, table_calibration)
    assert len(bounces) == 1
    assert bounces[0].t == 0.04 and not bounces[0].reviewed
    assert bounces[0].table_xy == pytest.approx(table_calibration.project([0.52, 0.5]))
    samples[1].observed = False
    assert not detect_bounces(samples, table_calibration)
    samples[1].observed = True
    samples[1].ball = [0.52, 0.45]
    samples[2].ball = [0.54, 0.5]
    assert not detect_bounces(samples, table_calibration)
    samples[1].ball = [0.01, 0.5]
    assert not detect_bounces(samples, table_calibration)


def test_long_tracking_gap_cannot_become_a_bounce(table_calibration):
    samples = [Sample(t, xy, confidence=0.8, observed=True) for t, xy in
               [(0, [0.5, 0.4]), (0.3, [0.5, 0.5]), (0.6, [0.5, 0.4])]]
    assert not detect_bounces(samples, table_calibration)


@pytest.mark.parametrize("color,bgr", [("white", (250, 250, 250)), ("orange", (0, 140, 255))])
def test_table_detector_tracks_selected_ball_color_and_ignores_static_lines(color, bgr):
    detector = TableBallDetector(color)
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.line(image, (10, 200), (310, 200), (255, 255, 255), 2)
    for _ in range(12):
        detector.detect(image)
    moving = image.copy()
    cv2.circle(moving, (150, 100), 5, bgr, -1)
    balls = detector.detect(moving)
    assert len(balls) == 1
    assert balls[0].xy == pytest.approx([150 / 320, 100 / 240], abs=0.01)


def test_table_history_delete_keeps_video_and_does_not_recreate_record(qapp, tmp_path, table_demo, monkeypatch):
    window = MainWindow(tmp_path)
    tab = window.table_tennis
    tab.load_session(deepcopy(table_demo))
    tab.persist()
    assert tab.history.currentData() == table_demo.id
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.No)
    tab.delete_button.click()
    assert len(tab.store.list()) == 1
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.Yes)
    tab.delete_button.click()
    assert not tab.store.list()
    assert tab.session is None and tab.canvas.image.isNull()
    assert tab.events.rowCount() == 0
    assert not tab.delete_button.isEnabled()
    tab.persist()
    assert not tab.store.list()
    assert Path(table_demo.video_path).is_file()
    window.close()


def test_target_rate_uses_reviewed_included_bounces_only(table_calibration):
    session = TableSession("test.mp4", table_calibration, duration=10)
    for t, y, reviewed in [(0.4, 0.25, True), (0.8, 0.75, True), (1.2, 0.25, False),
                           (3.5, 0.2, False), (4.0, 0.3, False), (8, 0.2, False)]:
        xy = [0.5, y]
        session.bounces.append(TableBounce(t, table_calibration.project(xy, True), xy, reviewed=reviewed))
    s = session.summary()
    assert s["candidates"] == 6 and s["reviewed"] == 2
    assert s["hit_rate"] == 50
    assert s["rallies"] == 2 and s["longest"] == 3
    session.bounces[0].included = False
    assert session.summary()["hit_rate"] == 0
    session.bounces[1].reviewed = False
    assert session.summary()["hit_rate"] is None


def test_table_storage_is_separate_and_csv_keeps_review_flags(tmp_path, table_demo):
    store = TableStore(tmp_path / "table_tennis")
    store.save(table_demo)
    loaded = store.load(table_demo.id)
    assert loaded.to_dict() == table_demo.to_dict()
    assert len(store.list()) == 1
    loaded.bounces[0].included = False
    export_table_csv(loaded, tmp_path / "events.csv")
    with (tmp_path / "events.csv").open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 5 and rows[0]["included"] == "False"
    with pytest.raises(ValueError):
        TableSession.from_dict({"sport": "wall_tennis", "schema_version": 1})
    with pytest.raises(ValueError):
        store.load("../wall")


def test_pipeline_finds_synthetic_bounces_without_claiming_review(table_demo):
    original = table_demo.to_dict()
    result = analyze_table(table_demo)
    assert table_demo.to_dict() == original
    assert result.id != table_demo.id
    assert len(result.bounces) >= 4
    for expected in table_demo.bounces:
        assert any(abs(candidate.t - expected.t) < 0.06 for candidate in result.bounces)
    assert all(not b.reviewed for b in result.bounces)
    assert result.summary()["hit_rate"] is None
    with pytest.raises(AnalysisCancelled):
        analyze_table(table_demo, cancelled=lambda: True)
    assert table_demo.to_dict() == original


def test_table_tab_review_map_manual_add_and_wall_isolation(qapp, tmp_path, demo, table_demo):
    window = MainWindow(tmp_path)
    window.open_session(deepcopy(demo))
    wall_session = deepcopy(window.session.to_dict())
    tab = window.table_tennis
    window.tabs.setCurrentWidget(tab)
    tab.load_session(deepcopy(table_demo))
    window.show()
    qapp.processEvents()
    assert window.tabs.tabText(window.tabs.indexOf(tab)) == "Masa tenisi"
    assert tab.cards[0].value.text() == "5"
    # A point in the overview selects the same event and seeks to its frame.
    bounce = tab.session.bounces[0]
    point = tab.table_map.point(bounce.table_xy)
    QTest.mouseClick(tab.table_map, Qt.LeftButton, pos=QPoint(round(point.x()), round(point.y())))
    assert tab.canvas.selected_id == bounce.id
    assert tab.canvas.t == pytest.approx(bounce.t, abs=0.001)
    tab.toggle_selected()
    assert tab.session.summary()["candidates"] == 4
    tab.toggle_selected()
    tab.session.bounces[0].reviewed = False
    tab.kind.setCurrentIndex(tab.kind.findData("forehand"))
    tab.confirm_selected()
    assert tab.session.bounces[0].reviewed and tab.session.bounces[0].kind == "forehand"
    tab.change_target([0, 0, 1, 1])
    assert tab.session.summary()["hit_rate"] == 100
    tab.seek(100)
    tab.manual_mode()
    xy = tab.session.calibration.project([0.4, 0.3], True)
    tab.video_clicked(*xy)
    assert len(tab.session.bounces) == 6
    assert any(b.source == "manual" and b.reviewed for b in tab.session.bounces)
    assert window.session.to_dict() == wall_session
    assert tab.store.load(tab.session.id).summary()["candidates"] == 6
    assert all(row["id"] != tab.session.id for row in window.store.list())
    window.close()


def test_table_calibration_and_target_share_video_coordinates(qapp, tmp_path, table_demo):
    window = MainWindow(tmp_path)
    tab = window.table_tennis
    tab.load_session(deepcopy(table_demo))
    tab.calibrate()
    for corner in table_demo.calibration.corners:
        tab.video_clicked(*corner)
    assert len(tab.session.calibration.corners) == 4
    assert not tab.session.bounces  # Old results cannot survive a new calibration.
    assert tab.canvas.mode == "view"
    tab.change_target([0.1, 0.2, 0.6, 0.7])
    restored = tab.store.load(tab.session.id)
    assert restored.calibration.target == [0.1, 0.2, 0.6, 0.7]
    assert json.loads((tab.store.root / f"{tab.session.id}.json").read_text("utf-8"))["sport"] == "table_tennis"
    window.close()


def _candidate(xy, confidence=0.9):
    return Candidate(list(xy), 0.01, confidence)


def test_temporal_filter_rejects_static_ball():
    ball_filter = TemporalBallFilter(enabled=True, radius=0.004, min_frames=5)
    kept = [len(ball_filter.apply([_candidate([0.5, 0.5])])) for _ in range(7)]
    assert kept == [1, 1, 1, 1, 0, 0, 0]


def test_temporal_filter_keeps_moving_ball():
    ball_filter = TemporalBallFilter(enabled=True, radius=0.004, min_frames=5)
    kept = [
        len(ball_filter.apply([_candidate([0.1 + 0.05 * i, 0.5])])) for i in range(7)
    ]
    assert kept == [1] * 7


def test_temporal_filter_disabled_passes_static_ball():
    ball_filter = TemporalBallFilter(enabled=False)
    kept = [len(ball_filter.apply([_candidate([0.5, 0.5])])) for _ in range(7)]
    assert kept == [1] * 7


def test_temporal_filter_resets_after_gap():
    ball_filter = TemporalBallFilter(enabled=True, radius=0.004, min_frames=5)
    for _ in range(4):
        assert len(ball_filter.apply([_candidate([0.5, 0.5])])) == 1
    assert ball_filter.apply([]) == []
    assert len(ball_filter.apply([_candidate([0.5, 0.5])])) == 1


def _write_dummy_model(tmp_path, sha256_value=None):
    weights = tmp_path / "table-nano.pth"
    weights.write_bytes(b"dummy-weights")
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    meta = {
        "architecture": "RFDETRNano",
        "resolution": 640,
        "class_ids": {"ball": 0, "racket": 1},
        "sha256": sha256_value if sha256_value is not None else digest,
    }
    (tmp_path / "table-nano.json").write_text(json.dumps(meta), encoding="utf-8")
    return weights, meta


def test_verify_model_files_ok(tmp_path):
    weights, meta = _write_dummy_model(tmp_path)
    verified = verify_model_files(weights)
    assert verified["resolution"] == 640
    assert verified["ball_id"] == 0 and verified["racket_id"] == 1
    assert verified["sha256"] == meta["sha256"]


def test_verify_model_files_rejects_wrong_sha(tmp_path):
    weights, _meta = _write_dummy_model(tmp_path, sha256_value="0" * 64)
    with pytest.raises(ValueError, match="SHA256"):
        verify_model_files(weights)


def test_verify_model_files_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        verify_model_files(tmp_path / "yok.pth")
    weights, _meta = _write_dummy_model(tmp_path)
    weights.with_suffix(".json").unlink()
    with pytest.raises(FileNotFoundError):
        TableRFDETRDetector(weights)


def test_analyze_falls_back_to_color_when_model_missing(tmp_path, table_demo):
    session = deepcopy(table_demo)
    session.synthetic = False
    session.detector_model_path = str(tmp_path / "missing.pth")
    result = analyze_table(session)
    assert result.detector_kind == "color"
    assert result.detector_model_name == "missing.pth"
    assert result.detector_model_resolution == 0
    assert any("renk tabanlı yedek" in w for w in result.warnings)
    assert len(result.bounces) >= 4
    assert table_demo.detector_kind == ""


def test_session_detector_settings_roundtrip_and_validation(table_calibration):
    session = TableSession("x.mp4", table_calibration, duration=10)
    assert session.detector_confidence == 0.3 and session.temporal_filter is True
    restored = TableSession.from_dict(session.to_dict())
    assert restored.detector_confidence == 0.3 and restored.temporal_filter is True
    assert restored.detector_model_resolution == 0
    bad = session.to_dict()
    bad["detector_confidence"] = 2.0
    with pytest.raises(ValueError):
        TableSession.from_dict(bad)
    bad_sha = session.to_dict()
    bad_sha["detector_model_sha256"] = "xyz"
    with pytest.raises(ValueError):
        TableSession.from_dict(bad_sha)


def test_table_tab_shows_detector_info(qapp, tmp_path, table_demo):
    window = MainWindow(tmp_path)
    tab = window.table_tennis
    assert tab.detector_info.text()
    tab.load_session(deepcopy(table_demo))
    assert tab.detector_info.text()
    window.close()


def _shot_frames(points, rackets=None, conf=0.9):
    return [
        {"t": t, "ball": list(xy), "conf": conf, "rackets": rackets or []}
        for t, xy in points
    ]


def test_detect_shot_at_reversal_near_racket(table_calibration):
    frames = _shot_frames(
        [(0, (0.2, 0.5)), (0.05, (0.3, 0.5)), (0.1, (0.22, 0.5)), (0.15, (0.3, 0.5))],
        rackets=[[0.26, 0.44, 0.34, 0.56]],
    )
    shots, _stats = detect_shots(frames, table_calibration)
    assert len(shots) == 1
    assert shots[0].t == pytest.approx(0.05)
    assert shots[0].kind == "unknown" and not shots[0].reviewed
    assert shots[0].racket_box == [0.26, 0.44, 0.34, 0.56]


def test_detect_shot_rejected_when_racket_far(table_calibration):
    frames = _shot_frames(
        [(0, (0.2, 0.5)), (0.05, (0.3, 0.5)), (0.1, (0.22, 0.5)), (0.15, (0.3, 0.5))],
        rackets=[[0.8, 0.44, 0.88, 0.56]],
    )
    shots, stats = detect_shots(frames, table_calibration)
    assert shots == []
    assert stats["rejected_no_racket"] >= 1


def test_detect_shot_rejected_when_racket_absent(table_calibration):
    frames = _shot_frames(
        [(0, (0.2, 0.5)), (0.05, (0.3, 0.5)), (0.1, (0.22, 0.5)), (0.15, (0.3, 0.5))],
    )
    shots, stats = detect_shots(frames, table_calibration)
    assert shots == []
    assert stats["rejected_no_racket"] >= 1


def test_table_bounce_is_not_a_shot(table_calibration):
    point = table_calibration.project([0.5, 0.5], inverse=True)
    frames = _shot_frames(
        [
            (0, (point[0], point[1] - 0.06)),
            (0.05, tuple(point)),
            (0.1, (point[0], point[1] - 0.09)),
        ],
        rackets=[[point[0] - 0.04, point[1] - 0.05, point[0] + 0.04, point[1] + 0.05]],
    )
    shots, stats = detect_shots(frames, table_calibration)
    assert shots == []
    assert stats["bounce_like_excluded"] == 1


def test_detect_shots_merges_close_candidates(table_calibration):
    points = [
        (0, (0.2, 0.5)), (0.05, (0.3, 0.5)), (0.1, (0.22, 0.5)),
        (0.15, (0.32, 0.5)), (0.2, (0.24, 0.5)),
    ]
    confs = [0.9, 0.6, 0.95, 0.7, 0.9]
    frames = [
        {"t": t, "ball": list(xy), "conf": conf, "rackets": [[0.18, 0.44, 0.38, 0.56]]}
        for (t, xy), conf in zip(points, confs)
    ]
    shots, _stats = detect_shots(frames, table_calibration)
    assert len(shots) == 1
    assert shots[0].t == pytest.approx(0.1)


def test_racket_tracker_ignores_transient_detections():
    tracker = RacketTracker()
    det = RacketDetection([0.3, 0.4, 0.4, 0.5], 0.9)
    assert tracker.update(0.0, [det]) == []
    assert len(tracker.update(0.016, [det])) == 1
    far = RacketDetection([0.8, 0.4, 0.9, 0.5], 0.9)
    assert tracker.update(0.032, [far]) == []


def test_session_shots_roundtrip_and_legacy_defaults(table_calibration):
    session = TableSession("x.mp4", table_calibration, duration=10)
    session.shots.append(
        TableShot(1.5, [0.5, 0.5], [0.45, 0.45, 0.55, 0.55], 0.8, kind="forehand")
    )
    restored = TableSession.from_dict(session.to_dict())
    assert restored.shots[0].kind == "forehand"
    assert restored.racket_confidence == 0.3
    legacy = session.to_dict()
    for key in ("shots", "racket_confidence", "racket_detections"):
        legacy.pop(key)
    restored_legacy = TableSession.from_dict(legacy)
    assert restored_legacy.shots == [] and restored_legacy.racket_detections == []


def test_table_tab_shot_panel_present(qapp, tmp_path, table_demo):
    window = MainWindow(tmp_path)
    tab = window.table_tennis
    tab.load_session(deepcopy(table_demo))
    assert tab.shot_events.columnCount() == 4
    assert tab.shot_events.rowCount() == 0
    window.close()


def test_table_canvas_clicks_do_not_crash_on_table_session(qapp, tmp_path, table_demo):
    from tennis_tracking.table_tennis_ui import TableCanvas

    window = MainWindow(tmp_path)
    tab = window.table_tennis
    tab.load_session(deepcopy(table_demo))
    window.show()
    qapp.processEvents()

    canvas = tab.canvas
    assert isinstance(canvas, TableCanvas)
    rect = canvas.image_rect()
    center = QPoint(round(rect.center().x()), round(rect.center().y()))
    # view mode: press + move must not raise (wall attribute regression)
    QTest.mousePress(canvas, Qt.LeftButton, pos=center)
    QTest.mouseRelease(canvas, Qt.LeftButton, pos=center)
    QTest.mouseMove(canvas, pos=center)

    # calibrate mode: four clicks place corners through the real handler
    tab.calibrate()
    qapp.processEvents()
    fracs = [(0.3, 0.35), (0.7, 0.35), (0.72, 0.65), (0.28, 0.65)]
    for fx, fy in fracs:
        QTest.mouseClick(
            canvas,
            Qt.LeftButton,
            pos=QPoint(round(rect.x() + fx * rect.width()), round(rect.y() + fy * rect.height())),
        )
        qapp.processEvents()
    assert len(tab.session.calibration.corners) == 4
    assert canvas.mode == "view"

    # corner drag in view mode moves the table corner, not a wall attribute
    corner = tab.session.calibration.corners[0]
    spot = QPoint(
        round(rect.x() + corner[0] * rect.width()),
        round(rect.y() + corner[1] * rect.height()),
    )
    QTest.mousePress(canvas, Qt.LeftButton, pos=spot)
    QTest.mouseRelease(canvas, Qt.LeftButton, pos=spot)
    window.close()


def test_sidebar_history_switches_with_table_tab(qapp, tmp_path, demo, table_demo, monkeypatch):
    window = MainWindow(tmp_path)
    window.open_session(deepcopy(demo))
    window.persist()
    tab = window.table_tennis
    tab.load_session(deepcopy(table_demo))
    tab.persist()

    def texts():
        return [window.history.item(i).text() for i in range(window.history.count())]

    assert window.history_label.text() == "ANTRENMAN GEÇMİŞİ"
    assert any(demo.name in text for text in texts())
    window.tabs.setCurrentWidget(tab)
    assert window.history_label.text() == "MASA TENİSİ GEÇMİŞİ"
    assert any(table_demo.name in text for text in texts())

    item = next(
        window.history.item(i)
        for i in range(window.history.count())
        if window.history.item(i).data(Qt.UserRole) == table_demo.id
    )
    window.load_history(item)
    assert tab.session.id == table_demo.id

    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.Yes)
    window.history.setCurrentItem(item)
    window.delete_history()
    assert tab.store.list() == []
    assert window.history.count() == 0

    window.tabs.setCurrentWidget(window.tabs.widget(0))
    assert window.history_label.text() == "ANTRENMAN GEÇMİŞİ"
    assert any(demo.name in text for text in texts())
    window.close()
