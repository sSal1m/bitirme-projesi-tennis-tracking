import csv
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
from tennis_tracking.domain import Sample
from tennis_tracking.table_tennis import (
    TableBallDetector,
    TableBounce,
    TableCalibration,
    TableSession,
    TableStore,
    analyze_table,
    create_table_demo,
    detect_bounces,
    export_table_csv,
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
