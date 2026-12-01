"""ModeProfile switching; old sessions open as wall tennis."""

from copy import deepcopy

from tennis_tracking.app import MainWindow
from tennis_tracking.domain import Calibration, Session
from tennis_tracking.modes import (
    DEFAULT_MODE,
    TABLE_TENNIS,
    TABLE_TENNIS_PROFILE,
    WALL_TENNIS,
    WALL_TENNIS_PROFILE,
    get_profile,
    mode_ids,
)
from tennis_tracking.storage import SessionStore

VALID_WALL = [[0.1, 0.1], [0.6, 0.1], [0.6, 0.6], [0.1, 0.6]]


def test_wall_profile_reproduces_current_behaviour():
    p = WALL_TENNIS_PROFILE
    assert p.id == WALL_TENNIS
    assert p.num_poses == 1
    assert p.model_default == "models/wall-nano.pth"
    assert p.shot_kinds == ("unknown", "forehand", "backhand")
    assert "hit_rate" in p.metrics and "approach_kmh" in p.metrics
    assert p.player_sides == ()


def test_table_profile_shape_and_net_relative_sides():
    p = TABLE_TENNIS_PROFILE
    assert p.id == TABLE_TENNIS
    assert p.num_poses == 2
    assert p.player_sides == ("A", "B")  # relative to net line, not left/right
    assert p.model_default == "models/table-nano.pth"  # not bundled
    assert set(p.event_types) == {"table_bounce", "racket_contact", "net_contact", "rally_start", "rally_end"}
    assert "table_bounce_heatmap_a" in p.metrics and "rally_lengths" in p.metrics
    assert p.extra["table_length_m"] == 2.74 and p.extra["table_width_m"] == 1.525
    assert p.calibration_steps[:4] == ("table_tl", "table_tr", "table_br", "table_bl")
    assert p.calibration_steps[4:] == ("net_a", "net_b")


def test_profile_switching():
    assert get_profile(WALL_TENNIS).id == WALL_TENNIS
    assert get_profile(TABLE_TENNIS).id == TABLE_TENNIS
    assert get_profile(None) is WALL_TENNIS_PROFILE
    assert get_profile("") is WALL_TENNIS_PROFILE
    assert get_profile("does-not-exist") is WALL_TENNIS_PROFILE  # unknown -> wall, old sessions open
    assert set(mode_ids()) == {WALL_TENNIS, TABLE_TENNIS}
    assert DEFAULT_MODE == WALL_TENNIS


def test_session_mode_default_and_roundtrip(tmp_path):
    s = Session("v.mp4", Calibration(wall=VALID_WALL))
    assert s.mode == WALL_TENNIS
    assert s.profile().id == WALL_TENNIS
    d = s.to_dict()
    assert d["mode"] == WALL_TENNIS
    assert d["schema_version"] == 1
    # legacy session WITHOUT mode field still loads
    legacy = s.to_dict()
    del legacy["mode"]
    loaded = Session.from_dict(legacy)
    assert loaded.mode == WALL_TENNIS
    # table mode roundtrip + store
    t = Session("v.mp4", Calibration(wall=VALID_WALL), mode=TABLE_TENNIS)
    store = SessionStore(tmp_path)
    store.save(t)
    assert store.load(t.id).mode == TABLE_TENNIS
    assert store.load(t.id).profile().id == TABLE_TENNIS


def test_ui_mode_selector_defaults_wall_and_builds_table(qapp, tmp_path, demo):
    window = MainWindow(tmp_path)
    assert window.mode.count() == 2
    assert window.mode.currentData() == WALL_TENNIS
    window.open_session(deepcopy(demo))
    assert window.mode.currentData() == WALL_TENNIS
    window.canvas.points = list(demo.calibration.wall)
    assert window.build_analysis_session().mode == WALL_TENNIS
    idx = window.mode.findData(TABLE_TENNIS)
    window.mode.setCurrentIndex(idx)
    assert window.build_analysis_session().mode == TABLE_TENNIS
    window.close()


def test_open_session_restores_mode(qapp, tmp_path, demo):
    window = MainWindow(tmp_path)
    table = deepcopy(demo)
    table.mode = TABLE_TENNIS
    window.open_session(table)
    assert window.mode.currentData() == TABLE_TENNIS
    window.close()
