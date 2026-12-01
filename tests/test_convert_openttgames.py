"""OpenTTGames converter: verified real format -> COCO ball + event GT."""

import json
import sys

import pytest

from scripts.convert_openttgames import ball_boxes, event_gt, main


def test_ball_boxes_point_to_square_and_skip_absent():
    markup = {"10": {"x": 100, "y": 100}, "11": {"x": -1, "y": -1}, "12": {"x": 5, "y": 5}}
    out = {f: b for f, b in ball_boxes(markup, 1920, 1080, 32, 0)}
    assert out[10] == [84.0, 84.0, 32.0, 32.0]
    assert 11 not in out  # absent (-1,-1)
    assert out[12][0] == 0.0 and out[12][1] == 0.0  # clipped to frame
    assert out[12][2] <= 32


def test_ball_boxes_rejects_malformed():
    with pytest.raises(SystemExit):
        list(ball_boxes({"x": {"x": 1}}, 100, 100, 32, 0))
    with pytest.raises(SystemExit):
        list(ball_boxes({"kare": {"x": 1, "y": 1}}, 100, 100, 32, 0))


def test_event_gt_filters_hard_negatives_and_maps_time():
    events = {"190": "bounce", "219": "net", "999": "empty_event"}
    out, negatives = event_gt(events, "game_1", 120.0, 0)
    types = sorted(e["type"] for e in out)
    assert types == ["bounce", "net"]
    assert negatives == 1
    assert out[0]["time_s"] == round(190 / 120, 6)
    assert all(e["session"] == "game_1" for e in out)


def test_event_gt_passes_through_extended_labels():
    out, _ = event_gt({"58": "left_forehand_lob right_leaning both_feet_planted"}, "s", 120, 0)
    assert out[0]["type"].startswith("left_forehand_lob")
    assert out[0].get("extended_label") is True


def test_main_writes_coco_events_and_manifest(tmp_path, monkeypatch):
    ann = tmp_path / "ann"
    ann.mkdir()
    (ann / "ball_markup.json").write_text(json.dumps({"186": {"x": 160, "y": 120}, "187": {"x": -1, "y": -1}}), "utf-8")
    (ann / "events_markup.json").write_text(json.dumps({"186": "bounce", "200": "net", "201": "empty_event"}), "utf-8")
    images = tmp_path / "imgs"
    images.mkdir()
    (images / "s_0000186.jpg").write_bytes(b"\xff\xd8\xff\xd9")  # converter does not re-read pixels
    out = tmp_path / "out"
    monkeypatch.setattr(
        sys, "argv",
        ["convert_openttgames.py", "--annotations", str(ann), "--session-id", "s",
         "--output", str(out), "--images-dir", str(images), "--width", "1920", "--height", "1080"],
    )
    assert main() == 0
    session = out / "s"
    coco = json.loads((session / "_annotations.coco.json").read_text("utf-8"))
    assert len(coco["annotations"]) == 1
    assert coco["annotations"][0]["category_id"] == 0  # ball
    assert not any(a["category_id"] == 1 for a in coco["annotations"])  # no racket from OpenTTGames
    assert {c["name"] for c in coco["categories"]} == {"ball", "racket"}
    events = json.loads((session / "events.json").read_text("utf-8"))
    assert events["schema"] == "table_events_v1"
    assert sorted(e["type"] for e in events["events"]) == ["bounce", "net"]
    assert events["negatives_count"] == 1
    manifest = json.loads((session / "conversion.json").read_text("utf-8"))
    assert manifest["racket_annotations_from_source"] == 0
    assert manifest["ball_annotations"] == 1
    assert manifest["fps"] == 120.0
    assert (session / "images" / "s_0000186.jpg").is_file()


def test_main_rejects_missing_markup(tmp_path, monkeypatch):
    ann = tmp_path / "ann"
    ann.mkdir()
    monkeypatch.setattr(
        sys, "argv",
        ["x", "--annotations", str(ann), "--session-id", "s", "--output", str(tmp_path / "o")],
    )
    with pytest.raises(SystemExit):
        main()
