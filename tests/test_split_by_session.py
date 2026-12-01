"""Split by session, never random frames; sources separate; test = own."""

import json
import sys

from scripts.split_by_session import assign_splits, main, session_source


def make_session(root, name, *, source=None, frames=2):
    folder = root / name
    (folder / "images").mkdir(parents=True)
    images, annotations = [], []
    for i in range(frames):
        fname = f"{name}_{i:07d}.jpg"
        (folder / "images" / fname).write_bytes(b"x")
        images.append({"id": i + 1, "file_name": fname, "width": 100, "height": 100})
        annotations.append({"id": i + 1, "image_id": i + 1, "category_id": 0, "bbox": [1, 1, 5, 5], "area": 25, "iscrowd": 0})
    doc = {
        "categories": [{"id": 0, "name": "ball"}, {"id": 1, "name": "racket"}],
        "images": images,
        "annotations": annotations,
    }
    (folder / "_annotations.coco.json").write_text(json.dumps(doc), "utf-8")
    if source == "openttgames":
        (folder / "conversion.json").write_text(json.dumps({"source": "openttgames", "note": "openttgames"}), "utf-8")
        (folder / "events.json").write_text(json.dumps({"schema": "table_events_v1", "source": "openttgames", "events": []}), "utf-8")
    return folder


def test_assign_splits_shuffles_sessions_never_frames():
    a = assign_splits(["a", "b", "c", "d"], {"train": 0.5, "valid": 0.25, "test": 0.25}, seed=0)
    assert sorted(a) == ["a", "b", "c", "d"]
    assert sorted(a.values()).count("train") == 2
    # same seed reproducible
    assert a == assign_splits(["a", "b", "c", "d"], {"train": 0.5, "valid": 0.25, "test": 0.25}, seed=0)


def test_session_source_detection(tmp_path):
    own = make_session(tmp_path, "my_rally")
    pub = make_session(tmp_path, "game_1", source="openttgames")
    assert session_source(own) == "own"
    assert session_source(pub) == "openttgames"


def test_split_no_leakage_and_sources_separate(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    make_session(data, "my_a", frames=3)
    make_session(data, "my_b", frames=3)
    make_session(data, "game_1", source="openttgames", frames=3)
    out = tmp_path / "out"
    monkeypatch.setattr(
        sys, "argv",
        ["split_by_session.py", "--dataset", str(data), "--output", str(out),
         "--split", "train=0.5,valid=0.0,test=0.5", "--separate-by-source", "--test-source", "any"],
    )
    assert main() == 0
    # own group separate from openttgames group
    assert (out / "own").is_dir() and (out / "openttgames").is_dir()
    # no frame appears in two splits within a group
    for group in ("own", "openttgames"):
        seen = {}
        for split in ("train", "valid", "test"):
            doc = json.loads((out / group / split / "_annotations.coco.json").read_text("utf-8"))
            for img in doc["images"]:
                key = img["file_name"]
                assert key not in seen or seen[key] == split, (group, key)
                seen[key] = split


def test_default_test_source_is_own(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    make_session(data, "my_a", frames=2)
    make_session(data, "game_1", source="openttgames", frames=2)
    out = tmp_path / "out"
    monkeypatch.setattr(
        sys, "argv",
        ["split_by_session.py", "--dataset", str(data), "--output", str(out),
         "--split", "train=0.0,valid=0.0,test=1.0"],
    )
    assert main() == 0
    test_doc = json.loads((out / "test" / "_annotations.coco.json").read_text("utf-8"))
    names = {img["file_name"] for img in test_doc["images"]}
    assert names and all(n.startswith("my_") for n in names)  # final test = own videos only
    assert not any(n.startswith("game_") for n in names)
