"""Colab table-tennis training script: dataset validation (no GPU run here)."""

import json

import pytest

from scripts.train_table_colab import validate_dataset


def make_dataset(root, classes=("ball", "racket")):
    for split in ("train", "valid"):
        folder = root / split
        (folder / "images").mkdir(parents=True)
        cats = [{"id": i, "name": name} for i, name in enumerate(classes)]
        images = [{"id": 1, "file_name": f"{split}s_0000001.jpg", "width": 100, "height": 100}]
        annotations = [
            {"id": 1, "image_id": 1, "category_id": c, "bbox": [1, 1, 5, 5], "area": 25, "iscrowd": 0}
            for c in range(len(classes))
        ]
        (folder / "images" / images[0]["file_name"]).write_bytes(b"x")
        (folder / "_annotations.coco.json").write_text(
            json.dumps({"categories": cats, "images": images, "annotations": annotations}), "utf-8"
        )


def test_validate_dataset_ok(tmp_path):
    make_dataset(tmp_path)
    counts = validate_dataset(tmp_path, ["ball", "racket"])
    assert counts["train"]["images"] == 1


def test_validate_dataset_ball_only_when_classes_ball(tmp_path):
    make_dataset(tmp_path, classes=("ball",))
    counts = validate_dataset(tmp_path, ["ball"])
    assert counts["train"]["annotations"] == 1


def test_validate_dataset_requires_racket_class_for_default(tmp_path):
    make_dataset(tmp_path, classes=("ball",))
    with pytest.raises(SystemExit):
        validate_dataset(tmp_path, ["ball", "racket"])


def test_validate_dataset_rejects_session_leakage(tmp_path):
    make_dataset(tmp_path)
    # same recording key in both splits
    for split in ("train", "valid"):
        doc = json.loads((tmp_path / split / "_annotations.coco.json").read_text("utf-8"))
        doc["images"][0]["file_name"] = "same_0000001.jpg"
        (tmp_path / split / "images" / "same_0000001.jpg").write_bytes(b"x")
        (tmp_path / split / "_annotations.coco.json").write_text(json.dumps(doc), "utf-8")
    with pytest.raises(SystemExit, match="iki bolumde"):
        validate_dataset(tmp_path, ["ball", "racket"])
