"""Convert OpenTTGames markup to COCO ball boxes + event ground truth.

VERIFIED INPUT FORMAT (checked against real dataset files, not docs):

  <annotations-dir>/ball_markup.json
      {"<frame-number>": {"x": int, "y": int}, ...}      pixels, full-HD frame
      {"x": -1, "y": -1}                                 ball absent
      only frames around events are annotated; a "visibility" key is NOT
      present in the base archive but is tolerated if present
  <annotations-dir>/events_markup.json
      {"<frame-number>": "bounce" | "net" | "empty_event", ...}
      "empty_event" is a hard negative and is NOT emitted as ground truth
  <annotations-dir>/segmentation_masks/*.png             not used here

OpenTTGames has NO racket annotations (checked events + ball + names).
COCO output therefore contains class 0 "ball" only; class 1 "racket" is
listed for compatibility but is left for your own labelling
(scripts: `python -m tennis_tracking.labeler`). Racket-contact events in
table mode can run without a racket model (pose wrist + ball turn).

Ball markup gives a POINT, not a box. Boxes are a fixed square
(`--box-size`, default 32 px, centred on the point, clipped to the frame);
this convention is recorded in the output manifest. Frame numbering base
(0 vs 1) cannot be proven without the source video; `--frame-offset`
(default 0) shifts it and `--fps` (default 120) sets time = frame/fps.

Usage:
    python scripts/convert_openttgames.py \
        --annotations <dir-with-ball_markup.json> --session-id game_1 \
        --output datasets/table_openttgames --video game_1.mp4

Without --video, images are not extracted; COCO image entries then point
at images/<name>.jpg that you must produce yourself (e.g. with
scripts/extract_frames.py); the event file is still written. Nothing is
downloaded. No accuracy is claimed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

CATEGORIES = [
    {"id": 0, "name": "ball", "supercategory": "object"},
    {"id": 1, "name": "racket", "supercategory": "object"},
]

EVENT_TYPES = ("bounce", "net")  # emitted; "empty_event" is a negative, not GT
NEGATIVE_EVENT = "empty_event"

# session ids become directory names; keep them simple and safe
SESSION_ID = re.compile(r"^[A-Za-z0-9_.-]+$")


def _load_json(path: Path):
    if not path.is_file():
        raise SystemExit(f"Zorunlu dosya yok: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"JSON okunamadi: {path}: {exc}") from exc


def _frame_key(key: str) -> int:
    try:
        return int(str(key).strip())
    except ValueError as exc:
        raise SystemExit(f"Kare numarasi sayi degil: {key!r}") from exc


def ball_boxes(ball_markup: dict, width: int, height: int, box_size: int, frame_offset: int):
    """Frame -> square COCO ball box; absent balls skipped."""
    for key, value in ball_markup.items():
        frame = _frame_key(key) + frame_offset
        if not isinstance(value, dict) or "x" not in value or "y" not in value:
            raise SystemExit(f"Ball markup bozuk: kare {key}: {value!r}")
        x, y = value["x"], value["y"]
        if x is None or y is None or x == -1 and y == -1 or x < 0 or y < 0:
            continue  # ball absent (-1,-1) or unknown
        if value.get("visibility") == 0:  # tolerated variant; 0 = not visible
            continue
        half = box_size / 2
        x0 = max(0.0, float(x) - half)
        y0 = max(0.0, float(y) - half)
        x1 = min(float(width), float(x) + half)
        y1 = min(float(height), float(y) + half)
        if x1 - x0 < 1 or y1 - y0 < 1:
            continue
        yield frame, [x0, y0, x1 - x0, y1 - y0]


def event_gt(events_markup: dict, session_id: str, fps: float, frame_offset: int):
    """Ground-truth events; hard negatives counted but not emitted."""
    events = []
    negatives = 0
    for key, label in events_markup.items():
        frame = _frame_key(key) + frame_offset
        label = str(label).strip().lower()
        if label == NEGATIVE_EVENT:
            negatives += 1
            continue
        if label not in EVENT_TYPES:
            # extended forks add stroke/rally labels; keep them verbatim
            events.append(
                {
                    "session": session_id,
                    "frame": frame,
                    "time_s": round(frame / fps, 6),
                    "type": label,
                    "source": "openttgames",
                    "extended_label": True,
                }
            )
            continue
        events.append(
            {
                "session": session_id,
                "frame": frame,
                "time_s": round(frame / fps, 6),
                "type": label,
                "source": "openttgames",
            }
        )
    events.sort(key=lambda e: (e["frame"], e["type"]))
    return events, negatives


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--annotations", required=True, help="Klasor: ball_markup.json + events_markup.json")
    parser.add_argument("--session-id", required=True, help="Oturum adı (train/val/test ayrımında birim)")
    parser.add_argument("--output", required=True, help="Cikti kok klasoru")
    parser.add_argument("--video", help="Opsiyonel kaynak video: isaretli kareler images/ altina cikarilir")
    parser.add_argument("--images-dir", help="Opsiyonel hazir kare klasoru (ornegin TTNet images/<session>); kopyalanir")
    parser.add_argument("--fps", type=float, default=120.0, help="Video kare hizi (OpenTTGames: 120)")
    parser.add_argument("--frame-offset", type=int, default=0, help="Kare numarasi taban duzeltmesi")
    parser.add_argument("--box-size", type=int, default=32, help="Top noktasi -> kare kutu kenari (px)")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    args = parser.parse_args()

    if not SESSION_ID.match(args.session_id):
        raise SystemExit(f"Gecersiz session-id: {args.session_id!r}")
    if args.fps <= 0:
        raise SystemExit("fps pozitif olmali.")
    if args.box_size < 2:
        raise SystemExit("box-size >= 2 olmali.")

    ann = Path(args.annotations)
    ball_path = ann / "ball_markup.json"
    events_path = ann / "events_markup.json"
    ball_markup = _load_json(ball_path)
    events_markup = _load_json(events_path)
    if not isinstance(ball_markup, dict) or not isinstance(events_markup, dict):
        raise SystemExit("ball_markup.json ve events_markup.json sayi->deger sozlukleri olmali.")

    out = Path(args.output) / args.session_id
    images_dir = out / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    width, height = args.width, args.height
    extracted: set[int] = set()
    source_images = Path(args.images_dir) if args.images_dir else None
    if args.video:
        from tennis_tracking.video import frames, probe

        info = probe(args.video)
        width, height = info.width, info.height
        wanted = {f for f, _ in ball_boxes(ball_markup, width, height, args.box_size, args.frame_offset)}
        wanted |= {_frame_key(k) + args.frame_offset for k in events_markup}
        import cv2

        for index, _t, image in frames(args.video):
            frame_no = index + args.frame_offset
            if frame_no not in wanted:
                continue
            ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise RuntimeError(f"Kare kaydedilemedi: {frame_no}")
            encoded.tofile(images_dir / image_name(args.session_id, frame_no))
            extracted.add(frame_no)

    # COCO ball boxes; image presence checked, missing images reported honestly
    images: list[dict] = []
    annotations: list[dict] = []
    skipped_missing_image = 0
    seen_images: set[str] = set()
    for frame, bbox in ball_boxes(ball_markup, width, height, args.box_size, args.frame_offset):
        name = image_name(args.session_id, frame)
        image_path = images_dir / name
        if args.video:
            present = frame in extracted
        elif source_images is not None:
            present = (source_images / name).is_file() or (source_images / f"img_{frame + 1:06d}.jpg").is_file()
        else:
            present = image_path.is_file()
        if not present:
            skipped_missing_image += 1
            continue
        if source_images is not None and not args.video:
            src = source_images / name
            if not src.is_file():
                src = source_images / f"img_{frame + 1:06d}.jpg"
            if src.resolve() != image_path.resolve():
                shutil.copy2(src, image_path)
        if name not in seen_images:
            images.append(
                {
                    "id": len(images) + 1,
                    "file_name": name,
                    "width": width,
                    "height": height,
                }
            )
            seen_images.add(name)
        image_id = next(img["id"] for img in images if img["file_name"] == name)
        annotations.append(
            {
                "id": len(annotations) + 1,
                "image_id": image_id,
                "category_id": 0,
                "bbox": [round(v, 3) for v in bbox],
                "area": round(bbox[2] * bbox[3], 3),
                "iscrowd": 0,
            }
        )

    coco = {
        "info": {
            "description": f"OpenTTGames -> COCO ball; session={args.session_id}; "
            f"box={args.box_size}px square on point; frame_offset={args.frame_offset}",
            "source": str(ann),
        },
        "licenses": [],
        "categories": CATEGORIES,
        "images": images,
        "annotations": annotations,
    }
    (out / "_annotations.coco.json").write_text(
        json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    events, negatives = event_gt(events_markup, args.session_id, args.fps, args.frame_offset)
    event_doc = {
        "schema": "table_events_v1",
        "session": args.session_id,
        "fps": args.fps,
        "frame_offset": args.frame_offset,
        "types": list(EVENT_TYPES),
        "events": events,
        "negatives_count": negatives,
        "source": "openttgames",
    }
    (out / "events.json").write_text(json.dumps(event_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    def sha256(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    manifest = {
        "session": args.session_id,
        "source_annotations": str(ann),
        "source_sha256": {
            "ball_markup.json": sha256(ball_path),
            "events_markup.json": sha256(events_path),
        },
        "fps": args.fps,
        "frame_offset": args.frame_offset,
        "box_size_px": args.box_size,
        "width": width,
        "height": height,
        "images_extracted": len(extracted),
        "images_used": len(images),
        "ball_annotations": len(annotations),
        "events": len(events),
        "hard_negatives": negatives,
        "skipped_missing_image": skipped_missing_image,
        "racket_annotations_from_source": 0,
        "notes": [
            "Ball markup is a point; box = fixed square (box_size) centred on it, clipped.",
            "No racket annotations in OpenTTGames; racket boxes come from your own videos.",
            "empty_event hard negatives counted, not emitted as events.",
            "Frame numbering base not verifiable without source video; frame_offset applied.",
        ],
    }
    (out / "conversion.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Oturum: {args.session_id}")
    print(f"  kare: {len(images)} kullanildi, {skipped_missing_image} atildi (goruntu yok)")
    print(f"  top kutusu: {len(annotations)}   olay: {len(events)}   hard-negative: {negatives}")
    print(f"  -> {out / '_annotations.coco.json'}")
    print(f"  -> {out / 'events.json'}")
    print(f"  -> {out / 'conversion.json'}")
    if not args.video and not images:
        print("  NOT: goruntu bulunamadi; COCO goruntuleri images/ altina kendin ekle ya da --video ver.")
    return 0


def image_name(session_id: str, frame: int) -> str:
    return f"{session_id}_{frame:07d}.jpg"


if __name__ == "__main__":
    raise SystemExit(main())
