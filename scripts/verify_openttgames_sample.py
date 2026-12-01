"""Save N sample frames with the OpenTTGames ball box drawn, to verify offset + box size.

Use once the source video (e.g. test_1.mp4) is on disk. No accuracy is
claimed; this is a visual check that frame numbering base (--frame-offset),
pixel coordinates and --box-size line up. Output PNGs are for inspection.

    python scripts/verify_openttgames_sample.py \
        --video test_1.mp4 --annotations <dir-with-ball_markup.json> \
        --output data/opentt_check --count 10 --box-size 32 --frame-offset 0

Draws: ball box (green), ball centre (red), frame number, event label if any.
Frames are chosen that have a visible ball, spread across the annotated range.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


def load_ball(path: Path) -> dict:
    doc = json.loads((path / "ball_markup.json").read_text(encoding="utf-8"))
    out = {}
    for key, value in doc.items():
        if value.get("x", -1) == -1 and value.get("y", -1) == -1:
            continue
        if value.get("x", 0) < 0 or value.get("y", 0) < 0:
            continue
        out[int(key)] = (int(value["x"]), int(value["y"]))
    return out


def load_events(path: Path) -> dict:
    p = path / "events_markup.json"
    if not p.is_file():
        return {}
    return {int(k): v for k, v in json.loads(p.read_text(encoding="utf-8")).items()}


def choose(frames_with_ball: list[int], count: int) -> list[int]:
    if len(frames_with_ball) <= count:
        return sorted(frames_with_ball)
    ordered = sorted(frames_with_ball)
    step = (len(ordered) - 1) / (count - 1) if count > 1 else 0
    return sorted({ordered[round(i * step)] for i in range(count)})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--box-size", type=int, default=32)
    parser.add_argument("--frame-offset", type=int, default=0)
    args = parser.parse_args()

    ann = Path(args.annotations)
    ball = load_ball(ann)
    events = load_events(ann)
    if not ball:
        raise SystemExit("Isaretli top karesi bulunamadi (ball_markup.json).")
    wanted = {f + args.frame_offset for f in ball}
    chosen = {f - args.frame_offset for f in choose(sorted(wanted), args.count)}

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    from tennis_tracking.video import frames

    saved = 0
    half = args.box_size / 2
    for index, _t, image in frames(args.video):
        frame_no = index + args.frame_offset
        key = frame_no - args.frame_offset
        if key not in chosen:
            continue
        h, w = image.shape[:2]
        if key not in ball:
            continue
        x, y = ball[key]
        x0, y0 = max(0, round(x - half)), max(0, round(y - half))
        x1, y1 = min(w, round(x + half)), min(h, round(y + half))
        cv2.rectangle(image, (x0, y0), (x1, y1), (0, 220, 0), 2)
        cv2.circle(image, (x, y), 3, (0, 0, 255), -1)
        label = f"frame={frame_no} (+{args.frame_offset}) size={args.box_size}"
        ev = events.get(key)
        if ev:
            label += f" event={ev}"
        cv2.putText(image, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 0), 2, cv2.LINE_AA)
        dest = out / f"sample_{saved:02d}_frame_{frame_no:07d}.png"
        cv2.imwrite(str(dest), image)
        print(f"  kare {frame_no}: top=({x},{y}) kutu=({x0},{y0},{x1},{y1}) {ev or ''} -> {dest.name}")
        saved += 1

    print(f"{saved} ornek kare -> {out}")
    print("Kontrol: kutu topa tam oturuyor mu? kare numarasi dogru mu (frame-offset)? box-size yeterli mi?")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
