"""Convert an app shots CSV into eval_events prediction rows (read-only).

Usage:
  python scripts/eval/shots_to_events.py --shots <*_shots.csv> --video <name> --out <predicted.csv>
Each shot becomes one 'racket' row (time=contact_s); shots with a wall
time also become one 'wall' row (time=wall_s, with wall_x/wall_y).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

TYPE_MAP = {"forehand": "FH", "backhand": "BH", "unknown": "unknown"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", required=True)
    parser.add_argument("--video", required=True, help="video name to stamp on every row")
    parser.add_argument("--out", required=True)
    parser.add_argument("--included-only", action="store_true", default=True)
    args = parser.parse_args()

    rows = []
    with Path(args.shots).open(newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            if args.included_only and str(row.get("included", "True")).lower() == "false":
                continue
            contact = (row.get("contact_s") or "").strip()
            if not contact:
                continue
            rows.append({
                "video": args.video, "time_s": contact, "event": "racket",
                "shot_type": TYPE_MAP.get((row.get("type") or "unknown").strip().lower(), "unknown"),
                "wall_x": "", "wall_y": "",
            })
            wall = (row.get("wall_s") or "").strip()
            if wall:
                rows.append({
                    "video": args.video, "time_s": wall, "event": "wall",
                    "shot_type": "unknown",
                    "wall_x": (row.get("wall_x") or "").strip(),
                    "wall_y": (row.get("wall_y") or "").strip(),
                })
    rows.sort(key=lambda r: float(r["time_s"]))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["video", "time_s", "event", "shot_type", "wall_x", "wall_y"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} predicted events -> {out}")


if __name__ == "__main__":
    main()
