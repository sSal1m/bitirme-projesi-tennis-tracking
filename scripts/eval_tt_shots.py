"""Compare manually labelled shot times with automatic candidates.

Eval mode (default):

    python scripts/eval_tt_shots.py --actual manual_shots.csv \
        --predicted predicted_shots.csv --tolerance 0.1

Both CSVs need a seconds column (`time_s` preferred; common aliases are
accepted). Matching is greedy nearest-neighbour within the tolerance.

Export mode (build frames to preview/review candidates):

    python scripts/eval_tt_shots.py --session data/table_tennis/<id>.json \
        --out-dir shots_preview

Writes one frame per shot plus `shots_review.csv` next to them. Use the
reviewed times from that CSV as the manual reference for eval mode.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TIME_COLUMNS = ("time_s", "time", "timestamp_s", "timestamp", "t", "seconds", "zaman_s", "zaman")


def read_times(path: Path, column: str | None) -> list[float]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        chosen = column
        if chosen is None:
            lowered = {name.lower(): name for name in fields}
            chosen = next((lowered[name] for name in TIME_COLUMNS if name in lowered), None)
        if chosen is None or chosen not in fields:
            raise SystemExit(f"{path}: no time column found (looked for {TIME_COLUMNS})")
        times = []
        for row in reader:
            raw = str(row.get(chosen, "")).strip()
            if not raw:
                continue
            try:
                times.append(float(raw))
            except ValueError:
                continue
    return sorted(times)


def match_times(actual, predicted, tolerance):
    used = set()
    tp = 0
    for target in actual:
        best_index, best_diff = None, None
        for index, candidate in enumerate(predicted):
            if index in used:
                continue
            diff = abs(candidate - target)
            if diff <= tolerance and (best_diff is None or diff < best_diff):
                best_index, best_diff = index, diff
        if best_index is not None:
            used.add(best_index)
            tp += 1
    fp = len(predicted) - tp
    fn = len(actual) - tp
    return {
        "tolerance_s": tolerance,
        "actual": len(actual),
        "predicted": len(predicted),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
        "recall": round(tp / (tp + fn), 4) if tp + fn else 0.0,
    }


def export_frames(session_path: Path, out_dir: Path, video_override, included_only):
    import cv2

    from tennis_tracking.table_tennis import TableSession
    from tennis_tracking.video import frame_at

    session = TableSession.from_dict(
        json.loads(session_path.read_text(encoding="utf-8"))
    )
    video = str(video_override or session.video_path)
    shots = [s for s in session.shots if s.included] if included_only else list(session.shots)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    failed = 0
    for index, shot in enumerate(shots):
        stamp = f"t{shot.t:.1f}s".replace(".", "p")
        name = f"shot_{index:03d}_{stamp}.jpg"
        try:
            image = frame_at(video, shot.t)
        except Exception:
            failed += 1
            continue
        if image.shape[1] > 960:
            image = cv2.resize(image, (960, round(image.shape[0] * 960 / image.shape[1])))
        if not cv2.imwrite(str(out_dir / name), image, [cv2.IMWRITE_JPEG_QUALITY, 90]):
            failed += 1
            continue
        rows.append(
            {
                "time_s": f"{shot.t:.3f}",
                "frame_file": name,
                "ball_x": shot.ball_xy[0],
                "ball_y": shot.ball_xy[1],
                "kind": shot.kind,
                "confidence": shot.confidence,
                "reviewed": shot.reviewed,
                "included": shot.included,
                "source": shot.source,
            }
        )
    with (out_dir / "shots_review.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "time_s", "frame_file", "ball_x", "ball_y",
                "kind", "confidence", "reviewed", "included", "source",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"exported {len(rows)} shot frames to {out_dir} (failed={failed})")
    return {"exported": len(rows), "failed": failed, "out_dir": str(out_dir)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actual", default=None, help="manual shot-times CSV (eval mode)")
    parser.add_argument("--predicted", default=None, help="automatic shot-times CSV (eval mode)")
    parser.add_argument("--tolerance", type=float, default=0.1)
    parser.add_argument("--time-column", default=None)
    parser.add_argument("--session", default=None, help="TT session JSON (export mode)")
    parser.add_argument("--out-dir", default=None, help="export folder for shot frames")
    parser.add_argument("--video", default=None, help="override video path from session")
    parser.add_argument("--included-only", action="store_true")
    parser.add_argument("--output", default=None, help="optional JSON result file")
    args = parser.parse_args()

    if args.session:
        result = export_frames(
            Path(args.session),
            Path(args.out_dir or "shots_preview"),
            args.video,
            args.included_only,
        )
    else:
        if not args.actual or not args.predicted:
            parser.error("eval mode needs --actual and --predicted (or use --session for export)")
        actual = read_times(Path(args.actual), args.time_column)
        predicted = read_times(Path(args.predicted), args.time_column)
        result = match_times(actual, predicted, args.tolerance)
        print(
            f"TP={result['tp']} FP={result['fp']} FN={result['fn']} "
            f"P={result['precision']:.4f} R={result['recall']:.4f} "
            f"(tolerance=±{args.tolerance}s)"
        )
    if args.output:
        Path(args.output).write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
