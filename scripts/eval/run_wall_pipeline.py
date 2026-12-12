"""Run the app's own wall pipeline on our-own videos (evidence pack).

Uses tennis_tracking.analysis.analyze() unchanged (RF-DETR, CPU build),
then exports session CSV/JSON via storage helpers. For one full-length
video it also renders the annotated MP4 via rendering.export_video.

Usage:
  python scripts/eval/run_wall_pipeline.py --video <mp4> --out <dir> \
      --model models/wall-batch123.pth [--max-seconds 30] [--export-video]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Same court calibration used in earlier clip tests (green wall with shapes).
WALL_CORNERS = [[0.02, 0.30], [0.60, 0.30], [0.63, 0.60], [0.0, 0.62]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default=str(ROOT / "models" / "wall-batch123.pth"))
    parser.add_argument("--pose", default=str(ROOT / "models" / "pose_landmarker_lite.task"))
    parser.add_argument("--max-seconds", type=float, default=None,
                        help="analyse only the first N seconds (documented clip mode)")
    parser.add_argument("--export-video", action="store_true")
    args = parser.parse_args()

    from tennis_tracking.analysis import analyze
    from tennis_tracking.domain import Calibration, Session
    from tennis_tracking.rendering import export_video
    from tennis_tracking.storage import export_csv, export_json
    from tennis_tracking.video import probe

    video = Path(args.video)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = video.stem
    info = probe(str(video))
    duration = min(info.duration, args.max_seconds) if args.max_seconds else info.duration

    # For clip mode we analyse a trimmed copy so analyze() sees a short file.
    work_video = video
    if args.max_seconds and info.duration > args.max_seconds:
        from fractions import Fraction

        import av

        trimmed = out_dir / f"{stem}_first{int(args.max_seconds)}s.mp4"
        written = 0
        with av.open(str(video)) as inp, av.open(str(trimmed), "w") as out:
            in_stream = inp.streams.video[0]
            rate = int(round(float(in_stream.average_rate or 60)))
            stream = out.add_stream("libx264", rate=rate)
            stream.width, stream.height, stream.pix_fmt = in_stream.width, in_stream.height, "yuv420p"
            stream.options = {"preset": "veryfast", "crf": "18"}
            origin = None
            for frame in inp.decode(in_stream):
                if frame.pts is None:
                    continue
                t = float(frame.pts * frame.time_base)
                if origin is None:
                    origin = t
                t -= origin
                if t > args.max_seconds:
                    break
                frame.pts = written
                frame.time_base = Fraction(1, rate)
                for packet in stream.encode(frame):
                    out.mux(packet)
                written += 1
            for packet in stream.encode():
                out.mux(packet)
        work_video = trimmed

    cal = Calibration(wall=WALL_CORNERS, target=[0.3, 0.3, 0.7, 0.7])
    session = Session(video_path=str(work_video), calibration=cal, name=stem, detector="rfdetr")
    started = time.perf_counter()
    result = analyze(session, args.model, args.pose)
    elapsed = time.perf_counter() - started

    summary = result.summary()
    payload = {
        "video": video.name,
        "analysed_file": work_video.name,
        "mode": "clip_30s" if args.max_seconds else "full",
        "duration_s": round(duration, 2),
        "processing_seconds": round(elapsed, 2),
        "effective_fps": round(duration / elapsed, 3) if elapsed else None,
        "model": Path(args.model).name,
        "summary": summary,
        "warnings": result.warnings,
    }
    (out_dir / f"{stem}_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    export_csv(result, str(out_dir / f"{stem}_shots.csv"))
    export_json(result, str(out_dir / f"{stem}_session.json"))
    print(json.dumps(payload, ensure_ascii=False))
    if args.export_video:
        export_video(result, str(out_dir / f"{stem}_annotated.mp4"))
        print("exported annotated mp4")


if __name__ == "__main__":
    main()
