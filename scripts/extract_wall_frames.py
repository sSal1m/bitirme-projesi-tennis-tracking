"""Extract diverse, label-ready wall-tennis frames (batch2), additively.

Mirrors the incremental rules of scripts/extract_tt_frames.py for the
wall dataset: existing frames in datasets/wall are never overwritten, a
processed video (same key16 name) is skipped unless named with
--force-video, dedup compares only within the same video, and the split
of an old video is never changed. Filenames keep the historical scheme
<scripts/extract_frames.py>: <sha256(file)[:16]>_<frame_index:07d>.jpg
so new frames merge into the existing COCO files of datasets/wall.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import statistics
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tennis_tracking.detection import ColorDetector  # noqa: E402
from tennis_tracking.video import frame_at, oriented, probe  # noqa: E402

VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".avi"}
SPLITS = ("train", "valid", "test")
MANIFEST_FIELDS = [
    "video_file", "video_size_bytes", "video_key", "batch", "config_version",
    "split", "frame_idx", "timestamp_s", "path", "ball_score", "ball_detected",
    "ball_x", "ball_y", "ball_radius", "near_event", "hard_example",
    "camera_flow_norm", "blur_laplacian", "phash",
]


def safe_print(*args):
    print(" ".join(str(a) for a in args).encode("ascii", "backslashreplace").decode("ascii"))


def video_key(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()[:16]


def phash_value(image) -> int:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 32))
    try:
        import imagehash
        from PIL import Image

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return int(str(imagehash.phash(Image.fromarray(rgb))), 16)
    except Exception:
        mean = small.mean()
        value = 0
        for bit in (small > mean).flatten():
            value = (value << 1) | int(bit)
        return value


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


@dataclass
class SampleRec:
    t: float
    frame_idx: int
    detected: bool = False
    ball_xy: list | None = None
    ball_radius: float = 0.0
    ball_conf: float = 0.0
    speed: float = 0.0
    near_event: bool = False
    hard: bool = False
    score: float = 0.0
    blur: float = 0.0
    flow_norm: float | None = None
    phash: int = 0
    reason: str | None = None


@dataclass
class VideoAnalysis:
    path: Path
    info: object
    size_bytes: int
    key: str
    samples: list[SampleRec]
    selected: list[SampleRec]
    camera_ok: bool = True
    reject_counts: Counter = field(default_factory=Counter)


def _tc_seconds(tc) -> float:
    val = getattr(tc, "seconds", None)
    if val is not None and not callable(val):
        return float(val)
    return float(tc.get_seconds())


def classify(samples, cfg, cap, seed, video_name):
    counts = Counter()
    flows = [s.flow_norm for s in samples if s.flow_norm is not None]
    camera_ok = (statistics.median(flows) if flows else 0.0) <= float(
        cfg["camera_median_flow_norm_max"]
    )
    eligible = []
    for s in samples:
        if not camera_ok:
            s.reason = "camera_moving"
        elif s.blur < float(cfg["blur_laplacian_min"]):
            s.reason = "blur_high"
        elif not s.detected:
            s.reason = "no_ball"
        else:
            eligible.append(s)
        if s.reason:
            counts[s.reason] += 1

    observed = eligible
    event_times = []
    for i in range(1, len(observed) - 1):
        prev_s, cur, next_s = observed[i - 1], observed[i], observed[i + 1]
        dt_in, dt_out = cur.t - prev_s.t, next_s.t - cur.t
        if not (0 < dt_in <= 0.6 and 0 < dt_out <= 0.6):
            continue
        v_in = (np.asarray(cur.ball_xy) - np.asarray(prev_s.ball_xy)) / dt_in
        v_out = (np.asarray(next_s.ball_xy) - np.asarray(cur.ball_xy)) / dt_out
        if min(np.linalg.norm(v_in), np.linalg.norm(v_out)) < float(
            cfg["direction_change_min_speed"]
        ):
            continue
        min_disp = float(cfg["direction_change_min_displacement"])
        if min(
            float(np.linalg.norm(np.asarray(cur.ball_xy) - np.asarray(prev_s.ball_xy))),
            float(np.linalg.norm(np.asarray(next_s.ball_xy) - np.asarray(cur.ball_xy))),
        ) < min_disp:
            continue
        if float(np.dot(v_in, v_out)) < 0:
            event_times.append(cur.t)

    for s in eligible:
        s.near_event = any(abs(s.t - et) <= float(cfg["dense_window_sec"]) for et in event_times)
        s.hard = (
            s.ball_conf <= float(cfg["hard_confidence_max"])
            or s.ball_radius <= float(cfg["hard_radius_max"])
            or s.speed >= float(cfg["hard_speed_min"])
        )
        s.score = s.ball_conf + (float(cfg["event_score_boost"]) if s.near_event else 0.0)
        if s.hard:
            s.score += 0.1

    positives, last = [], None
    for s in eligible:
        dense = s.near_event or (
            last is not None and last.near_event and s.t - last.t <= float(cfg["dense_window_sec"])
        )
        gap_needed = float(cfg["dense_every_sec"] if dense else cfg["every_sec"])
        if last is not None and s.t - last.t < gap_needed - 1e-9:
            counts["duplicate_spacing"] += 1
            continue
        if last is not None and s.ball_xy and last.ball_xy:
            move = float(np.linalg.norm(np.asarray(s.ball_xy) - np.asarray(last.ball_xy)))
            if (
                s.t - last.t <= float(cfg["dup_time_gap_sec"])
                and hamming(s.phash, last.phash) <= int(cfg["phash_max_distance"])
                and move <= float(cfg["dup_ball_move_max"])
            ):
                counts["duplicate_similar"] += 1
                continue
        positives.append(s)
        last = s

    selected = positives
    if len(positives) > cap and positives:
        t0, t1 = positives[0].t, positives[-1].t
        digest = int(hashlib.sha1(video_name.encode("utf-8")).hexdigest()[:8], 16)
        rng = random.Random(seed + digest)
        tie = {id(s): rng.random() for s in positives}

        def _pick(pool, limit, prefer_hard=False):
            if limit <= 0 or not pool:
                return []
            width = max((t1 - t0) / max(limit, 1), 1e-9)
            chosen = {}
            for s in pool:
                bucket = min(limit - 1, int((s.t - t0) / width))
                cur_b = chosen.get(bucket)
                if prefer_hard:
                    cand = (1 if s.hard else 0, s.score, tie[id(s)])
                    curk = (1 if (cur_b and cur_b.hard) else 0, cur_b.score if cur_b else -1, tie[id(cur_b)] if cur_b else -1)
                else:
                    cand = (s.score, tie[id(s)])
                    curk = (cur_b.score, tie[id(cur_b)]) if cur_b else None
                if cur_b is None or cand > curk:
                    chosen[bucket] = s
            return sorted(chosen.values(), key=lambda s: s.t)

        ball_min = float(cfg.get("ball_confidence_min", 0.0) or 0.0)
        hard_fraction = float(cfg.get("hard_fraction", 0.0) or 0.0)
        if hard_fraction > 0:
            clear_pool = [s for s in positives if s.ball_conf >= ball_min]
            hard_pool = [s for s in positives if s.ball_conf < ball_min]
            clear_limit = int(round((1.0 - hard_fraction) * cap))
            selected = _pick(clear_pool, clear_limit)
            chosen_ids = {id(s) for s in selected}
            remaining = cap - len(selected)
            if remaining > 0:
                selected += [s for s in _pick(hard_pool, remaining, prefer_hard=True) if id(s) not in chosen_ids]
            still = cap - len(selected)
            if still > 0:
                leftover = [s for s in positives if id(s) not in {id(x) for x in selected}]
                selected += _pick(leftover, still)
            selected = sorted(selected, key=lambda s: s.t)[:cap]
            counts["hard_kept"] = sum(1 for s in selected if s.ball_conf < ball_min)
        else:
            selected = _pick(positives, cap)
        counts["over_cap"] += len(positives) - len(selected)
    return selected, camera_ok, counts


def analyze_video(path: Path, cfg, cap, seed) -> VideoAnalysis:
    info = probe(str(path))
    key = video_key(path)
    samples: list[SampleRec] = []
    detector = ColorDetector()
    prev_gray = None
    last_pos = None
    next_probe = 0.0
    last_milestone = -1
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        origin = None
        for frame_idx, frame in enumerate(container.decode(stream)):
            if frame.pts is None:
                continue
            absolute = float(frame.pts * frame.time_base)
            if origin is None:
                origin = absolute
            t = absolute - origin
            if t < next_probe - 1e-9:
                continue
            next_probe = t + float(cfg["probe_every_sec"])
            milestone = int(10 * t / max(info.duration, 1e-9)) if info.duration else 0
            if milestone > last_milestone:
                last_milestone = milestone
                safe_print(f"  probing {path.name[:50]} ... {milestone * 10}%")
            image = oriented(frame)
            det_w = int(cfg["detection_max_width"])
            det_img = cv2.resize(image, (det_w, round(image.shape[0] * det_w / image.shape[1]))) if image.shape[1] > det_w else image
            # camera stability via median optical flow
            gray_small = cv2.resize(cv2.cvtColor(det_img, cv2.COLOR_BGR2GRAY), (480, max(1, round(det_img.shape[0] * 480 / det_img.shape[1]))))
            flow_norm = None
            if prev_gray is not None and prev_gray.shape == gray_small.shape:
                flow = cv2.calcOpticalFlowFarneback(prev_gray, gray_small, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                flow_norm = float(np.median(np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2))) / gray_small.shape[1]
            prev_gray = gray_small
            candidates, _ = detector.detect(det_img)
            chosen = None
            if candidates:
                if last_pos is not None:
                    chosen = max(candidates, key=lambda c: c.confidence)
                else:
                    chosen = max(candidates, key=lambda c: c.confidence)
            rec = SampleRec(t=t, frame_idx=frame_idx, flow_norm=flow_norm)
            if chosen is not None:
                pos = np.asarray(chosen.xy, dtype=float)
                if last_pos is not None:
                    vel = (pos - last_pos) / max(float(cfg["probe_every_sec"]), 1e-6)
                    rec.speed = float(np.linalg.norm(vel))
                last_pos = pos
                rec.detected = True
                rec.ball_xy = [float(chosen.xy[0]), float(chosen.xy[1])]
                rec.ball_radius = float(chosen.radius)
                rec.ball_conf = float(chosen.confidence)
            rec.blur = float(cv2.Laplacian(cv2.cvtColor(det_img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
            rec.phash = phash_value(det_img)
            samples.append(rec)
    selected, camera_ok, counts = classify(samples, cfg, cap, seed, path.name)
    return VideoAnalysis(path=path, info=info, size_bytes=path.stat().st_size, key=key,
                         samples=samples, selected=selected, camera_ok=camera_ok, reject_counts=counts)


def frame_filename(key: str, rec: SampleRec) -> str:
    return f"{key}_{rec.frame_idx:07d}.jpg"


def resized_to(img, max_width):
    if img.shape[1] <= max_width:
        return img
    return cv2.resize(img, (max_width, round(img.shape[0] * max_width / img.shape[1])))


def write_exclusive(dest: Path, img, cfg) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(cfg["jpeg_quality"])])
    if not ok:
        raise RuntimeError(f"JPEG encode failed: {dest.name}")
    try:
        with open(dest, "xb") as handle:
            handle.write(encoded.tobytes())
    except FileExistsError:
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", default=None)
    parser.add_argument("--dataset", default=str(ROOT / "datasets" / "wall"))
    parser.add_argument("--batch", default="wall_batch2")
    parser.add_argument("--split", choices=SPLITS, default=None)
    parser.add_argument("--split-map", default=None)
    parser.add_argument("--include", action="append", default=[])
    parser.add_argument("--force-video", action="append", default=[])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", default=str(Path(__file__).with_name("wall_extract_config.json")))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if "config_version" not in cfg:
        raise SystemExit("config must contain config_version")
    dataset = Path(args.dataset).resolve()
    split_map = None
    if args.split_map:
        raw = json.loads(Path(args.split_map).read_text(encoding="utf-8"))
        split_map = {}
        for name, spec in raw.items():
            if isinstance(spec, dict):
                if spec.get("split") not in SPLITS:
                    raise SystemExit(f"invalid split for {name}")
                split_map[Path(name).name] = spec
            else:
                split_map[Path(name).name] = {"split": spec}
    src = Path(args.src) if args.src else None
    if src is None:
        raise SystemExit("--src required")
    if src.is_file():
        videos = [src]
    elif src.is_dir():
        allv = sorted((p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS), key=lambda p: str(p).lower())
        if split_map is not None:
            wanted = set(split_map)
            found = {p.name for p in allv}
            miss = wanted - found
            if miss:
                raise SystemExit(f"split-map videos not found: {sorted(miss)}")
            videos = [p for p in allv if p.name in wanted]
        elif args.include:
            videos = [p for p in allv if any(p.name == pat or pat in p.name for pat in args.include)]
        else:
            videos = allv
    else:
        raise SystemExit(f"--src not found: {src}")
    if not videos:
        raise SystemExit("no videos selected")
    safe_print(f"selected {len(videos)} video(s) batch={args.batch} dry={args.dry_run}")

    # registry + existing keys per split (leak guard)
    reg_path = dataset / "wall_batch2_processed.json"
    registry = {"videos": []}
    if reg_path.is_file():
        try:
            registry = json.loads(reg_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    by_key = {(e.get("video_file"), e.get("size_bytes")): e for e in registry.get("videos", [])}
    keys_by_split = {}
    for split in SPLITS:
        folder = dataset / split
        s = set()
        if folder.is_dir():
            s = {f.name.split("_")[0] for f in folder.glob("*.jpg")}
        keys_by_split[split] = s
    # splits of previously processed videos from registry
    recorded_split = {}
    for e in registry.get("videos", []):
        recorded_split[e.get("video_file")] = e.get("split")

    assignments = {}
    for video in videos:
        spec = (split_map or {}).get(video.name, {})
        assigned = spec.get("split", args.split)
        rec = recorded_split.get(video.name)
        if assigned and rec and assigned != rec:
            raise SystemExit(f"{video.name}: requested split {assigned!r} conflicts with recorded {rec!r}")
        effective = assigned or rec
        assignments[video] = (effective, int(spec.get("cap", 0)) if isinstance(spec, dict) else 0)
        if effective is None and not args.dry_run:
            raise SystemExit(f"no split assigned for {video.name}; pass --split or --split-map")
    force_set = {Path(p).name for p in args.force_video}
    now_iso = datetime.now(timezone.utc).isoformat()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dry_root = dataset.parent / (dataset.name + "_batch2_dryrun") / f"{args.batch}_{stamp}"
    queued_rows, queued_registry = [], []

    for video in videos:
        split, cap_override = assignments[video]
        key = video_key(video)
        size = video.stat().st_size
        cap = cap_override or int(cfg.get("max_per_video", 150))
        heading = f"[{video.name}] key={key} size={size} split={split} cap={cap} config={cfg['config_version']}"
        # leak guard
        for other in SPLITS:
            if other != split and key in keys_by_split.get(other, set()):
                raise SystemExit(f"LEAK: {video.name} key {key} already present in {other}; refusing")
        if not args.dry_run and (video.name, size) in by_key and video.name not in force_set:
            safe_print(f"skip already-processed {video.name}")
            continue
        safe_print(f"processing {heading}")
        analysis = analyze_video(video, cfg, cap, args.seed)
        if analysis.key != key:
            key = analysis.key
        counts = analysis.reject_counts
        rej = ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "none"
        if args.dry_run:
            vdir = dry_root / analysis.key
            for rec in analysis.selected:
                img = resized_to(frame_at(str(video), rec.t), int(cfg["detection_max_width"]))
                write_exclusive(vdir / "accepted" / frame_filename(analysis.key, rec), img, cfg)
            safe_print(f"{heading}\n  sampled={len(analysis.samples)} accepted={len(analysis.selected)} camera_ok={analysis.camera_ok}\n  rejected: {rej}")
            continue
        written = skipped_existing = 0
        for rec in analysis.selected:
            dest = dataset / split / frame_filename(analysis.key, rec)
            if dest.exists():
                skipped_existing += 1
                continue
            img = resized_to(frame_at(str(video), rec.t), int(cfg["max_output_width"]))
            if write_exclusive(dest, img, cfg):
                written += 1
                keys_by_split.setdefault(split, set()).add(analysis.key)
                queued_rows.append({
                    "video_file": video.name, "video_size_bytes": size, "video_key": analysis.key,
                    "batch": args.batch, "config_version": str(cfg["config_version"]), "split": split,
                    "frame_idx": rec.frame_idx, "timestamp_s": f"{rec.t:.3f}",
                    "path": dest.relative_to(dataset).as_posix(),
                    "ball_score": f"{rec.ball_conf:.4f}", "ball_detected": str(rec.detected).lower(),
                    "ball_x": f"{rec.ball_xy[0]:.4f}" if rec.ball_xy else "",
                    "ball_y": f"{rec.ball_xy[1]:.4f}" if rec.ball_xy else "",
                    "ball_radius": f"{rec.ball_radius:.5f}" if rec.detected else "",
                    "near_event": str(rec.near_event).lower(), "hard_example": str(rec.hard).lower(),
                    "camera_flow_norm": "" if rec.flow_norm is None else f"{rec.flow_norm:.6f}",
                    "blur_laplacian": f"{rec.blur:.2f}", "phash": f"{rec.phash:x}",
                })
            else:
                skipped_existing += 1
        safe_print(f"{heading}\n  sampled={len(analysis.samples)} accepted={len(analysis.selected)} written_new={written} skipped_existing={skipped_existing} camera_ok={analysis.camera_ok}\n  rejected: {rej}")
        queued_registry.append({
            "video_file": video.name, "size_bytes": size, "video_key": analysis.key,
            "batch": args.batch, "split": split, "config_version": str(cfg["config_version"]),
            "cap": cap, "processed_at": now_iso, "frames_written_new": written,
            "frames_skipped_existing": skipped_existing,
        })

    if args.dry_run:
        dry_root.mkdir(parents=True, exist_ok=True)
        safe_print(f"dry-run previews: {dry_root}")
        return

    manifest = dataset / "wall_batch2_manifest.csv"
    new_manifest = not manifest.is_file() or manifest.stat().st_size == 0
    with open(manifest, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        if new_manifest:
            writer.writeheader()
        writer.writerows(queued_rows)
    if queued_registry:
        merged = {(e.get("video_file"), e.get("size_bytes")): e for e in registry.get("videos", [])}
        for e in queued_registry:
            merged[(e["video_file"], e["size_bytes"])] = e
        registry["videos"] = sorted(merged.values(), key=lambda e: str(e.get("video_file")))
        tmp = reg_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(reg_path)
    safe_print(f"done: rows_appended={len(queued_rows)} videos={len(videos)} dataset={dataset}")


if __name__ == "__main__":
    main()
