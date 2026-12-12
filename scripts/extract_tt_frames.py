"""Extract diverse, label-ready table-tennis frames for RF-DETR training.

Incremental by design (see user requirements):
- Existing frames in the output folder are never deleted, renamed or rewritten.
- manifest.csv is only appended to; report.txt gains one new section per run.
- A video already processed (same filename + size) is skipped unless it is
  named explicitly with --force-video.
- Perceptual-hash deduplication only compares frames from the same video.
- Thresholds live in tt_extract_config.json; its version is recorded per row.
- In production mode every video needs a split (train/val/test) assigned
  before processing (--split or --split-map); old splits are never changed.

Dry-run mode writes previews to a separate "<out>_dryrun" folder and touches
neither manifest, report nor the processed registry.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import fnmatch
import hashlib
import json
import random
import re
import shutil
import statistics
import sys
import unicodedata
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

from tennis_tracking.table_tennis import TableBallDetector  # noqa: E402
from tennis_tracking.video import frame_at, oriented, probe  # noqa: E402

VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".avi"}
SPLITS = ("train", "val", "test")
TT_NAME_RE = re.compile(
    r"table[ _-]*tennis|ping[ _-]*pong|tenis de mesa|masa tenisi|(?<![a-z])tt(?![a-z])",
    re.IGNORECASE,
)
MANIFEST_FIELDS = [
    "video_file",
    "video_size_bytes",
    "video_short_name",
    "batch",
    "config_version",
    "split",
    "scene",
    "frame_idx",
    "timestamp_s",
    "path",
    "ball_score",
    "ball_detected",
    "ball_x",
    "ball_y",
    "ball_radius",
    "ball_color",
    "near_event",
    "hard_example",
    "negative_sample",
    "camera_flow_norm",
    "blur_laplacian",
    "excluded",
]


def safe_print(*args):
    text = " ".join(str(a) for a in args)
    print(text.encode("ascii", "backslashreplace").decode("ascii"))


def slugify(stem: str) -> str:
    ascii_stem = (
        unicodedata.normalize("NFKD", stem).encode("ascii", "ignore").decode("ascii").lower()
    )
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_stem).strip("_")
    slug = re.sub(r"_+", "_", slug)[:36].strip("_")
    return slug or "video"


def short_name_for(path: Path) -> str:
    digest = hashlib.sha1(path.name.encode("utf-8")).hexdigest()[:6]
    return f"{slugify(path.stem)}-{digest}"


def phash_value(image) -> int:
    """Perceptual hash as an int (imagehash if available, else average hash)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 32))
    try:
        import imagehash
        from PIL import Image

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return int(str(imagehash.phash(Image.fromarray(rgb))), 16)
    except Exception:
        mean = small.mean()
        bits = (small > mean).flatten()
        value = 0
        for bit in bits:
            value = (value << 1) | int(bit)
        return value


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def frame_has_table(image, cfg) -> bool:
    """True when the frame looks like a wide table shot (not a close-up).

    Two cues, either is enough: a large convex quadrilateral tabletop
    contour, or at least ``table_min_long_lines`` long straight Hough
    segments (table edges/net) at a strict threshold. Rejects static-camera
    close-ups (faces, celebration shots) that would otherwise pass a
    motion-only check. Heuristic only; the per-scene majority rule in
    classify_and_select absorbs single-frame misses.
    """
    width = int(cfg.get("table_max_width", 640))
    if image.shape[1] > width:
        image = cv2.resize(image, (width, round(image.shape[0] * width / image.shape[1])))
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    raw_edges = cv2.Canny(gray, 50, 150)
    edges = cv2.morphologyEx(
        raw_edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    )
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    total = float(image.shape[0] * image.shape[1])
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:10]:
        frac = cv2.contourArea(contour) / total if total else 0.0
        if not (
            float(cfg.get("table_min_area_frac", 0.03))
            <= frac
            <= float(cfg.get("table_max_area_frac", 0.75))
        ):
            continue
        approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return True
    lines = cv2.HoughLinesP(
        raw_edges,
        1,
        np.pi / 180,
        threshold=int(cfg.get("table_hough_threshold", 120)),
        minLineLength=int(float(cfg.get("table_hough_min_len_frac", 0.18)) * image.shape[1]),
        maxLineGap=10,
    )
    long_lines = 0 if lines is None else len(lines)
    return long_lines >= int(cfg.get("table_min_long_lines", 2))


@dataclass
class SampleRec:
    t: float
    scene: int
    frame_idx: int
    detected: bool = False
    ball_xy: list | None = None
    ball_radius: float = 0.0
    ball_conf: float = 0.0
    ball_color: str = ""
    speed: float = 0.0
    near_event: bool = False
    hard: bool = False
    score: float = 0.0
    blur: float = 0.0
    flow_norm: float | None = None
    phash: int = 0
    table_visible: bool = False
    reason: str | None = None


@dataclass
class VideoAnalysis:
    path: Path
    info: object
    size_bytes: int
    short_name: str
    scenes: list[tuple[float, float]]
    scene_camera_ok: list[bool]
    samples: list[SampleRec]
    selected: list[SampleRec]
    selected_kind: dict[int, str]  # id(sample) -> "positive" | "negative"
    scene_table_ok: list[bool] = field(default_factory=list)
    reject_counts: Counter = field(default_factory=Counter)
    rejected_examples: dict[str, list[SampleRec]] = field(default_factory=dict)
    event_count: int = 0


def _tc_seconds(tc) -> float:
    val = getattr(tc, "seconds", None)
    if val is not None and not callable(val):
        return float(val)
    return float(tc.get_seconds())


def detect_scenes(path: Path, duration: float, cfg) -> list[tuple[float, float]]:
    try:
        from scenedetect import ContentDetector, detect

        raw = detect(
            str(path),
            ContentDetector(
                threshold=float(cfg["scene_threshold"]),
                min_scene_len=int(cfg["min_scene_len_frames"]),
            ),
            show_progress=False,
        )
        scenes = [(_tc_seconds(s), _tc_seconds(e)) for s, e in raw]
    except Exception as exc:  # fall back to one scene; never fail the run
        safe_print(f"  scene detection failed ({exc!r}); using a single scene")
        scenes = []
    cleaned = []
    for start, end in scenes:
        start = max(0.0, min(start, duration))
        end = max(start, min(end, duration))
        if end - start >= 0.05:
            cleaned.append((start, end))
    if not cleaned:
        cleaned = [(0.0, duration)]
    if cleaned[0][0] > 0:
        cleaned[0] = (0.0, cleaned[0][1])
    return cleaned


def analyze_video(path: Path, cfg, seed: int) -> VideoAnalysis:
    info = probe(str(path))
    scenes = detect_scenes(path, info.duration, cfg)
    scene_starts = [s for s, _ in scenes]

    samples: list[SampleRec] = []
    detectors = {}
    current_scene = -1
    prev_gray = None
    last_pos = None
    last_obs_t = None
    velocity = np.zeros(2)
    next_probe = 0.0
    last_milestone = -1

    def reset_trackers():
        nonlocal detectors, prev_gray, last_pos, last_obs_t, velocity
        detectors = {"white": TableBallDetector("white"), "orange": TableBallDetector("orange")}
        prev_gray = None
        last_pos = None
        last_obs_t = None
        velocity = np.zeros(2)

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        origin = None
        for frame in container.decode(stream):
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
            if image.shape[1] > det_w:
                det_img = cv2.resize(
                    image, (det_w, round(image.shape[0] * det_w / image.shape[1]))
                )
            else:
                det_img = image

            scene_idx = bisect.bisect_right(scene_starts, t) - 1
            scene_idx = max(0, min(scene_idx, len(scenes) - 1))
            if scene_idx != current_scene:
                current_scene = scene_idx
                reset_trackers()

            gray_small = cv2.resize(
                cv2.cvtColor(det_img, cv2.COLOR_BGR2GRAY),
                (480, max(1, round(det_img.shape[0] * 480 / det_img.shape[1]))),
            )
            flow_norm = None
            if prev_gray is not None and prev_gray.shape == gray_small.shape:
                flow = cv2.calcOpticalFlowFarneback(
                    prev_gray, gray_small, None, 0.5, 3, 15, 3, 5, 1.2, 0
                )
                mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
                flow_norm = float(np.median(mag)) / gray_small.shape[1]
            prev_gray = gray_small

            candidates = []
            for color, detector in detectors.items():
                for cand in detector.detect(det_img):
                    candidates.append((color, cand))

            chosen = None
            if candidates:
                if last_pos is not None and last_obs_t is not None and t - last_obs_t <= 1.0:
                    dt_obs = max(t - last_obs_t, 1e-6)
                    predicted = last_pos + velocity * dt_obs
                    nearest = min(
                        candidates,
                        key=lambda cc: float(
                            np.linalg.norm(np.asarray(cc[1].xy) - predicted)
                        ),
                    )
                    gate = min(
                        0.5, max(0.20, float(np.linalg.norm(velocity)) * dt_obs * 1.8)
                    )
                    if float(np.linalg.norm(np.asarray(nearest[1].xy) - predicted)) <= gate:
                        chosen = nearest
                else:
                    chosen = max(candidates, key=lambda cc: cc[1].confidence)
            if last_pos is not None and last_obs_t is not None and t - last_obs_t > 1.0:
                last_pos = None
                velocity = np.zeros(2)

            rec = SampleRec(
                t=t,
                scene=scene_idx,
                frame_idx=int(round(t * info.fps)) if info.fps else 0,
                flow_norm=flow_norm,
            )
            if chosen is not None:
                color, cand = chosen
                pos = np.asarray(cand.xy, dtype=float)
                if last_pos is not None and last_obs_t is not None and t > last_obs_t:
                    step_vel = (pos - last_pos) / (t - last_obs_t)
                    velocity = 0.5 * velocity + 0.5 * step_vel
                    rec.speed = float(np.linalg.norm(step_vel))
                last_pos = pos
                last_obs_t = t
                rec.detected = True
                rec.ball_xy = [float(cand.xy[0]), float(cand.xy[1])]
                rec.ball_radius = float(cand.radius)
                rec.ball_conf = float(cand.confidence)
                rec.ball_color = color
            gray_det = cv2.cvtColor(det_img, cv2.COLOR_BGR2GRAY)
            rec.blur = float(cv2.Laplacian(gray_det, cv2.CV_64F).var())
            rec.phash = phash_value(det_img)
            rec.table_visible = frame_has_table(det_img, cfg)
            samples.append(rec)

    analysis = VideoAnalysis(
        path=path,
        info=info,
        size_bytes=path.stat().st_size,
        short_name=short_name_for(path),
        scenes=scenes,
        scene_camera_ok=[],
        samples=samples,
        selected=[],
        selected_kind={},
    )
    classify_and_select(analysis, cfg, seed)
    return analysis


def classify_and_select(analysis: VideoAnalysis, cfg, seed: int) -> None:
    scenes = analysis.scenes
    samples = analysis.samples
    counts = Counter()
    max_flow = float(cfg["camera_median_flow_norm_max"])
    camera_ok: list[bool] = []
    table_ok: list[bool] = []
    ball_ratio: list[float] = []
    for idx, (start, end) in enumerate(scenes):
        flows = [
            s.flow_norm
            for s in samples
            if s.scene == idx and s.flow_norm is not None
        ]
        median_flow = statistics.median(flows) if flows else 0.0
        camera_ok.append(median_flow <= max_flow)
        usable = [
            s
            for s in samples
            if s.scene == idx and s.t - start >= float(cfg["warmup_sec"])
        ]
        ratio = (
            sum(1 for s in usable if s.detected) / len(usable) if usable else 0.0
        )
        ball_ratio.append(ratio)
        table_ratio = (
            sum(1 for s in usable if s.table_visible) / len(usable) if usable else 0.0
        )
        table_ok.append(table_ratio >= float(cfg.get("table_scene_min_ratio", 0.5)))
    analysis.scene_camera_ok = camera_ok
    analysis.scene_table_ok = table_ok

    eligible: list[SampleRec] = []
    for s in samples:
        start, end = scenes[s.scene]
        if end - start < float(cfg["min_scene_sec"]):
            s.reason = "scene_too_short"
        elif not camera_ok[s.scene]:
            s.reason = "camera_moving"
        elif not table_ok[s.scene] or not s.table_visible:
            s.reason = "no_table_visible"
        elif s.t - start < float(cfg["warmup_sec"]):
            s.reason = "warmup"
        elif s.blur < float(cfg["blur_laplacian_min"]):
            s.reason = "blur_high"
        else:
            eligible.append(s)
        if s.reason:
            counts[s.reason] += 1

    # Direction reversals (hit/bounce neighbourhoods) among eligible observed balls.
    observed = [s for s in eligible if s.detected and s.ball_xy is not None]
    event_times: list[tuple[int, float]] = []
    min_speed = float(cfg["direction_change_min_speed"])
    for i in range(1, len(observed) - 1):
        prev_s, cur, next_s = observed[i - 1], observed[i], observed[i + 1]
        if not (prev_s.scene == cur.scene == next_s.scene):
            continue
        dt_in = cur.t - prev_s.t
        dt_out = next_s.t - cur.t
        if not (0 < dt_in <= 0.6 and 0 < dt_out <= 0.6):
            continue
        v_in = (np.asarray(cur.ball_xy) - np.asarray(prev_s.ball_xy)) / dt_in
        v_out = (np.asarray(next_s.ball_xy) - np.asarray(cur.ball_xy)) / dt_out
        if min(np.linalg.norm(v_in), np.linalg.norm(v_out)) < min_speed:
            continue
        min_disp = float(cfg.get("direction_change_min_displacement", 0.03))
        disp_in = float(np.linalg.norm(np.asarray(cur.ball_xy) - np.asarray(prev_s.ball_xy)))
        disp_out = float(np.linalg.norm(np.asarray(next_s.ball_xy) - np.asarray(cur.ball_xy)))
        if min(disp_in, disp_out) < min_disp:
            continue
        if float(np.dot(v_in, v_out)) < 0:
            event_times.append((cur.scene, cur.t))
    analysis.event_count = len(event_times)

    for s in eligible:
        s.near_event = any(
            scene == s.scene and abs(s.t - et) <= float(cfg["dense_window_sec"])
            for scene, et in event_times
        )
        if s.detected:
            s.hard = (
                s.ball_conf <= float(cfg["hard_confidence_max"])
                or s.ball_radius <= float(cfg["hard_radius_max"])
                or s.speed >= float(cfg["hard_speed_min"])
            )
            s.score = s.ball_conf
            if s.near_event:
                s.score += float(cfg["event_score_boost"])
            if s.hard:
                s.score += 0.1

    # Thin positives: base spacing, denser near events, near-duplicate guard
    # (hash compared only with the previous accepted frame of THIS video).
    positives: list[SampleRec] = []
    last: SampleRec | None = None
    for s in [x for x in eligible if x.detected]:
        dense = s.near_event or (
            last is not None
            and last.near_event
            and s.t - last.t <= float(cfg["dense_window_sec"])
        )
        gap_needed = float(cfg["dense_every_sec"] if dense else cfg["every_sec"])
        if last is not None and s.t - last.t < gap_needed - 1e-9:
            counts["duplicate_spacing"] += 1
            continue
        if last is not None and s.ball_xy is not None and last.ball_xy is not None:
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

    caps = cfg.get("per_video_caps", {}) or {}
    max_per = int(caps.get(analysis.short_name, cfg["max_per_video"]))
    selected_pos = positives
    if len(positives) > max_per and positives:
        t0, t1 = positives[0].t, positives[-1].t
        digest = int(hashlib.sha1(analysis.path.name.encode("utf-8")).hexdigest()[:8], 16)
        rng = random.Random(seed + digest)
        tie = {id(s): rng.random() for s in positives}

        def _pick(pool, limit, prefer_hard=False):
            if limit <= 0 or not pool:
                return []
            pool_width = max((t1 - t0) / max(limit, 1), 1e-9)
            chosen: dict[int, SampleRec] = {}
            for s in pool:
                bucket = min(limit - 1, int((s.t - t0) / pool_width))
                current = chosen.get(bucket)
                if prefer_hard:
                    cand_key = (1 if s.hard else 0, s.score, tie[id(s)])
                    cur_key = (
                        1 if (current and current.hard) else 0,
                        current.score if current else -1,
                        tie[id(current)] if current else -1,
                    )
                else:
                    cand_key = (s.score, tie[id(s)])
                    cur_key = (current.score, tie[id(current)]) if current else None
                if current is None or cand_key > cur_key:
                    chosen[bucket] = s
            return sorted(chosen.values(), key=lambda s: s.t)

        hard_fraction = float(cfg.get("hard_fraction", 0.0) or 0.0)
        if hard_fraction > 0:
            ball_min = float(cfg.get("ball_confidence_min", 0.0) or 0.0)
            clear_pool = [s for s in positives if s.ball_conf >= ball_min]
            hard_pool = [s for s in positives if s.ball_conf < ball_min]
            clear_limit = int(round((1.0 - hard_fraction) * max_per))
            selected_pos = _pick(clear_pool, clear_limit)
            chosen_ids = {id(s) for s in selected_pos}
            remaining = max_per - len(selected_pos)
            if remaining > 0:
                extra = _pick(hard_pool, remaining, prefer_hard=True)
                selected_pos += [s for s in extra if id(s) not in chosen_ids]
            still = max_per - len(selected_pos)
            if still > 0:
                leftover_pool = [s for s in positives if id(s) not in {id(x) for x in selected_pos}]
                selected_pos += _pick(leftover_pool, still)
            selected_pos = sorted(selected_pos, key=lambda s: s.t)[:max_per]
            counts["hard_kept"] = sum(1 for s in selected_pos if s.ball_conf < ball_min)
        else:
            selected_pos = _pick(positives, max_per)
        counts["over_cap"] += len(positives) - len(selected_pos)

    # Negative examples: no-ball frames inside play scenes, about 5%.
    negatives_pool = [
        s
        for s in eligible
        if not s.detected and ball_ratio[s.scene] >= float(cfg["min_play_ball_ratio"])
    ]
    thinned_neg: list[SampleRec] = []
    last_neg_t = None
    for s in negatives_pool:
        if last_neg_t is None or s.t - last_neg_t >= float(cfg["every_sec"]):
            thinned_neg.append(s)
            last_neg_t = s.t
    desired_neg = int(round(float(cfg["negative_ratio"]) * len(selected_pos)))
    selected_neg: list[SampleRec] = []
    if desired_neg > 0 and thinned_neg:
        if desired_neg == 1:
            selected_neg = [thinned_neg[len(thinned_neg) // 2]]
        else:
            idxs = sorted(
                {
                    round(i * (len(thinned_neg) - 1) / (desired_neg - 1))
                    for i in range(desired_neg)
                }
            )
            selected_neg = [thinned_neg[i] for i in idxs]

    selected_ids = {id(s) for s in selected_pos} | {id(s) for s in selected_neg}
    for s in eligible:
        if not s.detected and id(s) not in selected_ids:
            counts["no_ball_not_selected"] += 1
    for s in positives:
        if id(s) not in selected_ids:
            counts.setdefault("over_cap", 0)  # already counted in cap step

    kind: dict[int, str] = {}
    for s in selected_pos:
        kind[id(s)] = "positive"
    for s in selected_neg:
        kind[id(s)] = "negative"
    analysis.selected = sorted(
        selected_pos + selected_neg, key=lambda s: s.t
    )
    analysis.selected_kind = kind
    analysis.reject_counts = counts

    examples: dict[str, list[SampleRec]] = {}
    by_reason: dict[str, list[SampleRec]] = {}
    for s in samples:
        if s.reason:
            by_reason.setdefault(s.reason, []).append(s)
    by_reason["no_ball_not_selected"] = [
        s for s in eligible if not s.detected and id(s) not in selected_ids
    ]
    by_reason["over_cap"] = [s for s in positives if id(s) not in selected_ids]
    by_reason["duplicate_or_spacing"] = [
        s
        for s in eligible
        if s.detected and s not in positives
    ]
    for reason, group in by_reason.items():
        if not group:
            continue
        per = int(cfg.get("dry_run_samples_per_reason", 3))
        if len(group) <= per:
            examples[reason] = group
        else:
            idxs = sorted({round(i * (len(group) - 1) / max(per - 1, 1)) for i in range(per)})
            examples[reason] = [group[i] for i in idxs]
    analysis.rejected_examples = examples


def frame_filename(short_name: str, rec: SampleRec) -> str:
    stamp = f"t{rec.t:.1f}".replace(".", "p") + "s"
    return f"{short_name}_{rec.scene:03d}_{rec.frame_idx:05d}_{stamp}.jpg"


def resized_to(img, max_width: int):
    if img.shape[1] <= max_width:
        return img
    return cv2.resize(img, (max_width, round(img.shape[0] * max_width / img.shape[1])))


def write_exclusive(dest: Path, img, cfg) -> bool:
    """Write a new JPEG; never overwrite an existing file. Returns True if written."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(
        ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(cfg["jpeg_quality"])]
    )
    if not ok:
        raise RuntimeError(f"JPEG encode failed: {dest.name}")
    try:
        with open(dest, "xb") as handle:
            handle.write(encoded.tobytes())
    except FileExistsError:
        return False
    return True


def load_exclude_set() -> set:
    path = ROOT / "scripts" / "tt_exclude.txt"
    if not path.is_file():
        return set()
    names = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            names.add(Path(line).name)
    return names


def manifest_row(analysis, rec, split, rel_path, cfg, batch, exclude_set=None) -> dict:
    return {
        "video_file": analysis.path.name,
        "video_size_bytes": analysis.size_bytes,
        "video_short_name": analysis.short_name,
        "batch": batch,
        "config_version": str(cfg["config_version"]),
        "split": split,
        "scene": rec.scene,
        "frame_idx": rec.frame_idx,
        "timestamp_s": f"{rec.t:.3f}",
        "path": rel_path,
        "ball_score": f"{rec.ball_conf if rec.detected else 0.0:.4f}",
        "ball_detected": str(rec.detected).lower(),
        "ball_x": f"{rec.ball_xy[0]:.4f}" if rec.ball_xy else "",
        "ball_y": f"{rec.ball_xy[1]:.4f}" if rec.ball_xy else "",
        "ball_radius": f"{rec.ball_radius:.5f}" if rec.detected else "",
        "ball_color": rec.ball_color,
        "near_event": str(rec.near_event).lower(),
        "hard_example": str(rec.hard).lower(),
        "negative_sample": str(analysis.selected_kind.get(id(rec)) == "negative").lower(),
        "camera_flow_norm": "" if rec.flow_norm is None else f"{rec.flow_norm:.6f}",
        "blur_laplacian": f"{rec.blur:.2f}",
        "excluded": "1" if exclude_set and Path(rel_path).name in exclude_set else "0",
    }


def load_registry(out: Path) -> dict:
    reg_path = out / "processed_videos.json"
    if reg_path.is_file():
        try:
            data = json.loads(reg_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("videos"), list):
                return data
        except Exception:
            safe_print("warning: processed_videos.json unreadable; starting empty")
    return {"videos": []}


def load_manifest_state(out: Path):
    paths: set[str] = set()
    splits_by_video: dict[str, set[str]] = {}
    manifest = out / "manifest.csv"
    if manifest.is_file():
        with open(manifest, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("path"):
                    paths.add(row["path"])
                name = row.get("video_file") or ""
                if name and row.get("split"):
                    splits_by_video.setdefault(name, set()).add(row["split"])
    return paths, splits_by_video


def do_reset_batch(out: Path, batch: str) -> None:
    """Delete one batch's frames + manifest rows. Refuses if labelling exists.

    Safety rules: any ``_annotations.coco.json`` under the output folder
    (written by the labeller) blocks the reset entirely. Only frame paths
    recorded in manifest.csv for this batch are deleted, and every path
    must resolve inside the output folder.
    """
    if not out.is_dir():
        raise SystemExit(f"output folder not found: {out}")
    label_files = sorted(out.rglob("_annotations.coco.json"))
    if label_files:
        listing = "; ".join(str(p) for p in label_files)
        raise SystemExit(
            f"refusing --reset-batch {batch}: labelling files already exist "
            f"({listing}). Frames would lose their labels."
        )
    manifest_path = out / "manifest.csv"
    if not manifest_path.is_file():
        safe_print(f"batch {batch}: no manifest.csv; nothing to reset")
        return
    with open(manifest_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    targets = [r for r in rows if r.get("batch") == batch]
    if not targets:
        safe_print(f"batch {batch}: no manifest rows; nothing to reset")
        return
    deleted = missing = 0
    for row in targets:
        rel = row.get("path") or ""
        dest = (out / rel).resolve()
        try:
            dest.relative_to(out)
        except ValueError:
            raise SystemExit(f"refusing reset: path escapes output folder: {rel}")
        if dest.is_file():
            dest.unlink()
            deleted += 1
        else:
            missing += 1
    remaining = [r for r in rows if r.get("batch") != batch]
    tmp = manifest_path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=MANIFEST_FIELDS, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(remaining)
    tmp.replace(manifest_path)

    remaining_videos = {r.get("video_file") for r in remaining}
    registry = load_registry(out)
    registry["videos"] = [
        entry
        for entry in registry["videos"]
        if not (
            entry.get("batch") == batch
            and entry.get("video_file") not in remaining_videos
        )
    ]
    reg_tmp = out / "processed_videos.json.tmp"
    reg_tmp.write_text(
        json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    reg_tmp.replace(out / "processed_videos.json")

    rejected_root = out.parent / (out.name + "_rejected_examples")
    removed_dirs = 0
    if rejected_root.is_dir():
        for folder in rejected_root.glob(f"{batch}_*"):
            if folder.is_dir():
                shutil.rmtree(folder)
                removed_dirs += 1

    now_iso = datetime.now(timezone.utc).isoformat()
    with open(out / "report.txt", "a", encoding="utf-8") as handle:
        handle.write(
            f"\n===== RESET BATCH {batch} {now_iso} =====\n"
            f"deleted_frames={deleted} missing={missing} "
            f"manifest_rows_removed={len(targets)} "
            f"rejected_example_dirs_removed={removed_dirs}\n"
        )
    safe_print(
        f"reset batch {batch}: deleted={deleted} missing={missing} "
        f"rows_removed={len(targets)} rejected_dirs={removed_dirs}"
    )


def collect_videos(src: Path, include: list[str], split_map: dict | None) -> list[Path]:
    if src.is_file():
        return [src]
    if not src.is_dir():
        raise SystemExit(f"--src not found or not a file/directory: {src}")
    all_videos = sorted(
        (p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS),
        key=lambda p: str(p).lower(),
    )
    if split_map is not None:
        wanted = set(split_map.keys())
        found = {p.name for p in all_videos}
        missing = wanted - found
        if missing:
            raise SystemExit(f"split-map videos not found under --src: {sorted(missing)}")
        return [p for p in all_videos if p.name in wanted]
    if include:
        selected = [
            p
            for p in all_videos
            if any(
                fnmatch.fnmatch(p.name.lower(), pat.lower()) or p.name == pat
                for pat in include
            )
        ]
        if not selected:
            raise SystemExit("no videos matched --include patterns")
        return selected
    return [
        p
        for p in all_videos
        if TT_NAME_RE.search(p.relative_to(src).as_posix())
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", default=None, help="video file or folder (read-only)")
    parser.add_argument(
        "--reset-batch",
        default=None,
        help="delete one batch's frames+rows; refuses if labelling files exist",
    )
    parser.add_argument(
        "--out",
        default=str(Path.home() / "Videos" / "table_tennis_frames"),
        help="output dataset folder (outside the repo)",
    )
    parser.add_argument("--batch", default="batch1")
    parser.add_argument("--split", choices=SPLITS, default=None)
    parser.add_argument("--split-map", default=None, help="JSON {video basename: split}")
    parser.add_argument("--include", action="append", default=[])
    parser.add_argument("--force-video", action="append", default=[])
    parser.add_argument("--every-sec", type=float, default=None)
    parser.add_argument("--max-per-video", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", default=str(Path(__file__).with_name("tt_extract_config.json")))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.reset_batch:
        do_reset_batch(Path(args.out).resolve(), args.reset_batch)
        return
    if not args.src:
        parser.error("--src is required unless --reset-batch is given")

    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if "config_version" not in cfg:
        raise SystemExit("config must contain config_version")
    overrides = {}
    if args.every_sec is not None:
        cfg["every_sec"] = args.every_sec
        overrides["every_sec"] = args.every_sec
    if args.max_per_video is not None:
        cfg["max_per_video"] = args.max_per_video
        overrides["max_per_video"] = args.max_per_video

    src = Path(args.src)
    out = Path(args.out).resolve()
    split_map = None
    if args.split_map:
        raw_map = json.loads(Path(args.split_map).read_text(encoding="utf-8"))
        split_map = {}
        for name, split in raw_map.items():
            if split not in SPLITS:
                raise SystemExit(f"invalid split {split!r} for {name}; use {SPLITS}")
            split_map[Path(name).name] = split

    videos = collect_videos(src, args.include, split_map)
    if not videos:
        raise SystemExit("no table-tennis videos selected")
    safe_print(f"selected {len(videos)} video(s); dry={args.dry_run} batch={args.batch}")

    registry = load_registry(out) if out.is_dir() else {"videos": []}
    manifest_paths, manifest_splits = (
        load_manifest_state(out) if out.is_dir() else (set(), {})
    )
    by_key = {
        (e.get("video_file"), e.get("size_bytes")): e for e in registry["videos"]
    }
    by_name: dict[str, dict] = {}
    for entry in registry["videos"]:
        by_name.setdefault(str(entry.get("video_file")), entry)

    # Resolve + validate splits for ALL videos before touching anything.
    assignments: dict[Path, str | None] = {}
    missing_split: list[str] = []
    for video in videos:
        size = video.stat().st_size
        recorded = None
        entry = by_key.get((video.name, size))
        if entry and entry.get("split"):
            recorded = str(entry["split"])
        elif video.name in manifest_splits:
            recorded_set = manifest_splits[video.name]
            if len(recorded_set) > 1:
                raise SystemExit(f"{video.name}: conflicting old splits {recorded_set}")
            recorded = next(iter(recorded_set))
        assigned = (split_map or {}).get(video.name, args.split)
        if assigned and recorded and assigned != recorded:
            raise SystemExit(
                f"{video.name}: requested split {assigned!r} conflicts with "
                f"existing split {recorded!r}; refusing to change old splits"
            )
        effective = assigned or recorded
        assignments[video] = effective
        if effective is None and not args.dry_run:
            missing_split.append(video.name)
    if missing_split:
        raise SystemExit(
            "no split assigned for: " + ", ".join(sorted(missing_split))
            + " -- ask the user, then pass --split or --split-map"
        )

    force_set = {Path(p).name for p in args.force_video}
    exclude_set = load_exclude_set()
    now_iso = datetime.now(timezone.utc).isoformat()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dry_root = out.parent / (out.name + "_dryrun") / f"{args.batch}_{stamp}"
    rejected_root = (
        out.parent / (out.name + "_rejected_examples") / f"{args.batch}_{stamp}"
    )

    queued_rows: list[dict] = []
    queued_registry: list[dict] = []
    report_sections: list[str] = []
    dry_summaries: list[str] = []

    for video in videos:
        size = video.stat().st_size
        key = (video.name, size)
        split = assignments[video]
        entry = by_key.get(key)
        heading = (
            f"[{video.name}] size={size} split={split} "
            f"config={cfg['config_version']}"
        )
        if not args.dry_run and entry is not None and video.name not in force_set:
            safe_print(f"skip already-processed {video.name}")
            report_sections.append(
                f"{heading}\n  SKIPPED already processed in batch "
                f"{entry.get('batch')} at {entry.get('processed_at')} "
                f"(use --force-video for this file only to re-analyse; "
                "existing frames are never overwritten)"
            )
            continue

        safe_print(f"processing {heading}")
        analysis = analyze_video(video, cfg, args.seed)
        if entry and entry.get("short_name"):
            analysis.short_name = str(entry["short_name"])  # stable old names
        counts = analysis.reject_counts
        pos_count = sum(
            1 for s in analysis.selected if analysis.selected_kind.get(id(s)) == "positive"
        )
        neg_count = len(analysis.selected) - pos_count
        scene_ok = sum(1 for ok in analysis.scene_camera_ok if ok)
        table_ok_count = sum(1 for ok in analysis.scene_table_ok if ok)
        rejected_text = ", ".join(
            f"{k}={v}" for k, v in sorted(counts.items())
        ) or "none"

        if args.dry_run:
            vdir = dry_root / analysis.short_name
            for rec in analysis.selected:
                img = resized_to(
                    frame_at(str(video), rec.t), int(cfg["detection_max_width"])
                )
                dest = vdir / "accepted" / frame_filename(analysis.short_name, rec)
                write_exclusive(dest, img, cfg)
            for reason, examples in sorted(analysis.rejected_examples.items()):
                for rec in examples:
                    img = resized_to(
                        frame_at(str(video), rec.t), int(cfg["detection_max_width"])
                    )
                    dest = (
                        vdir
                        / "rejected"
                        / reason
                        / frame_filename(analysis.short_name, rec)
                    )
                    write_exclusive(dest, img, cfg)
            summary = (
                f"{heading}\n"
                f"  duration={analysis.info.duration:.1f}s fps={analysis.info.fps:.2f} "
                f"res={analysis.info.width}x{analysis.info.height} "
                f"scenes={len(analysis.scenes)} camera_ok={scene_ok} table_ok={table_ok_count} "
                f"events={analysis.event_count}\n"
                f"  sampled={len(analysis.samples)} accepted_pos={pos_count} "
                f"negatives={neg_count}\n  rejected: {rejected_text}"
            )
            safe_print(summary)
            dry_summaries.append(summary)
            continue

        # Preview copies of rejected examples (outside the dataset folders).
        for reason, examples in sorted(analysis.rejected_examples.items()):
            for rec in examples:
                preview = resized_to(
                    frame_at(str(video), rec.t), int(cfg["detection_max_width"])
                )
                dest = (
                    rejected_root
                    / analysis.short_name
                    / reason
                    / frame_filename(analysis.short_name, rec)
                )
                write_exclusive(dest, preview, cfg)

        written = recovered = skipped_existing = 0
        for rec in analysis.selected:
            dest = (
                out
                / str(split)
                / frame_filename(analysis.short_name, rec)
            )
            rel_path = dest.relative_to(out).as_posix()
            if dest.exists():
                skipped_existing += 1
                if rel_path not in manifest_paths:
                    queued_rows.append(
                        manifest_row(analysis, rec, split, rel_path, cfg, args.batch, exclude_set)
                    )
                    manifest_paths.add(rel_path)
                    recovered += 1
                continue
            img = frame_at(str(video), rec.t)
            img = resized_to(img, int(cfg["max_output_width"]))
            if write_exclusive(dest, img, cfg):
                written += 1
                queued_rows.append(
                    manifest_row(analysis, rec, split, rel_path, cfg, args.batch, exclude_set)
                )
                manifest_paths.add(rel_path)
            else:
                skipped_existing += 1

        section = (
            f"{heading} short_name={analysis.short_name}\n"
            f"  duration={analysis.info.duration:.1f}s fps={analysis.info.fps:.2f} "
            f"res={analysis.info.width}x{analysis.info.height} "
            f"scenes={len(analysis.scenes)} camera_ok={scene_ok} table_ok={table_ok_count} "
            f"events={analysis.event_count}\n"
            f"  sampled={len(analysis.samples)} accepted_pos={pos_count} "
            f"negatives={neg_count} written_new={written} "
            f"recovered_rows={recovered} skipped_existing={skipped_existing}\n"
            f"  rejected: {rejected_text}"
        )
        safe_print(section)
        report_sections.append(section)
        queued_registry.append(
            {
                "video_file": video.name,
                "size_bytes": size,
                "short_name": analysis.short_name,
                "batch": args.batch,
                "split": split,
                "config_version": str(cfg["config_version"]),
                "processed_at": now_iso,
                "frames_written_new": written,
                "frames_recovered_rows": recovered,
                "frames_skipped_existing": skipped_existing,
            }
        )

    if args.dry_run:
        dry_root.mkdir(parents=True, exist_ok=True)
        report_text = (
            f"DRY-RUN batch={args.batch} at {now_iso} config={cfg['config_version']} "
            f"seed={args.seed} overrides={overrides or 'none'}\n"
            + "\n\n".join(dry_summaries)
            + "\n"
        )
        (dry_root / "dryrun_report.txt").write_text(report_text, encoding="utf-8")
        safe_print(f"dry-run previews: {dry_root}")
        return

    # Production commit phase: append manifest rows, append report, save registry.
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.csv"
    new_manifest = not manifest_path.is_file() or manifest_path.stat().st_size == 0
    with open(manifest_path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        if new_manifest:
            writer.writeheader()
        writer.writerows(queued_rows)

    report_path = out / "report.txt"
    with open(report_path, "a", encoding="utf-8") as handle:
        handle.write(
            f"\n===== BATCH {args.batch} {now_iso} config={cfg['config_version']} "
            f"seed={args.seed} overrides={overrides or 'none'} =====\n"
        )
        handle.write("\n\n".join(report_sections))
        handle.write("\n")

    if queued_registry:
        merged = {
            (e.get("video_file"), e.get("size_bytes")): e for e in registry["videos"]
        }
        for new_entry in queued_registry:
            merged[(new_entry["video_file"], new_entry["size_bytes"])] = new_entry
        registry["videos"] = sorted(
            merged.values(), key=lambda e: str(e.get("video_file"))
        )
        reg_tmp = out / "processed_videos.json.tmp"
        reg_tmp.write_text(
            json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        reg_tmp.replace(out / "processed_videos.json")

    safe_print(
        f"done: rows_appended={len(queued_rows)} videos={len(videos)} out={out}"
    )


if __name__ == "__main__":
    main()
