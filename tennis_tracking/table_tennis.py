"""Reviewable table-tennis bounce candidates; independent of wall-tennis sessions."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from uuid import uuid4

import av
import cv2
import numpy as np

from .analysis import AnalysisCancelled, CameraMonitor
from .detection import BallTracker, Candidate
from .domain import Sample
from .video import frames, probe

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "masa_tenisi_modeli" / "table-nano.pth"
DEFAULT_BALL_CONFIDENCE = 0.3
TEMPORAL_STATIC_RADIUS = 0.004
TEMPORAL_STATIC_MIN_FRAMES = 5
SUPPORTED_DETECTOR_ARCHITECTURES = frozenset(
    {"RFDETRNano", "RFDETRSmall", "RFDETRMedium", "RFDETRBase", "RFDETRLarge"}
)
# Racket tracking / shot-candidate parameters (tune on valid only, never test).
RACKET_MATCH_RADIUS = 0.08
RACKET_MIN_HITS = 2
RACKET_MAX_GAP_S = 0.3
SHOT_MIN_SPEED = 0.2
SHOT_REVERSAL_COS = -0.25
SHOT_SPEED_JUMP_FACTOR = 2.0
SHOT_MAX_DT_S = 0.15
SHOT_MAX_STEP = 0.35
SHOT_RACKET_WINDOW_S = 0.12
SHOT_RACKET_MAX_DIST = 0.06
SHOT_MIN_INTERVAL_S = 0.25


@dataclass
class TableCalibration:
    # Far left, far right, near right, near left. Net divides normalized y at 0.5.
    corners: list[list[float]] = field(default_factory=list)
    target: list[float] = field(default_factory=lambda: [0, 0, 1, 0.5])

    def validate(self):
        pts = np.asarray(self.corners, dtype=np.float32)
        if pts.shape != (4, 2) or not np.isfinite(pts).all() or np.any(pts < 0) or np.any(pts > 1):
            raise ValueError("Masanın dört köşesini seç: uzak sol, uzak sağ, yakın sağ, yakın sol.")
        if not cv2.isContourConvex(pts) or abs(cv2.contourArea(pts)) < 0.01:
            raise ValueError("Masa alanı çok küçük veya köşeler çapraz seçilmiş.")
        if len(self.target) != 4 or not all(math.isfinite(v) for v in self.target):
            raise ValueError("Hedef alanı geçersiz.")
        x0, y0, x1, y1 = self.target
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError("Hedef alanı masa sınırları içinde olmalı.")

    def project(self, xy, inverse=False):
        self.validate()
        table = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
        image = np.float32(self.corners)
        matrix = cv2.getPerspectiveTransform(table, image) if inverse else cv2.getPerspectiveTransform(image, table)
        return cv2.perspectiveTransform(np.float32([[xy]]), matrix)[0, 0].astype(float).tolist()

    def contains(self, xy):
        return cv2.pointPolygonTest(np.float32(self.corners), tuple(xy), False) >= 0


@dataclass
class TableBounce:
    t: float
    image_xy: list[float]
    table_xy: list[float]
    confidence: float = 0.0
    reviewed: bool = False
    included: bool = True
    kind: str = "unknown"
    source: str = "automatic"
    id: str = field(default_factory=lambda: uuid4().hex)


@dataclass
class RacketDetection:
    box: list[float]  # normalized [x0, y0, x1, y1]
    confidence: float = 0.0

    @property
    def center(self):
        x0, y0, x1, y1 = self.box
        return [(x0 + x1) / 2, (y0 + y1) / 2]


@dataclass
class TableShot:
    t: float
    ball_xy: list[float]
    racket_box: list[float]
    confidence: float = 0.0
    reviewed: bool = False
    included: bool = True
    kind: str = "unknown"
    source: str = "automatic"
    id: str = field(default_factory=lambda: uuid4().hex)


@dataclass
class TableSession:
    video_path: str
    calibration: TableCalibration = field(default_factory=TableCalibration)
    id: str = field(default_factory=lambda: uuid4().hex)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    name: str = "Masa tenisi antrenmanı"
    width: int = 0
    height: int = 0
    fps: float = 0
    duration: float = 0
    ball_color: str = "white"
    rally_gap: float = 1.5
    detector_model_path: str = ""
    detector_kind: str = ""
    detector_model_name: str = ""
    detector_model_sha256: str = ""
    detector_model_resolution: int = 0
    detector_confidence: float = DEFAULT_BALL_CONFIDENCE
    racket_confidence: float = DEFAULT_BALL_CONFIDENCE
    temporal_filter: bool = True
    samples: list[Sample] = field(default_factory=list)
    bounces: list[TableBounce] = field(default_factory=list)
    shots: list[TableShot] = field(default_factory=list)
    racket_detections: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    synthetic: bool = False
    sport: str = "table_tennis"
    schema_version: int = 1

    def summary(self):
        included = sorted((b for b in self.bounces if b.included), key=lambda b: b.t)
        reviewed = [b for b in included if b.reviewed]
        x0, y0, x1, y1 = self.calibration.target
        hits = sum(x0 <= b.table_xy[0] <= x1 and y0 <= b.table_xy[1] <= y1 for b in reviewed)
        groups = []
        for bounce in included:
            if not groups or bounce.t - groups[-1][-1].t > self.rally_gap:
                groups.append([])
            groups[-1].append(bounce)
        # Single isolated candidates do not make a rally.
        rallies = [group for group in groups if len(group) >= 2]
        return {
            "candidates": len(included), "reviewed": len(reviewed), "pending": len(included) - len(reviewed),
            "hits": hits, "hit_rate": round(100 * hits / len(reviewed), 1) if reviewed else None,
            "near": sum(b.table_xy[1] >= 0.5 for b in reviewed),
            "far": sum(b.table_xy[1] < 0.5 for b in reviewed),
            "rallies": len(rallies), "longest": max((len(g) for g in rallies), default=0),
            "shot_candidates": sum(1 for s in self.shots if s.included),
            "shots_reviewed": sum(1 for s in self.shots if s.included and s.reviewed),
        }

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        data = deepcopy(data)
        if data.get("sport") != "table_tennis" or data.get("schema_version") != 1:
            raise ValueError("Bu dosya desteklenen bir masa tenisi oturumu değil.")
        data["calibration"] = TableCalibration(**data["calibration"])
        data["calibration"].validate()
        data["samples"] = [Sample(**s) for s in data.get("samples", [])]
        data["bounces"] = [TableBounce(**b) for b in data.get("bounces", [])]
        data["shots"] = [TableShot(**s) for s in data.get("shots", [])]
        session = cls(**data)
        if session.ball_color not in ("white", "orange") or not 0.3 <= session.rally_gap <= 10:
            raise ValueError("Masa tenisi analiz ayarları geçersiz.")
        if (
            not math.isfinite(session.detector_confidence)
            or not 0 < session.detector_confidence <= 1
            or not math.isfinite(session.racket_confidence)
            or not 0 < session.racket_confidence <= 1
            or not isinstance(session.detector_model_resolution, int)
            or isinstance(session.detector_model_resolution, bool)
            or session.detector_model_resolution < 0
            or session.detector_kind not in ("", "rfdetr", "color")
            or not isinstance(session.temporal_filter, bool)
        ):
            raise ValueError("Dedektör ayarları geçersiz.")
        sha = session.detector_model_sha256
        if sha and (len(sha) != 64 or any(c not in "0123456789abcdefABCDEF" for c in sha)):
            raise ValueError("Dedektör SHA256 geçersiz.")
        for b in session.bounces:
            if not math.isfinite(b.t) or not 0 <= b.t <= session.duration:
                raise ValueError("Sekme zamanı video süresinin dışında.")
            if b.kind not in ("unknown", "forehand", "backhand", "serve"):
                raise ValueError("Sekme etiketi geçersiz.")
            for point in (b.image_xy, b.table_xy):
                if len(point) != 2 or not all(math.isfinite(v) and 0 <= v <= 1 for v in point):
                    raise ValueError("Sekme konumu geçersiz.")
        for shot in session.shots:
            if not math.isfinite(shot.t) or not 0 <= shot.t <= session.duration:
                raise ValueError("Şut zamanı video süresinin dışında.")
            if shot.kind not in ("unknown", "forehand", "backhand", "serve"):
                raise ValueError("Şut etiketi geçersiz.")
            if len(shot.ball_xy) != 2 or not all(
                math.isfinite(v) and 0 <= v <= 1 for v in shot.ball_xy
            ):
                raise ValueError("Şut top konumu geçersiz.")
            box = shot.racket_box
            if len(box) != 4 or not all(math.isfinite(v) and 0 <= v <= 1 for v in box):
                raise ValueError("Şut raket kutusu geçersiz.")
            if box[2] < box[0] or box[3] < box[1]:
                raise ValueError("Şut raket kutusu geçersiz.")
        for det in session.racket_detections:
            if not isinstance(det, dict) or not math.isfinite(float(det.get("t", float("nan")))):
                raise ValueError("Raket algılama kaydı geçersiz.")
            for box in det.get("boxes", []):
                if len(box) != 4 or not all(math.isfinite(v) and 0 <= v <= 1 for v in box):
                    raise ValueError("Raket algılama kutusu geçersiz.")
        return session


class TableBallDetector:
    def __init__(self, color):
        if color not in ("white", "orange"):
            raise ValueError("Beyaz veya turuncu top seç.")
        self.color = color
        self.background = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=20, detectShadows=False)

    def detect(self, image):
        h, w = image.shape[:2]
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        low, high = ((0, 0, 155), (179, 65, 255)) if self.color == "white" else ((3, 100, 90), (28, 255, 255))
        mask = cv2.inRange(hsv, np.uint8(low), np.uint8(high))
        mask = cv2.bitwise_and(mask, self.background.apply(image))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            (x, y), radius = cv2.minEnclosingCircle(contour)
            if not 2 <= area <= min(600, w * h * 0.001) or not 1 <= radius <= w * 0.025:
                continue
            fill = area / (math.pi * radius**2)
            if fill >= 0.3:
                candidates.append(Candidate([x / w, y / h], radius / w, min(0.75, 0.35 + fill * 0.4)))
        return candidates

    def detect_all(self, image):
        """Color fallback has no racket class; rackets are always empty."""
        return self.detect(image), []


def verify_model_files(model_path):
    """Validate a detector bundle and return its parsed metadata.

    The .json sibling is the source of truth for architecture, resolution
    and class ids; the .pth bytes must match its SHA256 fingerprint.
    Raises FileNotFoundError or ValueError on any problem.
    """
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model dosyası yok: {path}")
    meta_path = path.with_suffix(".json")
    if not meta_path.is_file():
        raise FileNotFoundError(f"Model JSON dosyası yok: {meta_path}")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Model JSON okunamadı: {exc}") from exc
    architecture = str(meta.get("architecture", ""))
    if architecture not in SUPPORTED_DETECTOR_ARCHITECTURES:
        raise ValueError(f"Desteklenmeyen model mimarisi: {architecture!r}")
    class_ids = meta.get("class_ids")
    if not isinstance(class_ids, dict) or "ball" not in class_ids or "racket" not in class_ids:
        raise ValueError("Model JSON içinde ball/racket sınıf kimlikleri yok.")
    try:
        ball_id, racket_id = int(class_ids["ball"]), int(class_ids["racket"])
    except (TypeError, ValueError) as exc:
        raise ValueError("Model sınıf kimlikleri geçersiz.") from exc
    if ball_id < 0 or racket_id < 0 or ball_id == racket_id:
        raise ValueError("Model sınıf kimlikleri geçersiz.")
    resolution = meta.get("resolution")
    if not isinstance(resolution, int) or isinstance(resolution, bool) or resolution <= 0:
        raise ValueError("Model çözünürlüğü geçersiz.")
    expected = str(meta.get("sha256", "")).lower()
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError("Model JSON SHA256 geçersiz.")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest().lower() != expected:
        raise ValueError("Model SHA256 uyuşmuyor; model reddedildi.")
    meta["sha256"] = expected
    meta["ball_id"] = ball_id
    meta["racket_id"] = racket_id
    return meta


class TableRFDETRDetector:
    """Ball+racket detector backed by a trained RF-DETR bundle (primary).

    Architecture, resolution and class ids all come from the verified
    JSON metadata. ``detect_all`` runs the model once per frame and
    returns ball candidates plus racket detections from that single pass.
    """

    def __init__(
        self,
        model_path,
        confidence=DEFAULT_BALL_CONFIDENCE,
        racket_confidence=DEFAULT_BALL_CONFIDENCE,
        meta=None,
    ):
        self.model_path = Path(model_path)
        self.meta = meta if meta is not None else verify_model_files(self.model_path)
        self.confidence = float(confidence)
        self.racket_confidence = float(racket_confidence)
        if (
            not math.isfinite(self.confidence)
            or not 0 < self.confidence <= 1
            or not math.isfinite(self.racket_confidence)
            or not 0 < self.racket_confidence <= 1
        ):
            raise ValueError("Dedektör güven eşiği geçersiz.")
        self.model_name = self.model_path.name
        self.sha256 = str(self.meta.get("sha256", "")).lower()
        self.resolution = int(self.meta["resolution"])
        self.ball_id = int(self.meta.get("ball_id", self.meta["class_ids"]["ball"]))
        self.racket_id = int(self.meta.get("racket_id", self.meta["class_ids"]["racket"]))
        try:
            import rfdetr
        except ImportError as exc:
            raise RuntimeError(
                "RF-DETR kurulu değil (pip install -e \".[ai]\")."
            ) from exc
        cls = getattr(rfdetr, str(self.meta["architecture"]), None)
        if cls is None:
            raise ValueError(f"RF-DETR sınıfı bulunamadı: {self.meta['architecture']!r}")
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
        self.model = cls(
            pretrain_weights=str(self.model_path),
            device=device,
            resolution=self.resolution,
        )

    def detect_all(self, image):
        height, width = image.shape[:2]
        detections = self.model.predict(
            cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
            threshold=min(self.confidence, self.racket_confidence),
        )
        balls, rackets = [], []
        for box, score, class_id in zip(
            detections.xyxy, detections.confidence, detections.class_id
        ):
            x0, y0, x1, y1 = (float(v) for v in box)
            if int(class_id) == self.ball_id and float(score) >= self.confidence:
                balls.append(
                    Candidate(
                        [(x0 + x1) / (2 * width), (y0 + y1) / (2 * height)],
                        float(max((x1 - x0 + y1 - y0) / (4 * width), 0.001)),
                        float(score),
                    )
                )
            elif int(class_id) == self.racket_id and float(score) >= self.racket_confidence:
                rackets.append(
                    RacketDetection(
                        [
                            min(1.0, max(0.0, x0 / width)),
                            min(1.0, max(0.0, y0 / height)),
                            min(1.0, max(0.0, x1 / width)),
                            min(1.0, max(0.0, y1 / height)),
                        ],
                        float(score),
                    )
                )
        return balls, rackets

    def detect(self, image):
        return self.detect_all(image)[0]


class TemporalBallFilter:
    """Suppress ball candidates that stay in one place over consecutive frames.

    Logos, lights and other static objects produce persistent detections at
    (nearly) the same normalized position. A candidate whose streak of
    near-identical positions reaches ``min_frames`` is dropped. Track
    selection among several candidates is left to BallTracker, which picks
    the candidate closest to the predicted trajectory.
    """

    def __init__(
        self,
        enabled=True,
        radius=TEMPORAL_STATIC_RADIUS,
        min_frames=TEMPORAL_STATIC_MIN_FRAMES,
    ):
        self.enabled = enabled
        self.radius = float(radius)
        self.min_frames = int(min_frames)
        self._tracks = []

    def reset(self):
        self._tracks = []

    def apply(self, candidates):
        if not self.enabled:
            return list(candidates)
        kept = []
        new_tracks = []
        used = set()
        for cand in sorted(candidates, key=lambda c: -c.confidence):
            pos = np.asarray(cand.xy, dtype=float)
            best_index, best_distance = None, math.inf
            for index, (track_pos, _streak) in enumerate(self._tracks):
                if index in used:
                    continue
                distance = float(np.linalg.norm(pos - track_pos))
                if distance < best_distance:
                    best_index, best_distance = index, distance
            if best_index is not None and best_distance <= self.radius:
                streak = self._tracks[best_index][1] + 1
                used.add(best_index)
            else:
                streak = 1
            new_tracks.append((pos, streak))
            if streak < self.min_frames:
                kept.append(cand)
        self._tracks = new_tracks
        return kept


class RacketTracker:
    """Keep racket detections that persist across consecutive frames.

    Each detection is matched to the nearest existing track (by box
    center); tracks unseen for longer than ``max_gap_s`` expire, and
    tracks with fewer than ``min_hits`` sightings are transient noise and
    never reported.
    """

    def __init__(
        self,
        match_radius=RACKET_MATCH_RADIUS,
        min_hits=RACKET_MIN_HITS,
        max_gap_s=RACKET_MAX_GAP_S,
    ):
        self.match_radius = float(match_radius)
        self.min_hits = int(min_hits)
        self.max_gap_s = float(max_gap_s)
        self._tracks = []

    def reset(self):
        self._tracks = []

    def update(self, t, detections):
        self._tracks = [
            track for track in self._tracks if t - track["last_t"] <= self.max_gap_s
        ]
        original_count = len(self._tracks)
        confirmed = []
        used = set()
        for det in sorted(detections, key=lambda d: -d.confidence):
            center = np.asarray(det.center, dtype=float)
            best_index, best_distance = None, math.inf
            for index in range(original_count):
                if index in used:
                    continue
                distance = float(np.linalg.norm(center - self._tracks[index]["center"]))
                if distance < best_distance:
                    best_index, best_distance = index, distance
            if best_index is not None and best_distance <= self.match_radius:
                track = self._tracks[best_index]
                track["box"] = list(det.box)
                track["center"] = center
                track["hits"] += 1
                track["last_t"] = float(t)
                used.add(best_index)
            else:
                track = {
                    "box": list(det.box),
                    "center": center,
                    "hits": 1,
                    "last_t": float(t),
                }
                self._tracks.append(track)
            if track["hits"] >= self.min_hits:
                confirmed.append(det)
        return confirmed


def resolve_model_path(session) -> Path:
    raw = str(getattr(session, "detector_model_path", "") or "")
    path = Path(raw) if raw else DEFAULT_MODEL_PATH
    return path if path.is_absolute() else ROOT_DIR / path


def build_table_detector(session):
    """Return (detector, info, warnings); RF-DETR first, color fallback."""
    info = {
        "detector_kind": "color",
        "detector_model_name": "",
        "detector_model_sha256": "",
        "detector_model_resolution": 0,
    }
    path = resolve_model_path(session)
    info["detector_model_name"] = path.name
    if getattr(session, "synthetic", False):
        return TableBallDetector(session.ball_color), info, []
    try:
        meta = verify_model_files(path)
        info["detector_model_sha256"] = str(meta.get("sha256", "")).lower()
        info["detector_model_resolution"] = int(meta["resolution"])
        detector = TableRFDETRDetector(
            path,
            confidence=session.detector_confidence,
            racket_confidence=session.racket_confidence,
            meta=meta,
        )
        info["detector_kind"] = "rfdetr"
        return detector, info, []
    except Exception as exc:
        message = (
            f"RF-DETR modeli yüklenemedi ({exc}); "
            "renk tabanlı yedek dedektör kullanılıyor."
        )
        return TableBallDetector(session.ball_color), info, [message]


def detect_bounces(samples: list[Sample], calibration: TableCalibration):
    """Observed downward-to-upward turns inside the table projection are candidates only."""
    calibration.validate()
    observed = [s for s in samples if s.observed and s.ball is not None]
    result = []
    for i in range(1, len(observed) - 1):
        before, current, after = observed[i - 1:i + 2]
        dt0, dt1 = current.t - before.t, after.t - current.t
        if not (0.005 <= dt0 <= 0.08 and 0.005 <= dt1 <= 0.08):
            continue
        p0, p, p1 = map(lambda s: np.asarray(s.ball), (before, current, after))
        if max(np.linalg.norm(p - p0), np.linalg.norm(p1 - p)) > 0.18:
            continue
        down, up = (p[1] - p0[1]) / dt0, (p[1] - p1[1]) / dt1
        point = current.reference_ball or current.ball
        if min(down, up) < 0.035 or not calibration.contains(point):
            continue
        xy = calibration.project(point)
        if not all(0 <= v <= 1 for v in xy):
            continue
        candidate = TableBounce(current.t, list(point), xy, min(0.8, current.confidence))
        if result and candidate.t - result[-1].t < 0.12:
            if candidate.confidence > result[-1].confidence:
                result[-1] = candidate
        else:
            result.append(candidate)
    return result


def _point_box_distance(point, box):
    dx = max(box[0] - point[0], 0.0, point[0] - box[2])
    dy = max(box[1] - point[1], 0.0, point[1] - box[3])
    return math.hypot(dx, dy)


def detect_shots(frames, calibration: TableCalibration):
    """Shot candidates from ball-trajectory reversals near a racket.

    ``frames`` is a time-ordered list of dicts with keys ``t``, ``ball``
    (normalized xy or None), ``conf`` and ``rackets`` (normalized boxes).
    A candidate needs a sharp direction/speed change of the observed ball
    and a confirmed racket box within ``SHOT_RACKET_MAX_DIST`` in the
    neighbouring frames. Downward-to-upward reversals on the table
    polygon are bounces, not shots, and stay excluded here.
    Returns (shots, stats).
    """
    calibration.validate()
    observed = [f for f in frames if f.get("ball") is not None]
    stats = {"reversals": 0, "bounce_like_excluded": 0, "rejected_no_racket": 0}
    candidates = []
    for i in range(1, len(observed) - 1):
        prev_f, cur_f, next_f = observed[i - 1], observed[i], observed[i + 1]
        dt_in = cur_f["t"] - prev_f["t"]
        dt_out = next_f["t"] - cur_f["t"]
        if not (0 < dt_in <= SHOT_MAX_DT_S and 0 < dt_out <= SHOT_MAX_DT_S):
            continue
        p0 = np.asarray(prev_f["ball"], dtype=float)
        p = np.asarray(cur_f["ball"], dtype=float)
        p1 = np.asarray(next_f["ball"], dtype=float)
        if max(np.linalg.norm(p - p0), np.linalg.norm(p1 - p)) > SHOT_MAX_STEP:
            continue
        v_in = (p - p0) / dt_in
        v_out = (p1 - p) / dt_out
        speed_in = float(np.linalg.norm(v_in))
        speed_out = float(np.linalg.norm(v_out))
        if min(speed_in, speed_out) < SHOT_MIN_SPEED:
            continue
        dot = float(np.dot(v_in, v_out))
        cos = dot / (speed_in * speed_out) if speed_in and speed_out else 0.0
        ratio = max(speed_in, speed_out) / max(min(speed_in, speed_out), 1e-9)
        sharp = cos <= SHOT_REVERSAL_COS or (dot < 0 and ratio >= SHOT_SPEED_JUMP_FACTOR)
        if not sharp:
            continue
        stats["reversals"] += 1
        point = list(cur_f["ball"])
        if v_in[1] > 0.02 and v_out[1] < -0.02 and calibration.contains(point):
            stats["bounce_like_excluded"] += 1
            continue
        best_box, best_dist = None, math.inf
        for frame in frames:
            if abs(frame["t"] - cur_f["t"]) > SHOT_RACKET_WINDOW_S:
                continue
            for box in frame.get("rackets", []):
                dist = _point_box_distance(point, box)
                if dist < best_dist:
                    best_box, best_dist = list(box), dist
        if best_box is None or best_dist > SHOT_RACKET_MAX_DIST:
            stats["rejected_no_racket"] += 1
            continue
        conf = float(cur_f.get("conf", 0.5) or 0.5)
        if SHOT_RACKET_MAX_DIST > 0:
            conf *= 1.0 - 0.3 * (best_dist / SHOT_RACKET_MAX_DIST)
        candidates.append(
            TableShot(
                t=float(cur_f["t"]),
                ball_xy=[float(point[0]), float(point[1])],
                racket_box=best_box,
                confidence=min(0.95, conf),
            )
        )
    merged = []
    for shot in sorted(candidates, key=lambda s: s.t):
        if merged and shot.t - merged[-1].t < SHOT_MIN_INTERVAL_S:
            if shot.confidence > merged[-1].confidence:
                merged[-1] = shot
            continue
        merged.append(shot)
    stats["candidates"] = len(merged)
    return merged, stats


def analyze_table(session, progress=lambda value, message: None, cancelled=lambda: False):
    # Work on a copy so cancellation never destroys a reviewed session.
    result = deepcopy(session)
    result.calibration.validate()
    if result.ball_color not in ("white", "orange"):
        raise ValueError("Geçerli bir top rengi seç.")
    info = probe(result.video_path)
    result.width, result.height, result.fps, result.duration = info.width, info.height, info.fps, info.duration
    result.id = uuid4().hex
    result.created_at = datetime.now(timezone.utc).isoformat()
    result.samples = []
    result.shots = []
    result.racket_detections = []
    result.warnings = ["Deneysel top/sekme takibi: otomatik noktaları videodan kontrol edip onayla."]
    if result.synthetic:
        result.warnings.insert(0, "SENTETİK ÖRNEK: gerçek video doğruluğunu göstermez.")
    detector, det_info, det_warnings = build_table_detector(result)
    result.detector_kind = det_info["detector_kind"]
    result.detector_model_name = det_info["detector_model_name"]
    result.detector_model_sha256 = det_info["detector_model_sha256"]
    result.detector_model_resolution = det_info["detector_model_resolution"]
    result.warnings.extend(det_warnings)
    if result.detector_kind == "rfdetr":
        result.warnings.append(
            f"RF-DETR: {result.detector_model_name} "
            f"(çözünürlük {result.detector_model_resolution}, "
            f"top eşiği {result.detector_confidence:g}, "
            f"raket eşiği {result.racket_confidence:g}, "
            f"zamansal filtre {'açık' if result.temporal_filter else 'kapalı'})."
        )
    temporal = TemporalBallFilter(enabled=result.temporal_filter)
    racket_tracker = RacketTracker()
    tracker, camera = BallTracker(), CameraMonitor()
    shot_frames = []
    moved = False
    for index, t, image in frames(result.video_path, max_width=1280):
        if cancelled():
            raise AnalysisCancelled()
        ball_candidates, racket_dets = detector.detect_all(image)
        sample = tracker.update(t, temporal.apply(ball_candidates))
        confirmed_rackets = racket_tracker.update(t, racket_dets)
        if confirmed_rackets:
            result.racket_detections.append(
                {
                    "t": float(t),
                    "boxes": [list(d.box) for d in confirmed_rackets],
                    "confidences": [float(d.confidence) for d in confirmed_rackets],
                }
            )
        shot_frames.append(
            {
                "t": float(t),
                "ball": list(sample.ball)
                if sample.observed and sample.ball is not None
                else None,
                "conf": float(sample.confidence) if sample.observed else 0.0,
                "rackets": [list(d.box) for d in confirmed_rackets],
            }
        )
        if index % 15 == 0:
            moved |= camera.update(image)
            progress(min(90, round(90 * t / max(0.01, info.duration))), f"Masa tenisi · {t:.1f} sn")
        sample.reference_ball = camera.reference_point(sample.ball)
        result.samples.append(sample)
    if cancelled():
        raise AnalysisCancelled()
    result.bounces = detect_bounces(result.samples, result.calibration) if not moved else []
    if moved:
        result.shots = []
        shot_stats = {"reversals": 0, "bounce_like_excluded": 0, "rejected_no_racket": 0}
    else:
        result.shots, shot_stats = detect_shots(shot_frames, result.calibration)
    if moved:
        result.warnings.append("Kamera hareket etti; masa konumu geçersiz. Sabit kamerayla tekrar çek.")
    elif camera.drift:
        result.warnings.append("Kamera kayması var; ilk kareye hizalanan sekme konumlarını incele.")
    if info.fps < 50:
        result.warnings.append("Bu kaydın FPS değeri düşük; hızlı sekmeler atlanabilir.")
    observed = sum(s.observed for s in result.samples)
    if observed / max(1, len(result.samples)) < 0.35:
        result.warnings.append("Top görünürlüğü düşük; top rengini, ışığı ve kadrajı kontrol et.")
    if shot_stats.get("rejected_no_racket"):
        result.warnings.append(
            f"{shot_stats['rejected_no_racket']} top yön değişimi, yakınında raket "
            "bulunamadığı için şut sayılmadı."
        )
    if not result.racket_detections:
        result.warnings.append(
            "Raket algılanmadı; şut adayları oluşturulamadı. "
            "Kamera açısını ve raket eşiğini kontrol et."
        )
    if not result.bounces:
        result.warnings.append("Sekme adayı bulunamadı; temas karesine gidip elle ekleyebilirsin.")
    progress(100, "Masa tenisi analizi hazır.")
    return result


class TableStore:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def save(self, session):
        if not session.id.isalnum():
            raise ValueError("Oturum kimliği geçersiz.")
        dst = self.root / f"{session.id}.json"
        temp = dst.with_suffix(".tmp")
        temp.write_text(json.dumps(session.to_dict(), ensure_ascii=False, allow_nan=False), encoding="utf-8")
        temp.replace(dst)

    def load(self, session_id):
        if not session_id.isalnum():
            raise ValueError("Oturum kimliği geçersiz.")
        return TableSession.from_dict(json.loads((self.root / f"{session_id}.json").read_text("utf-8")))

    def delete(self, session_id):
        if not session_id or not session_id.isalnum():
            raise ValueError("Oturum kimliği geçersiz.")
        path = self.root / f"{session_id}.json"
        if path.is_symlink() or path.resolve() != self.root.resolve() / path.name:
            raise ValueError("Oturum dosyasının konumu geçersiz.")
        path.unlink(missing_ok=True)

    def list(self):
        sessions = []
        for path in self.root.glob("*.json"):
            try:
                obj = json.loads(path.read_text("utf-8"))
                if isinstance(obj, dict) and obj.get("sport") == "table_tennis":
                    sessions.append((obj["id"], obj["name"], obj["created_at"]))
            except (ValueError, KeyError, OSError):
                continue
        return sorted(sessions, key=lambda row: row[2], reverse=True)


def export_table_csv(session, path):
    with Path(path).open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "time_s", "table_x", "table_y", "kind", "source", "reviewed", "included"])
        for b in session.bounces:
            writer.writerow([b.id, b.t, *b.table_xy, b.kind, b.source, b.reviewed, b.included])


def export_shots_csv(session, path):
    with Path(path).open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "id", "time_s", "ball_x", "ball_y",
                "racket_x0", "racket_y0", "racket_x1", "racket_y1",
                "confidence", "kind", "source", "reviewed", "included",
            ]
        )
        for shot in session.shots:
            writer.writerow(
                [
                    shot.id, shot.t, *shot.ball_xy, *shot.racket_box,
                    shot.confidence, shot.kind, shot.source,
                    shot.reviewed, shot.included,
                ]
            )


def create_table_demo(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "table-tennis-demo.mp4"
    if path.exists():
        # A previous example may still be open in the video player on Windows.
        path = folder / f"table-tennis-demo-{uuid4().hex[:8]}.mp4"
    cal = TableCalibration([[0.25, 0.3], [0.75, 0.3], [0.9, 0.85], [0.1, 0.85]])
    session = TableSession(str(path.resolve()), cal, name="Örnek · sentetik masa tenisi", width=960,
                           height=540, fps=60, duration=4.4, synthetic=True)
    session.warnings = ["SENTETİK ÖRNEK: etiketler arayüz içindir; gerçek video doğruluğunu göstermez."]
    with av.open(str(path), "w") as output:
        stream = output.add_stream("libx264", rate=60)
        stream.width, stream.height, stream.pix_fmt = 960, 540, "yuv420p"
        stream.options = {"preset": "ultrafast", "crf": "18"}
        for i in range(264):
            t = i / 60
            xy = [0.5 + 0.18 * math.sin(t * 2),
                  0.58 + 0.10 * math.sin(t * 2) - 0.22 * abs((t - 0.2) % 0.8 - 0.4) / 0.4]
            image = np.full((540, 960, 3), (39, 41, 38), np.uint8)
            polygon = (np.asarray(cal.corners) * [960, 540]).astype(np.int32)
            cv2.fillConvexPoly(image, polygon, (126, 91, 35))
            cv2.polylines(image, [polygon], True, (235, 240, 235), 3)
            net = np.asarray([cal.project([0, 0.5], True), cal.project([1, 0.5], True)])
            net = (net * [960, 540]).astype(int)
            cv2.line(image, tuple(net[0]), tuple(net[1]), (215, 220, 215), 2)
            cv2.circle(image, (round(xy[0] * 960), round(xy[1] * 540)), 5, (250, 250, 250), -1)
            cv2.putText(image, "SYNTHETIC TABLE TENNIS DEMO", (25, 35), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (225, 225, 225), 1, cv2.LINE_AA)
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            frame.pts, frame.time_base = i, Fraction(1, 60)
            for packet in stream.encode(frame):
                output.mux(packet)
            session.samples.append(Sample(t, xy, observed=True, confidence=1))
        for packet in stream.encode():
            output.mux(packet)
    for t in (0.6, 1.4, 2.2, 3.0, 3.8):
        xy = [0.5 + 0.18 * math.sin(t * 2), 0.58 + 0.10 * math.sin(t * 2)]
        session.bounces.append(TableBounce(t, xy, cal.project(xy), 1, True, source="synthetic"))
    return session
