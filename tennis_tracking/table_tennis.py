"""Reviewable table-tennis bounce candidates; independent of wall-tennis sessions."""

from __future__ import annotations

import csv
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
    samples: list[Sample] = field(default_factory=list)
    bounces: list[TableBounce] = field(default_factory=list)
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
        session = cls(**data)
        if session.ball_color not in ("white", "orange") or not 0.3 <= session.rally_gap <= 10:
            raise ValueError("Masa tenisi analiz ayarları geçersiz.")
        for b in session.bounces:
            if not math.isfinite(b.t) or not 0 <= b.t <= session.duration:
                raise ValueError("Sekme zamanı video süresinin dışında.")
            if b.kind not in ("unknown", "forehand", "backhand", "serve"):
                raise ValueError("Sekme etiketi geçersiz.")
            for point in (b.image_xy, b.table_xy):
                if len(point) != 2 or not all(math.isfinite(v) and 0 <= v <= 1 for v in point):
                    raise ValueError("Sekme konumu geçersiz.")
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
    result.warnings = ["Deneysel top/sekme takibi: otomatik noktaları videodan kontrol edip onayla."]
    if result.synthetic:
        result.warnings.insert(0, "SENTETİK ÖRNEK: gerçek video doğruluğunu göstermez.")
    detector, tracker, camera = TableBallDetector(result.ball_color), BallTracker(), CameraMonitor()
    moved = False
    for index, t, image in frames(result.video_path, max_width=1280):
        if cancelled():
            raise AnalysisCancelled()
        sample = tracker.update(t, detector.detect(image))
        if index % 15 == 0:
            moved |= camera.update(image)
            progress(min(90, round(90 * t / max(0.01, info.duration))), f"Masa tenisi · {t:.1f} sn")
        sample.reference_ball = camera.reference_point(sample.ball)
        result.samples.append(sample)
    if cancelled():
        raise AnalysisCancelled()
    result.bounces = detect_bounces(result.samples, result.calibration) if not moved else []
    if moved:
        result.warnings.append("Kamera hareket etti; masa konumu geçersiz. Sabit kamerayla tekrar çek.")
    elif camera.drift:
        result.warnings.append("Kamera kayması var; ilk kareye hizalanan sekme konumlarını incele.")
    if info.fps < 50:
        result.warnings.append("Bu kaydın FPS değeri düşük; hızlı sekmeler atlanabilir.")
    observed = sum(s.observed for s in result.samples)
    if observed / max(1, len(result.samples)) < 0.35:
        result.warnings.append("Top görünürlüğü düşük; top rengini, ışığı ve kadrajı kontrol et.")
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
