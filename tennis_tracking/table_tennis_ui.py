from __future__ import annotations

import json
from bisect import bisect_right
from copy import deepcopy
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer, QVideoFrame, QVideoSink
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QStyle,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .table_tennis import (
    DEFAULT_MODEL_PATH,
    TableBounce,
    TableCalibration,
    TableSession,
    TableShot,
    TableStore,
    analyze_table,
    create_table_demo,
    export_shots_csv,
    export_table_csv,
    resolve_model_path,
)
from .video import frame_at, probe
from .widgets import GREEN, LIME, MetricCard, VideoCanvas, as_qimage

KINDS = {"unknown": "Belirsiz", "forehand": "Forehand", "backhand": "Backhand", "serve": "Servis"}
TARGETS = [[0, 0, 1, 0.5], [0, 0.5, 1, 1], [0, 0, 1, 1]]


def action(text, callback, primary=False):
    widget = QPushButton(text)
    widget.clicked.connect(callback)
    if primary:
        widget.setObjectName("primary")
    return widget


class TableCanvas(VideoCanvas):
    def __init__(self):
        self._racket_times = []
        self.selected_shot_id = None
        super().__init__()
        self.setMinimumSize(340, 220)
        self.selected_id = None

    def set_session(self, session):
        super().set_session(session)
        detections = session.racket_detections if session else []
        self._racket_times = [float(d.get("t", 0.0)) for d in detections]

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor("#173e32"))
        if self.image.isNull():
            painter.setPen(QColor("#eef2df"))
            painter.drawText(self.rect().adjusted(20, 20, -20, -20), Qt.AlignCenter | Qt.TextWordWrap,
                             "Masa tenisi videonu yükle\nMasanın tamamı ve topun uçuşu kadrajda olsun.")
            return
        rect = self.image_rect()
        painter.drawImage(rect, self.image)

        def point(xy):
            return QPointF(rect.x() + xy[0] * rect.width(), rect.y() + xy[1] * rect.height())

        corners = self.points if self.mode == "calibrate" else self.session.calibration.corners
        painter.setPen(QPen(LIME, 2))
        polygon = QPolygonF([point(p) for p in corners])
        if len(corners) == 4:
            painter.drawPolygon(polygon)
        elif corners:
            painter.drawPolyline(polygon)
        for index, p in enumerate(corners):
            pos = point(p)
            painter.setBrush(GREEN)
            painter.drawEllipse(pos, 9, 9)
            painter.setPen(Qt.white)
            painter.drawText(QRectF(pos.x() - 9, pos.y() - 9, 18, 18), Qt.AlignCenter, str(index + 1))
            painter.setPen(LIME)
        if len(corners) == 4 and self.mode != "calibrate":
            cal = self.session.calibration
            x0, y0, x1, y1 = cal.target
            target = QPolygonF([point(cal.project(p, True)) for p in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])
            painter.setBrush(QColor(220, 232, 149, 35))
            painter.setPen(QPen(LIME, 2, Qt.DashLine))
            painter.drawPolygon(target)
        if self._times:
            index = bisect_right(self._times, self.t) - 1
            if index >= 0 and abs(self._times[index] - self.t) < 0.12:
                previous = None
                for sample in self.session.samples[max(0, index - 10):index + 1]:
                    if sample.ball and sample.observed:
                        pos = point(sample.ball)
                        painter.setPen(QPen(LIME, 2))
                        if previous is not None:
                            painter.drawLine(previous, pos)
                        painter.setBrush(LIME)
                        painter.drawEllipse(pos, 4, 4)
                        previous = pos
                    else:
                        previous = None
        selected = next((b for b in self.session.bounces if b.id == self.selected_id), None)
        if selected and abs(selected.t - self.t) < 0.15:
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(QColor("#ffbf69"), 3))
            painter.drawEllipse(point(selected.image_xy), 12, 12)
        if self._racket_times and self.session:
            rindex = bisect_right(self._racket_times, self.t) - 1
            nearest = None
            for candidate_index in (rindex, rindex + 1):
                if 0 <= candidate_index < len(self._racket_times):
                    if nearest is None or abs(
                        self._racket_times[candidate_index] - self.t
                    ) < abs(self._racket_times[nearest] - self.t):
                        nearest = candidate_index
            if nearest is not None and abs(self._racket_times[nearest] - self.t) <= 0.12:
                painter.setBrush(Qt.NoBrush)
                painter.setPen(QPen(QColor("#ffb703"), 2))
                for box in self.session.racket_detections[nearest].get("boxes", []):
                    painter.drawRect(QRectF(point(box[:2]), point(box[2:])))
        shot = next(
            (s for s in self.session.shots if s.id == self.selected_shot_id), None
        ) if self.session else None
        if shot and abs(shot.t - self.t) < 0.15:
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(QColor("#ef476f"), 3))
            painter.drawEllipse(point(shot.ball_xy), 12, 12)
            box = shot.racket_box
            painter.drawRect(QRectF(point(box[:2]), point(box[2:])))


class TableMap(QWidget):
    target_changed = Signal(list)
    bounce_clicked = Signal(str)

    def __init__(self):
        super().__init__()
        self.session = None
        self.drag_start = None
        self.drag_end = None
        self.setMinimumSize(240, 210)
        self.setMaximumHeight(270)
        self.setToolTip("Hedef alanını sürükleyerek seç. Sekme noktasına tıklayarak videoda incele.")

    def plot_rect(self):
        # Orientation matches the camera: far edge at top, near edge at bottom.
        area = QRectF(self.rect()).adjusted(28, 28, -28, -28)
        width = min(area.width(), area.height() * 0.8)
        return QRectF(area.center().x() - width / 2, area.y(), width, area.height())

    def point(self, xy):
        r = self.plot_rect()
        return QPointF(r.x() + xy[0] * r.width(), r.y() + xy[1] * r.height())

    def normalized(self, pos):
        r = self.plot_rect()
        return [min(1, max(0, (pos.x() - r.x()) / r.width())),
                min(1, max(0, (pos.y() - r.y()) / r.height()))]

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton or not self.session or not self.plot_rect().contains(event.position()):
            return
        visible = [b for b in self.session.bounces if b.included]
        if visible:
            closest = min(visible, key=lambda b: (self.point(b.table_xy) - event.position()).manhattanLength())
            if (self.point(closest.table_xy) - event.position()).manhattanLength() < 12:
                self.bounce_clicked.emit(closest.id)
                return
        self.drag_start = self.drag_end = self.normalized(event.position())

    def mouseMoveEvent(self, event):
        if self.drag_start is not None:
            self.drag_end = self.normalized(event.position())
            self.update()

    def mouseReleaseEvent(self, event):
        if self.drag_start is None or event.button() != Qt.LeftButton:
            return
        end = self.normalized(event.position())
        target = [min(self.drag_start[0], end[0]), min(self.drag_start[1], end[1]),
                  max(self.drag_start[0], end[0]), max(self.drag_start[1], end[1])]
        self.drag_start = self.drag_end = None
        if target[2] - target[0] > 0.03 and target[3] - target[1] > 0.03:
            self.target_changed.emit(target)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = self.plot_rect()
        p.setPen(QColor("#577766"))
        p.drawText(QRectF(r.x(), 0, r.width(), 24), Qt.AlignCenter, "UZAK YARI")
        p.drawText(QRectF(r.x(), r.bottom(), r.width(), 25), Qt.AlignCenter, "YAKIN YARI")
        p.setBrush(QColor("#236477"))
        p.setPen(QPen(Qt.white, 2))
        p.drawRect(r)
        p.drawLine(QPointF(r.center().x(), r.top()), QPointF(r.center().x(), r.bottom()))
        p.setPen(QPen(QColor("#e0e6d6"), 3))
        p.drawLine(QPointF(r.left() - 8, r.center().y()), QPointF(r.right() + 8, r.center().y()))
        if not self.session:
            return
        x0, y0, x1, y1 = self.session.calibration.target
        if self.drag_start is not None:
            x0, x1 = sorted((self.drag_start[0], self.drag_end[0]))
            y0, y1 = sorted((self.drag_start[1], self.drag_end[1]))
        p.setPen(QPen(LIME, 2, Qt.DashLine))
        p.setBrush(QColor(220, 232, 149, 60))
        p.drawRect(QRectF(self.point([x0, y0]), self.point([x1, y1])))
        for index, bounce in enumerate(self.session.bounces):
            if not bounce.included:
                continue
            p.setPen(QPen(QColor("#fffef8"), 1))
            p.setBrush(QColor("#dce895") if bounce.reviewed else Qt.NoBrush)
            p.drawEllipse(self.point(bounce.table_xy), 7, 7)
            pos = self.point(bounce.table_xy)
            p.drawText(QRectF(pos.x() + 8, pos.y() - 9, 28, 18), str(index + 1))


class TableTennisTab(QScrollArea):
    message = Signal(str)

    def __init__(self, root, run_work, parent=None):
        super().__init__(parent)
        self.store = TableStore(root)
        self.run_work = run_work
        self.session = None
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setObjectName("overviewScroll")
        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.player.setAudioOutput(self.audio)
        self.audio.setVolume(0.5)
        self.sink = QVideoSink(self)
        self.player.setVideoSink(self.sink)
        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.timeout.connect(self.preview_frame)
        self._build()
        self.player.positionChanged.connect(self.position_changed)
        self.player.durationChanged.connect(self.duration_changed)
        self.player.playbackStateChanged.connect(self.play_state)
        self.player.errorOccurred.connect(lambda error, message: self.notify("Video: " + message))
        self.sink.videoFrameChanged.connect(self.video_frame)
        self.refresh_history()

    def _build(self):
        body = QWidget()
        body.setObjectName("main")
        layout = QVBoxLayout(body)
        layout.setContentsMargins(0, 10, 12, 10)
        layout.setSpacing(12)
        layout.addWidget(QLabel("MASA TENİSİ · TOP TAKİBİ VE SEKME İNCELEME", objectName="sectionTitle"))
        intro = QLabel("Sabit kamerayla masanın tamamını çek. Top rengini seç, masa köşelerini işaretle ve analiz et. "
                       "Sekmeler adaydır; isabet oranı yalnızca onayladığın sekmelerden hesaplanır.")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        toolbar = QHBoxLayout()
        toolbar.addWidget(action("Masa tenisi videosu yükle", self.open_video, True))
        toolbar.addWidget(action("Örnek oturum", self.load_demo))
        toolbar.addWidget(action("CSV dışa aktar", self.export_csv))
        toolbar.addWidget(action("Şut CSV", self.export_shots))
        toolbar.addStretch()
        layout.addLayout(toolbar)
        self.history = QComboBox()
        self.history.activated.connect(self.open_history)
        self.history.setToolTip("Masa tenisi oturumları ayrı kaydedilir; duvar antrenmanlarıyla karışmaz.")
        history_row = QHBoxLayout()
        history_row.addWidget(self.history, 1)
        self.delete_button = action("Kaydı sil", self.delete_history)
        self.delete_button.setEnabled(False)
        self.history.currentIndexChanged.connect(
            lambda index: self.delete_button.setEnabled(self.history.itemData(index) is not None)
        )
        history_row.addWidget(self.delete_button)
        layout.addLayout(history_row)
        top = QSplitter(Qt.Horizontal)
        video = QWidget()
        video_layout = QVBoxLayout(video)
        video_layout.setContentsMargins(0, 0, 0, 0)
        self.canvas = TableCanvas()
        self.canvas.point_clicked.connect(self.video_clicked)
        video_layout.addWidget(self.canvas, 1)
        controls = QHBoxLayout()
        self.play_button = action("", self.toggle_play)
        self.play_button.setFixedWidth(44)
        self.play_state(QMediaPlayer.StoppedState)
        controls.addWidget(self.play_button)
        controls.addWidget(action("−1", lambda: self.step(-1)))
        controls.addWidget(action("+1", lambda: self.step(1)))
        self.timeline = QSlider(Qt.Horizontal)
        self.timeline.sliderMoved.connect(self.seek)
        self.timeline.sliderReleased.connect(self.preview_frame)
        controls.addWidget(self.timeline, 1)
        self.time_label = QLabel("00:00 / 00:00", objectName="timecode")
        controls.addWidget(self.time_label)
        video_layout.addLayout(controls)
        self.selected_label = QLabel("Seçili sekme: —", objectName="sectionHint")
        video_layout.addWidget(self.selected_label)
        editing = QHBoxLayout()
        self.kind = QComboBox()
        for key, label in KINDS.items():
            self.kind.addItem(label, key)
        editing.addWidget(self.kind)
        editing.addWidget(action("Onayla", self.confirm_selected, True))
        editing.addWidget(action("Hariç / dahil", self.toggle_selected))
        video_layout.addLayout(editing)
        video_layout.addWidget(action("Bu karede elle sekme ekle → topa tıkla", self.manual_mode))
        top.addWidget(video)
        settings_scroll = QScrollArea()
        settings_scroll.setWidgetResizable(True)
        settings_scroll.setMinimumWidth(270)
        settings_scroll.setMaximumWidth(330)
        settings = QWidget()
        settings.setObjectName("card")
        form = QVBoxLayout(settings)
        form.addWidget(QLabel("ANALİZ AYARLARI", objectName="setupGroup"))
        fields = QFormLayout()
        self.name = QLineEdit()
        self.color = QComboBox()
        self.color.addItem("Beyaz top", "white")
        self.color.addItem("Turuncu top", "orange")
        self.rally_gap = QDoubleSpinBox()
        self.rally_gap.setRange(0.3, 10)
        self.rally_gap.setValue(1.5)
        self.rally_gap.setSuffix(" sn")
        self.rally_gap.valueChanged.connect(self.rally_gap_changed)
        self.rally_gap.setToolTip("Sekmeler arasındaki boşluk bu süreyi aşarsa yeni ralli adayı başlar.")
        self.confidence = QDoubleSpinBox()
        self.confidence.setRange(0.05, 0.9)
        self.confidence.setDecimals(2)
        self.confidence.setSingleStep(0.05)
        self.confidence.setValue(0.3)
        self.confidence.valueChanged.connect(self.confidence_changed)
        self.confidence.setToolTip("RF-DETR top güven eşiği (varsayılan 0.30).")
        self.racket_confidence = QDoubleSpinBox()
        self.racket_confidence.setRange(0.05, 0.9)
        self.racket_confidence.setDecimals(2)
        self.racket_confidence.setSingleStep(0.05)
        self.racket_confidence.setValue(0.3)
        self.racket_confidence.valueChanged.connect(self.racket_confidence_changed)
        self.racket_confidence.setToolTip("RF-DETR raket güven eşiği (varsayılan 0.30).")
        self.temporal_filter = QCheckBox("Top için zamansal filtre")
        self.temporal_filter.setChecked(True)
        self.temporal_filter.toggled.connect(self.temporal_filter_changed)
        self.temporal_filter.setToolTip(
            "Aynı konumda kalan sabit top adaylarını (logo/ışık) eler."
        )
        fields.addRow("Antrenman", self.name)
        fields.addRow("Top rengi", self.color)
        fields.addRow("Ralli arası mola", self.rally_gap)
        fields.addRow("Top güven eşiği", self.confidence)
        fields.addRow("Raket güven eşiği", self.racket_confidence)
        form.addLayout(fields)
        form.addWidget(self.temporal_filter)
        self.detector_info = QLabel("", objectName="muted")
        self.detector_info.setWordWrap(True)
        form.addWidget(self.detector_info)
        self.refresh_detector_info()
        form.addWidget(action("Masanın 4 köşesini seç", self.calibrate))
        self.calibration_hint = QLabel("Sıra: uzak sol → uzak sağ → yakın sağ → yakın sol. "
                                       "File, uzak ve yakın kenarın ortasında olmalı.")
        self.calibration_hint.setWordWrap(True)
        form.addWidget(self.calibration_hint)
        self.target = QComboBox()
        self.target.addItems(["Hedef: uzak yarı", "Hedef: yakın yarı", "Hedef: tüm masa", "Özel hedef (haritada sürükle)"])
        self.target.activated.connect(self.target_preset)
        form.addWidget(self.target)
        form.addWidget(action("Masa tenisini analiz et", self.start_analysis, True))
        help_text = QLabel("60–120 FPS ve iyi ışık önerilir. Yan-çapraz veya hafif yüksek açı kullan; "
                           "top ve temas noktaları görünür olsun. Çok üstten çekimde sekmeler bulunamayabilir. "
                           "Spin ve gerçek 3B hız ölçülmez; FH/BH/servis etiketleri elle verilir.")
        help_text.setWordWrap(True)
        help_text.setObjectName("muted")
        form.addWidget(help_text)
        form.addStretch()
        settings_scroll.setWidget(settings)
        top.addWidget(settings_scroll)
        top.setStretchFactor(0, 1)
        top.setStretchFactor(1, 0)
        top.setMinimumHeight(350)
        top.setMaximumHeight(440)
        layout.addWidget(top)
        self.status = QLabel("Video yükle veya sentetik örnek oturumu aç.", objectName="notice")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        metrics = QHBoxLayout()
        self.cards = [MetricCard("SEKME ADAYI", "Vuruş veya skor sayısı değildir"),
                      MetricCard("ONAYLANAN SEKME", "Videodan kontrol edilen temaslar"),
                      MetricCard("HEDEF İSABETİ", "Yalnızca onaylanan sekmeler"),
                      MetricCard("RALLİ ADAYI", "En az iki sekme; maç skoru değildir"),
                      MetricCard("ŞUT ADAYI", "Top yön değişimi + yakın raket"),
                      MetricCard("ONAYLANAN ŞUT", "Videodan kontrol edilen şutlar")]
        for card in self.cards:
            metrics.addWidget(card, 1)
        layout.addLayout(metrics)
        lower = QHBoxLayout()
        map_panel = QVBoxLayout()
        map_panel.addWidget(QLabel("MASA ÜZERİNDE İSABET", objectName="setupGroup"))
        self.table_map = TableMap()
        self.table_map.target_changed.connect(self.change_target)
        self.table_map.bounce_clicked.connect(self.select_bounce)
        map_panel.addWidget(self.table_map)
        legend = QLabel("● Onaylandı   ○ Aday\nHedefi sürükle; noktaya tıkla ve incele.")
        legend.setWordWrap(True)
        map_panel.addWidget(legend)
        lower.addLayout(map_panel, 1)
        review = QVBoxLayout()
        review.addWidget(QLabel("SEKME İNCELEME", objectName="setupGroup"))
        self.events = QTableWidget(0, 5)
        self.events.setHorizontalHeaderLabels(["#", "Zaman sn", "Yarı", "Etiket", "Durum"])
        self.events.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.events.setSelectionBehavior(QTableWidget.SelectRows)
        self.events.setSelectionMode(QTableWidget.SingleSelection)
        self.events.setEditTriggers(QTableWidget.NoEditTriggers)
        self.events.setMinimumHeight(200)
        self.events.itemSelectionChanged.connect(self.event_selected)
        review.addWidget(self.events)
        hint = QLabel("Satır veya harita noktası seç: video temas karesine gider. "
                      "Videonun altındaki düğmelerle etiketi onayla veya adayı hariç bırak.")
        hint.setWordWrap(True)
        review.addWidget(hint)
        lower.addLayout(review, 2)
        shot_panel = QVBoxLayout()
        shot_panel.addWidget(QLabel("ŞUT İNCELEME", objectName="setupGroup"))
        self.shot_events = QTableWidget(0, 4)
        self.shot_events.setHorizontalHeaderLabels(["#", "Zaman sn", "Etiket", "Durum"])
        self.shot_events.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.shot_events.setSelectionBehavior(QTableWidget.SelectRows)
        self.shot_events.setSelectionMode(QTableWidget.SingleSelection)
        self.shot_events.setEditTriggers(QTableWidget.NoEditTriggers)
        self.shot_events.setMinimumHeight(200)
        self.shot_events.itemSelectionChanged.connect(self.shot_selected)
        shot_panel.addWidget(self.shot_events)
        shot_editing = QHBoxLayout()
        self.shot_kind = QComboBox()
        for key, label in KINDS.items():
            self.shot_kind.addItem(label, key)
        shot_editing.addWidget(self.shot_kind)
        shot_editing.addWidget(action("Onayla", self.confirm_shot, True))
        shot_editing.addWidget(action("Hariç / dahil", self.toggle_shot))
        shot_panel.addLayout(shot_editing)
        shot_panel.addWidget(action("Bu karede elle şut ekle → topa tıkla", self.shot_manual_mode))
        shot_hint = QLabel("Şut satırı seç: video temas karesine gider. "
                           "Tür elle verilir; otomatik sınıflandırma yapılmaz.")
        shot_hint.setWordWrap(True)
        shot_panel.addWidget(shot_hint)
        lower.addLayout(shot_panel, 2)
        layout.addLayout(lower)
        self.setWidget(body)

    def notify(self, message):
        self.status.setText(message)
        self.message.emit(message)

    def open_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "Masa tenisi videosu", "", "Videolar (*.mp4 *.mov *.mkv *.avi)")
        if path:
            self.load_session(TableSession(str(Path(path).resolve()), name=Path(path).stem))

    def load_session(self, session):
        try:
            info, first = probe(session.video_path), frame_at(session.video_path, 0)
        except Exception as exc:
            self.notify(str(exc))
            return
        self.player.stop()
        self.preview_timer.stop()
        self.session = session
        session.width, session.height, session.fps, session.duration = info.width, info.height, info.fps, info.duration
        self.canvas.set_session(session)
        self.canvas.set_image(as_qimage(first))
        self.canvas.mode = "view"
        self.canvas.points = deepcopy(session.calibration.corners)
        self.canvas.selected_id = None
        self.player.setSource(QUrl.fromLocalFile(session.video_path))
        self.duration_changed(round(session.duration * 1000))
        self.name.setText(session.name)
        self.color.setCurrentIndex(self.color.findData(session.ball_color))
        self.rally_gap.setValue(session.rally_gap)
        self.confidence.setValue(session.detector_confidence)
        self.racket_confidence.setValue(session.racket_confidence)
        self.temporal_filter.setChecked(session.temporal_filter)
        self.refresh_detector_info()
        self.refresh()
        self.position_changed(0)
        self.notify(" · ".join(session.warnings) or "Önce masanın dört köşesini işaretle.")

    def load_demo(self):
        self.notify("Sentetik masa tenisi örneği hazırlanıyor…")
        try:
            session = create_table_demo(self.store.root / "demo")
            self.store.save(session)
            self.load_session(session)
            self.refresh_history()
        except Exception as exc:
            self.notify(str(exc))

    def refresh_history(self):
        self.history.clear()
        self.history.addItem("Kayıtlı masa tenisi oturumları…", None)
        for session_id, name, date in self.store.list():
            self.history.addItem(f"{date[:10]} · {name}", session_id)
            if self.session and session_id == self.session.id:
                self.history.setCurrentIndex(self.history.count() - 1)

    def open_history(self, index):
        session_id = self.history.itemData(index)
        if session_id:
            try:
                self.load_session(self.store.load(session_id))
            except Exception as exc:
                self.notify(str(exc))

    def delete_history(self):
        session_id = self.history.currentData()
        if not session_id:
            return
        if QMessageBox.question(self, "Masa tenisi kaydını sil",
                                "Bu analiz kaydı silinsin mi? Kaynak video korunur.",
                                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        try:
            self.store.delete(session_id)
        except Exception as exc:
            self.notify("Kayıt silinemedi: " + str(exc))
            return
        if self.session and self.session.id == session_id:
            self.player.stop()
            self.player.setSource(QUrl())
            self.session = None
            self.preview_timer.stop()
            self.canvas.set_session(None)
            self.canvas.set_image(QImage())
            self.canvas.points = []
            self.canvas.mode = "view"
            self.canvas.selected_id = None
            self.name.clear()
            self.confidence.setValue(0.3)
            self.racket_confidence.setValue(0.3)
            self.temporal_filter.setChecked(True)
            self.selected_label.setText("Seçili sekme: —")
            self.events.setRowCount(0)
            self.shot_events.setRowCount(0)
            self.canvas.selected_shot_id = None
            self.table_map.session = None
            self.table_map.update()
            for card in self.cards:
                card.value.setText("—")
                card.hint.setText("Bir masa tenisi oturumu aç")
            self.timeline.setMaximum(0)
            self.position_changed(0)
        self.refresh_history()
        self.notify("Masa tenisi kaydı silindi; kaynak video korundu.")

    def persist(self):
        if self.session:
            self.session.name = self.name.text().strip() or self.session.name
            self.session.rally_gap = self.rally_gap.value()
            self.session.detector_confidence = self.confidence.value()
            self.session.racket_confidence = self.racket_confidence.value()
            self.session.temporal_filter = self.temporal_filter.isChecked()
            try:
                self.store.save(self.session)
                self.refresh_history()
            except Exception as exc:
                self.notify("Masa tenisi oturumu kaydedilemedi: " + str(exc))

    def refresh_detector_info(self):
        session = self.session
        path = resolve_model_path(session) if session else DEFAULT_MODEL_PATH
        if session and session.detector_kind == "rfdetr":
            text = (
                f"Son analiz: RF-DETR modeli kullanıldı "
                f"({session.detector_model_name}, çözünürlük "
                f"{session.detector_model_resolution})."
            )
        elif session and session.detector_kind == "color":
            text = (
                "Son analiz: renk dedektörü kullanıldı "
                f"(model: {session.detector_model_name or path.name})."
            )
        elif path.with_suffix(".json").is_file():
            text = f"Model: {path.name} hazır (SHA analiz başında doğrulanır)."
            try:
                meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
                text = (
                    f"Model: {path.name} ({meta.get('architecture', '?')}, "
                    f"{meta.get('resolution', '?')}) hazır — SHA analiz başında doğrulanır."
                )
            except Exception:
                pass
        else:
            text = f"Model bulunamadı ({path.name}) — analizde renk yedeği kullanılır."
        self.detector_info.setText(text)

    def duration_changed(self, value):
        self.timeline.setMaximum(max(value, round(self.session.duration * 1000) if self.session else 0))

    def play_state(self, state):
        playing = state == QMediaPlayer.PlayingState
        self.play_button.setIcon(self.style().standardIcon(QStyle.SP_MediaPause if playing else QStyle.SP_MediaPlay))
        self.play_button.setToolTip("Duraklat" if playing else "Oynat")
        self.play_button.setAccessibleName(self.play_button.toolTip())

    def toggle_play(self):
        if not self.session:
            return
        if self.player.playbackState() == QMediaPlayer.PlayingState:
            self.player.pause()
        else:
            if self.timeline.value() >= self.timeline.maximum():
                self.seek(0)
            self.canvas.mode = "view"
            self.player.play()

    def position_changed(self, ms):
        if not self.timeline.isSliderDown():
            self.timeline.setValue(ms)
        self.canvas.t = ms / 1000
        self.canvas.update()
        total = self.timeline.maximum() // 1000
        seconds = ms // 1000
        self.time_label.setText(f"{seconds // 60:02d}:{seconds % 60:02d} / {total // 60:02d}:{total % 60:02d}")
        self.time_label.setToolTip(f"Geçerli konum: {ms / 1000:.3f} sn")

    def seek(self, ms):
        if not self.session:
            return
        ms = max(0, min(int(ms), self.timeline.maximum()))
        self.player.setPosition(ms)
        self.position_changed(ms)
        if self.player.playbackState() != QMediaPlayer.PlayingState:
            if self.timeline.isSliderDown():
                self.preview_timer.start(80)
            else:
                self.preview_frame()

    def step(self, direction):
        if self.session and self.session.fps > 0:
            self.player.pause()
            self.seek(self.timeline.value() + round(direction * 1000 / self.session.fps))

    def preview_frame(self):
        self.preview_timer.stop()
        if not self.session or self.player.playbackState() == QMediaPlayer.PlayingState:
            return
        try:
            self.canvas.set_image(as_qimage(frame_at(self.session.video_path, self.canvas.t)))
        except Exception as exc:
            self.notify(str(exc))

    def video_frame(self, frame):
        if not frame.isValid() or not self.session:
            return
        image = QImage(self.session.width, self.session.height, QImage.Format_RGB32)
        image.fill(Qt.black)
        painter = QPainter(image)
        frame.paint(painter, QRectF(0, 0, image.width(), image.height()), QVideoFrame.PaintOptions())
        painter.end()
        self.canvas.set_image(image)

    def calibrate(self):
        if not self.session:
            self.notify("Önce bir masa tenisi videosu yükle.")
            return
        self.player.pause()
        self.canvas.mode = "calibrate"
        self.canvas.points = []
        self.canvas.update()
        self.notify("1/4: Masanın uzak sol köşesine tıkla. Sıra: uzak sol, uzak sağ, yakın sağ, yakın sol.")

    def video_clicked(self, x, y):
        if not self.session:
            return
        if self.canvas.mode == "calibrate":
            self.canvas.points.append([x, y])
            self.canvas.update()
            if len(self.canvas.points) < 4:
                corner = ("uzak sol", "uzak sağ", "yakın sağ", "yakın sol")[len(self.canvas.points)]
                self.notify(f"{len(self.canvas.points) + 1}/4: {corner} köşeye tıkla.")
                return
            try:
                cal = TableCalibration(deepcopy(self.canvas.points), list(self.session.calibration.target))
                cal.validate()
            except ValueError as exc:
                self.canvas.points = []
                self.notify(str(exc) + " Dört köşeyi yeniden seç.")
                return
            self.session.calibration = cal
            self.session.bounces = []
            self.session.samples = []
            self.canvas.mode = "view"
            self.canvas.selected_id = None
            self.refresh()
            self.persist()
            self.notify("Masa işaretlendi. Yeni kalibrasyon için eski sekmeler temizlendi; analiz edebilirsin.")
        elif self.canvas.mode == "manual":
            if not self.session.calibration.contains([x, y]):
                self.notify("Top merkezini işaretli masa alanının içinde seç.")
                return
            if any(abs(b.t - self.canvas.t) < 1 / max(1, self.session.fps) for b in self.session.bounces):
                self.notify("Bu karede zaten sekme var; listeden seçip onayla veya hariç bırak.")
                return
            xy = self.session.calibration.project([x, y])
            if not all(0 <= value <= 1 for value in xy):
                return
            bounce = TableBounce(self.canvas.t, [x, y], xy, 1, True, kind=self.kind.currentData(), source="manual")
            self.session.bounces.append(bounce)
            self.session.bounces.sort(key=lambda b: b.t)
            self.canvas.mode = "view"
            self.canvas.selected_id = bounce.id
            self.persist()
            self.refresh()
            self.notify("Elle işaretlenen sekme kaydedildi ve onaylandı.")
        elif self.canvas.mode == "shot_manual":
            if any(abs(s.t - self.canvas.t) < 1 / max(1, self.session.fps) for s in self.session.shots):
                self.notify("Bu karede zaten şut var; listeden seçip onayla veya hariç bırak.")
                return
            racket_box = None
            nearest_dist = None
            for det in self.session.racket_detections:
                if abs(det.get("t", 0) - self.canvas.t) > 0.12:
                    continue
                for box in det.get("boxes", []):
                    center = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]
                    dist = ((center[0] - x) ** 2 + (center[1] - y) ** 2) ** 0.5
                    if nearest_dist is None or dist < nearest_dist:
                        nearest_dist, racket_box = dist, list(box)
            if racket_box is None:
                racket_box = [
                    max(0.0, x - 0.03), max(0.0, y - 0.03),
                    min(1.0, x + 0.03), min(1.0, y + 0.03),
                ]
            shot = TableShot(
                self.canvas.t, [x, y], racket_box, 1.0, True,
                kind=self.shot_kind.currentData(), source="manual",
            )
            self.session.shots.append(shot)
            self.session.shots.sort(key=lambda s: s.t)
            self.canvas.mode = "view"
            self.canvas.selected_shot_id = shot.id
            self.persist()
            self.refresh()
            self.notify("Elle işaretlenen şut kaydedildi ve onaylandı.")

    def manual_mode(self):
        if not self.session or len(self.session.calibration.corners) != 4:
            self.notify("Önce video yükle ve masanın dört köşesini işaretle.")
            return
        self.player.pause()
        self.canvas.mode = "manual"
        self.notify("Sekme temas karesine git; topun masaya değdiği merkez noktasına tıkla.")

    def target_preset(self, index):
        if index < len(TARGETS):
            self.change_target(list(TARGETS[index]))

    def rally_gap_changed(self, value):
        if self.session:
            self.session.rally_gap = value
            self.refresh()
            if len(self.session.calibration.corners) == 4:
                self.persist()

    def confidence_changed(self, value):
        if self.session:
            self.session.detector_confidence = value
            if len(self.session.calibration.corners) == 4:
                self.persist()

    def racket_confidence_changed(self, value):
        if self.session:
            self.session.racket_confidence = value
            if len(self.session.calibration.corners) == 4:
                self.persist()

    def temporal_filter_changed(self, checked):
        if self.session:
            self.session.temporal_filter = checked
            if len(self.session.calibration.corners) == 4:
                self.persist()

    def change_target(self, target):
        if self.session:
            self.session.calibration.target = target
            self.refresh()
            if len(self.session.calibration.corners) == 4:
                self.persist()

    def start_analysis(self):
        if not self.session:
            self.notify("Önce bir masa tenisi videosu yükle.")
            return
        try:
            self.session.calibration.validate()
        except ValueError as exc:
            self.notify(str(exc))
            return
        self.player.pause()
        self.canvas.mode = "view"
        session = deepcopy(self.session)
        session.name = self.name.text().strip() or session.name
        session.ball_color = self.color.currentData()
        session.rally_gap = self.rally_gap.value()
        session.detector_confidence = self.confidence.value()
        session.racket_confidence = self.racket_confidence.value()
        session.temporal_filter = self.temporal_filter.isChecked()
        self.notify("Analiz başladı. İlerleme ve iptal düğmesi pencerenin altında.")
        self.run_work(lambda progress, stop: analyze_table(session, progress, stop), self.analysis_done)

    def analysis_done(self, session):
        self.session = session
        self.canvas.selected_id = None
        self.refresh()
        self.refresh_detector_info()
        self.persist()
        self.notify(" · ".join(session.warnings))

    def refresh(self):
        if not self.session:
            return
        self.canvas.set_session(self.session)
        self.table_map.session = self.session
        self.table_map.update()
        summary = self.session.summary()
        values = [str(summary["candidates"]), str(summary["reviewed"]),
                  f"%{summary['hit_rate']:g}" if summary["hit_rate"] is not None else "—", str(summary["rallies"]),
                  str(summary["shot_candidates"]), str(summary["shots_reviewed"])]
        for card, value in zip(self.cards, values):
            card.value.setText(value)
        self.cards[0].hint.setText(f"{summary['pending']} aday inceleme bekliyor")
        self.cards[1].hint.setText(f"Uzak: {summary['far']} · Yakın: {summary['near']}")
        self.cards[2].hint.setText(f"{summary['hits']}/{summary['reviewed']} onaylı sekme hedefte")
        self.cards[3].hint.setText(f"En uzun: {summary['longest']} sekme · skor değildir")
        pending_shots = summary["shot_candidates"] - summary["shots_reviewed"]
        self.cards[4].hint.setText(f"{pending_shots} şut inceleme bekliyor")
        self.cards[5].hint.setText(f"{summary['shots_reviewed']} onaylı şut · tür elle verilir")
        index = TARGETS.index(self.session.calibration.target) if self.session.calibration.target in TARGETS else 3
        self.target.setCurrentIndex(index)
        self.events.blockSignals(True)
        self.events.setRowCount(len(self.session.bounces))
        for row, b in enumerate(self.session.bounces):
            values = [row + 1, f"{b.t:.3f}", "Uzak" if b.table_xy[1] < 0.5 else "Yakın", KINDS[b.kind],
                      "Hariç" if not b.included else "Onaylı" if b.reviewed else "Aday"]
            for col, value in enumerate(values):
                self.events.setItem(row, col, QTableWidgetItem(str(value)))
            if b.id == self.canvas.selected_id:
                self.events.selectRow(row)
        self.events.blockSignals(False)
        selected = next((b for b in self.session.bounces if b.id == self.canvas.selected_id), None)
        self.selected_label.setText(
            f"Seçili sekme: {selected.t:.3f} sn · {KINDS[selected.kind]} · "
            f"{'hariç' if not selected.included else 'onaylı' if selected.reviewed else 'aday'}"
            if selected else "Seçili sekme: —"
        )
        self.shot_events.blockSignals(True)
        self.shot_events.setRowCount(len(self.session.shots))
        for row, shot in enumerate(self.session.shots):
            values = [row + 1, f"{shot.t:.3f}", KINDS[shot.kind],
                      "Hariç" if not shot.included else "Onaylı" if shot.reviewed else "Aday"]
            for col, value in enumerate(values):
                self.shot_events.setItem(row, col, QTableWidgetItem(str(value)))
            if shot.id == self.canvas.selected_shot_id:
                self.shot_events.selectRow(row)
        self.shot_events.blockSignals(False)

    def selected(self):
        row = self.events.currentRow()
        if self.session and 0 <= row < len(self.session.bounces):
            return self.session.bounces[row]
        return None

    def event_selected(self):
        bounce = self.selected()
        if bounce:
            self.canvas.selected_id = bounce.id
            self.kind.setCurrentIndex(self.kind.findData(bounce.kind))
            self.selected_label.setText(f"Seçili sekme: {bounce.t:.3f} sn · {KINDS[bounce.kind]}")
            self.player.pause()
            self.seek(round(bounce.t * 1000))
            self.ensureWidgetVisible(self.canvas, 0, 10)

    def select_bounce(self, bounce_id):
        if self.session:
            for row, bounce in enumerate(self.session.bounces):
                if bounce.id == bounce_id:
                    if self.events.currentRow() == row:
                        self.event_selected()
                    else:
                        self.events.selectRow(row)
                    return

    def confirm_selected(self):
        bounce = self.selected()
        if bounce:
            bounce.reviewed = True
            bounce.kind = self.kind.currentData()
            self.persist()
            self.refresh()
            self.notify("Sekme videodan kontrol edildi olarak kaydedildi. Etiket elle verildi.")
        else:
            self.notify("Önce listeden veya masa haritasından bir sekme seç.")

    def toggle_selected(self):
        bounce = self.selected()
        if bounce:
            bounce.included = not bounce.included
            self.persist()
            self.refresh()
        else:
            self.notify("Önce listeden veya masa haritasından bir sekme seç.")

    def selected_shot(self):
        row = self.shot_events.currentRow()
        if self.session and 0 <= row < len(self.session.shots):
            return self.session.shots[row]
        return None

    def shot_selected(self):
        shot = self.selected_shot()
        if shot:
            self.canvas.selected_shot_id = shot.id
            self.shot_kind.setCurrentIndex(self.shot_kind.findData(shot.kind))
            self.player.pause()
            self.seek(round(shot.t * 1000))
            self.ensureWidgetVisible(self.canvas, 0, 10)

    def confirm_shot(self):
        shot = self.selected_shot()
        if shot:
            shot.reviewed = True
            shot.kind = self.shot_kind.currentData()
            self.persist()
            self.refresh()
            self.notify("Şut videodan kontrol edildi olarak kaydedildi. Etiket elle verildi.")
        else:
            self.notify("Önce şut listesinden bir şut seç.")

    def toggle_shot(self):
        shot = self.selected_shot()
        if shot:
            shot.included = not shot.included
            self.persist()
            self.refresh()
        else:
            self.notify("Önce şut listesinden bir şut seç.")

    def shot_manual_mode(self):
        if not self.session:
            self.notify("Önce bir masa tenisi videosu yükle.")
            return
        self.player.pause()
        self.canvas.mode = "shot_manual"
        self.notify("Şut temas karesine git; topun rakete değdiği noktaya tıkla.")

    def export_csv(self):
        if not self.session:
            self.notify("Önce bir masa tenisi oturumu aç.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Masa tenisi CSV", "masa-tenisi.csv", "CSV (*.csv)")
        if path:
            try:
                export_table_csv(self.session, path)
                self.notify("Sekmeler ve inceleme durumları CSV dosyasına kaydedildi.")
            except Exception as exc:
                self.notify(str(exc))

    def export_shots(self):
        if not self.session:
            self.notify("Önce bir masa tenisi oturumu aç.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Şut CSV", "sutlar.csv", "CSV (*.csv)")
        if path:
            try:
                export_shots_csv(self.session, path)
                self.notify("Şutlar ve inceleme durumları CSV dosyasına kaydedildi.")
            except Exception as exc:
                self.notify(str(exc))
