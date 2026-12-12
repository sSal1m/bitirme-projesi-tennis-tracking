"""Headless UI screenshots for the evidence pack (read-only on sessions).

Usage:
  python scripts/eval/capture_screenshots.py \
      --wall-session <wall session.json> --table-session <table session.json> \
      --out final_evidence/06_visuals
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtGui import QFontDatabase  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from tennis_tracking.app import STYLE, MainWindow  # noqa: E402
from tennis_tracking.domain import Session  # noqa: E402
from tennis_tracking.table_tennis import TableSession  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wall-session", default=None)
    parser.add_argument("--table-session", default=None)
    parser.add_argument("--out", default="final_evidence/06_visuals")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    app = QApplication(sys.argv[:1])
    for filename in ("segoeui.ttf", "segoeuib.ttf", "consola.ttf"):
        font_path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / filename
        if font_path.is_file():
            QFontDatabase.addApplicationFont(str(font_path))
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)

    window = MainWindow()
    window.show()

    wall_session = None
    if args.wall_session and Path(args.wall_session).is_file():
        wall_session = Session.from_dict(
            json.loads(Path(args.wall_session).read_text(encoding="utf-8"))
        )

    def grab(name):
        window.grab().save(str(out / name))
        print("saved", out / name)

    def step_table():
        QTimer.singleShot(700, lambda: (grab("screenshot_table_tab.png"), app.quit()))

    def step3():
        # history sidebar is visible on every tab; capture analysis tab again clean
        grab("screenshot_wall_analysis.png")
        if args.table_session and Path(args.table_session).is_file():
            tt = TableSession.from_dict(
                json.loads(Path(args.table_session).read_text(encoding="utf-8"))
            )
            window.tabs.setCurrentWidget(window.table_tennis)
            window.table_tennis.load_session(tt)
            QTimer.singleShot(900, step_table)
        else:
            QTimer.singleShot(300, app.quit)

    def step2():
        # review tab = index 1 ("Vuruş inceleme")
        try:
            window.tabs.setCurrentIndex(1)
        except Exception:
            pass
        QTimer.singleShot(700, lambda: (grab("screenshot_wall_review.png"), step3()))

    def step1():
        if wall_session is not None:
            window.open_session(wall_session)
            window.tabs.setCurrentIndex(0)
        QTimer.singleShot(1200, lambda: (grab("screenshot_wall_calibration.png"), step2()))

    QTimer.singleShot(600, step1)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
