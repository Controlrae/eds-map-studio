"""Drive the real main window with the synthetic demo set and save the README images.

    python tools/make_screenshots.py

The window is never shown on the desktop (Qt.WA_DontShowOnScreen), but the normal Windows platform plugin is used
so that Korean fonts are available. Only relative paths are fed in, so no local path ends up in an image.
Origin is not started.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from semeds.config import load_config  # noqa: E402
from semeds.ui import main_window as MW  # noqa: E402

OUT = ROOT / "docs" / "images"
SIZE = (1400, 860)


def main() -> int:
    if "--no-web" in sys.argv:          # Matplotlib fallback instead of the Plotly view
        MW.QWebEngineView = None
    app = QApplication.instance() or QApplication(sys.argv[:1])
    # a message box would wait for a click that never comes
    for name in ("warning", "information"):
        setattr(QMessageBox, name, staticmethod(lambda *a, **k: print("message box:", *a[1:])))
    w = MW.MainWindow()
    w.setAttribute(Qt.WA_DontShowOnScreen, True)
    w.resize(*SIZE)
    w.show()

    def pump(seconds: float):
        end = time.time() + seconds
        while time.time() < end:
            app.processEvents()
            time.sleep(0.01)

    def shot(name: str, wait: float = 1.0):
        pump(wait)
        OUT.mkdir(parents=True, exist_ok=True)
        pix = w.grab()
        if pix.width() != SIZE[0]:      # high-DPI display: store one image pixel per logical pixel
            pix.setDevicePixelRatio(1.0)
            pix = pix.scaledToWidth(SIZE[0], Qt.SmoothTransformation)
        pix.save(str(OUT / f"{name}.png"))
        print(f"{name}.png  {pix.width()} x {pix.height()}")

    def select(sample: str):
        w.ds_list.setCurrentItem(w.ds_list.findItems(sample, Qt.MatchExactly)[0])

    w.base_cfg = load_config(Path("examples") / "demo_config.yaml")
    w._load_form(w.base_cfg)
    w.ed_out.setText("outputs")
    w.add_paths([str(Path("examples") / "synthetic")])
    w.run_analysis()
    while w.worker.isRunning():
        pump(0.1)
    pump(0.5)
    if w.errors or len(w.results) != w.ds_list.count():
        print("analysis failed:", w.errors)
        return 1

    select("syn_clumped_1")
    w.tabs.setCurrentIndex(1)
    w.cmb_view.setCurrentText("Segmentation")
    shot("segmentation")
    w.cmb_view.setCurrentText("3D surface")
    w.cmb_el.setCurrentText("C")
    shot("map_3d", 8.0)
    w.tabs.setCurrentIndex(2)
    shot("metrics")
    w.tabs.setCurrentIndex(3)
    shot("compare")
    w.tabs.setCurrentIndex(4)
    kinds = [w.kind_list.item(i).data(Qt.UserRole) for i in range(w.kind_list.count())]
    w.kind_list.setCurrentRow(kinds.index("cmp_agg"))
    shot("export")
    w.close()
    pump(0.2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
