"""재사용 위젯: pandas 표 모델, Matplotlib 패널. (EIS Studio 의 widgets 를 바탕으로 맵 표시 기능을 더했다.)"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QDoubleSpinBox, QHeaderView, QLabel, QSizePolicy, QStackedLayout, QTableView,
                               QVBoxLayout, QWidget)

import matplotlib
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

UI_FONT = ["Malgun Gothic", "Arial", "DejaVu Sans"]
# 한글 글꼴에는 수식용 마이너스 기호가 없어 log 축 눈금(10^-1)이 깨진다 → 수식은 DejaVu 로 그린다.
RC = {"font.family": UI_FONT, "axes.unicode_minus": False, "mathtext.fontset": "dejavusans"}
matplotlib.rcParams["mathtext.fontset"] = "dejavusans"     # 수식 글꼴은 그릴 때 읽히므로 전역으로 둔다
matplotlib.rcParams["axes.unicode_minus"] = False
REGION_COLOURS = {"large": "#E69F00", "small": "#56B4E9", "inter": "#000000", "particle": "#E69F00"}


class PandasModel(QAbstractTableModel):
    """읽기 전용 DataFrame 모델."""

    def __init__(self, df: Optional[pd.DataFrame] = None, parent=None):
        super().__init__(parent)
        self._df = df if df is not None else pd.DataFrame()

    def set_frame(self, df: Optional[pd.DataFrame]):
        self.beginResetModel()
        self._df = df if df is not None else pd.DataFrame()
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self._df)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else self._df.shape[1]

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        v = self._df.iat[index.row(), index.column()]
        if role == Qt.DisplayRole:
            if v is None:
                return "—"
            if isinstance(v, (float, np.floating)):
                return "—" if not np.isfinite(v) else f"{v:.5g}"      # 누락은 0 이 아니라 빈 값으로 보인다
            if isinstance(v, (bool, np.bool_)):
                return "예" if v else "아니오"
            return str(v)
        if role == Qt.TextAlignmentRole and isinstance(v, (int, float, np.integer, np.floating)):
            return int(Qt.AlignRight | Qt.AlignVCenter)
        return None

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        return str(self._df.columns[section]) if orientation == Qt.Horizontal else str(section + 1)


def make_table(stretch_last: bool = True) -> tuple[QTableView, PandasModel]:
    view = QTableView()
    model = PandasModel()
    view.setModel(model)
    view.setAlternatingRowColors(True)
    view.setSelectionBehavior(QTableView.SelectRows)
    view.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
    view.horizontalHeader().setStretchLastSection(stretch_last)
    view.verticalHeader().setDefaultSectionSize(22)
    return view, model


class EmptyState(QLabel):
    def __init__(self, text: str):
        super().__init__(text)
        self.setAlignment(Qt.AlignCenter)
        self.setWordWrap(True)
        self.setStyleSheet("color:#667; font-size:14px; padding:40px;")


class PlotPanel(QWidget):
    """Matplotlib canvas + toolbar(zoom/pan/이미지 저장) + 주석 라벨."""

    def __init__(self, empty_text: str = "분석을 실행하면 그래프가 여기에 표시됩니다."):
        super().__init__()
        self.fig = Figure(figsize=(5, 4.6), dpi=100, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.note = QLabel("")
        self.note.setWordWrap(True)
        self.note.setStyleSheet("color:#555; font-size:11px; padding:2px 6px;")
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.toolbar)
        lay.addWidget(self.canvas, 1)
        lay.addWidget(self.note)
        holder = QWidget()
        self._stack = QStackedLayout(holder)
        self.empty = EmptyState(empty_text)
        self._stack.addWidget(self.empty)
        self._stack.addWidget(inner)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(holder)

    def _show(self, on: bool, text: Optional[str] = None):
        if text is not None:
            self.empty.setText(text)
        self._stack.setCurrentIndex(1 if on else 0)

    def clear(self, text: Optional[str] = None):
        self.fig.clear()
        self.canvas.draw_idle()
        self.note.setText("")
        self._show(False, text)

    def _done(self, note: str = ""):
        self.canvas.draw_idle()
        self.note.setText(note)
        self._show(True)

    def draw_spec(self, spec, preset: dict):
        """GraphSpec 을 그린다 (Python 미리보기 — 같은 명세가 Origin 으로 보내진다)."""
        if getattr(spec, "column", None):
            return self._draw_column(spec, preset)
        with matplotlib.rc_context(RC):
            self.fig.clear()
            ax = self.fig.add_subplot(111)
            lw = max(0.8, float(preset.get("line_width", 2.0)) * 0.75)
            marker = {"circle": "o", "square": "s", "triangle": "^", "down_triangle": "v", "diamond": "D"}
            for c in spec.curves:
                kw = dict(color=c.color, lw=lw, label=c.label if c.legend else "_nolegend_")
                if c.dash:
                    kw["ls"] = "--"
                if c.mode in ("symbol", "line+symbol"):
                    kw.update(marker=marker.get(c.symbol, "o"), ms=6 * c.size_scale,
                              mfc="none" if c.open_symbol else c.color, mec=c.color)
                    if c.mode == "symbol":
                        kw["ls"] = ""
                ax.plot(c.x, c.y, **kw)
            ax.set_xlabel(spec.xlabel, fontsize=12)
            ax.set_ylabel(spec.ylabel, fontsize=12)
            if spec.x_log:
                ax.set_xscale("log")
            if spec.y_log:
                ax.set_yscale("log")
            if spec.x_range:
                ax.set_xlim(spec.x_range[0], spec.x_range[1])
            if spec.y_range:
                ax.set_ylim(spec.y_range[0], spec.y_range[1])
            frame = bool(preset.get("frame", True))
            ax.tick_params(direction=preset.get("tick_direction", "in"), which="both", top=frame, right=frame)
            for side in ("top", "right"):
                ax.spines[side].set_visible(frame)
            n_leg = sum(1 for c in spec.curves if c.legend)
            if preset.get("legend_on", True) and n_leg:
                ax.legend(frameon=False, fontsize=9 if n_leg <= 10 else 7)
            ax.set_title(spec.title + "   [미리보기]", fontsize=10, color="#555")
        self._done("  ·  ".join(dict.fromkeys(spec.notes)))

    def _draw_column(self, spec, preset: dict):
        """범주형 막대 + 범위선(최소~최대) + 값 글자."""
        col = spec.column
        n = len(col["categories"])
        x = np.arange(1, n + 1)
        vals, lo, hi = (np.asarray(col[k], float) for k in ("values", "lo", "hi"))
        with matplotlib.rc_context(RC):
            self.fig.clear()
            ax = self.fig.add_subplot(111)
            ax.bar(x, vals, width=0.6, color=col.get("color", "#0072B2"), edgecolor="k", linewidth=0.8)
            ax.errorbar(x, vals, yerr=[vals - lo, hi - vals], fmt="none", ecolor="k", elinewidth=1.2, capsize=6)
            span = spec.y_range[1] - spec.y_range[0]
            for xi, h, text in zip(x, hi, col.get("labels") or []):
                ax.text(xi, h + 0.03 * span, text, ha="center", va="bottom", fontsize=9)
            ax.set_xticks(x, col["categories"])
            ax.set_xlim(0.5, n + 0.5)
            ax.set_ylim(spec.y_range[0], spec.y_range[1])
            ax.set_xlabel(spec.xlabel, fontsize=12)
            ax.set_ylabel(spec.ylabel, fontsize=12)
            frame = bool(preset.get("frame", True))
            for side in ("top", "right"):
                ax.spines[side].set_visible(frame)
            ax.set_title(spec.title + "   [미리보기]", fontsize=10, color="#555")
        self._done("  ·  ".join(spec.notes))

    def draw_image(self, img, um_per_px: float, title: str, cmap: str = "cividis", label: str = "", note: str = "",
                   vmax=None):
        """2D 맵 (x, y 는 um)."""
        with matplotlib.rc_context(RC):
            self.fig.clear()
            ax = self.fig.add_subplot(111)
            h, w = img.shape[:2]
            im = ax.imshow(img, cmap=cmap, vmin=0, vmax=vmax, extent=(0, w * um_per_px, h * um_per_px, 0),
                           interpolation="nearest")
            ax.set_xlabel("x (µm)")
            ax.set_ylabel("y (µm)")
            ax.set_title(title, fontsize=11)
            if label:
                self.fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label=label)
        self._done(note)

    def draw_segmentation(self, sem, regions: dict, um_per_px: float, title: str, note: str = ""):
        from matplotlib.colors import to_rgb
        from matplotlib.lines import Line2D
        with matplotlib.rc_context(RC):
            self.fig.clear()
            axes = self.fig.subplots(1, 2, sharex=True, sharey=True)
            h, w = sem.shape
            ext = (0, w * um_per_px, h * um_per_px, 0)
            axes[0].imshow(sem, cmap="gray", vmin=0, vmax=1, extent=ext, interpolation="nearest")
            axes[0].set_title("Electron image", fontsize=11)
            rgb = np.dstack([sem] * 3) * 0.55
            handles = []
            for name, mask in regions.items():
                c = np.array(to_rgb(REGION_COLOURS.get(name, "#CC79A7")))
                rgb[mask] = rgb[mask] * 0.45 + c * 0.55
                handles.append(Line2D([], [], marker="s", ls="", color=c, label=f"{name} ({mask.mean() * 100:.0f}%)"))
            axes[1].imshow(np.clip(rgb, 0, 1), extent=ext, interpolation="nearest")
            axes[1].set_title(title, fontsize=11)
            axes[1].legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=len(handles),
                           frameon=False, fontsize=9)
            for a in axes:
                a.set_xlabel("x (µm)")
            axes[0].set_ylabel("y (µm)")
        self._done(note)

    def draw_surface(self, z, um_per_px: float, title: str, zlabel: str, colour=None, note: str = ""):
        """웹 엔진이 없을 때 쓰는 Matplotlib 3D surface (z 는 intensity, 높이 아님)."""
        with matplotlib.rc_context(RC):
            self.fig.clear()
            ax = self.fig.add_subplot(111, projection="3d")
            step = max(1, int(max(z.shape) / 120))
            zz = z[::step, ::step]
            y, x = np.mgrid[0:zz.shape[0], 0:zz.shape[1]] * um_per_px * step
            if colour is not None:
                cc = colour[::step, ::step]
                fc = matplotlib.colormaps["cividis"](cc / (cc.max() or 1.0))
                ax.plot_surface(x, y, zz, facecolors=fc, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
            else:
                ax.plot_surface(x, y, zz, cmap="cividis", rstride=1, cstride=1, linewidth=0, antialiased=False)
            ax.set_xlabel("x (µm)")
            ax.set_ylabel("y (µm)")
            ax.set_zlabel(zlabel)
            ax.invert_yaxis()
            ax.set_title(title, fontsize=11)
        self._done(note)


def dspin(lo: float, hi: float, step: float, decimals: int = 2, suffix: str = "") -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setDecimals(decimals)
    if suffix:
        s.setSuffix(" " + suffix)
    return s
