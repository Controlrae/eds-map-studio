"""EDS Map Studio 메인 창.

흐름: ① 데이터·설정 → ② 맵·3D → ③ 수치·해석 → ④ 샘플 비교 → ⑤ 그래프·내보내기(Origin, 보고서).
계산은 모두 semeds 분석 코드(Python)가 하고, Origin 은 계산된 값을 받아 그리기만 한다.
"""
from __future__ import annotations

import copy
import html
import os
import tempfile
import time
from pathlib import Path
from typing import Optional

import pandas as pd
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
                               QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
                               QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSpinBox, QSplitter,
                               QStackedWidget, QTableWidget, QTableWidgetItem, QTabWidget, QTextBrowser, QVBoxLayout,
                               QWidget)

from .. import APP_NAME, __author__, __version__
from ..config import dump_config, load_config
from ..io import discover_samples
from ..origin.job import PROJECT_NAME, job_timeout, make_job
from ..origin.preset import EXPORT_FORMATS, PALETTES, default_preset
from ..origin.spec import GRAPH_KINDS, build_graphs
from .widgets import PlotPanel, dspin, make_table
from .workers import AnalysisWorker, ExportWorker, OriginWorker

try:                                    # 3D 보기용 웹 엔진 (없으면 Matplotlib 3D 로 대신한다)
    from PySide6.QtWebEngineWidgets import QWebEngineView
except Exception:                       # pragma: no cover
    QWebEngineView = None

ROOT = Path(__file__).resolve().parents[2]
VIEWS = ["2D 맵", "전자 이미지", "Segmentation", "3D surface", "3D overlay (전자 이미지 + 원소 색)", "3D stacked layers"]
LABEL_COLOURS = {"measured": "#0072B2", "inferred": "#B26F00", "hypothesis": "#A04A7C", "general knowledge": "#555555"}
NOT_3D = "z 축은 신호 intensity(또는 전자 이미지 밝기)이며 실제 높이·깊이가 아닙니다."


def _btn(text, slot, tip=""):
    b = QPushButton(text)
    b.clicked.connect(slot)
    if tip:
        b.setToolTip(tip)
    return b


def _split(text: str) -> list[str]:
    return [t.strip() for t in text.replace(";", ",").split(",") if t.strip()]


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        cfg_file = ROOT / "config.yaml"
        self.base_cfg = load_config(cfg_file if cfg_file.exists() else None)
        self.preset = default_preset()
        self.results: list = []
        self.errors: list = []
        self.paths: list = []
        self.worker = self.export_worker = self.origin_worker = None
        self._tmp3d = Path(tempfile.mkdtemp(prefix="semeds_3d_"))
        self._loading = False
        self.setAcceptDrops(True)
        self.resize(1500, 950)
        self.setWindowTitle(f"{APP_NAME} {__version__}")
        self._build_menu()
        self._build_ui()
        self._load_form(self.base_cfg)
        self._refresh_all()

    # ------------------------------------------------------------------ 메뉴
    def _build_menu(self):
        m = self.menuBar().addMenu("파일")
        for text, slot, key in (("report 파일 추가…", self.add_files, "Ctrl+I"), ("폴더 추가…", self.add_folder, "Ctrl+O"),
                                ("설정 불러오기…", self.load_settings, ""), ("설정 저장…", self.save_settings, "Ctrl+S"),
                                ("끝내기", self.close, "")):
            a = QAction(text, self)
            if key:
                a.setShortcut(key)
            a.triggered.connect(slot)
            m.addAction(a)
        h = self.menuBar().addMenu("도움말")
        a = QAction("정보", self)
        a.triggered.connect(lambda: QMessageBox.about(
            self, APP_NAME, f"{APP_NAME} {__version__}\n\nSEM-EDS 원소 맵의 공간분포 정량화 · 3D 보기 · Origin 내보내기.\n"
            "수치는 입력 맵에서 직접 계산합니다. Level B(report 그림) 입력은 semi-quantitative 입니다.\n"
            "EDS 맵만으로 전기화학적 효과를 증명하지 않습니다.\n\n"
            f"만든이: {__author__}"))
        h.addAction(a)

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.addWidget(QLabel("<b>샘플</b> (체크 = 분석·비교·내보내기에 포함)"))
        self.ds_list = QListWidget()
        self.ds_list.currentRowChanged.connect(lambda *_: self._refresh_views())
        self.ds_list.itemChanged.connect(lambda *_: self._refresh_compare())
        ll.addWidget(self.ds_list, 1)
        row = QHBoxLayout()
        row.addWidget(_btn("파일 추가…", self.add_files))
        row.addWidget(_btn("폴더 추가…", self.add_folder))
        row.addWidget(_btn("제거", self.remove_current))
        ll.addLayout(row)
        self.btn_run = _btn("▶ 분석 실행", self.run_analysis, "체크한 샘플을 현재 설정으로 분석")
        self.btn_run.setStyleSheet("font-weight:bold; padding:6px;")
        ll.addWidget(self.btn_run)
        self.btn_cancel = _btn("취소", self.cancel_analysis)
        self.btn_cancel.setEnabled(False)
        ll.addWidget(self.btn_cancel)
        self.progress = QProgressBar()
        self.progress_label = QLabel("")
        self.progress_label.setWordWrap(True)
        ll.addWidget(self.progress)
        ll.addWidget(self.progress_label)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_data_tab(), "① 데이터 · 설정")
        self.tabs.addTab(self._build_map_tab(), "② 맵 · 3D")
        self.tabs.addTab(self._build_metric_tab(), "③ 수치 · 해석")
        self.tabs.addTab(self._build_compare_tab(), "④ 샘플 비교")
        self.tabs.addTab(self._build_export_tab(), "⑤ 그래프 · 내보내기")
        self.tabs.currentChanged.connect(lambda *_: self._refresh_views())

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(2000)
        right = QSplitter(Qt.Vertical)
        right.addWidget(self.tabs)
        right.addWidget(self.log_view)
        right.setStretchFactor(0, 5)
        right.setStretchFactor(1, 1)
        split = QSplitter(Qt.Horizontal)
        split.addWidget(left)
        split.addWidget(right)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        left.setMaximumWidth(330)
        self.setCentralWidget(split)

    def _build_data_tab(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        form_holder = QWidget()
        fv = QVBoxLayout(form_holder)
        g = QGroupBox("측정 조건 (report 파일에 없어 직접 입력)")
        f = QFormLayout(g)
        self.sp_kv = dspin(1, 30, 0.5, 1, "kV")
        self.cmb_det = QComboBox()
        self.cmb_det.addItems(["SE", "BSE"])
        self.cmb_det.setToolTip("SE: 밝기가 주로 표면 요철. BSE: 평균 원자번호에도 의존 → shadowing 판정 문구가 달라집니다.")
        self.ed_desc = QLineEdit()
        self.ed_expected = QLineEdit()
        self.ed_expected.setToolTip("시료에 있어야 하는 원소. 맵/정량 목록에 없으면 경고합니다.")
        f.addRow("가속전압", self.sp_kv)
        f.addRow("전자 이미지 detector", self.cmb_det)
        f.addRow("시료 설명", self.ed_desc)
        f.addRow("예상 원소", self.ed_expected)
        fv.addWidget(g)
        g = QGroupBox("입력")
        f = QFormLayout(g)
        self.sp_bar = dspin(0.01, 10000, 1, 2, "µm")
        self.sp_um = dspin(0, 1000, 0.01, 4, "µm/px")
        self.sp_um.setSpecialValueText("자동 (scale bar)")
        self.ed_order = QLineEdit()
        self.ed_order.setToolTip("Level B: 문서 안 원소 맵의 순서. 파일 이름에 원소 기호가 있으면 그것을 우선합니다.")
        f.addRow("Scale bar 값", self.sp_bar)
        f.addRow("맵 pixel size 직접 지정", self.sp_um)
        f.addRow("원소 맵 순서", self.ed_order)
        fv.addWidget(g)
        g = QGroupBox("분석")
        f = QFormLayout(g)
        self.cmb_pre = QComboBox()
        self.cmb_pre.addItems(["gaussian", "bin", "none"])
        self.sp_sigma = dspin(0.5, 5, 0.5, 1, "px")
        self.sp_bin = QSpinBox()
        self.sp_bin.setRange(2, 8)
        self.ed_quadrat = QLineEdit()
        self.sp_shuffle = QSpinBox()
        self.sp_shuffle.setRange(0, 5000)
        self.sp_shuffle.setSingleStep(50)
        self.sp_block = QSpinBox()
        self.sp_block.setRange(1, 64)
        self.ed_agg = QLineEdit()
        f.addRow("Preprocessing (주 분석)", self.cmb_pre)
        f.addRow("Gaussian sigma", self.sp_sigma)
        f.addRow("Bin factor", self.sp_bin)
        f.addRow("Quadrat 크기 (µm)", self.ed_quadrat)
        f.addRow("Shuffle 횟수", self.sp_shuffle)
        f.addRow("Block shuffle 크기 (px)", self.sp_block)
        f.addRow("Agglomerate 원소", self.ed_agg)
        note = QLabel("나머지 두 preprocessing 으로도 함께 계산해 ③ 탭에 비교표를 보여 줍니다.")
        note.setWordWrap(True)
        note.setStyleSheet("color:#555; font-size:11px;")
        f.addRow(note)
        fv.addWidget(g)
        fv.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidget(form_holder)
        scroll.setWidgetResizable(True)
        scroll.setMaximumWidth(500)
        lay.addWidget(scroll)

        rv = QVBoxLayout()
        rv.addWidget(QLabel("<b>샘플 정보</b> — group(비교 그룹)과 Map Sum Spectrum wt% 를 직접 입력 (비워 둘 수 있음)"))
        self.tbl_info = QTableWidget(0, 2)
        rv.addWidget(self.tbl_info, 1)
        rv.addWidget(QLabel("<b>입력 파일</b> (선택한 샘플, 분석 후 표시)"))
        self.tbl_files, self.mdl_files = make_table()
        rv.addWidget(self.tbl_files, 1)
        self.lbl_input = QLabel("")
        self.lbl_input.setWordWrap(True)
        self.lbl_input.setTextInteractionFlags(Qt.TextSelectableByMouse)
        rv.addWidget(self.lbl_input)
        rw = QWidget()
        rw.setLayout(rv)
        lay.addWidget(rw, 1)
        return w

    def _build_map_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        row = QHBoxLayout()
        row.addWidget(QLabel("보기"))
        self.cmb_view = QComboBox()
        self.cmb_view.addItems(VIEWS)
        self.cmb_view.currentIndexChanged.connect(lambda *_: self._refresh_map())
        row.addWidget(self.cmb_view)
        row.addWidget(QLabel("원소"))
        self.cmb_el = QComboBox()
        self.cmb_el.currentIndexChanged.connect(lambda *_: self._refresh_map())
        row.addWidget(self.cmb_el)
        self.lbl_map = QLabel("")
        self.lbl_map.setStyleSheet("color:#555;")
        row.addWidget(self.lbl_map, 1)
        lay.addLayout(row)
        self.map_stack = QStackedWidget()
        self.p_map = PlotPanel("샘플을 추가하고 ▶ 분석 실행을 누르면 맵이 표시됩니다.")
        self.map_stack.addWidget(self.p_map)
        self.web = QWebEngineView() if QWebEngineView is not None else None
        if self.web is not None:
            self.map_stack.addWidget(self.web)
        lay.addWidget(self.map_stack, 1)
        return w

    def _build_metric_tab(self) -> QWidget:
        w = QSplitter(Qt.Horizontal)
        lw = QWidget()
        lv = QVBoxLayout(lw)
        lv.addWidget(QLabel("<b>수치</b> (선택한 샘플, 주 preprocessing)"))
        self.tbl_metric, self.mdl_metric = make_table()
        lv.addWidget(self.tbl_metric, 2)
        lv.addWidget(QLabel("<b>Preprocessing 에 따른 차이</b> (같은 metric 을 세 방법으로 계산)"))
        self.tbl_sens, self.mdl_sens = make_table()
        lv.addWidget(self.tbl_sens, 1)
        w.addWidget(lw)
        self.txt_interp = QTextBrowser()
        self.txt_interp.setOpenExternalLinks(True)
        w.addWidget(self.txt_interp)
        w.setStretchFactor(0, 1)
        w.setStretchFactor(1, 1)
        return w

    def _build_compare_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        self.txt_compare = QTextBrowser()
        self.txt_compare.setMaximumHeight(190)
        lay.addWidget(self.txt_compare)
        self.tbl_compare, self.mdl_compare = make_table(stretch_last=False)
        lay.addWidget(self.tbl_compare, 1)
        return w

    def _build_export_tab(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lv = QVBoxLayout()
        g = QGroupBox("Origin 으로 보낼 그래프")
        gl = QVBoxLayout(g)
        self.kind_list = QListWidget()
        for k, name in GRAPH_KINDS.items():
            it = QListWidgetItem(name)
            it.setData(Qt.UserRole, k)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked)
            self.kind_list.addItem(it)
        self.kind_list.itemChanged.connect(lambda *_: self._refresh_export())
        self.kind_list.currentRowChanged.connect(lambda *_: self._refresh_export())
        gl.addWidget(self.kind_list)
        self.chk_overlay = QCheckBox("체크한 샘플을 한 그래프에 겹치기 (원소별 그래프, 색 = 샘플)")
        self.chk_overlay.toggled.connect(lambda *_: self._refresh_export())
        gl.addWidget(self.chk_overlay)
        lv.addWidget(g)
        g = QGroupBox("원소 맵 → Origin matrix")
        f = QFormLayout(g)
        self.cmb_mat = QComboBox()
        self.cmb_mat.addItems(["보내지 않음", "선택한 샘플만", "체크한 샘플 모두"])
        self.cmb_mat.setCurrentIndex(1)
        self.cmb_mat.currentIndexChanged.connect(lambda *_: self._update_out_status())
        self.ed_mat_el = QLineEdit("C, F")
        self.ed_mat_el.setToolTip("matrix 로 보낼 원소 (쉼표로 구분, 비우면 전부)")
        self.ed_mat_el.editingFinished.connect(self._update_out_status)
        self.chk_3d = QCheckBox("3D colormap surface")
        self.chk_3d.setChecked(True)
        self.chk_contour = QCheckBox("Contour (2D)")
        self.chk_contour.setChecked(True)
        f.addRow("대상", self.cmb_mat)
        f.addRow("원소", self.ed_mat_el)
        r = QHBoxLayout()
        r.addWidget(self.chk_3d)
        r.addWidget(self.chk_contour)
        f.addRow(r)
        lv.addWidget(g)
        g = QGroupBox("Origin 서식")
        f = QFormLayout(g)
        self.pre = {}
        for key, lab, lo, hi, step in (("page_width", "Page 폭 (mm)", 20, 1000, 10), ("page_height", "Page 높이 (mm)", 20, 1000, 10),
                                       ("axis_title_pt", "축 제목 (pt)", 4, 80, 1), ("tick_label_pt", "눈금 글자 (pt)", 4, 80, 1),
                                       ("legend_pt", "범례 (pt)", 4, 80, 1), ("line_width", "선 굵기", 0.1, 10, 0.5),
                                       ("symbol_size", "기호 크기", 1, 40, 1)):
            s = dspin(lo, hi, step, 1)
            s.setValue(float(self.preset[key]))
            s.valueChanged.connect(self._on_preset_changed)
            self.pre[key] = s
            f.addRow(lab, s)
        self.pre_pal = QComboBox()
        self.pre_pal.addItems(list(PALETTES))
        self.pre_pal.setCurrentText(self.preset["palette"])
        self.pre_pal.currentIndexChanged.connect(self._on_preset_changed)
        f.addRow("색 팔레트 (겹치기)", self.pre_pal)
        r = QHBoxLayout()
        r.addWidget(QLabel("이미지도 저장:"))
        self.img_checks = {}
        for fmt in EXPORT_FORMATS:
            c = QCheckBox(fmt)
            c.toggled.connect(self._on_preset_changed)
            self.img_checks[fmt] = c
            r.addWidget(c)
        f.addRow(r)
        lv.addWidget(g)
        g = QGroupBox("내보내기")
        gl = QVBoxLayout(g)
        r = QHBoxLayout()
        self.ed_out = QLineEdit(str(ROOT / "outputs"))
        r.addWidget(self.ed_out, 1)
        r.addWidget(_btn("…", self._browse_out))
        gl.addLayout(r)
        self.btn_origin = _btn("Origin 프로젝트(.opju) 만들기", self.generate_origin)
        self.btn_origin.setStyleSheet("font-weight:bold; padding:6px;")
        gl.addWidget(self.btn_origin)
        self.btn_origin_cancel = _btn("Origin 작업 취소", self.cancel_origin)
        self.btn_origin_cancel.setEnabled(False)
        gl.addWidget(self.btn_origin_cancel)
        self.btn_report = _btn("보고서 · 그림 · CSV 내보내기", self.export_report,
                               "report.html, metrics_tidy.csv, 600 dpi 그림, 3D HTML 을 결과 폴더에 씁니다.")
        gl.addWidget(self.btn_report)
        gl.addWidget(_btn("결과 폴더 열기", self.open_output_dir))
        self.out_status = QLabel("")
        self.out_status.setWordWrap(True)
        gl.addWidget(self.out_status)
        lv.addWidget(g)
        lv.addStretch(1)
        holder = QWidget()
        holder.setLayout(lv)
        scroll = QScrollArea()
        scroll.setWidget(holder)
        scroll.setWidgetResizable(True)
        scroll.setMaximumWidth(500)
        lay.addWidget(scroll)
        self.p_export = PlotPanel("왼쪽 목록에서 그래프를 고르면 Origin 으로 보낼 모습이 미리 표시됩니다.")
        lay.addWidget(self.p_export, 1)
        return w

    # ------------------------------------------------------------------ 공통
    def log(self, msg: str, level: str = "info"):
        mark = {"warn": "⚠ ", "error": "✖ "}.get(level, "")
        self.log_view.appendPlainText(f"[{time.strftime('%H:%M:%S')}] {mark}{msg}")

    def _busy(self) -> bool:
        return any(wk is not None and wk.isRunning() for wk in (self.worker, self.export_worker, self.origin_worker))

    def out_dir(self) -> Path:
        return Path(self.ed_out.text().strip() or (ROOT / "outputs"))

    def _browse_out(self):
        d = QFileDialog.getExistingDirectory(self, "결과 폴더", str(self.out_dir()))
        if d:
            self.ed_out.setText(d)
            self._update_out_status()

    def result_of(self, name: str):
        return next((r for r in self.results if str(r.name) == str(name)), None)

    def current(self):
        it = self.ds_list.currentItem()
        return self.result_of(it.text()) if it is not None else None

    def checked_names(self) -> list[str]:
        return [self.ds_list.item(i).text() for i in range(self.ds_list.count())
                if self.ds_list.item(i).checkState() == Qt.Checked]

    def checked_results(self) -> list:
        return [r for n in self.checked_names() if (r := self.result_of(n)) is not None]

    # ------------------------------------------------------------------ 설정 폼
    def _load_form(self, cfg: dict):
        self._loading = True
        a, i, p = cfg["acquisition"], cfg["input"], cfg["preprocess"]
        self.sp_kv.setValue(float(a["kv"]))
        self.cmb_det.setCurrentText(a["detector"])
        self.ed_desc.setText(str(a.get("sample_description") or ""))
        self.ed_expected.setText(", ".join(a.get("expected_elements") or []))
        self.sp_bar.setValue(float(i["scalebar_um"]))
        self.sp_um.setValue(float(i.get("um_per_px") or 0))
        self.ed_order.setText(", ".join(i["map_order"]))
        self.cmb_pre.setCurrentText(str(p["method"]))
        self.sp_sigma.setValue(float(p["gaussian_sigma_px"]))
        self.sp_bin.setValue(int(p["bin_factor"]))
        self.ed_quadrat.setText(", ".join(f"{v:g}" for v in cfg["quadrat"]["sizes_um"]))
        self.sp_shuffle.setValue(int(cfg["coloc"]["n_shuffle"]))
        self.sp_block.setValue(int(cfg["coloc"]["block_px"]))
        self.ed_agg.setText(", ".join(cfg["agglomerate"]["elements"]))
        self._loading = False
        self._rebuild_info_table()

    def current_cfg(self) -> dict:
        self._pull_info_table()
        try:
            quadrats = [float(v) for v in _split(self.ed_quadrat.text())]
        except ValueError:
            raise ValueError("Quadrat 크기는 숫자를 쉼표로 구분해 적어야 합니다.")
        if not quadrats:
            raise ValueError("Quadrat 크기를 하나 이상 적어야 합니다.")
        over = {
            "acquisition": {"kv": self.sp_kv.value(), "detector": self.cmb_det.currentText(),
                            "sample_description": self.ed_desc.text().strip(),
                            "expected_elements": _split(self.ed_expected.text())},
            "input": {"scalebar_um": self.sp_bar.value(), "um_per_px": self.sp_um.value() or None,
                      "map_order": _split(self.ed_order.text())},
            "preprocess": {"method": self.cmb_pre.currentText(), "gaussian_sigma_px": self.sp_sigma.value(),
                           "bin_factor": self.sp_bin.value()},
            "quadrat": {"sizes_um": quadrats},
            "coloc": {"n_shuffle": self.sp_shuffle.value(), "block_px": self.sp_block.value()},
            "agglomerate": {"elements": _split(self.ed_agg.text())},
            "samples": copy.deepcopy(self.base_cfg.get("samples", {})),
        }
        return load_config(None, _merge_over(self.base_cfg, over))

    def load_settings(self):
        f, _ = QFileDialog.getOpenFileName(self, "설정 불러오기", str(ROOT), "YAML (*.yaml *.yml)")
        if not f:
            return
        try:
            self.base_cfg = load_config(f)
        except Exception as e:
            QMessageBox.warning(self, APP_NAME, f"설정을 읽지 못했습니다.\n{e}")
            return
        self._load_form(self.base_cfg)
        self.log(f"설정 불러옴: {f}")

    def save_settings(self):
        f, _ = QFileDialog.getSaveFileName(self, "설정 저장", str(ROOT / "config.yaml"), "YAML (*.yaml)")
        if not f:
            return
        try:
            dump_config(self.current_cfg(), f)
            self.log(f"설정 저장: {f}")
        except Exception as e:
            QMessageBox.warning(self, APP_NAME, f"설정을 저장하지 못했습니다.\n{e}")

    # ------------------------------------------------------------------ 샘플 정보 표
    def _info_elements(self) -> list[str]:
        els = _split(self.ed_order.text()) or list(self.base_cfg["input"]["map_order"])
        for info in self.base_cfg.get("samples", {}).values():
            for el in (info or {}).get("wt_pct", {}) or {}:
                if el not in els:
                    els.append(el)
        return els

    def _rebuild_info_table(self):
        els = self._info_elements()
        names = [self.ds_list.item(i).text() for i in range(self.ds_list.count())]
        self._loading = True
        self.tbl_info.clear()
        self.tbl_info.setColumnCount(2 + len(els))
        self.tbl_info.setHorizontalHeaderLabels(["샘플", "group"] + [f"{e} wt%" for e in els])
        self.tbl_info.setRowCount(len(names))
        samples = self.base_cfg.get("samples", {})
        for r, name in enumerate(names):
            info = samples.get(name) or {}
            it = QTableWidgetItem(name)
            it.setFlags(it.flags() & ~Qt.ItemIsEditable)
            self.tbl_info.setItem(r, 0, it)
            self.tbl_info.setItem(r, 1, QTableWidgetItem(str(info.get("group", ""))))
            for c, el in enumerate(els):
                v = (info.get("wt_pct") or {}).get(el)
                self.tbl_info.setItem(r, 2 + c, QTableWidgetItem("" if v is None else f"{v:g}"))
        self.tbl_info.resizeColumnsToContents()
        self._loading = False

    def _pull_info_table(self):
        els = [self.tbl_info.horizontalHeaderItem(c).text().replace(" wt%", "") for c in range(2, self.tbl_info.columnCount())]
        samples = self.base_cfg.setdefault("samples", {})
        for r in range(self.tbl_info.rowCount()):
            name = self.tbl_info.item(r, 0).text()
            info = dict(samples.get(name) or {})
            grp = (self.tbl_info.item(r, 1).text() if self.tbl_info.item(r, 1) else "").strip()
            if grp:
                info["group"] = grp
            else:
                info.pop("group", None)
            wt = {}
            for c, el in enumerate(els):
                cell = self.tbl_info.item(r, 2 + c)
                txt = cell.text().strip() if cell else ""
                if txt:
                    try:
                        wt[el] = float(txt)
                    except ValueError:
                        raise ValueError(f"샘플 {name} 의 {el} wt% 가 숫자가 아닙니다: {txt!r}")
            info["wt_pct"] = wt
            samples[name] = info

    # ------------------------------------------------------------------ 샘플 목록
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.add_paths([u.toLocalFile() for u in e.mimeData().urls()])

    def add_files(self):
        files, _ = QFileDialog.getOpenFileNames(self, "AZtec report 추가", "", "AZtec report (*.docx);;모든 파일 (*)")
        self.add_paths(files)

    def add_folder(self):
        d = QFileDialog.getExistingDirectory(self, "샘플 폴더 또는 샘플들이 들어 있는 폴더")
        if d:
            self.add_paths([d])

    def add_paths(self, paths: list):
        existing = {self.ds_list.item(i).data(Qt.UserRole) for i in range(self.ds_list.count())}
        names = {self.ds_list.item(i).text() for i in range(self.ds_list.count())}
        added = 0
        for p in paths:
            try:
                found = discover_samples(p)
            except Exception as e:
                self.log(f"{p}: {e}", "error")
                continue
            if not found:
                self.log(f"{p}: 샘플을 찾지 못했습니다 (.docx, 또는 TIFF/CSV/PNG 가 든 폴더가 필요)", "warn")
            for s in found:
                name = s.stem if s.is_file() else s.name
                if str(s) in existing:
                    continue
                if name in names:
                    self.log(f"{s}: 같은 이름의 샘플 '{name}' 이 이미 있어 건너뜁니다 (파일 이름을 바꿔 주세요).", "warn")
                    continue
                it = QListWidgetItem(name)
                it.setData(Qt.UserRole, str(s))
                it.setToolTip(str(s))
                it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                it.setCheckState(Qt.Checked)
                self.ds_list.addItem(it)
                existing.add(str(s))
                names.add(name)
                added += 1
        if added:
            self.log(f"샘플 {added}개 추가")
            if self.ds_list.currentRow() < 0:
                self.ds_list.setCurrentRow(0)
            try:
                self._pull_info_table()
            except ValueError:
                pass
            self._rebuild_info_table()
            self._update_out_status()

    def remove_current(self):
        row = self.ds_list.currentRow()
        if row < 0 or self._busy():
            return
        name = self.ds_list.item(row).text()
        self.ds_list.takeItem(row)
        self.results = [r for r in self.results if str(r.name) != name]
        self._rebuild_info_table()
        self._refresh_all()

    # ------------------------------------------------------------------ 분석
    def run_analysis(self):
        if self._busy():
            return
        inputs = [self.ds_list.item(i).data(Qt.UserRole) for i in range(self.ds_list.count())
                  if self.ds_list.item(i).checkState() == Qt.Checked]
        if not inputs:
            QMessageBox.information(self, APP_NAME, "체크된 샘플이 없습니다. 파일이나 폴더를 먼저 추가하세요.")
            return
        try:
            cfg = self.current_cfg()
        except ValueError as e:
            QMessageBox.warning(self, APP_NAME, str(e))
            return
        self.cfg_used = cfg
        self.worker = AnalysisWorker(inputs, cfg, self)
        self.worker.log.connect(lambda m: self.log(m.splitlines()[0] if "FAILED" not in m else m, "info"))
        self.worker.progress.connect(self._on_progress)
        self.worker.finished_all.connect(self._on_analysis_finished)
        self.btn_run.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.log(f"분석 시작: 샘플 {len(inputs)}개, preprocessing = {cfg['preprocess']['method']}, "
                 f"{cfg['acquisition']['kv']:g} kV, {cfg['acquisition']['detector']}")
        self.worker.start()

    def cancel_analysis(self):
        if self.worker is not None and self.worker.isRunning():
            self.worker.cancel()
            self.log("취소 요청 — 진행 중인 샘플이 끝나면 멈춥니다.")

    def _on_progress(self, done: int, total: int, what: str):
        self.progress.setMaximum(max(total, 1))
        self.progress.setValue(done)
        self.progress_label.setText(what)

    def _on_analysis_finished(self, results, errors, paths, cancelled: bool):
        self.btn_run.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        new = {str(r.name) for r in results}
        self.results = [r for r in self.results if str(r.name) not in new] + list(results)
        order = {self.ds_list.item(i).text(): i for i in range(self.ds_list.count())}
        self.results.sort(key=lambda r: order.get(str(r.name), 1e9))
        self.errors, self.paths = list(errors), list(paths)
        for name, err in errors:
            self.log(f"{name}: {err}", "error")
        self.log(f"분석 {'취소됨' if cancelled else '완료'}: 성공 {len(results)}개, 실패 {len(errors)}개")
        if errors:
            QMessageBox.warning(self, APP_NAME, "일부 샘플을 분석하지 못했습니다.\n\n" +
                                "\n".join(f"{n}: {e}" for n, e in errors[:6]))
        self._refresh_all()

    # ------------------------------------------------------------------ 화면 갱신
    def _refresh_all(self):
        self._refresh_views()
        self._refresh_compare()
        self._update_out_status()

    def _refresh_views(self):
        res = self.current()
        els = list(res.main.maps) if res is not None else []
        if [self.cmb_el.itemText(i) for i in range(self.cmb_el.count())] != els:
            self.cmb_el.blockSignals(True)
            self.cmb_el.clear()
            self.cmb_el.addItems(els)
            self.cmb_el.blockSignals(False)
        self._refresh_data(res)
        idx = self.tabs.currentIndex()
        if idx == 1:
            self._refresh_map()
        elif idx == 2:
            self._refresh_metric(res)
        elif idx == 4:
            self._refresh_export()

    def _refresh_data(self, res):
        if res is None:
            self.mdl_files.set_frame(None)
            self.lbl_input.setText("")
            return
        s = res.sample
        rows = [{"file": f.get("file"), "kind": f.get("kind"), "element": f.get("element", ""),
                 "size (w×h px)": "×".join(map(str, f.get("size_px", []))), "bit depth": f.get("bit_depth", ""),
                 "scale bar (px)": f.get("scalebar_px", "")} for f in s.meta.get("files", [])]
        self.mdl_files.set_frame(pd.DataFrame(rows))
        self.tbl_files.resizeColumnsToContents()
        shape = next(iter(s.maps.values())).shape
        txt = (f"<b>입력 Level {res.level}</b>: {html.escape(res.intensity_kind)}<br>"
               f"맵 {shape[1]} × {shape[0]} px, {s.um_per_px:.4f} µm/px ({html.escape(str(s.meta.get('um_per_px_source')))}), "
               f"시야 {shape[1] * s.um_per_px:.1f} × {shape[0] * s.um_per_px:.1f} µm<br>"
               f"원소 배정: {html.escape(str(s.meta.get('element_assignment', '파일 이름')))}<br>"
               f"주 preprocessing: {html.escape(res.main.description)} · threshold: {html.escape(res.main.threshold_method)}")
        r = res.reg_info
        if r.get("r_zero") is not None:
            txt += (f"<br>registration: 기준 {r['reference']}, shift 0 에서 r = {r['r_zero']:+.3f}, "
                    f"적용 shift (dy, dx) = ({r['dy']}, {r['dx']}) px")
        self.lbl_input.setText(txt)

    def _refresh_map(self):
        res = self.current()
        if res is None:
            self.map_stack.setCurrentIndex(0)
            self.p_map.clear("샘플을 추가하고 ▶ 분석 실행을 누르면 맵이 표시됩니다.")
            self.lbl_map.setText("")
            return
        v, view, el = res.main, self.cmb_view.currentText(), self.cmb_el.currentText()
        unit = "intensity (a.u.)" if res.level == "B" else "value"
        self.cmb_el.setEnabled(view in ("2D 맵", "3D surface"))
        self.lbl_map.setText(NOT_3D if view.startswith("3D") else f"{v.description}")
        if el not in v.maps:
            el = next(iter(v.maps))
        if view == "2D 맵":
            self.map_stack.setCurrentIndex(0)
            self.p_map.draw_image(v.maps[el], v.um_per_px, f"{res.name} — {el}", label=unit)
        elif view in ("전자 이미지", "Segmentation"):
            self.map_stack.setCurrentIndex(0)
            if res.sample.electron is None:
                self.p_map.clear("이 샘플에는 전자 이미지가 없습니다.")
            elif view == "전자 이미지":
                self.p_map.draw_image(res.sample.electron, res.sample.electron_um_per_px,
                                      f"{res.name} — electron image ({self.cfg_used['acquisition']['detector']})",
                                      cmap="gray", vmax=1)
            else:
                si = res.seg_info
                self.p_map.draw_segmentation(res.sample.electron, res.regions_native, res.sample.electron_um_per_px,
                                             "Segmentation", note="전자 이미지 texture 기반의 근사 분류입니다. 넓고 매끈한 void 도 "
                                             f"large 로 분류될 수 있습니다. ({si.get('method', '')})")
        else:
            self._show_3d(res, view, el, unit)

    def _show_3d(self, res, view: str, el: str, unit: str):
        from .. import visualize as V
        v = res.main
        det = self.cfg_used["acquisition"]["detector"]
        if view != "3D surface" and view.startswith("3D overlay") and v.sem is None:
            self.map_stack.setCurrentIndex(0)
            self.p_map.clear("이 샘플에는 전자 이미지가 없어 overlay 를 만들 수 없습니다.")
            return
        if self.web is None:
            self.map_stack.setCurrentIndex(0)
            if view == "3D surface":
                self.p_map.draw_surface(v.maps[el], v.um_per_px, f"{res.name} — {el}", unit, note=NOT_3D)
            elif view.startswith("3D overlay"):
                self.p_map.draw_surface(v.sem, v.um_per_px, f"{res.name} — {el} colour over {det} brightness",
                                        f"{det} brightness (a.u.)", colour=v.maps[el], note=NOT_3D)
            else:
                self.p_map.clear("Stacked layers 보기는 웹 엔진(PySide6 QtWebEngine)이 필요합니다.")
            return
        if view == "3D surface":
            fig = V.plotly_surfaces({el: v.maps[el]}, v.um_per_px, unit, str(res.name))
        elif view.startswith("3D overlay"):
            fig = V.plotly_overlay(v.sem, v.maps, v.um_per_px, unit, det, str(res.name))
        else:
            fig = V.plotly_stack(v.maps, v.um_per_px, unit, str(res.name))
        fig.update_layout(height=None, autosize=True)
        f = self._tmp3d / "view.html"
        V.write_html(fig, f)
        self.map_stack.setCurrentWidget(self.web)
        self.web.load(QUrl.fromLocalFile(str(f)))

    def _refresh_metric(self, res):
        if res is None:
            self.mdl_metric.set_frame(None)
            self.mdl_sens.set_frame(None)
            self.txt_interp.setHtml("<p style='color:#667'>분석을 실행하면 수치와 해석이 표시됩니다.</p>")
            return
        from ..interpret import interpret_sample
        from ..report import _sensitivity_table
        t = pd.DataFrame(res.main.rows)[["category", "metric", "element", "region", "scale_um", "value", "unit"]]
        self.mdl_metric.set_frame(t)
        self.tbl_metric.resizeColumnsToContents()
        self.mdl_sens.set_frame(_sensitivity_table(res) if len(res.variants) > 1 else None)
        self.tbl_sens.resizeColumnsToContents()
        parts = [f"<h3>샘플 {html.escape(str(res.name))} — 점검과 해석</h3>",
                 "<p>" + " ".join(f"<b style='color:{c}'>[{k}]</b>" for k, c in LABEL_COLOURS.items())
                 + "<br><span style='color:#555'>measured: 계산한 값 · inferred: 가정이 들어간 해석 · hypothesis: 이 데이터로는 "
                   "확인할 수 없는 가능성 · general knowledge: 문헌으로 확인하지 않은 일반 지식</span></p>",
                 "<h4>Artifact 와 한계</h4><ul>"]
        for a in res.artifacts:
            mark = "<b style='color:#b00020'>[주의]</b>" if a["flag"] else "<b style='color:#2a6'>[정보]</b>"
            parts.append(f"<li>{mark} {_label(a['label'])} <b>{html.escape(a['check'])}</b>: {html.escape(a['message'])}</li>")
        parts.append("</ul><h4>해석 (이 맵 1장 기준)</h4><ul>")
        for s in interpret_sample(res):
            extra = f"<br><span style='color:#555'>검증 실험: {html.escape(s['test'])}</span>" if s.get("test") else ""
            if s.get("refs"):
                extra += f"<br><span style='color:#555'>문헌: {html.escape('; '.join(s['refs']))}</span>"
            parts.append(f"<li>{_label(s['label'])} {html.escape(s['text'])}{extra}</li>")
        parts.append("</ul>")
        self.txt_interp.setHtml("".join(parts))

    def _refresh_compare(self):
        from ..interpret import interpret_across
        from ..metrics import group_statistics
        from ..report import comparison_table, tidy_table
        res = self.checked_results()
        if not res:
            self.mdl_compare.set_frame(None)
            self.txt_compare.setHtml("<p style='color:#667'>분석한 샘플이 없습니다.</p>")
            return
        tidy = tidy_table(res)
        try:
            cfg = getattr(self, "cfg_used", self.base_cfg)
            gstats = group_statistics(tidy, int(cfg["stats"]["min_n_per_group"]), float(cfg["stats"]["alpha"]))
        except Exception as e:
            gstats = pd.DataFrame()
            self.log(f"그룹 통계 계산 실패: {e}", "warn")
        self.gstats = gstats
        self.mdl_compare.set_frame(comparison_table(tidy))
        self.tbl_compare.resizeColumnsToContents()
        items = "".join(f"<li>{_label(s['label'])} {html.escape(s['text'])}"
                        + (f"<br><span style='color:#555'>필요한 것: {html.escape(s['test'])}</span>" if s.get("test") else "")
                        + "</li>" for s in interpret_across(res, gstats))
        self.txt_compare.setHtml(f"<ul>{items}</ul><p style='color:#555'>아래 표의 mean / sd 는 체크한 샘플 전체의 기술 통계이며 "
                                 "그룹 검정이 아닙니다.</p>")

    # ------------------------------------------------------------------ 그래프 · 내보내기
    def _on_preset_changed(self, *_):
        for k, s in self.pre.items():
            self.preset[k] = s.value()
        self.preset["palette"] = self.pre_pal.currentText()
        self.preset["export_formats"] = [f for f, c in self.img_checks.items() if c.isChecked()]
        self._refresh_export()

    def _export_kinds(self) -> list:
        return [self.kind_list.item(i).data(Qt.UserRole) for i in range(self.kind_list.count())
                if self.kind_list.item(i).checkState() == Qt.Checked]

    def _level(self) -> float:
        return float(getattr(self, "cfg_used", self.base_cfg)["autocorr"]["level"])

    def _matrix_samples(self) -> list:
        mode = self.cmb_mat.currentIndex()
        if mode == 1:
            cur = self.current()
            return [str(cur.name)] if cur is not None else []
        return [str(r.name) for r in self.checked_results()] if mode == 2 else []

    def _matrix_plots(self) -> list:
        return [k for k, c in (("3d", self.chk_3d), ("contour", self.chk_contour)) if c.isChecked()]

    def _make_job(self) -> dict:
        return make_job(self.checked_results(), self.out_dir(), self.preset, self._export_kinds(),
                        self.chk_overlay.isChecked(), self._matrix_samples(), _split(self.ed_mat_el.text()) or None,
                        self._matrix_plots(), self._level())

    def _refresh_export(self):
        self._update_out_status()
        res = self.checked_results()
        it = self.kind_list.currentItem()
        if not res or it is None:
            self.p_export.clear("분석을 실행한 뒤 왼쪽 목록에서 그래프를 고르면 미리보기가 표시됩니다.")
            return
        kind = it.data(Qt.UserRole)
        graphs = build_graphs(res, self.preset, [kind], self.chk_overlay.isChecked(), self._level())
        if not graphs:
            self.p_export.clear("이 그래프는 만들 수 없습니다 (샘플 비교 그래프는 체크한 샘플이 2개 이상일 때만).")
            return
        cur = self.current()
        g = next((g for g in graphs if cur is not None and str(cur.name) in g.sample_names), graphs[0])
        self.p_export.draw_spec(g, self.preset)

    def _update_out_status(self):
        try:
            job = self._make_job()
            n, m = len(job["graphs"]), len(job["matrices"])
            pages = n + m * len(job["matrix_plots"])
            msg = f"Origin: 그래프 {n}개, matrix {m}개 (graph page 합계 {pages}개) → {self.out_dir() / PROJECT_NAME}"
            if m > 8:
                msg += "<br><span style='color:#b9770e'>⚠ matrix 가 많으면 Origin 작업이 오래 걸립니다.</span>"
        except Exception as e:
            msg = f"<span style='color:#b00020'>{html.escape(str(e))}</span>"
        self.out_status.setText(msg)

    def generate_origin(self):
        if self._busy():
            return
        try:
            job = self._make_job()
        except Exception as e:
            QMessageBox.warning(self, APP_NAME, f"Origin 작업을 준비하지 못했습니다.\n{e}")
            return
        if not job["graphs"] and not job["matrices"]:
            QMessageBox.information(self, APP_NAME, "만들 그래프가 없습니다. 분석을 실행하고 그래프 종류를 체크하세요.")
            return
        self.origin_worker = OriginWorker(job, timeout_s=job_timeout(job), parent=self)
        self.origin_worker.event.connect(self._on_origin_event)
        self.origin_worker.finished_job.connect(self._on_origin_finished)
        self.btn_origin.setEnabled(False)
        self.btn_origin_cancel.setEnabled(True)
        self.log(f"Origin 작업 시작: 그래프 {len(job['graphs'])}개, matrix {len(job['matrices'])}개 "
                 "(새 Origin instance 를 따로 띄웁니다. 열어 둔 Origin 창은 건드리지 않습니다)")
        self.origin_worker.start()

    def _on_origin_event(self, ev: dict):
        e = ev.get("event")
        if e == "graph_done":
            self.log(f"Origin: {ev.get('graph')} 완료")
        elif e == "warning":
            self.log(f"Origin: {ev.get('msg')}", "warn")
        elif e == "labtalk_failed":
            self.log(f"Origin LabTalk 실패: {ev.get('script')}", "warn")
        elif e == "error":
            self.log(f"Origin 오류: {ev.get('msg')}", "error")
        elif e == "progress":
            self.progress.setMaximum(max(ev.get("total", 1), 1))
            self.progress.setValue(ev.get("done", 0))

    def _on_origin_finished(self, r: dict):
        self.btn_origin.setEnabled(True)
        self.btn_origin_cancel.setEnabled(False)
        if r.get("ok"):
            v, vc = r.get("verify", {}), r.get("value_check", {})
            self.log(f"Origin 프로젝트 저장: {r.get('project')}  (다시 열어 검증: page {len(v.get('pages', {}))}개, "
                     f"plot 수 일치 = {v.get('match')})")
            self.log(f"값 대조: 배열 {vc.get('arrays', 0)}개, 값 {vc.get('values', 0)}개를 Origin 에서 다시 읽어 비교, "
                     f"최대 차이 = {vc.get('max_abs_diff', float('nan')):.3g}")
            if r.get("failed_labtalk"):
                self.log(f"일부 서식 명령 {len(r['failed_labtalk'])}건이 적용되지 않았습니다 (origin_log.txt 참조).", "warn")
        else:
            self.log(f"Origin 작업 실패: {r.get('error')}", "error")
            QMessageBox.warning(self, APP_NAME, f"Origin 프로젝트를 만들지 못했습니다.\n{r.get('error')}")

    def cancel_origin(self):
        if self.origin_worker is not None and self.origin_worker.isRunning():
            self.origin_worker.cancel()

    def export_report(self):
        if self._busy():
            return
        res = self.checked_results()
        if not res:
            QMessageBox.information(self, APP_NAME, "분석한 샘플이 없습니다.")
            return
        cfg = getattr(self, "cfg_used", self.base_cfg)
        self.export_worker = ExportWorker(res, cfg, self.out_dir(), self.errors, self.paths, self)
        self.export_worker.log.connect(self.log)
        self.export_worker.finished_export.connect(self._on_export_finished)
        self.btn_report.setEnabled(False)
        self.log(f"보고서 내보내기 시작 → {self.out_dir()} (600 dpi 그림을 만드느라 샘플당 수십 초 걸립니다)")
        self.export_worker.start()

    def _on_export_finished(self, out, error: str):
        self.btn_report.setEnabled(True)
        if error:
            self.log(f"보고서 내보내기 실패: {error}", "error")
            QMessageBox.warning(self, APP_NAME, f"보고서를 만들지 못했습니다.\n{error.splitlines()[0]}")
            return
        self.log(f"보고서 완료: {out['report']}")
        if QMessageBox.question(self, APP_NAME, f"보고서를 만들었습니다.\n{out['report']}\n\n지금 열까요?") == QMessageBox.Yes:
            os.startfile(str(out["report"]))

    def open_output_dir(self):
        d = self.out_dir()
        d.mkdir(parents=True, exist_ok=True)
        os.startfile(str(d))

    def closeEvent(self, e):
        if self._busy() and QMessageBox.question(self, APP_NAME, "작업이 진행 중입니다. 그래도 닫을까요?") != QMessageBox.Yes:
            e.ignore()
            return
        for wk in (self.worker, self.origin_worker):
            if wk is not None and wk.isRunning():
                wk.cancel()
                wk.wait(15000)
        e.accept()


def _label(label: str) -> str:
    return f"<b style='color:{LABEL_COLOURS.get(label, '#555')}'>[{html.escape(label)}]</b>"


def _merge_over(base: dict, over: dict) -> dict:
    """base 설정 위에 폼 값을 덮어쓴 dict (load_config 의 overrides 로 넘길 형태)."""
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k != "samples":
            out[k] = {**out[k], **v}
        else:
            out[k] = v
    return out


def run_app(argv: list) -> int:
    app = QApplication(argv)
    app.setApplicationName(APP_NAME)
    w = MainWindow()
    w.show()
    paths = [p for p in argv[1:] if Path(p).exists()]
    if paths:
        w.add_paths(paths)
    return app.exec()
