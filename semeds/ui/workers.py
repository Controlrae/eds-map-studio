"""백그라운드 작업 (GUI 응답성 유지). UI 갱신은 signal 로 메인 스레드에서만 한다."""
from __future__ import annotations

import threading
import traceback

from PySide6.QtCore import QObject, QThread, Signal

from ..origin.runner import run_job


class AnalysisWorker(QThread):
    log = Signal(str)
    progress = Signal(int, int, str)
    finished_all = Signal(object, object, object, bool)     # results, errors, paths, cancelled

    def __init__(self, inputs: list, cfg: dict, parent: QObject | None = None):
        super().__init__(parent)
        self.inputs, self.cfg = list(inputs), cfg
        self._cancel = threading.Event()

    def cancel(self):
        self._cancel.set()

    def run(self):
        from ..report import analyze_inputs
        try:
            results, errors, paths = analyze_inputs(self.inputs, self.cfg, log=self.log.emit,
                                                    cancel=self._cancel.is_set, progress=self.progress.emit)
        except Exception as e:
            self.log.emit(f"분석 실패: {e}\n{traceback.format_exc(limit=4)}")
            results, errors, paths = [], [("전체", str(e))], []
        self.finished_all.emit(results, errors, paths, self._cancel.is_set())


class ExportWorker(QThread):
    """보고서(HTML), 그림(PNG/PDF), 3D HTML, CSV 를 결과 폴더에 쓴다."""
    log = Signal(str)
    finished_export = Signal(object, str)      # out dict | None, error

    def __init__(self, results: list, cfg: dict, outdir, errors: list, paths: list, parent: QObject | None = None):
        super().__init__(parent)
        self.args = (results, cfg, outdir, errors, paths)

    def run(self):
        from ..report import write_outputs
        try:
            out = write_outputs(*self.args, log=self.log.emit)
            self.finished_export.emit(out, "")
        except Exception as e:
            self.finished_export.emit(None, f"{e}\n{traceback.format_exc(limit=4)}")


class OriginWorker(QThread):
    event = Signal(dict)
    finished_job = Signal(dict)

    def __init__(self, job: dict, timeout_s: float = 300.0, parent: QObject | None = None):
        super().__init__(parent)
        self.job = job
        self.timeout_s = timeout_s
        self._cancel = threading.Event()

    def cancel(self):
        self._cancel.set()

    def run(self):
        try:
            result = run_job(self.job, self.timeout_s, on_event=self.event.emit, cancel=self._cancel)
        except Exception as e:
            result = {"ok": False, "error": f"실행 실패: {e}", "exit_code": None}
        self.finished_job.emit(result)
