"""Origin graph/matrix specifications, the value read-back check, and an off-screen run of the desktop window."""
import json
import os
import re

import numpy as np
import pytest
from PIL import Image

from semeds.config import load_config
from semeds.origin import worker as W
from semeds.origin.job import make_job
from semeds.origin.spec import GRAPH_KINDS, build_graphs, build_matrices
from semeds.report import analyze_inputs
from test_pipeline import COLOURS, _report_image, _synthetic_sample


def _write_sample(folder, gain=1.0):
    sem, _, maps = _synthetic_sample()
    folder.mkdir()
    g = (sem * 255).astype(np.uint8)
    _report_image(np.dstack([g] * 3), bar_px=80).save(folder / "0_electron.png")
    for i, el in enumerate(["C", "O", "F", "Ni"]):
        m = maps[el] if el != "F" else np.clip(maps[el] * gain + 0.02 * i, 0, 1)
        v = np.round(m / m.max() * 255).astype(np.uint8)
        _report_image(np.dstack([v * c for c in COLOURS[el]]).astype(np.uint8), bar_px=40).save(folder / f"{i + 1}_{el}.png")


@pytest.fixture(scope="module")
def two_results(tmp_path_factory):
    root = tmp_path_factory.mktemp("two")
    _write_sample(root / "A1")
    _write_sample(root / "B 2", gain=0.7)            # a name with a space, like real file names
    cfg = load_config(overrides={"coloc": {"n_shuffle": 10}, "input": {"scalebar_um": 20.0}})
    results, errors, _ = analyze_inputs([root], cfg, log=lambda *_: None)
    assert not errors and [r.name for r in results] == ["A1", "B 2"]
    return results, root, cfg


def test_graph_specs_are_valid_for_origin(two_results):
    results, _, _ = two_results
    graphs = build_graphs(results, {"palette": ""})
    ids = [g.id for g in graphs]
    assert len(ids) == len(set(ids))
    assert {g.kind for g in graphs} == set(GRAPH_KINDS)             # every kind produced something
    for g in graphs:
        assert re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,23}", g.id), g.id   # Origin short name rules
        if g.column:                                                  # category column graph
            c = g.column
            assert len(c["categories"]) == len(c["values"]) == len(c["lo"]) == len(c["hi"]) == len(c["labels"])
            tol = 1e-9          # equal-sized synthetic discs: mean and min differ only by rounding
            assert all(a - tol <= m <= b + tol for a, m, b in zip(c["lo"], c["values"], c["hi"]))
            assert g.y_range[1] >= max(c["hi"])
            continue
        assert g.curves and g.x_range and g.y_range
        for c in g.curves:
            assert len(c.x) == len(c.y) > 0 and np.isfinite(c.x).all() and np.isfinite(c.y).all(), (g.id, c.label)
            if g.x_log:
                assert min(c.x) > 0
            if g.y_log:
                assert min(c.y) > 0
            assert c.comment                                          # every column says what it is
    json.dumps([g.to_dict() for g in graphs])                         # must be serialisable for the worker


def test_graph_values_equal_the_computed_metrics(two_results):
    results, _, _ = two_results
    r = results[0]
    g = next(g for g in build_graphs([r], {}, ["quadrat_cv"]) if g.id == "CV_sA1")
    c = next(c for c in g.curves if c.label == "Ni")
    assert np.allclose(c.y, r.main.quadrat["Ni"]["cv"]) and np.allclose(c.x, r.main.quadrat["Ni"]["size_um"])
    # the synthetic C map repeats every 16 um, so its 16 um quadrats are identical: CV = 0 cannot go on a log axis
    q = r.main.quadrat["C"]
    c0 = next(c for c in g.curves if c.label == "C")
    assert (q["cv"] <= 1e-12).sum() == 1 and len(c0.x) == len(q) - 1 and "1개 제외" in c0.comment
    assert any("빠졌습니다" in n for n in g.notes)
    cmp_ = next(g for g in build_graphs(results, {}, ["cmp_coloc"]))
    cf = next(c for c in cmp_.curves if c.label == "C-F")
    assert cf.x == [1.0, 2.0] and np.allclose(cf.y, [x.main.coloc["C-F"]["pearson_r"] for x in results])
    assert "1 = A1" in cmp_.notes[0] and "2 = B 2" in cmp_.notes[0]
    assert build_graphs([r], {}, ["cmp_coloc"]) == []                 # comparison needs at least two samples


def test_agglomerate_column_graph_shows_mean_and_min_max(two_results):
    results, _, _ = two_results
    graphs = build_graphs(results, {}, ["cmp_agg"])
    assert [g.id for g in graphs] == ["Cmp_AggCol_C", "Cmp_AggCol_F"]
    c = graphs[0].column
    assert c["categories"] == ["A1", "B 2"]
    for i, r in enumerate(results):
        d = r.main.agg_tables["C"]["eq_diameter_um"].to_numpy()
        assert c["values"][i] == pytest.approx(d.mean()) and c["lo"][i] == d.min() and c["hi"][i] == d.max()
        assert c["labels"][i] == f"{d.mean():.1f} ({d.min():.1f}–{d.max():.1f})" and c["n"][i] == d.size
    assert "반복 측정의 오차가 아니라" in graphs[0].notes[0] and "하한" in graphs[0].notes[1]
    assert build_graphs(results[:1], {}, ["cmp_agg"]) == []           # a comparison needs two samples


def test_overlay_mode_makes_one_graph_per_element(two_results):
    results, _, _ = two_results
    graphs = build_graphs(results, {"palette": ""}, ["acf"], overlay=True)
    assert [g.id for g in graphs] == ["ACF_C_all", "ACF_O_all", "ACF_F_all", "ACF_Ni_all"]
    assert [c.label for c in graphs[0].curves if c.legend] == ["A1", "B 2"]


def test_matrices_and_job(two_results, tmp_path):
    results, _, _ = two_results
    mats = build_matrices(results[:1], ["C", "F"])
    assert [m.id for m in mats] == ["Map_sA1_C", "Map_sA1_F"]
    img = results[0].main.maps["C"]
    assert np.allclose(mats[0].z, img) and mats[0].x_max == pytest.approx(img.shape[1] * 0.5)
    assert "높이·깊이가 아님" in mats[0].comment
    job = make_job(results, tmp_path, kinds=["acf"], matrix_samples=["B 2"], matrix_elements=["Ni"], matrix_plots=["3d"])
    assert [m["id"] for m in job["matrices"]] == ["Map_sB_2_Ni"] and job["matrix_plots"] == ["3d"]
    assert len(job["graphs"]) == 2 and job["project_name"].endswith(".opju")
    assert make_job(results, tmp_path, kinds=["acf"])["matrices"] == []   # nothing sent unless asked
    json.dumps(job)


def test_value_readback_check():
    W.VALUE_CHECK.update(arrays=0, values=0, max_abs_diff=0.0)
    W.check_values([1.0, 2.5, float("nan")], ((1.0,), (2.5,), (-1.23456789e-300,)), "ok")   # Origin column shape
    W.check_values([[1.0, 2.0], [3.0, 4.0]], ((1.0, 2.0), (3.0, 4.0)), "matrix")
    assert W.VALUE_CHECK["arrays"] == 2 and W.VALUE_CHECK["values"] == 7 and W.VALUE_CHECK["max_abs_diff"] == 0.0
    with pytest.raises(RuntimeError, match="보낸 값과 다름"):
        W.check_values([1.0, 2.0], ((1.0,), (2.001,)), "bad")
    with pytest.raises(RuntimeError, match="개수가 다름"):
        W.check_values([1.0, 2.0], ((1.0,),), "short")
    # a value that comes back as missing (or the reverse) is a mismatch; NaN comparisons alone would not catch it
    for sent, back in ((2.0, float("nan")), (0.0, -1.23456789e-300), (float("nan"), 2.0)):
        with pytest.raises(RuntimeError, match="보낸 값과 다름"):
            W.check_values([1.0, sent], ((1.0,), (back,)), "missing")


def test_main_window_offscreen(two_results, tmp_path, monkeypatch):
    """Drive the real window without a display: add samples, analyse, visit every tab and view, export."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication, QMessageBox
    from semeds.ui import main_window as MW
    monkeypatch.setattr(MW, "QWebEngineView", None)                   # no web engine in the test
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.No)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    app = QApplication.instance() or QApplication([])
    _, root, _ = two_results
    w = MW.MainWindow()
    w.sp_bar.setValue(20.0)
    w.sp_shuffle.setValue(10)
    w.ed_expected.setText("Ni, Co, O, C, F")
    w.add_paths([str(root)])
    assert [w.ds_list.item(i).text() for i in range(w.ds_list.count())] == ["A1", "B 2"]
    assert w.tbl_info.rowCount() == 2
    w.tbl_info.item(0, 1).setText("grpA")
    w.tbl_info.item(0, 2).setText("23.5")                             # C wt% of sample A1

    def wait(worker_attr):
        loop = QEventLoop()
        t = QTimer()
        t.timeout.connect(lambda: loop.quit() if not getattr(w, worker_attr).isRunning() else None)
        t.start(50)
        QTimer.singleShot(120000, loop.quit)
        loop.exec()
        app.processEvents()

    w.run_analysis()
    wait("worker")
    assert [str(r.name) for r in w.results] == ["A1", "B 2"] and not w.errors
    assert w.results[0].group == "grpA" and w.results[0].wt_pct == {"C": 23.5}
    assert w.cfg_used["acquisition"]["expected_elements"] == ["Ni", "Co", "O", "C", "F"]
    for tab in range(w.tabs.count()):
        w.tabs.setCurrentIndex(tab)
        for row in range(w.ds_list.count()):
            w.ds_list.setCurrentRow(row)
            app.processEvents()
    w.tabs.setCurrentIndex(1)
    for i in range(w.cmb_view.count()):                               # every map / 3D view draws without error
        w.cmb_view.setCurrentIndex(i)
        app.processEvents()
    assert w.mdl_metric.rowCount() > 50 and w.mdl_compare.rowCount() > 20
    assert "Co" in w.txt_interp.toPlainText() and "hypothesis" in w.txt_interp.toPlainText()
    assert "검정을 수행하지 않았습니다" in w.txt_compare.toPlainText()
    w.tabs.setCurrentIndex(4)
    for i in range(w.kind_list.count()):
        w.kind_list.setCurrentRow(i)
        app.processEvents()
    w.chk_overlay.setChecked(True)
    w.ed_out.setText(str(tmp_path / "out"))
    job = w._make_job()
    assert len(job["graphs"]) > 10 and [m["sample"] for m in job["matrices"]] == ["B 2", "B 2"]   # current sample, C and F
    w.cfg_used["figure"]["dpi"] = 50
    w.export_report()
    wait("export_worker")
    assert (tmp_path / "out" / "report.html").exists() and (tmp_path / "out" / "A1" / "3d_surfaces.html").exists()
    Image.open(tmp_path / "out" / "A1" / "fig_overview.png").verify()
    w.close()
