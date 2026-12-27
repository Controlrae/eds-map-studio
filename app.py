"""Streamlit GUI.   실행:  .venv\\Scripts\\python -m streamlit run app.py"""
from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from semeds import visualize as V
from semeds.config import load_config
from semeds.report import comparison_table, run_batch

st.set_page_config(page_title="SEM-EDS map analysis", layout="wide")
st.title("SEM-EDS elemental map 공간분포 분석")
ROOT = Path(__file__).resolve().parent

with st.sidebar:
    st.header("측정 조건")
    kv = st.number_input("가속전압 (kV)", 1.0, 30.0, 15.0, 0.5)
    detector = st.radio("전자 이미지 detector", ["SE", "BSE"], horizontal=True)
    st.header("입력")
    scalebar = st.number_input("Scale bar 값 (um)", 0.1, 1000.0, 25.0)
    um_override = st.number_input("맵 pixel size 직접 지정 (um/px, 0 = scale bar에서 계산)", 0.0, 100.0, 0.0, format="%.4f")
    map_order = st.text_input("Level B 원소 맵 순서 (문서 순서)", "C, O, F, Ni")
    expected = st.text_input("예상 원소 (없으면 경고)", "Ni, Co, Mn, O, C, F")
    st.header("분석")
    method = st.selectbox("Preprocessing", ["gaussian", "bin", "none"])
    sigma = st.number_input("Gaussian sigma (px)", 0.5, 5.0, 1.0, 0.5)
    quadrats = st.text_input("Quadrat 크기 (um)", "2, 4, 8, 16, 32")
    n_shuffle = st.number_input("Shuffle 횟수", 0, 2000, 200, 50)
    dpi = st.selectbox("Figure dpi", [600, 300, 150], index=2)
    cfg_file = st.text_input("config.yaml 경로 (샘플 group, wt% 입력용)", str(ROOT / "config.yaml"))

st.markdown("AZtec report `.docx` (Level B) 를 올리거나, 아래에 파일/폴더 경로를 한 줄에 하나씩 적으세요 "
            "(Level A raw export 폴더는 경로로만 지정).")
uploads = st.file_uploader("report .docx", type=["docx"], accept_multiple_files=True)
paths_txt = st.text_area("파일 또는 폴더 경로", "", height=80)
outdir = st.text_input("결과 폴더", str(ROOT / "results_gui"))


def _split(txt):
    return [t.strip() for t in txt.replace(";", ",").split(",") if t.strip()]


if st.button("분석 실행", type="primary"):
    overrides = {
        "acquisition": {"kv": kv, "detector": detector, "expected_elements": _split(expected)},
        "input": {"scalebar_um": scalebar, "um_per_px": um_override or None, "map_order": _split(map_order)},
        "preprocess": {"method": method, "gaussian_sigma_px": sigma},
        "quadrat": {"sizes_um": [float(x) for x in _split(quadrats)]},
        "coloc": {"n_shuffle": int(n_shuffle)}, "figure": {"dpi": int(dpi)},
    }
    cfg = load_config(cfg_file if cfg_file and Path(cfg_file).exists() else None, overrides)
    inputs = [Path(p.strip().strip('"')) for p in paths_txt.splitlines() if p.strip()]
    tmp = Path(tempfile.mkdtemp(prefix="semeds_"))
    for up in uploads or []:
        (tmp / up.name).write_bytes(up.getbuffer())
        inputs.append(tmp / up.name)
    if not inputs:
        st.error("입력이 없습니다.")
    else:
        log = st.empty()
        lines: list[str] = []

        def _log(msg):
            lines.append(str(msg))
            log.code("\n".join(lines[-8:]))

        with st.spinner("분석 중..."):
            try:
                st.session_state["out"] = run_batch(inputs, cfg, outdir, log=_log)
                st.session_state["cfg"] = cfg
            except Exception as exc:
                st.error(f"실패: {exc}")

out = st.session_state.get("out")
if out:
    cfg = st.session_state["cfg"]
    odir = Path(out["outdir"])
    st.success(f"완료: {out['report']}")
    for name, err in out["errors"]:
        st.error(f"{name}: {err}")
    names = [r.name for r in out["results"]]
    tabs = st.tabs(["샘플 비교"] + names + ["다운로드"])
    with tabs[0]:
        st.caption("주요 metric (measured). 그룹당 맵 수가 3 미만이면 통계 검정은 수행되지 않습니다.")
        st.dataframe(comparison_table(out["tidy"]), use_container_width=True)
        if (odir / "fig_compare_samples.png").exists():
            st.image(str(odir / "fig_compare_samples.png"))
    for tab, res in zip(tabs[1:-1], out["results"]):
        with tab:
            st.warning(f"입력 Level {res.level}: {res.intensity_kind}")
            st.caption(f"pixel size {res.um_per_px:.4f} um/px | preprocessing: {res.main.description} | "
                       f"{cfg['acquisition']['kv']:g} kV, {cfg['acquisition']['detector']}")
            d = odir / res.name
            mode = st.radio("3D 보기 (z는 intensity이며 실제 높이·깊이가 아님)",
                            ["Surface", "Overlay (전자 이미지 + 원소 색)", "Stacked layers"], horizontal=True,
                            key=f"mode_{res.name}")
            v = res.main
            if mode == "Surface":
                el = st.selectbox("원소", list(v.maps), key=f"el_{res.name}")
                fig = V.plotly_surfaces({el: v.maps[el]}, v.um_per_px, "intensity (a.u.)", res.name)
            elif mode.startswith("Overlay") and v.sem is not None:
                fig = V.plotly_overlay(v.sem, v.maps, v.um_per_px, "intensity (a.u.)", cfg["acquisition"]["detector"], res.name)
            else:
                fig = V.plotly_stack(v.maps, v.um_per_px, "intensity (a.u.)", res.name)
            st.plotly_chart(fig, use_container_width=True)
            for png in ["fig_overview", "fig_segmentation", "fig_quadrat", "fig_acf", "fig_agglomerates",
                        "fig_colocalization", "fig_partition", "fig_smoothing"]:
                if (d / f"{png}.png").exists():
                    st.image(str(d / f"{png}.png"), caption=png)
            st.subheader("Artifact / 한계")
            for a in res.artifacts:
                (st.warning if a["flag"] else st.info)(f"[{a['label']}] {a['check']}: {a['message']}")
            st.subheader("Metric (tidy)")
            t = res.tidy()
            st.dataframe(t[t["preprocess_main"]].drop(columns=["preprocess_main"]), use_container_width=True)
    with tabs[-1]:
        st.download_button("metrics_tidy.csv", (odir / "metrics_tidy.csv").read_bytes(), "metrics_tidy.csv")
        st.download_button("report.html (그림은 결과 폴더 기준 상대경로)", (odir / "report.html").read_bytes(), "report.html")
        st.download_button("summary_figures.pdf", (odir / "summary_figures.pdf").read_bytes(), "summary_figures.pdf")
        st.write(f"전체 결과 폴더: `{odir}`")
        with st.expander("보고서 미리보기 (그림 제외)"):
            components.html((odir / "report.html").read_text(encoding="utf-8"), height=800, scrolling=True)
    _ = pd  # keep import for type hints in editors
