"""Batch runner and outputs: tidy CSV, figures (PNG + one PDF), interactive HTML views, HTML summary report."""
from __future__ import annotations

import html
import json
import platform
import traceback
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image

from . import __version__, visualize as V
from .config import dump_config
from .interpret import REFERENCES, interpret_across, interpret_sample
from .io import discover_samples, load_sample
from .metrics import group_statistics
from .pipeline import SampleResult, analyze_sample

LABEL_KO = {"measured": "measured", "inferred": "inferred", "hypothesis": "hypothesis",
            "general knowledge": "일반 지식(문헌 미확인)"}
CSS = """
body{font-family:Arial,'Malgun Gothic',sans-serif;font-size:14px;line-height:1.5;max-width:1100px;margin:24px auto;
padding:0 16px;color:#1a1a1a;background:#fff}
h1{font-size:22px}h2{font-size:18px;border-bottom:2px solid #333;padding-bottom:4px;margin-top:36px}
h3{font-size:15px;margin-top:22px}table{border-collapse:collapse;margin:8px 0;font-size:13px}
th,td{border:1px solid #bbb;padding:3px 8px;text-align:right}th{background:#eee}td:first-child,th:first-child{text-align:left}
td.t{text-align:left}.wrap{overflow-x:auto}img{max-width:100%;height:auto;border:1px solid #ddd;margin:6px 0}
.tag{display:inline-block;font-size:11px;font-weight:bold;padding:1px 6px;border-radius:3px;margin-right:6px;color:#fff}
.measured{background:#0072B2}.inferred{background:#E69F00;color:#000}.hypothesis{background:#CC79A7;color:#000}
.general{background:#666}.flag{color:#b00020;font-weight:bold}.ok{color:#2a6}
.note{background:#f4f4f4;border-left:4px solid #888;padding:8px 12px;margin:10px 0}
.warn{background:#fff4e5;border-left:4px solid #E69F00;padding:8px 12px;margin:10px 0}
li{margin:4px 0}small{color:#555}a{color:#0072B2}
"""


def _esc(x) -> str:
    return html.escape(str(x))


def _fmt(x) -> str:
    if isinstance(x, (float, np.floating)):
        return "" if not np.isfinite(x) else f"{x:.4g}"
    return _esc(x)


def _table(df: pd.DataFrame) -> str:
    head = "".join(f"<th>{_esc(c)}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{_fmt(v)}</td>" for v in row) + "</tr>" for row in df.itertuples(index=False))
    return f'<div class="wrap"><table><tr>{head}</tr>{body}</table></div>'


def _tag(label: str) -> str:
    cls = "general" if label.startswith("general") else label
    return f'<span class="tag {cls}">{_esc(LABEL_KO.get(label, label))}</span>'


def _statements(items: list[dict]) -> str:
    out = ["<ul>"]
    for s in items:
        extra = ""
        if s.get("test"):
            extra += f"<br><small>검증 실험: {_esc(s['test'])}</small>"
        if s.get("refs"):
            extra += "<br><small>문헌: " + "; ".join(_esc(r) for r in s["refs"]) + "</small>"
        out.append(f"<li>{_tag(s['label'])}{_esc(s['text'])}{extra}</li>")
    return "".join(out) + "</ul>"


# ----------------------------------------------------------------------------- per-sample outputs
def write_sample_outputs(res: SampleResult, cfg: dict, outdir: Path, pdf: PdfPages | None = None) -> dict:
    """Write figures, interactive views and tables for one sample. Returns {key: relative file name}."""
    d = outdir / res.name
    d.mkdir(parents=True, exist_ok=True)
    V.set_style(cfg)
    v, files = res.main, {}

    def save(key, fig):
        fig.suptitle(f"{res.name}", x=0.01, y=1.0, ha="left", va="bottom", fontsize=plt.rcParams["font.size"])
        if pdf is not None:
            pdf.savefig(fig, bbox_inches="tight")
        V.save(fig, d / f"{key}.png", cfg)
        files[key] = f"{res.name}/{key}.png"

    unit_short = "Intensity (a.u.)" if res.level == "B" else "Exported value"
    save("fig_overview", V.fig_overview(v.maps, v.sem, v.um_per_px, cfg, unit_short))
    save("fig_histograms", V.fig_histograms(v.maps, cfg, unit_short, v.thresholds))
    if res.sem_grid is not None and res.regions_native:
        save("fig_segmentation", V.fig_segmentation(res.sample.electron, res.regions_native,
                                                    res.sample.electron_um_per_px, cfg))
    save("fig_quadrat", V.fig_quadrat(v.quadrat, cfg))
    save("fig_acf", V.fig_acf(v.acf_profiles, v.um_per_px, float(cfg["autocorr"]["level"]), cfg))
    if v.agg_tables:
        save("fig_agglomerates", V.fig_agglomerates(v.maps, v.thresholds, v.agg_tables, v.um_per_px, cfg))
    if v.coloc:
        save("fig_colocalization", V.fig_coloc(v.coloc, cfg))
    if v.partition is not None:
        save("fig_partition", V.fig_partition(v.partition, cfg))
    if len(res.variants) > 1:
        noisy = max(res.sample.maps, key=lambda e: float(np.mean(res.sample.maps[e] <= 0)))
        save("fig_smoothing", V.fig_smoothing(
            res.sample.maps[noisy], {f"{n} ({vv.description})": vv.maps[noisy] for n, vv in res.variants.items()},
            {f"{n} ({vv.description})": vv.um_per_px for n, vv in res.variants.items()}, noisy, cfg, unit_short))
        files["smoothing_element"] = noisy

    unit3d = "intensity (a.u.)" if res.level == "B" else "value"
    V.write_html(V.plotly_surfaces(v.maps, v.um_per_px, unit3d, res.name), d / "3d_surfaces.html")
    files["3d_surfaces"] = f"{res.name}/3d_surfaces.html"
    if v.sem is not None:
        V.write_html(V.plotly_overlay(v.sem, v.maps, v.um_per_px, unit3d, cfg["acquisition"]["detector"], res.name),
                     d / "3d_overlay.html")
        files["3d_overlay"] = f"{res.name}/3d_overlay.html"
    V.write_html(V.plotly_stack(v.maps, v.um_per_px, unit3d, res.name), d / "3d_stack.html")
    files["3d_stack"] = f"{res.name}/3d_stack.html"

    pd.concat([q.assign(element=el) for el, q in v.quadrat.items()]).to_csv(d / "quadrat_curves.csv", index=False)
    n = max(len(p) for p in v.acf_profiles.values())
    acf = pd.DataFrame({"lag_um": np.arange(n) * v.um_per_px})
    for el, p in v.acf_profiles.items():
        acf[el] = pd.Series(p)
    acf.to_csv(d / "acf_profiles.csv", index=False)
    for el, t in v.agg_tables.items():
        t.to_csv(d / f"agglomerates_{el}.csv", index=False)
    if v.partition is not None:
        v.partition.to_csv(d / "partition.csv", index=False)
    # original title strips and non-map images, so the element assignment / wt% can be checked by eye
    titles = res.sample.extras.get("titles", {})
    if titles:
        strips = [t for t in titles.values() if t.size]
        if strips:
            h = max(s.shape[0] for s in strips)
            canvas = np.full((h, sum(s.shape[1] for s in strips), 3), 255, np.uint8)
            x = 0
            for s in strips:
                canvas[:s.shape[0], x:x + s.shape[1]] = s
                x += s.shape[1]
            Image.fromarray(canvas).save(d / "source_map_titles.png")
            files["titles"] = f"{res.name}/source_map_titles.png"
    for i, other in enumerate(res.sample.extras.get("other", [])):
        Image.fromarray(other).save(d / f"source_other_{i}.png")
        files[f"other_{i}"] = f"{res.name}/source_other_{i}.png"
    return files


# ----------------------------------------------------------------------------- HTML report
def _sample_section(res: SampleResult, files: dict, cfg: dict) -> str:
    v, s = res.main, res.sample
    h = [f'<h2 id="s-{_esc(res.name)}">샘플 {_esc(res.name)} <small>(group: {_esc(res.group)})</small></h2>']
    h.append(f'<div class="warn"><b>입력 Level {res.level}</b>: {_esc(res.intensity_kind)}</div>')
    rows = [{"file": f["file"], "kind": f.get("kind"), "element": f.get("element", ""),
             "size_px (w x h)": "x".join(map(str, f.get("size_px", []))), "bit depth": f.get("bit_depth", ""),
             "scalebar_px": f.get("scalebar_px", "")} for f in s.meta.get("files", [])]
    h.append("<h3>1. 입력 파일 (measured)</h3>" + _table(pd.DataFrame(rows)))
    shape = next(iter(s.maps.values())).shape
    rng = s.meta.get("um_per_px_range_pm1px")
    cal = [f"맵 {shape[1]} x {shape[0]} px, pixel size {s.um_per_px:.4f} um/px ({_esc(s.meta.get('um_per_px_source'))})"
           + (f", scale bar ±1 px 오차 시 {rng[0]:.4f}~{rng[1]:.4f}" if rng else ""),
           f"field of view {shape[1] * s.um_per_px:.1f} x {shape[0] * s.um_per_px:.1f} um"]
    if s.electron is not None:
        cal.append(f"전자 이미지 {s.electron.shape[1]} x {s.electron.shape[0]} px, {s.electron_um_per_px:.4f} um/px, "
                   f"detector 설정 {cfg['acquisition']['detector']}, {cfg['acquisition']['kv']:g} kV (사용자 입력값)")
        r = res.reg_info
        if r.get("r_zero") is not None:
            cal.append(f"registration: reference {r['reference']}, shift 0에서 r = {r['r_zero']:+.3f}, "
                       f"탐색 최적 r = {r['r_best']:+.3f}; 적용한 shift (dy, dx) = ({r['dy']}, {r['dx']}) px"
                       + ("" if r["applied"] else " (개선폭이 기준 미만이라 shift 미적용)"))
    cal.append(f"분석에 쓴 preprocessing: <b>{_esc(v.name)}</b> ({_esc(v.description)}); threshold: {_esc(v.threshold_method)}")
    if s.level == "B":
        cal.append(_esc(s.meta.get("element_assignment", "")))
    h.append("<ul>" + "".join(f"<li>{c}</li>" for c in cal) + "</ul>")
    if "titles" in files:
        h.append(f'<p>원본 맵 제목(원소 배정 확인용, 순서 = {", ".join(s.maps)}):<br><img src="{files["titles"]}" style="max-width:700px"></p>')
    if res.wt_pct:
        wt = pd.DataFrame({"element": list(res.wt_pct), "wt% (사용자 입력)": list(res.wt_pct.values()),
                           "sigma": [res.wt_sigma.get(e, np.nan) for e in res.wt_pct]})
        h.append("<h3>Map sum spectrum wt% (사용자 입력값)</h3>" + _table(wt))
    for k in sorted(k for k in files if k.startswith("other_")):
        h.append(f'<p><img src="{files[k]}" style="max-width:520px"></p>')

    h.append(f'<h3>2. 맵과 3D 보기</h3><img src="{files["fig_overview"]}">')
    links = [("3d_surfaces", "Surface (원소별 intensity 곡면)"), ("3d_overlay", "Overlay (전자 이미지 위에 원소 색)"),
             ("3d_stack", "Stacked layers (원소 층 비교)")]
    h.append('<div class="note">Interactive 3D (Plotly): ' + " | ".join(
        f'<a href="{files[k]}" target="_blank">{t}</a>' for k, t in links if k in files)
        + "<br>top-view EDS 맵은 2D입니다. 아래 3D 보기의 z축은 신호 intensity(또는 전자 이미지 밝기)이며 실제 높이·깊이가 아닙니다.</div>")
    h.append(f'<img src="{files["fig_histograms"]}"><br><small>점선: threshold ({_esc(v.threshold_method)})</small>')
    if "fig_smoothing" in files:
        h.append(f'<h3>Smoothing 선택의 영향 ({_esc(files["smoothing_element"])} 맵, 0 픽셀 비율이 가장 높은 원소)</h3>'
                 f'<img src="{files["fig_smoothing"]}">')
        sens = _sensitivity_table(res)
        h.append("<p>같은 metric을 세 가지 preprocessing으로 계산한 값 (measured):</p>" + _table(sens))
        floor = 2 * float(cfg["preprocess"]["gaussian_sigma_px"]) * res.um_per_px
        h.append('<div class="warn">이 표에서 값이 preprocessing에 따라 크게 달라지는 metric(특히 Moran\'s I, domain 개수, '
                 "correlation length)은 절대값으로 해석하면 안 됩니다. Gaussian smoothing은 그 자체로 인접 픽셀 상관을 만듭니다: "
                 f"구조가 전혀 없는 noise 맵도 Gaussian sigma {cfg['preprocess']['gaussian_sigma_px']:g} px 뒤에는 correlation length가 "
                 f"약 {floor:.2f} um (= 2 x sigma, 합성 맵 test로 확인한 관계)로 나옵니다. 이 값에 가까운 correlation length는 "
                 "실제 구조가 아니라 smoothing 하한일 수 있습니다. 같은 preprocessing을 쓴 샘플끼리의 상대 비교에만 쓰세요.</div>")

    if "fig_segmentation" in files:
        si = res.seg_info
        h.append(f'<h3>3. Segmentation (전자 이미지)</h3><img src="{files["fig_segmentation"]}">')
        split = si.get("split_large_small")
        h.append("<ul><li>" + _esc(si.get("method", "")) + "</li><li>smooth(저 texture) 영역 면적분율 = "
                 f"{si.get('smooth_area_fraction', float('nan')) * 100:.1f}% → large/small 분리 "
                 f"{'수행' if split else '미수행'}"
                 + (f", large region {si.get('n_large_regions')}개, equivalent diameter median "
                    f"{si.get('large_eq_diameter_median_um', float('nan')):.1f} um" if split else "")
                 + "</li><li>근사적 분류입니다. 수 um 이상의 매끈한 영역은 큰 void나 binder film이어도 'large'로 분류됩니다. "
                   "위 overlay가 실제 입자와 맞는지 눈으로 확인하세요.</li></ul>")

    tid = pd.DataFrame(v.rows)
    basic = tid[tid["category"].isin(["intensity", "autocorrelation"])].pivot_table(
        index="element", columns="metric", values="value", sort=False).reset_index()
    h.append("<h3>4. 정량 결과 (measured)</h3><p>원소별 intensity / autocorrelation:</p>" + _table(basic))
    h.append(f'<img src="{files["fig_quadrat"]}"><img src="{files["fig_acf"]}" style="max-width:480px">')
    if v.agg_summary:
        agg = pd.DataFrame(v.agg_summary).T.reset_index().rename(columns={"index": "element"})
        h.append("<p>Agglomerate (threshold 위 connected domain):</p>" + _table(agg)
                 + f'<img src="{files["fig_agglomerates"]}">')
    if v.coloc:
        co = pd.DataFrame(v.coloc).T.reset_index().rename(columns={"index": "pair"})
        n = int(cfg["coloc"]["n_shuffle"])
        h.append("<p>Co-localization:</p>" + _table(co) + f'<img src="{files["fig_colocalization"]}">'
                 f"<br><small>shuffle {n}회, 가능한 최소 p = {1 / (n + 1):.3f}. pixel shuffle은 인접 픽셀 상관을 무시하므로 "
                 f"유의성을 과대평가합니다. block shuffle(block {cfg['coloc']['block_px']} px)을 기준으로 보세요.</small>")
    if v.partition is not None:
        pt = v.partition.pivot_table(index="element", columns="region", values="enrichment", sort=False).reset_index()
        h.append("<p>Partitioning (영역 평균 / 맵 전체 평균):</p>" + _table(pt)
                 + f'<img src="{files["fig_partition"]}" style="max-width:480px">')

    h.append("<h3>5. Artifact와 한계 점검</h3><ul>")
    for a in res.artifacts:
        mark = '<span class="flag">[주의]</span>' if a["flag"] else '<span class="ok">[정보]</span>'
        h.append(f"<li>{mark} {_tag(a['label'])}<b>{_esc(a['check'])}</b>: {_esc(a['message'])}</li>")
    h.append("</ul>")
    h.append("<h3>6. 해석 (이 맵 1장 기준)</h3>" + _statements(interpret_sample(res)))
    return "\n".join(h)


SENS_METRICS = [("cv_pixel", None), ("morans_i", None), ("correlation_length", None), ("n_domains", None),
                ("eq_diameter_median_um", None), ("pearson_r", None)]


def _sensitivity_table(res: SampleResult) -> pd.DataFrame:
    rows = []
    wanted = {m for m, _ in SENS_METRICS}
    for name, v in res.variants.items():
        for r in v.rows:
            if r["metric"] in wanted:
                rows.append({"metric": r["metric"], "element": r["element"], "preprocess": name, "value": r["value"]})
    df = pd.DataFrame(rows)
    return df.pivot_table(index=["metric", "element"], columns="preprocess", values="value", sort=False).reset_index()


KEY_METRICS = [("intensity", "cv_pixel"), ("autocorrelation", "morans_i"), ("autocorrelation", "correlation_length"),
               ("agglomerate", "n_domains"), ("agglomerate", "eq_diameter_median_um"),
               ("agglomerate", "eq_diameter_max_um"), ("agglomerate", "nnd_mean_um"),
               ("agglomerate", "domain_area_fraction"), ("colocalization", "pearson_r"),
               ("colocalization", "block_shuffle_p"), ("colocalization", "manders_m1"),
               ("colocalization", "manders_m2"), ("sum_spectrum", "wt_pct_user_entered")]


def comparison_table(tidy: pd.DataFrame) -> pd.DataFrame:
    main = tidy[tidy["preprocess_main"]]
    keep = pd.concat([main[(main["category"] == c) & (main["metric"] == m)] for c, m in KEY_METRICS])
    big = main[(main["metric"].isin(["quadrat_cv", "mixing_index"]))]
    if not big.empty:
        keep = pd.concat([keep, big[big["scale_um"] == big["scale_um"].max()].assign(
            metric=lambda d: d["metric"] + "@" + d["scale_um"].map("{:.0f}um".format))])
    part = main[main["metric"] == "enrichment_vs_map_mean"]
    if not part.empty:
        keep = pd.concat([keep, part.assign(metric=lambda d: "enrichment:" + d["region"])])
    if keep.empty:
        return keep
    wide = keep.pivot_table(index=["metric", "element"], columns="sample", values="value", sort=False)
    wide.columns = [str(c) for c in wide.columns]
    wide["mean"], wide["sd"] = wide.mean(axis=1), wide.iloc[:, :].std(axis=1, ddof=1)
    return wide.reset_index()


def build_report(results: list[SampleResult], files: dict, tidy: pd.DataFrame, gstats: pd.DataFrame, cfg: dict,
                 outdir: Path, errors: list, compare_png: str | None) -> Path:
    acq = cfg["acquisition"]
    h = [f"<!doctype html><html lang='ko'><head><meta charset='utf-8'><title>SEM-EDS map analysis</title>"
         f"<style>{CSS}</style></head><body>",
         "<h1>SEM-EDS elemental map 공간분포 분석 보고서</h1>",
         f"<p><small>semeds {__version__} | {datetime.now():%Y-%m-%d %H:%M} | Python {platform.python_version()} | "
         f"{acq['kv']:g} kV, detector {acq['detector']} | {_esc(acq.get('sample_description') or '')}</small></p>",
         '<div class="note">라벨: ' + _tag("measured") + "이 실행에서 계산한 값 " + _tag("inferred") + "가정을 포함한 해석 "
         + _tag("hypothesis") + "이 데이터로는 확인할 수 없는 가능성(검증 실험 제시) " + _tag("general knowledge")
         + "문헌으로 확인하지 않은 일반 지식</div>",
         "<p>샘플: " + " | ".join(f'<a href="#s-{_esc(r.name)}">{_esc(r.name)}</a>' for r in results) + "</p>"]
    if errors:
        h.append('<div class="warn"><b>처리 실패</b><ul>' + "".join(f"<li>{_esc(n)}: {_esc(e)}</li>" for n, e in errors)
                 + "</ul></div>")
    h.append("<h2>A. 샘플 간 비교</h2>" + _statements(interpret_across(results, gstats)))
    comp = comparison_table(tidy)
    if not comp.empty:
        h.append("<p>주요 metric (샘플별 값, measured). mean/sd는 샘플 전체에 대한 기술 통계이며 그룹 검정이 아닙니다.</p>"
                 + _table(comp))
    if compare_png:
        h.append(f'<img src="{compare_png}">')
    if gstats is not None and not gstats.empty and gstats["p"].notna().any():
        h.append("<h3>그룹 간 검정</h3>" + _table(gstats[gstats["p"].notna()]))
    for r in results:
        h.append(_sample_section(r, files[r.name], cfg))
    h.append("<h2>B. 방법 요약</h2><ul>"
             "<li>Quadrat CV: 맵을 한 변 L인 정사각 quadrat으로 나눠 quadrat 평균들의 CV(표준편차/평균). L이 커져도 CV가 "
             "random 기준선(점선)보다 높게 유지되면 그 스케일의 불균일이 있다는 뜻.</li>"
             "<li>Mixing index = 1 − CV(L)/CV(pixel). 1이면 그 스케일에서 균일. (이 도구의 정의)</li>"
             "<li>Moran's I: 인접 4-neighbour 픽셀 간 공간 자기상관. 0 근처 = random, 1 근처 = 큰 덩어리/기울기.</li>"
             "<li>Correlation length: radial 평균 2D autocorrelation이 1/e로 떨어지는 거리.</li>"
             "<li>Agglomerate: threshold 위 픽셀의 8-connected domain. equivalent diameter = 같은 면적의 원 지름.</li>"
             "<li>Co-localization: Pearson r, Manders M1/M2(threshold 기반), pixel-shuffle 및 block-shuffle control.</li>"
             "<li>모든 metric은 합성 맵(uniform, random, clustered, gradient)의 알려진 정답으로 unit test됨 (tests/).</li></ul>")
    h.append("<h2>C. 참고문헌 (검증 상태 포함)</h2><ul>" + "".join(
        f"<li><b>{_esc(k)}</b>: {_esc(c)}<br><small>{_esc(note)}</small></li>" for k, (c, note) in REFERENCES.items())
        + "</ul><p><small>문헌 검증은 Crossref 서지와 초록 수준입니다. 본문 전체를 읽고 확인한 것이 아니므로 인용 전 원문 확인이 필요합니다.</small></p>")
    import yaml
    h.append("<h2>D. 사용한 설정 (재현용)</h2><pre>" + _esc(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
             + "</pre></body></html>")
    path = outdir / "report.html"
    path.write_text("\n".join(h), encoding="utf-8")
    return path


# ----------------------------------------------------------------------------- batch
def analyze_inputs(inputs: list[str | Path], cfg: dict, log=print, cancel=None, progress=None
                   ) -> tuple[list[SampleResult], list, list[Path]]:
    """Load and analyse every sample. Returns (results, errors, paths). Writes nothing."""
    paths = []
    for inp in inputs:
        paths += discover_samples(inp)
    if not paths:
        raise ValueError(f"no samples found in {inputs}")
    results, errors = [], []
    for i, p in enumerate(paths):
        if cancel is not None and cancel():
            break
        if progress:
            progress(i, len(paths), p.name)
        try:
            log(f"[{p.name}] loading")
            sample = load_sample(p, cfg)
            log(f"[{sample.name}] Level {sample.level}: {sample.intensity_kind}")
            results.append(analyze_sample(sample, cfg))
        except Exception as exc:  # keep the batch going, report the failure
            errors.append((p.name, f"{type(exc).__name__}: {exc}"))
            log(f"[{p.name}] FAILED: {exc}\n{traceback.format_exc()}")
    if progress:
        progress(len(paths), len(paths), "")
    return results, errors, paths


def tidy_table(results: list[SampleResult]) -> pd.DataFrame:
    return pd.concat([r.tidy() for r in results], ignore_index=True)


def run_batch(inputs: list[str | Path], cfg: dict, outdir: str | Path, log=print) -> dict:
    results, errors, paths = analyze_inputs(inputs, cfg, log)
    if not results:
        raise RuntimeError(f"all samples failed: {errors}")
    return write_outputs(results, cfg, outdir, errors, paths, log)


def write_outputs(results: list[SampleResult], cfg: dict, outdir: str | Path, errors: list | None = None,
                  paths: list | None = None, log=print) -> dict:
    """Write figures, 3D views, CSVs and the HTML report for already-analysed samples."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    errors, paths, files = list(errors or []), list(paths or []), {}
    V.set_style(cfg)
    with PdfPages(outdir / "summary_figures.pdf") as pdf:
        for res in results:
            log(f"[{res.name}] writing figures")
            files[res.name] = write_sample_outputs(res, cfg, outdir, pdf)
        tidy = tidy_table(results)
        gstats = group_statistics(tidy, int(cfg["stats"]["min_n_per_group"]), float(cfg["stats"]["alpha"]))
        compare_png = None
        if len(results) > 1:
            main = tidy[tidy["preprocess_main"]]
            els = list(results[0].main.maps)
            wanted = [("correlation_length", e, f"{e} correlation length (µm)") for e in els if e in ("C", "F")]
            wanted += [("morans_i", e, f"{e} Moran's I") for e in els if e in ("C", "F")]
            wanted += [("pearson_r", p, f"Pearson r ({p})") for p in results[0].main.coloc]
            wanted = [w for w in wanted if not main[(main["metric"] == w[0]) & (main["element"] == w[1])].empty]
            if wanted:
                fig = V.fig_compare_samples(main, wanted[:9], cfg)
                pdf.savefig(fig, bbox_inches="tight")
                V.save(fig, outdir / "fig_compare_samples.png", cfg)
                compare_png = "fig_compare_samples.png"
    tidy.to_csv(outdir / "metrics_tidy.csv", index=False, encoding="utf-8-sig")
    gstats.to_csv(outdir / "group_statistics.csv", index=False, encoding="utf-8-sig")
    dump_config(cfg, outdir / "config_used.yaml")
    report = build_report(results, files, tidy, gstats, cfg, outdir, errors, compare_png)
    info = {"semeds_version": __version__, "time": datetime.now().isoformat(timespec="seconds"),
            "python": platform.python_version(), "inputs": [str(p) for p in paths],
            "samples": [{"name": r.name, "group": r.group, "level": r.level, "um_per_px": r.um_per_px} for r in results],
            "errors": errors}
    (outdir / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"done: {report}")
    return {"results": results, "tidy": tidy, "group_stats": gstats, "report": report, "errors": errors,
            "outdir": outdir}
