"""분석 결과 → Origin 그래프 명세 (GraphSpec) 와 matrix 명세.

같은 명세를 앱 안의 Matplotlib 미리보기와 Origin worker 가 함께 쓴다.
모든 값은 분석에서 계산한 값 그대로이며, Origin 쪽에서 smoothing/fitting 을 하지 않는다.
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

from .preset import colors_for

GRAPH_KINDS = {
    "quadrat_cv": "균일도: quadrat CV vs 구역 크기",
    "mixing": "Mixing index vs 구역 크기",
    "acf": "Autocorrelation (radial 평균)",
    "agg_cdf": "Agglomerate 크기 누적분포",
    "hist": "Intensity histogram",
    "cmp_coloc": "샘플 비교: Pearson r",
    "cmp_corrlen": "샘플 비교: correlation length",
    "cmp_partition": "샘플 비교: 입자 사이 영역 enrichment",
    "cmp_agg": "샘플 비교: agglomerate 지름 (column, 평균 + 최소~최대)",
}
MATRIX_KINDS = {"map3d": "원소 맵 → matrix + 3D colormap surface"}
ELEMENT_COLOURS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#000000", "#F0E442"]
SYMBOL_CYCLE = ["circle", "square", "triangle", "diamond", "down_triangle"]


@dataclass
class CurveSpec:
    label: str
    x: list
    y: list
    color: str = "#000000"
    mode: str = "line"            # line | symbol | line+symbol
    legend: bool = True
    dash: bool = False
    symbol: str = "circle"
    open_symbol: bool = False
    size_scale: float = 1.0
    comment: str = ""
    x_name: str = ""
    y_name: str = ""
    yerr: Optional[list] = None


@dataclass
class GraphSpec:
    id: str
    kind: str
    title: str
    xlabel: str
    ylabel: str
    curves: list = field(default_factory=list)
    x_range: Optional[tuple] = None   # (min, max, major)
    y_range: Optional[tuple] = None
    x_log: bool = False
    y_log: bool = False
    equal_aspect: bool = False
    legend_pos: Optional[tuple] = None
    notes: list = field(default_factory=list)
    sample_names: list = field(default_factory=list)
    # column 그래프일 때만: {"categories": [이름], "values": [막대 높이], "lo": [범위 아래], "hi": [범위 위],
    #                        "labels": [막대 위 글자], "color": "#RRGGBB", "what": "막대와 범위가 뜻하는 것"}
    column: Optional[dict] = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class MatrixSpec:
    id: str
    title: str
    z: list                 # rows (y) of columns (x)
    x_max: float            # field of view in um
    y_max: float
    zlabel: str
    comment: str = ""
    sample: str = ""
    element: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def safe_id(text: str, maxlen: int = 22) -> str:
    s = re.sub(r"[^0-9A-Za-z]+", "_", str(text)).strip("_")
    return (s or "g")[:maxlen]


def nice_step(span: float, target: int = 5) -> float:
    raw = span / target
    mag = 10 ** math.floor(math.log10(raw))
    return min((1, 2, 2.5, 5, 10), key=lambda m: abs(m * mag - raw)) * mag


def nice_range(vals, pad: float = 0.05, include_zero: bool = False) -> Optional[tuple]:
    a = np.asarray([v for v in vals if v is not None and np.isfinite(v)], float)
    if a.size == 0:
        return None
    lo, hi = float(a.min()), float(a.max())
    if include_zero:
        lo, hi = min(lo, 0.0), max(hi, 0.0)
    if hi == lo:
        hi, lo = hi + (abs(hi) * 0.05 or 1.0), lo - (abs(lo) * 0.05 or 1.0)
    span = hi - lo
    step = nice_step(span)
    return (round(math.floor((lo - pad * span) / step) * step, 12), round(math.ceil((hi + pad * span) / step) * step, 12),
            round(step, 12))


def log_range(vals) -> Optional[tuple]:
    a = np.asarray([v for v in vals if v is not None and np.isfinite(v) and v > 0], float)
    if a.size == 0:
        return None
    return (10.0 ** math.floor(math.log10(a.min()) + 1e-9), 10.0 ** math.ceil(math.log10(a.max()) - 1e-9), None)


def _f(arr) -> list:
    return [float(v) for v in np.asarray(arr, float)]


def _finite_xy(x, y, positive: bool = False):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if positive:
        ok &= (x > 0) & (y > 0)
    return _f(x[ok]), _f(y[ok])


def _metric(res, metric: str, element: str, region: str = "") -> float:
    for r in res.main.rows:
        if r["metric"] == metric and r["element"] == element and r["region"] == region:
            return float(r["value"])
    return float("nan")


def _tag(res) -> str:
    return "s" + safe_id(res.name, 14)


# ----------------------------------------------------------------------------- per-sample / overlay curves
def _series(kind: str, res, el: str):
    """(x, y, comment) of one sample + element for a curve-type graph, or None."""
    v = res.main
    pre = f"{res.name} | {el} | preprocessing: {v.description}"
    if kind in ("quadrat_cv", "mixing"):
        q = v.quadrat.get(el)
        if q is None or q.empty:
            return None
        col = "cv" if kind == "quadrat_cv" else "mixing_index"
        x, y = _finite_xy(q["size_um"], q[col], positive=(kind == "quadrat_cv"))
        if not x:
            return None
        dropped = len(q) - len(x)
        extra = f" | log 축에 그릴 수 없는 점(CV ≤ 0 또는 누락) {dropped}개 제외" if dropped else ""
        return x, y, f"{pre} | 계산값: quadrat 평균의 " + ("CV" if kind == "quadrat_cv" else "1 − CV(L)/CV(pixel)") + extra
    if kind == "acf":
        p = v.acf_profiles.get(el)
        if p is None or not np.isfinite(p).all():
            return None
        return _f(np.arange(len(p)) * v.um_per_px), _f(p), f"{pre} | 계산값: radial 평균 2D autocorrelation"
    if kind == "agg_cdf":
        t = v.agg_tables.get(el)
        if t is None or t.empty:
            return None
        d = np.sort(t["eq_diameter_um"].to_numpy(float))
        return _f(d), _f(np.arange(1, d.size + 1) / d.size), (f"{pre} | 계산값: threshold({v.threshold_method}) 위 domain "
                                                              f"{d.size}개의 equivalent diameter 누적 개수 분율")
    if kind == "hist":
        img = v.maps.get(el)
        if img is None:
            return None
        counts, edges = np.histogram(img.ravel(), bins=64, range=(0.0, float(img.max()) or 1.0))
        return _f((edges[:-1] + edges[1:]) / 2), _f(counts), f"{pre} | 계산값: 64-bin histogram (픽셀 수)"
    return None


AXES = {
    "quadrat_cv": ("Quadrat size (µm)", "CV of quadrat means", True, True),
    "mixing": ("Quadrat size (µm)", "Mixing index", True, False),
    "acf": ("Lag distance (µm)", "Autocorrelation", False, False),
    "agg_cdf": ("Equivalent diameter (µm)", "Cumulative number fraction", True, False),
    "hist": ("Intensity (a.u.)", "Pixel count", False, False),
}
PREFIX = {"quadrat_cv": "CV", "mixing": "Mix", "acf": "ACF", "agg_cdf": "Agg", "hist": "Hist"}


def _finish(g: GraphSpec, kind: str, level: float) -> None:
    xs = [v for c in g.curves for v in c.x]
    ys = [v for c in g.curves for v in c.y]
    g.x_range = log_range(xs) if g.x_log else nice_range(xs, pad=0.0, include_zero=True)
    if kind == "quadrat_cv":
        g.y_range = log_range(ys)
    elif kind == "mixing" or kind == "agg_cdf":
        g.y_range = (0.0, 1.0, 0.2)
    elif kind == "acf":
        r = nice_range(ys, pad=0.05, include_zero=True)
        g.y_range = (r[0], 1.0, r[2]) if r else None
        if g.x_range:
            g.curves.append(CurveSpec("1/e", [g.x_range[0], g.x_range[1]], [level, level], "#888888", "line",
                                      legend=False, dash=True, comment="기준선: correlation length 판정 수준", x_name="lag",
                                      y_name="level"))
    else:
        g.y_range = nice_range(ys, pad=0.05, include_zero=True)
    g.legend_pos = {"quadrat_cv": (0.78, 0.85), "mixing": (0.25, 0.85), "acf": (0.75, 0.8), "agg_cdf": (0.25, 0.85),
                    "hist": (0.75, 0.8)}[kind]


def _curve_graphs(kind: str, results: list, overlay: bool, palette: str, level: float) -> list[GraphSpec]:
    xlabel, ylabel, xlog, ylog = AXES[kind]
    out = []
    if overlay and len(results) > 1:
        elements = list(dict.fromkeys(el for r in results for el in r.main.maps))
        cols = colors_for(max(len(results), 2), palette)
        for el in elements:
            g = GraphSpec(f"{PREFIX[kind]}_{safe_id(el, 4)}_all", kind, f"{el} — {GRAPH_KINDS[kind]}", xlabel, ylabel,
                          x_log=xlog, y_log=ylog)
            for i, r in enumerate(results):
                s = _series(kind, r, el)
                if s is None:
                    continue
                g.curves.append(CurveSpec(str(r.name), s[0], s[1], cols[i], "line" if kind in ("acf", "hist", "agg_cdf")
                                          else "line+symbol", symbol=SYMBOL_CYCLE[i % 5], comment=s[2],
                                          x_name=xlabel, y_name=f"{el} {r.name}"))
            if g.curves:
                g.sample_names = [str(r.name) for r in results]
                _finish(g, kind, level)
                out.append(g)
        return out
    for r in results:
        g = GraphSpec(f"{PREFIX[kind]}_{_tag(r)}", kind, f"{r.name} — {GRAPH_KINDS[kind]}", xlabel, ylabel,
                      x_log=xlog, y_log=ylog)
        for j, el in enumerate(r.main.maps):
            s = _series(kind, r, el)
            if s is None:
                continue
            col = ELEMENT_COLOURS[j % len(ELEMENT_COLOURS)]
            g.curves.append(CurveSpec(el, s[0], s[1], col, "line" if kind in ("acf", "hist", "agg_cdf") else "line+symbol",
                                      symbol=SYMBOL_CYCLE[j % 5], comment=s[2], x_name=xlabel, y_name=f"{el} {r.name}"))
            if kind == "quadrat_cv":
                q = r.main.quadrat[el]
                x, y = _finite_xy(q["size_um"], q["cv_random"], positive=True)
                g.curves.append(CurveSpec(f"{el} random reference", x, y, col, "line", legend=False, dash=True,
                                          comment=f"{r.name} | {el} | 기준선: 픽셀이 공간적으로 무상관일 때 기대 CV = CV(pixel)/q",
                                          x_name=xlabel, y_name=f"{el} random ref"))
        if g.curves:
            if kind == "quadrat_cv":
                g.notes.append("실선: 측정, 점선: 공간적으로 random일 때 기대값")
            if any("제외" in c.comment for c in g.curves):
                g.notes.append("일부 곡선에서 log 축에 그릴 수 없는 점(값 ≤ 0)이 빠졌습니다. 워크북 열 주석 참조.")
            g.sample_names = [str(r.name)]
            _finish(g, kind, level)
            out.append(g)
    return out


# ----------------------------------------------------------------------------- across-sample comparison
def _compare_graph(kind: str, results: list) -> Optional[GraphSpec]:
    if not results:
        return None
    n = len(results)
    xs = list(range(1, n + 1))
    key = ", ".join(f"{i} = {r.name}" for i, r in zip(xs, results))
    if kind == "cmp_coloc":
        items = list(dict.fromkeys(p for r in results for p in r.main.coloc))
        get = lambda r, it: r.main.coloc.get(it, {}).get("pearson_r", float("nan"))  # noqa: E731
        g = GraphSpec("Cmp_PearsonR", kind, "Pearson r by sample", "Sample", "Pearson r")
    elif kind == "cmp_corrlen":
        items = list(dict.fromkeys(el for r in results for el in r.main.maps))
        get = lambda r, it: _metric(r, "correlation_length", it)  # noqa: E731
        g = GraphSpec("Cmp_CorrLength", kind, "Correlation length by sample", "Sample", "Correlation length (µm)")
    else:
        if not all(r.main.partition is not None and "inter" in r.main.regions for r in results):
            return None
        items = list(dict.fromkeys(el for r in results for el in r.main.maps))
        get = lambda r, it: _metric(r, "enrichment_vs_map_mean", it, "inter")  # noqa: E731
        g = GraphSpec("Cmp_InterEnrich", kind, "Inter-particle enrichment by sample", "Sample",
                      "Inter-particle mean / map mean")
    for j, it in enumerate(items):
        y = [get(r, it) for r in results]
        if not np.isfinite(y).any():
            continue
        x2, y2 = _finite_xy(xs, y)
        g.curves.append(CurveSpec(it, x2, y2, ELEMENT_COLOURS[j % len(ELEMENT_COLOURS)], "line+symbol",
                                  symbol=SYMBOL_CYCLE[j % 5], comment=f"계산값 | {it} | x 축 번호: {key}",
                                  x_name="sample index", y_name=it))
    if not g.curves:
        return None
    g.x_range = (0.5, n + 0.5, 1)
    g.y_range = nice_range([v for c in g.curves for v in c.y], pad=0.08, include_zero=True)
    if kind == "cmp_partition":
        g.curves.append(CurveSpec("map mean", [0.5, n + 0.5], [1.0, 1.0], "#888888", "line", legend=False, dash=True,
                                  comment="기준선: 맵 전체 평균과 같음", x_name="sample index", y_name="1"))
    g.notes.append(f"x 축: {key}. 선은 눈으로 따라가기 위한 연결일 뿐 샘플 간 추세를 뜻하지 않습니다.")
    g.legend_pos = (0.8, 0.85)
    g.sample_names = [str(r.name) for r in results]
    return g


def _agg_column_graphs(results: list) -> list[GraphSpec]:
    """샘플별 agglomerate 지름: 막대 = 평균, 범위선 = 최소~최대 (원소마다 그래프 1개)."""
    out = []
    elements = list(dict.fromkeys(el for r in results for el in r.main.agg_tables))
    for j, el in enumerate(elements):
        cats, mean, lo, hi, n_dom = [], [], [], [], []
        for r in results:
            t = r.main.agg_tables.get(el)
            if t is None or t.empty:
                continue
            d = t["eq_diameter_um"].to_numpy(float)
            cats.append(str(r.name))
            mean.append(float(d.mean()))
            lo.append(float(d.min()))
            hi.append(float(d.max()))
            n_dom.append(int(d.size))
        if not cats:
            continue
        v = results[0].main
        floor = 2.0 * math.sqrt(4 * v.um_per_px ** 2 / math.pi)
        g = GraphSpec(f"Cmp_AggCol_{safe_id(el, 4)}", "cmp_agg", f"{el} agglomerate diameter by sample", "Sample",
                      f"{el} domain equivalent diameter (µm)")
        g.column = {"categories": cats, "values": mean, "lo": lo, "hi": hi,
                    "labels": [f"{m:.1f} ({a:.1f}–{b:.1f})" for m, a, b in zip(mean, lo, hi)],
                    "color": ELEMENT_COLOURS[j % len(ELEMENT_COLOURS)],
                    "what": "막대 = 평균, 세로선 = 최소~최대 (한 맵 안의 domain 지름 분포)", "n": n_dom}
        g.y_range = nice_range(hi + [0.0], pad=0.12, include_zero=True)
        g.y_range = (0.0, g.y_range[1], g.y_range[2])
        g.notes = [
            "막대 = domain equivalent diameter 의 평균, 세로선 = 최소~최대. 반복 측정의 오차가 아니라 한 맵 안의 크기 분포입니다.",
            f"최소값은 domain 최소 면적 기준(4 px)으로 정해지는 하한(약 {floor:.2f} µm)에 걸립니다. "
            "최대값은 가장 큰 domain 1개의 값이라 threshold 와 smoothing 에 민감합니다.",
            "domain 개수: " + ", ".join(f"{c} = {n}" for c, n in zip(cats, n_dom)) + f" ({v.description}, threshold {v.threshold_method})",
        ]
        g.sample_names = cats
        out.append(g)
    return out


def build_graphs(results: list, preset: dict, kinds: Optional[list] = None, overlay: bool = False,
                 level: float = 0.36788) -> list[GraphSpec]:
    kinds = kinds or list(GRAPH_KINDS)
    out: list[GraphSpec] = []
    for kind in kinds:
        if kind == "cmp_agg":
            if len(results) > 1:
                out += _agg_column_graphs(results)
        elif kind in AXES:
            out += _curve_graphs(kind, results, overlay, preset.get("palette", ""), level)
        elif kind in GRAPH_KINDS and len(results) > 1:
            g = _compare_graph(kind, results)
            if g is not None:
                out.append(g)
    seen: dict = {}
    for g in out:
        seen[g.id] = seen.get(g.id, 0) + 1
        if seen[g.id] > 1:
            g.id = f"{g.id}_{seen[g.id]}"
    return out


def build_matrices(results: list, elements: Optional[list] = None) -> list[MatrixSpec]:
    """One matrix per sample and element (analysis image, y from top to bottom as in the map)."""
    out = []
    for r in results:
        v = r.main
        for el, img in v.maps.items():
            if elements and el not in elements:
                continue
            out.append(MatrixSpec(
                id=f"Map_{_tag(r)}_{safe_id(el, 4)}", title=f"{r.name} — {el} map", z=[_f(row) for row in img],
                x_max=float(img.shape[1] * v.um_per_px), y_max=float(img.shape[0] * v.um_per_px),
                zlabel=f"{el} intensity (a.u.)" if r.level == "B" else f"{el} value",
                comment=f"{r.name} | {el} | Level {r.level} | {v.description} | {v.um_per_px:g} um/px | "
                        "z 는 신호 intensity 이며 높이·깊이가 아님", sample=str(r.name), element=el))
    return out
