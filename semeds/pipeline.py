"""Per-sample analysis: preprocessing -> registration -> segmentation -> metrics -> artifact checks."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import metrics as M
from .config import sample_info
from .io import SampleData
from .preprocess import mask_to_grid, register_electron, smooth, to_grid, variant_params
from .segment import segment_electron


@dataclass
class VariantResult:
    name: str
    description: str
    um_per_px: float
    maps: dict
    thresholds: dict = field(default_factory=dict)
    threshold_method: str = ""
    quadrat: dict = field(default_factory=dict)
    acf_profiles: dict = field(default_factory=dict)
    agg_summary: dict = field(default_factory=dict)
    agg_tables: dict = field(default_factory=dict)
    coloc: dict = field(default_factory=dict)
    partition: pd.DataFrame | None = None
    sem: np.ndarray | None = None
    regions: dict = field(default_factory=dict)
    rows: list = field(default_factory=list)


@dataclass
class SampleResult:
    name: str
    group: str
    level: str
    intensity_kind: str
    unit: str
    um_per_px: float
    sample: SampleData
    main: VariantResult
    variants: dict
    sem_grid: np.ndarray | None
    regions_native: dict
    seg_info: dict
    reg_info: dict
    artifacts: list
    wt_pct: dict
    wt_sigma: dict

    def tidy(self) -> pd.DataFrame:
        rows = []
        for v in self.variants.values():
            for r in v.rows:
                rows.append({"sample": self.name, "group": self.group, "level": self.level,
                             "preprocess": v.name, "preprocess_main": v.name == self.main.name, **r})
        for el, val in self.wt_pct.items():
            rows.append({"sample": self.name, "group": self.group, "level": self.level,
                         "preprocess": self.main.name, "preprocess_main": True, "category": "sum_spectrum",
                         "metric": "wt_pct_user_entered", "element": el, "region": "", "scale_um": np.nan,
                         "value": float(val), "unit": "wt%"})
        cols = ["sample", "group", "level", "preprocess", "preprocess_main", "category", "metric", "element",
                "region", "scale_um", "value", "unit"]
        return pd.DataFrame(rows, columns=cols)


def _row(category, metric, element, value, unit="", region="", scale_um=np.nan) -> dict:
    return {"category": category, "metric": metric, "element": element, "region": region,
            "scale_um": scale_um, "value": value, "unit": unit}


def _run_variant(name: str, params: dict, sample: SampleData, sem_grid, regions_native: dict, cfg: dict,
                 unit: str, shuffle: bool) -> VariantResult:
    maps, um, desc = {}, sample.um_per_px, ""
    for el, raw in sample.maps.items():
        maps[el], um, desc = smooth(raw, sample.um_per_px, **params)
    v = VariantResult(name=name, description=desc, um_per_px=um, maps=maps)
    shape = next(iter(maps.values())).shape
    if sem_grid is not None:
        v.sem = to_grid(sem_grid, shape)
        v.regions = {k: mask_to_grid(m, shape) for k, m in regions_native.items()}
    level = float(cfg["autocorr"]["level"])
    for el, img in maps.items():
        thr, v.threshold_method = M.threshold_value(img, cfg)
        v.thresholds[el] = thr
        v.rows += [
            _row("intensity", "mean", el, float(img.mean()), unit),
            _row("intensity", "median", el, float(np.median(img)), unit),
            _row("intensity", "cv_pixel", el, M.cv(img)),
            _row("intensity", "threshold", el, thr, unit),
            _row("intensity", "area_fraction_above_threshold", el, M.area_fraction(img, thr)),
            _row("intensity", "fraction_zero_pixels", el, float(np.mean(img <= 0))),
        ]
        q = M.quadrat_curve(img, um, cfg["quadrat"]["sizes_um"])
        v.quadrat[el] = q
        for _, r in q.iterrows():
            v.rows.append(_row("homogeneity", "quadrat_cv", el, r["cv"], scale_um=r["size_um"]))
            v.rows.append(_row("homogeneity", "mixing_index", el, r["mixing_index"], scale_um=r["size_um"]))
            v.rows.append(_row("homogeneity", "quadrat_cv_random_reference", el, r["cv_random"],
                               scale_um=r["size_um"]))
        prof = M.radial_profile(M.acf2d(img))
        v.acf_profiles[el] = prof
        v.rows.append(_row("autocorrelation", "morans_i", el, M.morans_i(img)))
        v.rows.append(_row("autocorrelation", "correlation_length", el, M.correlation_length(prof, um, level), "um"))
    acfg = cfg["agglomerate"]
    for el in acfg["elements"]:
        if el not in maps:
            continue
        summ, table = M.agglomerates(maps[el], um, v.thresholds[el], int(acfg["min_area_px"]),
                                     int(acfg["connectivity"]))
        v.agg_summary[el], v.agg_tables[el] = summ, table
        for k, val in summ.items():
            u = "um" if k.endswith("_um") else ("1/1000um2" if "density" in k else "")
            v.rows.append(_row("agglomerate", k, el, val, u))
    ccfg = cfg["coloc"]
    block = max(1, int(round(int(ccfg["block_px"]) * sample.um_per_px / um)))
    for a, b in ccfg["pairs"]:
        if a not in maps or b not in maps:
            continue
        res = M.colocalization(maps[a], maps[b], v.thresholds[a], v.thresholds[b],
                               int(ccfg["n_shuffle"]) if shuffle else 0, block, int(ccfg["seed"]))
        v.coloc[f"{a}-{b}"] = res
        for k, val in res.items():
            v.rows.append(_row("colocalization", k, f"{a}-{b}", val))
    if v.regions:
        v.partition = M.partition(maps, v.regions)
        for _, r in v.partition.iterrows():
            v.rows.append(_row("partition", "region_mean", r["element"], r["mean"], unit, region=r["region"]))
            v.rows.append(_row("partition", "enrichment_vs_map_mean", r["element"], r["enrichment"],
                               region=r["region"]))
        for reg, mask in v.regions.items():
            v.rows.append(_row("partition", "region_area_fraction", "", float(mask.mean()), region=reg))
    return v


def _artifacts(sample: SampleData, main: VariantResult, cfg: dict, wt_pct: dict) -> list[dict]:
    """Each entry: check, value, flag (True = needs attention), label, message (Korean, English terms)."""
    out = []
    acq, acfg = cfg["acquisition"], cfg["artifacts"]
    maps, um = main.maps, main.um_per_px

    def add(check, value, flag, label, message):
        out.append({"check": check, "value": value, "flag": bool(flag), "label": label, "message": message})

    if sample.level == "B":
        maxes = sample.meta.get("map_max_value", {})
        all_full = bool(maxes) and all(abs(v - 1.0) < 1e-9 for v in maxes.values())
        add("input level", "B", True, "measured",
            "Level B (report PNG) 입력입니다. intensity는 8-bit display 값이며 raw counts가 아닙니다. "
            "절대 농도, 맵 간 intensity 크기 비교는 할 수 없습니다.")
        add("per-map auto-scaling", f"map maxima = {maxes}", all_full, "inferred",
            "모든 맵의 최대값이 정확히 255(=1.0)입니다. 맵마다 자기 최대값에 맞춰 scale된 것으로 보입니다."
            if all_full else "맵 최대값이 서로 다릅니다. 공통 scale일 가능성이 있으나 확인 필요.")
    else:
        add("input level", "A", False, "measured", f"Level A 입력: {sample.intensity_kind}.")

    a, b = acfg["overlap_pair"]
    if a in maps and b in maps:
        r = M.pearson(maps[a], maps[b])
        others = {e: M.pearson(maps[a], maps[e]) for e in maps if e not in (a, b)}
        flag = r > float(acfg["overlap_r_warn"])
        msg = (f"Pearson r({a},{b}) = {r:+.3f}. " + ", ".join(f"r({a},{e}) = {v:+.3f}" for e, v in others.items()) + ". ")
        msg += (f"{a} 맵이 {b} 맵과 양의 상관을 보입니다. {a} Kα와 {b} L line 겹침(overlap)에 의한 오염과 "
                f"양립하지만, {b} 입자 위의 실제 {a} 분포와도 구분되지 않습니다. spectrum deconvolution(TruMap) 확인 필요."
                if flag else
                f"{a} 맵이 {b} 맵을 그대로 따라가는 양상은 아닙니다(경고 기준 r > {acfg['overlap_r_warn']}). "
                "다만 상관이 낮다는 것만으로 overlap이 없다고 증명되지는 않습니다.")
        add(f"peak overlap {a}-{b}", round(r, 4), flag, "measured", msg)

    if main.sem is not None:
        det = acq["detector"]
        corr = {e: M.pearson(maps[e], main.sem) for e in maps}
        dark, expected = M.dark_in_all(maps)
        frac = float(dark.mean())
        sem_dark = float(main.sem[dark].mean()) if dark.any() else float("nan")
        sem_all = float(main.sem.mean())
        flag = frac > 3 * expected and sem_dark < sem_all
        msg = ("원소 맵과 전자 이미지 밝기의 Pearson r: " + ", ".join(f"{e} {v:+.3f}" for e, v in corr.items()) + ". "
               f"모든 원소가 동시에 하위 25%인 픽셀 = {frac * 100:.1f}% (맵이 서로 독립이면 {expected * 100:.2f}%), "
               f"그 픽셀의 전자 이미지 평균 밝기 {sem_dark:.3f} (전체 {sem_all:.3f}). ")
        if det == "SE":
            msg += ("SE 이미지에서 어두운 곳은 주로 오목한 곳입니다(일반 지식). 모든 원소가 함께 낮고 SE도 어두운 픽셀은 "
                    "X-ray shadowing 또는 깊은 pore 후보입니다. 이 영역의 낮은 신호를 '원소가 없다'로 읽으면 안 됩니다."
                    if flag else "모든 원소가 함께 어두운 영역이 SE의 어두운 영역에 집중된다는 뚜렷한 증거는 없습니다.")
        else:
            msg += ("BSE 밝기는 평균 원자번호에도 의존하므로(일반 지식), 이 상관만으로 topography와 조성을 구분할 수 없습니다. "
                    "shadowing 판정은 SE 이미지가 있을 때 더 신뢰할 수 있습니다.")
        add("topography / shadowing", round(frac, 4), flag, "measured", msg)

    present = set(maps) | set(wt_pct)
    missing = [e for e in acq.get("expected_elements", []) if e not in present]
    if missing:
        add("missing expected elements", ", ".join(missing), True, "measured",
            f"예상 원소 {missing} 가 맵/정량 목록에 없습니다. sum spectrum wt%는 선택한 원소 목록으로 normalize되므로, "
            "빠진 원소만큼 나머지 원소의 wt%가 실제보다 높게 표시됩니다.")
    if wt_pct:
        tot = float(sum(wt_pct.values()))
        add("wt% total", round(tot, 2), abs(tot - 100) > 1.0, "measured",
            f"입력된 wt% 합 = {tot:.1f}. 100으로 normalize된 표로 보입니다(Li는 EDS로 검출되지 않아 포함되지 않음: 일반 지식).")

    kv = float(acq["kv"])
    ranges = {name: M.kanaya_okayama_um(kv, **p) for name, p in acfg["materials"].items()}
    add("interaction volume", "; ".join(f"{k}: {v:.2f} um" for k, v in ranges.items()),
        max(ranges.values()) > um, "inferred",
        f"{kv:g} kV에서 Kanaya-Okayama 전자 range 추정값(order of magnitude, 평균 A/Z 근사): "
        + "; ".join(f"{k} 약 {v:.1f} um" for k, v in ranges.items())
        + f". 맵 픽셀 {um:.2f} um 와 같거나 큰 규모이므로 맵은 순수 표면 신호가 아니고, "
          "픽셀 크기보다 작은 구조는 분해되지 않습니다. (저에너지 X-ray는 실제로는 더 얕은 깊이에서만 빠져나옴: 일반 지식)")
    light = [e for e in maps if e in ("B", "C", "N", "O", "F")]
    if light:
        add("light elements", ", ".join(light), True, "general knowledge",
            f"{light} 는 경원소로 EDS 정량 정확도가 낮습니다. C 신호에는 contamination, 도전 테이프·코팅이 포함될 수 있습니다. "
            "(Newbury & Ritchie 2013: standardless 정량과 거친 표면에서 큰 systematic error 가능)")
    return out


def analyze_sample(sample: SampleData, cfg: dict) -> SampleResult:
    info = sample_info(cfg, sample.name)
    unit = "intensity (0-1, display-scaled)" if sample.level == "B" else "exported value"
    sem_grid, regions_native, seg_info, reg_info = None, {}, {}, {}
    if sample.electron is not None:
        sem_grid, reg_info = register_electron(sample.electron, sample.maps, cfg)
        regions_native, seg_info = segment_electron(sample.electron, sample.electron_um_per_px, cfg)
        if reg_info.get("applied"):
            from .preprocess import shift_image
            f = sample.electron.shape[0] / sem_grid.shape[0]
            dy, dx = int(round(reg_info["dy"] * f)), int(round(reg_info["dx"] * f))
            regions_native = {k: shift_image(m.astype(float), dy, dx) >= 0.5 for k, m in regions_native.items()}
    params = variant_params(cfg)
    main_name = str(cfg["preprocess"]["method"]).lower()
    names = list(params) if cfg["preprocess"].get("sensitivity", True) else [main_name]
    variants = {n: _run_variant(n, params[n], sample, sem_grid, regions_native, cfg, unit, shuffle=(n == main_name))
                for n in names}
    main = variants[main_name]
    return SampleResult(name=sample.name, group=info["group"], level=sample.level,
                        intensity_kind=sample.intensity_kind, unit=unit, um_per_px=sample.um_per_px,
                        sample=sample, main=main, variants=variants, sem_grid=sem_grid,
                        regions_native=regions_native, seg_info=seg_info, reg_info=reg_info,
                        artifacts=_artifacts(sample, main, cfg, info["wt_pct"]),
                        wt_pct=info["wt_pct"], wt_sigma=info["wt_sigma"])
