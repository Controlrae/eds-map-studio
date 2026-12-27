"""Rule-based interpretation. Every statement carries a label: measured / inferred / hypothesis.

measured   = a number computed from the maps in this run.
inferred   = a reading of those numbers that needs an assumption (stated in the sentence).
hypothesis = a possible consequence for the electrode that these maps cannot show; each comes with the
             experiment that would test it and, where available, a literature reference.
Thresholds used to choose the wording (e.g. |r| < 0.1 "거의 없음") are plain descriptive cut-offs, not
physical criteria.
"""
from __future__ import annotations

import numpy as np

REFERENCES = {
    "Hein2020": ("Hein S. et al., J. Electrochem. Soc. 167, 013546 (2020). DOI 10.1149/1945-7111/ab6b1d",
                 "서지·초록 확인. NMC622 cathode: CBD는 electronic conduction을 돕지만 pore 내 Li-ion transport를 방해; "
                 "입자 접촉점에 CBD가 모인 배치가 impedance 데이터와 가장 잘 맞는 것으로 제시됨."),
    "Zielke2015": ("Zielke L. et al., Adv. Energy Mater. 5, 1401612 (2015). DOI 10.1002/aenm.201401612",
                   "서지·초록 확인. LiCoO2 cathode 모델링: CBD 내부 nanoporosity 가정에 따라 ionic conduction이 최대 3.6배 달라짐."),
    "Trembacki2018": ("Trembacki B.L. et al., J. Electrochem. Soc. 165, E725 (2018). DOI 10.1149/2.0981813jes",
                      "서지만 확인(초록 미확인). CBD morphology 생성 모델 비교 연구로만 인용."),
    "Jaiser2016": ("Jaiser S. et al., J. Power Sources 318, 210 (2016). DOI 10.1016/j.jpowsour.2016.04.018",
                   "서지 확인, 초록은 부분 확인. graphite anode: 건조 속도가 높으면 binder가 표면에 농축, "
                   "adhesion은 집전체 근처 binder 농도에 강하게 의존."),
    "Font2018": ("Font F. et al., J. Power Sources 393, 177 (2018). DOI 10.1016/j.jpowsour.2018.04.097",
                 "서지·초록(preprint) 확인. 모델 연구: 빠른 건조에서 증발면 근처 binder 축적. rate 성능은 측정하지 않음."),
    "Mueller2017": ("Müller M. et al., J. Power Sources 340, 1 (2017). DOI 10.1016/j.jpowsour.2016.11.051",
                    "서지 확인, 초록은 부분 확인. graphite anode에서 F를 PVDF의 EDS marker로 사용(표면, 계면, 단면). "
                    "전이금속이 없는 계라 F-TM overlap 문제는 다루지 않음. NCM으로의 적용은 팀 해석."),
    "Newbury2013": ("Newbury D.E., Ritchie N.W.M., Scanning 35, 141 (2013). DOI 10.1002/sca.21041",
                    "서지·초록 확인. standardless 정량의 한계, specimen topography에 의한 큰 systematic error 가능성."),
    "Newbury2015": ("Newbury D.E., Ritchie N.W.M., J. Mater. Sci. 50, 493 (2015). DOI 10.1007/s10853-014-8685-2",
                    "서지·초록 확인. 평탄 연마 시편 + standards + peak fitting 조건에서는 심한 overlap과 C, N, O, F 정량이 가능. "
                    "거친 시편의 standardless 맵에는 해당하지 않음."),
    "Kanaya1972": ("Kanaya K., Okayama S., J. Phys. D: Appl. Phys. 5, 43 (1972). DOI 10.1088/0022-3727/5/1/308",
                   "서지·초록 확인. range 식의 계수 형태(0.0276 A E^1.67 / (Z^0.89 rho))는 2차 자료로만 확인(원문 미대조)."),
    "Manders1993": ("Manders E.M.M. et al., J. Microsc. 169, 375 (1993). DOI 10.1111/j.1365-2818.1993.tb03313.x",
                    "서지·초록 확인. colocalization 계수 M1, M2."),
    "Costes2004": ("Costes S.V. et al., Biophys. J. 86, 3993 (2004). DOI 10.1529/biophysj.103.038422",
                   "서지·본문 Methods 확인. block scrambling 기반 colocalization 유의성 검정."),
    "Moran1950": ("Moran P.A.P., Biometrika 37, 17 (1950). DOI 10.1093/biomet/37.1-2.17", "서지만 확인."),
    "Danckwerts1952": ("Danckwerts P.V., Appl. Sci. Res. 3, 279 (1952). DOI 10.1007/BF03184936",
                       "서지만 확인. mixing 정도(intensity of segregation) 개념의 출처. 이 도구의 mixing index는 그 정의와 "
                       "같지 않으며 1 - CV(L)/CV(pixel) 로 따로 정의함."),
}


def _strength(r: float) -> str:
    a = abs(r)
    return "거의 없음" if a < 0.1 else "약함" if a < 0.3 else "중간" if a < 0.5 else "강함"


def _p(p) -> str:
    return "n/a" if p is None or not np.isfinite(p) else f"{p:.3f}"


def interpret_sample(res) -> list[dict]:
    """Statements for one map. Nothing here compares samples."""
    v, out = res.main, []

    def add(label, text, test="", refs=()):
        out.append({"label": label, "text": text, "test": test, "refs": list(refs)})

    um = v.um_per_px
    # --- homogeneity / correlation length
    for el in v.maps:
        q = v.quadrat[el]
        cl = next(r["value"] for r in v.rows if r["metric"] == "correlation_length" and r["element"] == el)
        mi = next(r["value"] for r in v.rows if r["metric"] == "morans_i" and r["element"] == el)
        if q.empty:
            continue
        big = q.iloc[-1]
        ratio = big["cv"] / big["cv_random"] if big["cv_random"] else np.nan
        cl_txt = f"{cl:.2f} um" if np.isfinite(cl) else "측정 범위 내에서 1/e 아래로 떨어지지 않음"
        add("measured", f"{el}: Moran's I = {mi:.3f}, correlation length = {cl_txt}, "
                        f"quadrat {big['size_um']:.0f} um 에서 CV = {big['cv']:.3f} (공간적으로 random일 때 기대값의 "
                        f"{ratio:.1f}배), mixing index = {big['mixing_index']:.3f}.")
    # --- CBD integrity and coverage
    names = {"C-F": "CBD integrity (carbon과 binder가 같은 곳에 있는가)",
             "F-Ni": "binder의 active material 위 분포", "C-Ni": "carbon의 active material 위 분포"}
    for pair, c in v.coloc.items():
        r = c["pearson_r"]
        txt = (f"{pair} ({names.get(pair, 'co-localization')}): Pearson r = {r:+.3f} ({_strength(r)}), "
               f"Manders M1 = {c['manders_m1']:.3f}, M2 = {c['manders_m2']:.3f}")
        if "block_shuffle_p" in c:
            txt += (f"; control: pixel shuffle p = {_p(c['pixel_shuffle_p'])}, block shuffle p = {_p(c['block_shuffle_p'])} "
                    f"(block-shuffled r = {c['block_shuffle_r_mean']:+.3f} ± {c['block_shuffle_r_sd']:.3f})")
        add("measured", txt + ".")
    cf, cn, fn = v.coloc.get("C-F"), v.coloc.get("C-Ni"), v.coloc.get("F-Ni")
    others = {n: vv.coloc for n, vv in res.variants.items() if n != v.name}

    def sens(pair):
        vals = [f"{n}: {c[pair]['pearson_r']:+.2f}" for n, c in others.items() if pair in c]
        return f" 다른 preprocessing에서의 r ({', '.join(vals)}); 부호는 같아도 크기는 smoothing에 의존합니다." if vals else ""

    if cf:
        r = cf["pearson_r"]
        if r >= 0.3:
            add("inferred", f"C와 F 맵이 함께 움직입니다(r = {r:+.2f}). C-rich 영역에 F도 많다는 뜻이며, carbon과 binder가 "
                            "같은 domain(CBD)을 이룬다는 해석과 양립합니다. 가정: F 신호가 주로 PVDF에서 온다." + sens("C-F"))
        else:
            add("inferred", f"C와 F 맵의 픽셀 단위 상관이 {_strength(r)}({r:+.2f}). 이 맵만으로는 'C-rich 영역 = binder-rich 영역'"
                            "이라고 말하기 어렵습니다. 가능한 이유: (a) F 맵의 신호가 약해 noise가 지배, (b) binder가 carbon "
                            "agglomerate와 다른 곳(입자 표면 등)에 분포, (c) F 신호에 PVDF 외 성분 기여. 이 데이터로는 구분 불가.")
    if cn and cn["pearson_r"] <= -0.1:
        add("inferred", f"C와 Ni 맵은 음의 상관(r = {cn['pearson_r']:+.2f})입니다. C-rich domain이 Ni 신호가 약한 곳, 즉 입자 사이 "
                        "또는 입자를 두껍게 덮은 곳에 있다는 해석과 양립합니다. 가정: Ni Lα(저에너지)는 위에 덮인 층에 쉽게 흡수된다(일반 지식)."
                        + sens("C-Ni"))
    if fn and abs(fn["pearson_r"]) < 0.1:
        add("inferred", f"F와 Ni 맵은 상관이 거의 없습니다(r = {fn['pearson_r']:+.2f}). F가 입자 위에 선택적으로 많거나 적다는 "
                        "증거가 이 해상도(픽셀 {:.2f} um)에서는 보이지 않습니다.".format(um))
    # --- agglomerates
    for el, s in v.agg_summary.items():
        if s["n_domains"] == 0:
            add("measured", f"{el}: threshold({v.threshold_method}) 위의 domain이 검출되지 않았습니다.")
            continue
        add("measured", f"{el} domain (threshold: {v.threshold_method} = {v.thresholds[el]:.3f}): n = {s['n_domains']}, "
                        f"수밀도 {s['number_density_per_1000um2']:.1f} /1000 um², 면적분율 {s['domain_area_fraction'] * 100:.1f}%, "
                        f"equivalent diameter median {s['eq_diameter_median_um']:.2f} um / p90 {s['eq_diameter_p90_um']:.2f} um / "
                        f"max {s['eq_diameter_max_um']:.2f} um, nearest-neighbour distance mean {s['nnd_mean_um']:.2f} um, "
                        f"Clark-Evans R = {s['clark_evans_R']:.2f}.")
    # --- partitioning
    if v.partition is not None:
        for el in v.maps:
            sub = v.partition[v.partition["element"] == el]
            add("measured", f"{el} partitioning (영역 평균 / 맵 전체 평균): "
                + ", ".join(f"{r['region']} {r['enrichment']:.2f}" for _, r in sub.iterrows()) + ".")
        add("inferred", "partitioning 값은 전자 이미지의 texture 기반 segmentation에 의존합니다. segmentation overlay 그림에서 "
                        "large/small/inter 구분이 타당한지 확인한 뒤에만 사용하세요.")
    # --- hypotheses (always the same structure; numbers quoted from this map)
    c_agg = v.agg_summary.get("C")
    if c_agg and c_agg["n_domains"]:
        add("hypothesis",
            f"C-rich domain이 median {c_agg['eq_diameter_median_um']:.1f} um, 최대 {c_agg['eq_diameter_max_um']:.1f} um 크기로 "
            "뭉쳐 있다면, 그 부분은 pore를 막아 ionic transport(tortuosity)에 불리하고 나머지 영역은 conductive network가 "
            "성길 수 있습니다. 문헌은 CBD가 electronic conduction을 돕는 동시에 pore 내 ion transport를 방해한다고 보고합니다. "
            "단, top-view 맵은 표면 근처(대략 um 규모 깊이)만 보므로 전극 두께 방향 분포는 알 수 없습니다.",
            "symmetric cell EIS(tortuosity), EIS/DRT, 4-point probe electronic conductivity, cross-section EDS",
            ["Hein2020", "Zielke2015"])
    add("hypothesis",
        "표면의 F(binder) 분포가 불균일하거나 표면에 농축돼 있으면 집전체 쪽 binder가 부족해 adhesion이 낮을 수 있습니다. "
        "이 관계는 graphite anode의 건조 연구에서 보고된 것이고, top-view 맵 하나로는 두께 방향 농도 기울기를 알 수 없습니다.",
        "peel test, cross-section EDS(F의 두께 방향 profile)", ["Jaiser2016", "Font2018", "Mueller2017"])
    add("hypothesis",
        "F 신호의 일부가 PVDF가 아니라 LiF나 electrolyte 잔여물에서 올 수 있습니다. EDS는 화학 상태를 구분하지 못합니다.",
        "XPS F 1s (C-F 결합과 LiF 구분)", [])
    add("hypothesis",
        "Ni Lα(0.85 keV 부근, 일반 지식)는 저에너지라 흡수·shadowing에 민감합니다. sum spectrum에 Ni K line이 보이면 "
        "Ni Kα 맵을 함께 export해 비교하면 topography 영향과 F-Ni overlap 의심을 줄일 수 있습니다.",
        "AZtec에서 Ni Kα 맵, TruMap(deconvolution) 맵 재export", ["Newbury2013", "Newbury2015"])
    return out


def interpret_across(results: list, group_stats) -> list[dict]:
    out = []
    groups = {}
    for r in results:
        groups.setdefault(r.group, []).append(r.name)
    n_min = min(len(v) for v in groups.values()) if groups else 0
    out.append({"label": "measured", "test": "", "refs": [],
                "text": f"샘플 {len(results)}개, 그룹 {len(groups)}개 (" +
                        ", ".join(f"{g}: n={len(v)}" for g, v in groups.items()) + ")."})
    tested = 0 if group_stats is None or group_stats.empty else int(group_stats["p"].notna().sum())
    if tested == 0:
        out.append({"label": "measured", "test": "그룹당 최소 3개 영역(가능하면 5개 이상)의 맵을 같은 조건으로 측정", "refs": [],
                    "text": f"그룹당 맵 수가 최소 {n_min}개라 그룹 간 통계 검정을 수행하지 않았습니다. 같은 샘플 안에서 위치에 따른 "
                            "변동(within-sample variability)을 모르기 때문에, 아래 표의 샘플 간 차이가 처리 효과인지 측정 위치 "
                            "차이인지 이 데이터로는 구분할 수 없습니다. 샘플 간 수치는 기술(description)로만 사용하세요."})
    else:
        sig = group_stats[group_stats.get("significant", False) == True]  # noqa: E712
        out.append({"label": "measured", "test": "", "refs": [],
                    "text": f"{tested}개 metric을 검정했고 Holm 보정 후 유의한 것은 {len(sig)}개입니다 (group_statistics.csv)."})
    if any(r.level == "B" for r in results):
        out.append({"label": "inferred", "test": "raw count 맵(Level A) export", "refs": [],
                    "text": "Level B 맵은 각자 최대값으로 scale된 것으로 보이므로 mean, area fraction처럼 intensity 크기에 의존하는 "
                            "값은 샘플 간 비교에 쓰면 안 됩니다. CV, mixing index, Moran's I, correlation length, Pearson처럼 "
                            "상대 패턴에 기반한 값이 비교에 더 적합하지만, 이것도 획득·export 설정이 같을 때만 유효합니다."})
    return out
