"""Every metric is checked on synthetic maps whose answer is known."""
import numpy as np
import pandas as pd
import pytest

from semeds import metrics as M
from semeds import synthetic as S
from semeds.config import load_config
from semeds.preprocess import bin_image, smooth

CFG = load_config()
SIZES = [2, 4, 8, 16, 32]


# ------------------------------------------------------------------ uniform
def test_uniform_map_is_perfectly_homogeneous():
    img = S.uniform()
    q = M.quadrat_curve(img, 1.0, SIZES)
    assert np.allclose(q["cv"], 0)
    assert np.allclose(q["mixing_index"], 1)
    assert np.isnan(M.morans_i(img))
    thr, _ = M.threshold_value(img, CFG)
    assert M.area_fraction(img, thr) == 0
    summ, table = M.agglomerates(img, 1.0, thr)
    assert summ["n_domains"] == 0 and table.empty


# ------------------------------------------------------------------ random
def test_random_map_has_no_spatial_structure():
    img = S.random_poisson(shape=(256, 256), lam=20, seed=1)
    assert abs(M.morans_i(img)) < 0.02
    prof = M.radial_profile(M.acf2d(img))
    assert prof[0] == pytest.approx(1.0)
    assert abs(prof[1:6]).max() < 0.03
    assert M.correlation_length(prof, 1.0) < 1.0           # below one pixel
    q = M.quadrat_curve(img, 1.0, SIZES)
    assert np.allclose(q["cv"], q["cv_random"], rtol=0.25)  # CV falls as 1/q
    assert q["mixing_index"].iloc[-1] > 0.95
    assert M.cv(img) == pytest.approx(1 / np.sqrt(20), rel=0.05)   # Poisson: CV = 1/sqrt(lambda)


def test_independent_random_maps_are_not_colocalised():
    a, b = S.random_poisson(seed=1), S.random_poisson(seed=2)
    res = M.colocalization(a, b, a.mean(), b.mean(), n_shuffle=200, block_px=8, seed=0)
    assert abs(res["pearson_r"]) < 0.03
    assert res["pixel_shuffle_p"] > 0.05 and res["block_shuffle_p"] > 0.05


# ------------------------------------------------------------------ clustered
def test_clustered_discs_are_counted_and_sized():
    um = 0.5
    img, truth = S.clustered(shape=(200, 240), spacing_px=40, radius_px=6)
    thr, method = M.threshold_value(img, CFG)
    assert method == "otsu" and 0 < thr < 1
    assert M.area_fraction(img, thr) == pytest.approx(truth["area_fraction"])
    summ, table = M.agglomerates(img, um, thr)
    assert summ["n_domains"] == truth["n"]
    assert summ["eq_diameter_mean_um"] == pytest.approx(truth["diameter_px"] * um, rel=1e-6)
    assert summ["eq_diameter_mean_um"] == pytest.approx(truth["nominal_diameter_px"] * um, rel=0.05)
    assert summ["nnd_mean_um"] == pytest.approx(truth["nnd_px"] * um, rel=1e-6)
    assert summ["number_density_per_1000um2"] == pytest.approx(1000 * truth["n"] / (200 * 240 * um ** 2))
    assert summ["clark_evans_R"] > 1.5                      # square lattice is regular, not clustered
    assert len(table) == truth["n"]


def test_min_area_removes_single_pixel_noise():
    img, truth = S.clustered()
    img[3, 3] = 1.0                                         # one isolated hot pixel
    summ, _ = M.agglomerates(img, 1.0, 0.5, min_area_px=4)
    assert summ["n_domains"] == truth["n"]


# ------------------------------------------------------------------ gradient
def test_gradient_is_heterogeneous_at_every_scale():
    img = S.gradient(shape=(128, 256))
    assert M.morans_i(img) > 0.95
    q = M.quadrat_curve(img, 1.0, SIZES)
    assert q["mixing_index"].iloc[0] < 0.05                 # small quadrats do not average it away
    # CV stays at the pixel-level value, so it exceeds the random reference by the quadrat edge q
    assert np.allclose(q["cv"] / q["cv_random"], q["size_px"], rtol=0.02)
    prof = M.radial_profile(M.acf2d(img))
    cl = M.correlation_length(prof, 1.0)
    assert np.isnan(cl) or cl > 20                          # no short correlation length


# ------------------------------------------------------------------ correlation length
@pytest.mark.parametrize("sigma", [3.0, 5.0])
def test_correlation_length_of_filtered_noise(sigma):
    img = S.correlated(shape=(384, 384), sigma_px=sigma, seed=3)
    um = 0.5
    cl = M.correlation_length(M.radial_profile(M.acf2d(img)), um)
    assert cl == pytest.approx(2 * sigma * um, rel=0.15)    # ACF = exp(-r^2/4 sigma^2) -> 1/e at 2 sigma
    assert M.morans_i(img) > 0.9


# ------------------------------------------------------------------ co-localisation
def test_identical_maps_are_fully_colocalised():
    a = S.correlated(shape=(128, 128), sigma_px=3, seed=5)
    thr = float(np.median(a))
    res = M.colocalization(a, a.copy(), thr, thr, n_shuffle=100, block_px=8, seed=0)
    assert res["pearson_r"] == pytest.approx(1.0)
    assert res["block_shuffle_p"] == pytest.approx(1 / 101)
    m1, m2 = M.manders(a, a, thr, thr)
    assert m1 == m2 and m1 > 0.5


def test_manders_known_overlap():
    a = np.zeros((10, 10)); b = np.zeros((10, 10))
    a[:, :4] = 1.0            # A occupies columns 0-3
    b[:, 2:8] = 1.0           # B occupies columns 2-7 -> overlap columns 2-3
    m1, m2 = M.manders(a, b, 0.5, 0.5)
    assert m1 == pytest.approx(2 / 4)     # half of A intensity lies where B is present
    assert m2 == pytest.approx(2 / 6)
    assert M.manders(a, 1 - a, 0.5, 0.5) == (0.0, 0.0)      # complementary maps
    assert M.pearson(a, 1 - a) == pytest.approx(-1.0)


def test_block_shuffle_is_stricter_than_pixel_shuffle_on_smooth_maps():
    """Two independent smooth maps: chance correlation looks 'significant' against a pixel shuffle."""
    hits_pixel = hits_block = 0
    for seed in range(8):
        a = S.correlated(shape=(128, 128), sigma_px=6, seed=seed)
        b = S.correlated(shape=(128, 128), sigma_px=6, seed=100 + seed)
        res = M.colocalization(a, b, a.mean(), b.mean(), n_shuffle=100, block_px=32, seed=0)
        hits_pixel += res["pixel_shuffle_p"] < 0.05
        hits_block += res["block_shuffle_p"] < 0.05
    assert hits_pixel >= 4                 # the maps are independent, yet at least half look "significant"
    assert hits_block < hits_pixel


# ------------------------------------------------------------------ partition
def test_partition_enrichment():
    img = np.ones((20, 20)); region = np.zeros((20, 20), bool); region[:, :5] = True
    img[region] = 3.0                                        # mean = 0.25*3 + 0.75*1 = 1.5
    p = M.partition({"X": img}, {"in": region, "out": ~region}).set_index("region")
    assert p.loc["in", "enrichment"] == pytest.approx(2.0)
    assert p.loc["out", "enrichment"] == pytest.approx(1 / 1.5)
    assert p.loc["in", "region_area_fraction"] == pytest.approx(0.25)


# ------------------------------------------------------------------ invariance / preprocessing
def test_relative_metrics_do_not_depend_on_display_gain():
    img = S.correlated(shape=(128, 128), sigma_px=3, seed=7) + 0.2
    q1, q2 = M.quadrat_curve(img, 1.0, SIZES), M.quadrat_curve(3.7 * img, 1.0, SIZES)
    assert np.allclose(q1["cv"], q2["cv"]) and np.allclose(q1["mixing_index"], q2["mixing_index"])
    assert M.morans_i(img) == pytest.approx(M.morans_i(3.7 * img))
    assert M.pearson(img, img ** 2) == pytest.approx(M.pearson(3.7 * img, img ** 2))


def test_binning_and_smoothing():
    img = S.random_poisson(shape=(100, 120), seed=4)
    assert bin_image(img, 2, "sum").sum() == pytest.approx(img.sum())
    assert bin_image(img, 2).mean() == pytest.approx(img.mean())
    b, um, _ = smooth(img, 0.5, "bin", bin_factor=2)
    assert um == 1.0 and b.shape == (50, 60)
    assert b.std() == pytest.approx(img.std() / 2, rel=0.1)   # mean of 4 independent pixels
    g, um, desc = smooth(img, 0.5, "gaussian", sigma_px=1.0)
    assert um == 0.5 and g.shape == img.shape and g.std() < img.std() and "0.50 um" in desc
    assert M.morans_i(g) > 0.5 > M.morans_i(img)             # smoothing itself creates autocorrelation


def test_kanaya_okayama_values():
    # hand calculation: carbon, 15 kV, rho 2.0 -> 0.0276*12.01*15^1.67 / (6^0.89 * 2.0) ~ 3.1 um
    assert M.kanaya_okayama_um(15, 12.01, 6, 2.0) == pytest.approx(3.1, abs=0.1)
    assert M.kanaya_okayama_um(15, 58.69, 28, 8.9) == pytest.approx(0.86, abs=0.05)
    assert M.kanaya_okayama_um(5, 12.01, 6, 2.0) < M.kanaya_okayama_um(15, 12.01, 6, 2.0)


# ------------------------------------------------------------------ group statistics
def _tidy(values_by_group):
    rows = []
    for g, vals in values_by_group.items():
        for i, v in enumerate(vals):
            rows.append({"sample": f"{g}{i}", "group": g, "level": "B", "preprocess": "gaussian",
                         "preprocess_main": True, "category": "x", "metric": "m", "element": "C", "region": "",
                         "scale_um": np.nan, "value": v, "unit": ""})
    return pd.DataFrame(rows)


def test_no_test_with_one_map_per_group():
    g = M.group_statistics(_tidy({"a": [1.0], "b": [2.0], "c": [3.0]}))
    assert len(g) == 1 and np.isnan(g["p"].iloc[0]) and g["test"].iloc[0].startswith("not tested")


def test_regions_of_one_map_are_not_counted_as_replicates():
    """Three regions of a single map must not turn n=1 into n=3."""
    rows = []
    for g in ("a", "b"):
        for reg, v in (("large", 1.0), ("small", 2.0), ("inter", 3.0)):
            rows.append({"sample": g, "group": g, "level": "B", "preprocess": "gaussian", "preprocess_main": True,
                         "category": "partition", "metric": "enrichment", "element": "C", "region": reg,
                         "scale_um": np.nan, "value": v, "unit": ""})
    g = M.group_statistics(pd.DataFrame(rows))
    assert len(g) == 3 and g["p"].isna().all() and g["test"].str.startswith("not tested").all()
    with pytest.raises(ValueError, match="more than one value per sample"):
        M.group_statistics(pd.DataFrame(rows + rows[:1]))


def test_group_test_runs_with_enough_maps():
    g = M.group_statistics(_tidy({"a": [1.0, 1.1, 0.9, 1.05], "b": [2.0, 2.1, 1.9, 2.05]}))
    assert g["test"].iloc[0] == "Welch t-test" and g["p"].iloc[0] < 0.001 and bool(g["significant"].iloc[0])
    g3 = M.group_statistics(_tidy({"a": [1, 1.1, 0.9], "b": [2, 2.1, 1.9], "c": [3, 3.1, 2.9]}))
    assert g3["test"].iloc[0] == "Kruskal-Wallis" and g3["p"].iloc[0] < 0.05
    same = M.group_statistics(_tidy({"a": [1.0, 1.2, 0.8, 1.1], "b": [1.05, 0.9, 1.15, 1.0]}))
    assert same["p"].iloc[0] > 0.05
