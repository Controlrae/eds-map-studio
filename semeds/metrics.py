"""Spatial metrics for 2D elemental maps. Every function works on plain numpy arrays.

All metrics that depend only on relative intensity (CV, mixing index, Moran's I, correlation length,
Pearson, Manders, enrichment ratios) are unchanged if a map is multiplied by a constant, which is what
makes them usable on display-scaled Level B images. They are NOT unchanged by a display offset/gamma.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy import stats as sstats
from scipy.spatial import cKDTree
from skimage import filters, measure

from .preprocess import bin_image


# ----------------------------------------------------------------------------- basics
def threshold_value(img: np.ndarray, cfg: dict) -> tuple[float, str]:
    tcfg = cfg.get("threshold", {})
    method = str(tcfg.get("method", "otsu")).lower()
    if method == "fixed":
        v = float(tcfg.get("value", 0.5)) * float(img.max())
        return v, f"fixed {tcfg.get('value', 0.5):g} x map maximum"
    if np.ptp(img) == 0:
        return float(img.max()), "otsu (constant image: nothing above threshold)"
    return float(filters.threshold_otsu(img)), "otsu"


def area_fraction(img: np.ndarray, thr: float) -> float:
    return float(np.mean(img > thr))


def cv(img: np.ndarray) -> float:
    m = float(img.mean())
    return float(img.std() / m) if m > 0 else float("nan")


# ----------------------------------------------------------------------------- homogeneity vs scale
def quadrat_curve(img: np.ndarray, um_per_px: float, sizes_um) -> pd.DataFrame:
    """Coefficient of variation of quadrat means and a mixing index for several quadrat sizes.

    mixing_index = 1 - CV(L) / CV(pixel). 1 = uniform at that scale, 0 = as heterogeneous as single pixels.
    cv_random = CV(pixel) / q is the value expected if pixels were spatially uncorrelated
    (q = quadrat edge in px), so CV(L) above cv_random means structure larger than a pixel.
    """
    cv0 = cv(img)
    rows = []
    for size in sizes_um:
        q = max(1, int(round(float(size) / um_per_px)))
        blocks = bin_image(img, q)
        if blocks.size < 4:
            continue
        c = cv(blocks)
        mix = 1.0 if (cv0 == 0 or np.isnan(cv0)) and blocks.std() == 0 else (1.0 - c / cv0 if cv0 else np.nan)
        rows.append({"size_um": q * um_per_px, "size_px": q, "n_quadrats": int(blocks.size), "cv": c,
                     "mixing_index": mix, "cv_random": cv0 / q if cv0 == cv0 else np.nan})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- spatial autocorrelation
def morans_i(img: np.ndarray) -> float:
    """Global Moran's I with rook (4-neighbour) contiguity, binary weights."""
    z = img.astype(float) - img.mean()
    den = float((z * z).sum())
    if den == 0:
        return float("nan")
    num = float((z[:, 1:] * z[:, :-1]).sum() + (z[1:, :] * z[:-1, :]).sum())
    n_pairs = z.shape[0] * (z.shape[1] - 1) + (z.shape[0] - 1) * z.shape[1]
    return (z.size / n_pairs) * num / den


def acf2d(img: np.ndarray) -> np.ndarray:
    """Normalised 2D autocorrelation (zero lag = 1, centred), corrected for the overlap area."""
    z = img.astype(float) - img.mean()
    h, w = z.shape
    shape = (2 * h - 1, 2 * w - 1)
    f = np.fft.rfft2(z, shape)
    corr = np.fft.irfft2(f * np.conj(f), shape)
    ones = np.fft.rfft2(np.ones_like(z), shape)
    overlap = np.fft.irfft2(ones * np.conj(ones), shape)
    corr, overlap = np.fft.fftshift(corr), np.fft.fftshift(overlap)
    var = float((z * z).mean())
    if var == 0:
        return np.full(shape, np.nan)
    return corr / np.maximum(overlap, 1.0) / var


def radial_profile(acf: np.ndarray, max_r: int | None = None) -> np.ndarray:
    cy, cx = acf.shape[0] // 2, acf.shape[1] // 2
    y, x = np.indices(acf.shape)
    r = np.rint(np.hypot(y - cy, x - cx)).astype(int)
    if max_r is None:
        max_r = min(cy, cx) // 2      # lags beyond a quarter of the image are too poorly sampled
    keep = r <= max_r
    sums = np.bincount(r[keep], weights=acf[keep])
    return sums / np.bincount(r[keep])


def correlation_length(profile: np.ndarray, um_per_px: float, level: float = 0.36788) -> float:
    """First radius (um, linearly interpolated) where the radial ACF falls to `level`. NaN if it never does."""
    if not np.isfinite(profile).all():
        return float("nan")
    below = np.nonzero(profile <= level)[0]
    if below.size == 0:
        return float("nan")
    i = int(below[0])
    if i == 0:
        return 0.0
    p0, p1 = profile[i - 1], profile[i]
    return float((i - 1 + (p0 - level) / (p0 - p1)) * um_per_px)


# ----------------------------------------------------------------------------- agglomerates
def agglomerates(img: np.ndarray, um_per_px: float, thr: float, min_area_px: int = 4,
                 connectivity: int = 2) -> tuple[dict, pd.DataFrame]:
    """Connected domains above threshold: size distribution, number density, nearest-neighbour distance."""
    lab = measure.label(img > thr, connectivity=connectivity)
    props = [p for p in measure.regionprops(lab) if p.area >= min_area_px]
    area_um2 = np.array([p.area for p in props], float) * um_per_px ** 2
    diam = 2.0 * np.sqrt(area_um2 / np.pi)
    cen = np.array([p.centroid for p in props], float).reshape(-1, 2) * um_per_px
    field_um2 = img.size * um_per_px ** 2
    n = len(props)
    out = {"n_domains": n, "number_density_per_1000um2": 1000.0 * n / field_um2,
           "domain_area_fraction": float(area_um2.sum() / field_um2),
           "eq_diameter_mean_um": float(diam.mean()) if n else np.nan,
           "eq_diameter_median_um": float(np.median(diam)) if n else np.nan,
           "eq_diameter_p90_um": float(np.percentile(diam, 90)) if n else np.nan,
           "eq_diameter_max_um": float(diam.max()) if n else np.nan,
           "eq_diameter_area_weighted_um": float((diam * area_um2).sum() / area_um2.sum()) if n else np.nan,
           "nnd_mean_um": np.nan, "nnd_median_um": np.nan, "clark_evans_R": np.nan}
    nnd = np.full(n, np.nan)
    if n >= 2:
        nnd = cKDTree(cen).query(cen, k=2)[0][:, 1]
        out["nnd_mean_um"], out["nnd_median_um"] = float(nnd.mean()), float(np.median(nnd))
        # Clark-Evans ratio (no edge correction): <1 clustered centroids, ~1 random, >1 regular
        out["clark_evans_R"] = float(nnd.mean() / (0.5 / np.sqrt(n / field_um2)))
    table = pd.DataFrame({"area_um2": area_um2, "eq_diameter_um": diam, "y_um": cen[:, 0] if n else [],
                          "x_um": cen[:, 1] if n else [], "nnd_um": nnd})
    return out, table


# ----------------------------------------------------------------------------- co-localisation
def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else float("nan")


def manders(a: np.ndarray, b: np.ndarray, thr_a: float, thr_b: float) -> tuple[float, float]:
    """M1 = fraction of A intensity located where B is above its threshold; M2 = the converse."""
    sa, sb = float(a.sum()), float(b.sum())
    m1 = float(a[b > thr_b].sum() / sa) if sa > 0 else float("nan")
    m2 = float(b[a > thr_a].sum() / sb) if sb > 0 else float("nan")
    return m1, m2


def _block_view(img: np.ndarray, block: int) -> np.ndarray:
    h, w = (img.shape[0] // block) * block, (img.shape[1] // block) * block
    v = img[:h, :w].reshape(h // block, block, w // block, block).swapaxes(1, 2)
    return v.reshape(-1, block, block)


def _block_assemble(blocks: np.ndarray, shape: tuple[int, int], block: int) -> np.ndarray:
    nh, nw = shape[0] // block, shape[1] // block
    return blocks.reshape(nh, nw, block, block).swapaxes(1, 2).reshape(nh * block, nw * block)


def colocalization(a: np.ndarray, b: np.ndarray, thr_a: float, thr_b: float, n_shuffle: int = 200,
                   block_px: int = 8, seed: int = 0) -> dict:
    """Pearson and Manders coefficients with two randomisation controls.

    pixel shuffle: destroys all spatial structure of B (the control named in the specification).
    block shuffle: moves block_px x block_px tiles of B, keeping structure inside a tile. It is the
    stricter control when neighbouring pixels are correlated (smoothed maps), where pixel shuffling
    makes almost any correlation look significant.
    p values are two-sided for Pearson, one-sided (greater) for Manders, with the +1 correction;
    the smallest possible p is 1 / (n_shuffle + 1).
    """
    rng = np.random.default_rng(seed)
    r = pearson(a, b)
    m1, m2 = manders(a, b, thr_a, thr_b)
    out = {"pearson_r": r, "manders_m1": m1, "manders_m2": m2}
    if n_shuffle <= 0 or not np.isfinite(r):
        return out
    flat_b = b.ravel()
    null = np.array([pearson(a, rng.permutation(flat_b).reshape(b.shape)) for _ in range(n_shuffle)])
    out["pixel_shuffle_r_mean"] = float(null.mean())
    out["pixel_shuffle_r_sd"] = float(null.std())
    out["pixel_shuffle_p"] = float((1 + np.sum(np.abs(null) >= abs(r))) / (n_shuffle + 1))
    block = int(block_px)
    if min(a.shape) // block >= 2 and block >= 1:
        h, w = (a.shape[0] // block) * block, (a.shape[1] // block) * block
        ac, bc = a[:h, :w], b[:h, :w]
        r_c = pearson(ac, bc)
        m1_c, m2_c = manders(ac, bc, thr_a, thr_b)
        blocks = _block_view(bc, block)
        nr, nm1, nm2 = [], [], []
        for _ in range(n_shuffle):
            bs = _block_assemble(blocks[rng.permutation(len(blocks))], (h, w), block)
            nr.append(pearson(ac, bs))
            x1, x2 = manders(ac, bs, thr_a, thr_b)
            nm1.append(x1)
            nm2.append(x2)
        nr, nm1, nm2 = np.array(nr), np.array(nm1), np.array(nm2)
        out.update({
            "block_shuffle_r_mean": float(nr.mean()), "block_shuffle_r_sd": float(nr.std()),
            "block_shuffle_p": float((1 + np.sum(np.abs(nr) >= abs(r_c))) / (n_shuffle + 1)),
            "manders_m1_null_mean": float(nm1.mean()), "manders_m2_null_mean": float(nm2.mean()),
            "manders_m1_p": float((1 + np.sum(nm1 >= m1_c)) / (n_shuffle + 1)),
            "manders_m2_p": float((1 + np.sum(nm2 >= m2_c)) / (n_shuffle + 1)),
        })
    return out


# ----------------------------------------------------------------------------- partitioning
def partition(maps: dict[str, np.ndarray], regions: dict[str, np.ndarray]) -> pd.DataFrame:
    """Mean signal of each element in each microstructure region and its ratio to the whole-map mean."""
    rows = []
    for el, img in maps.items():
        total = float(img.mean())
        for name, mask in regions.items():
            n = int(mask.sum())
            mean = float(img[mask].mean()) if n else np.nan
            rows.append({"element": el, "region": name, "region_area_fraction": n / mask.size,
                         "mean": mean, "enrichment": mean / total if total > 0 and n else np.nan})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- artifacts
def kanaya_okayama_um(kv: float, A: float, Z: float, rho: float) -> float:
    """Kanaya-Okayama electron range in um (E in keV, rho in g/cm3). An order-of-magnitude estimate."""
    return 0.0276 * A * kv ** 1.67 / (Z ** 0.89 * rho)


def dark_in_all(maps: dict[str, np.ndarray], q: float = 0.25) -> tuple[np.ndarray, float]:
    """Pixels that are in the lowest q fraction of every map at once (candidate shadowed / deep-pore pixels).

    Returns the mask and the fraction expected if the maps were independent (q ** n_maps).
    """
    mask = np.ones(next(iter(maps.values())).shape, bool)
    for img in maps.values():
        mask &= img <= np.quantile(img, q)
    return mask, q ** len(maps)


# ----------------------------------------------------------------------------- across samples
def group_statistics(tidy: pd.DataFrame, min_n: int = 3, alpha: float = 0.05) -> pd.DataFrame:
    """Mean / SD per group for every metric, and a test between groups only when each group has >= min_n maps.

    2 groups: Welch t-test and Mann-Whitney U. >2 groups: Kruskal-Wallis. p values are Holm-adjusted
    over all metrics tested.
    """
    # one replicate = one map: every column that distinguishes values within a map must be a key
    keys = ["metric", "element", "region", "scale_um"]
    df = tidy[tidy["preprocess_main"]].copy()
    df = df[pd.to_numeric(df["value"], errors="coerce").notna()]
    df["value"] = df["value"].astype(float)
    df["scale_um"] = df["scale_um"].fillna(-1.0)
    df["region"] = df["region"].fillna("").astype(str)
    df["element"] = df["element"].fillna("").astype(str)
    dup = df.duplicated(["sample", *keys])
    if dup.any():
        raise ValueError("group_statistics: more than one value per sample for "
                         f"{df.loc[dup, keys].drop_duplicates().to_dict('records')[:3]}")
    rows = []
    for key, sub in df.groupby(keys, sort=False):
        groups = {g: s["value"].to_numpy() for g, s in sub.groupby("group", sort=False)}
        row = dict(zip(keys, key))
        row["n_groups"] = len(groups)
        row["n_per_group"] = "; ".join(f"{g}: {len(v)}" for g, v in groups.items())
        row["group_mean"] = "; ".join(f"{g}: {np.mean(v):.4g}" for g, v in groups.items())
        row["group_sd"] = "; ".join(f"{g}: {np.std(v, ddof=1):.4g}" if len(v) > 1 else f"{g}: n/a"
                                    for g, v in groups.items())
        vals = np.concatenate(list(groups.values()))
        row["overall_mean"], row["overall_sd"] = float(vals.mean()), \
            float(vals.std(ddof=1)) if len(vals) > 1 else np.nan
        row["test"], row["p"], row["p_extra"] = "not tested", np.nan, ""
        ok = len(groups) >= 2 and all(len(v) >= min_n for v in groups.values())
        if not ok:
            row["test"] = f"not tested (needs >= {min_n} maps in each of >= 2 groups)"
        elif len(groups) == 2:
            a, b = groups.values()
            row["test"] = "Welch t-test"
            row["p"] = float(sstats.ttest_ind(a, b, equal_var=False).pvalue)
            row["p_extra"] = f"Mann-Whitney p={sstats.mannwhitneyu(a, b, alternative='two-sided').pvalue:.4g}"
        else:
            row["test"] = "Kruskal-Wallis"
            try:
                row["p"] = float(sstats.kruskal(*groups.values()).pvalue)
            except ValueError:
                row["test"] = "Kruskal-Wallis (all values identical)"
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["scale_um"] = out["scale_um"].replace(-1.0, np.nan)
    out["p_holm"] = np.nan
    tested = out["p"].notna()
    if tested.any():
        p = out.loc[tested, "p"].to_numpy()
        order = np.argsort(p)
        adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
        holm = np.empty_like(adj)
        holm[order] = np.minimum(adj, 1.0)
        out.loc[tested, "p_holm"] = holm
        out["significant"] = out["p_holm"] < alpha
    return out
