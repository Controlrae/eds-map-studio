"""Segmentation of the electron image into large particles, small particles and inter-particle regions.

Method (a plain Otsu mask + morphological opening does not separate the particle sizes, because touching
small particles merge into one blob):

* large particles = areas of LOW local texture. A secondary particle several um across shows a smooth
  face in the image, while a bed of small particles is a dense pattern of bright grains and dark gaps.
  Local standard deviation in a window (segmentation.smooth_radius_um) is thresholded with Otsu, then
  opened and small regions are dropped. Brightness is deliberately not used: large particles can be
  brighter or darker than their surroundings, depending on the image.
* inter-particle = the darkest class of a 3-class multi-Otsu on the smoothed image, outside large particles.
* small particles = everything else.

Limits, stated plainly:
* This is an approximate, image-based classification of a top view, not a particle-size measurement.
  Check it on the overlay figure.
* Any smooth area several um across is called "large particle", including a large smooth void or a
  smooth binder film. The method cannot tell these apart.
* There is no reliable statistical test for "two particle sizes" in this approach (Otsu separability of
  the texture histogram did not distinguish electrode images from pure noise). The
  large/small split is therefore reported only when smooth regions cover at least
  segmentation.min_large_area_fraction of the image; otherwise only 'particle' and 'inter' are returned.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage import filters, measure, morphology


def local_std(img: np.ndarray, radius_px: float) -> np.ndarray:
    k = int(2 * max(1, round(radius_px)) + 1)
    m1 = ndi.uniform_filter(img, k, mode="reflect")
    m2 = ndi.uniform_filter(img * img, k, mode="reflect")
    return np.sqrt(np.clip(m2 - m1 * m1, 0, None))


def segment_electron(electron: np.ndarray, um_per_px: float, cfg: dict) -> tuple[dict[str, np.ndarray], dict]:
    """Return ({region name: boolean mask on the electron-image grid}, info)."""
    scfg = cfg["segmentation"]
    e = electron.astype(float)
    g = ndi.gaussian_filter(e, float(scfg["sem_sigma_um"]) / um_per_px)
    info: dict = {"method": "large = low local texture (Otsu on local SD, opened); "
                            "inter = darkest class of 3-class multi-Otsu; small = rest"}
    if np.ptp(g) < 1e-6:
        raise ValueError("electron image is constant; cannot segment")
    t_dark = float(filters.threshold_multiotsu(g, 3)[0])
    info["inter_threshold"] = t_dark

    tex = local_std(e, float(scfg["smooth_radius_um"]) / um_per_px)
    t_tex = float(filters.threshold_otsu(tex))
    info["texture_threshold"] = t_tex
    large = tex < t_tex
    r_open = max(1, int(round(float(scfg["large_open_radius_um"]) / um_per_px * 0.6)))
    large = morphology.opening(large, morphology.disk(r_open))
    lab = measure.label(large)
    min_area = float(scfg["min_region_area_um2"]) / um_per_px ** 2
    keep = [p.label for p in measure.regionprops(lab) if p.area >= min_area]
    large = ndi.binary_fill_holes(np.isin(lab, keep))
    min_frac = float(scfg.get("min_large_area_fraction", 0.08))
    info["smooth_area_fraction"] = float(large.mean())
    info["split_large_small"] = bool(large.mean() >= min_frac)

    if info["split_large_small"]:
        d = np.array([2 * np.sqrt(p.area / np.pi) for p in measure.regionprops(measure.label(large))]) * um_per_px
        info["n_large_regions"] = int(d.size)
        info["large_eq_diameter_median_um"] = float(np.median(d)) if d.size else float("nan")
        inter = (g < t_dark) & ~large
        regions = {"large": large, "small": ~large & ~inter, "inter": inter}
    else:
        inter = g < t_dark
        regions = {"particle": ~inter, "inter": inter}
        info["note"] = (f"smooth regions cover {large.mean() * 100:.1f}% (< {min_frac * 100:.0f}%): "
                        "no large/small split, only particle vs inter")
    info["area_fraction"] = {k: float(v.mean()) for k, v in regions.items()}
    return regions, info
