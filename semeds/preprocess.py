"""Preprocessing: noise handling (binning / Gaussian), registration of the electron image to the map grid."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.transform import resize

METHODS = ("none", "gaussian", "bin")


def bin_image(img: np.ndarray, factor: int, reducer: str = "mean") -> np.ndarray:
    """Block-reduce by an integer factor (edges that do not fill a block are cropped)."""
    factor = int(factor)
    if factor <= 1:
        return img.copy()
    h, w = (img.shape[0] // factor) * factor, (img.shape[1] // factor) * factor
    blocks = img[:h, :w].reshape(h // factor, factor, w // factor, factor)
    return blocks.sum(axis=(1, 3)) if reducer == "sum" else blocks.mean(axis=(1, 3))


def smooth(img: np.ndarray, um_per_px: float, method: str, sigma_px: float = 1.0, bin_factor: int = 2
           ) -> tuple[np.ndarray, float, str]:
    """Return (image, new um/px, description of the kernel)."""
    method = method.lower()
    if method == "none":
        return img.astype(float), um_per_px, "none"
    if method == "gaussian":
        out = ndi.gaussian_filter(img.astype(float), sigma_px, mode="nearest")
        return out, um_per_px, f"Gaussian sigma={sigma_px:g} px ({sigma_px * um_per_px:.2f} um)"
    if method == "bin":
        return (bin_image(img.astype(float), bin_factor), um_per_px * bin_factor,
                f"{bin_factor}x{bin_factor} binning (mean) -> {um_per_px * bin_factor:.2f} um/px")
    raise ValueError(f"unknown preprocess method {method!r}; use one of {METHODS}")


def variant_params(cfg: dict) -> dict[str, dict]:
    p = cfg["preprocess"]
    return {"none": {"method": "none"},
            "gaussian": {"method": "gaussian", "sigma_px": float(p["gaussian_sigma_px"])},
            "bin": {"method": "bin", "bin_factor": int(p["bin_factor"])}}


def to_grid(img: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Area-averaging resample of an image onto another grid covering the same field of view."""
    if img.shape == tuple(shape):
        return img.astype(float)
    return resize(img.astype(float), shape, order=1, anti_aliasing=True, mode="reflect")


def mask_to_grid(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return to_grid(mask.astype(float), shape) >= 0.5


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else 0.0


def shift_image(img: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Integer shift with edge replication (content moves down/right for positive dy/dx)."""
    return ndi.shift(img, (dy, dx), order=0, mode="nearest")


def register_electron(electron: np.ndarray, maps: dict[str, np.ndarray], cfg: dict) -> tuple[np.ndarray, dict]:
    """Put the electron image on the map grid and test small integer shifts against a reference map.

    The electron image and the X-ray maps are different signals, so alignment is judged by the
    absolute Pearson correlation with the summed reference maps (default Ni + O).
    """
    shape = next(iter(maps.values())).shape
    sem = to_grid(electron, shape)
    rcfg = cfg["registration"]
    info = {"dy": 0, "dx": 0, "applied": False, "reference": None, "r_zero": None, "r_best": None}
    refs = [e for e in rcfg["reference"] if e in maps]
    if not rcfg["enabled"] or not refs:
        info["note"] = "registration skipped (disabled or no reference map)"
        return sem, info
    ref = sum(maps[e] / (maps[e].max() or 1.0) for e in refs)
    r0 = _pearson(sem, ref)
    best = (r0, 0, 0)
    m = int(rcfg["max_shift_px"])
    for dy in range(-m, m + 1):
        for dx in range(-m, m + 1):
            a = sem[max(0, -dy):sem.shape[0] - max(0, dy), max(0, -dx):sem.shape[1] - max(0, dx)]
            b = ref[max(0, dy):ref.shape[0] - max(0, -dy), max(0, dx):ref.shape[1] - max(0, -dx)]
            r = _pearson(a, b)
            if abs(r) > abs(best[0]):
                best = (r, dy, dx)
    info.update(reference="+".join(refs), r_zero=r0, r_best=best[0], dy=best[1], dx=best[2])
    if (best[1], best[2]) != (0, 0) and abs(best[0]) - abs(r0) >= float(rcfg["min_gain"]):
        sem = shift_image(sem, best[1], best[2])
        info["applied"] = True
    else:
        info["dy"], info["dx"] = 0, 0
    return sem, info
