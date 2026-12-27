"""Synthetic maps with known ground truth, used to validate every metric before it touches real data."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def uniform(shape=(128, 160), value=0.5) -> np.ndarray:
    return np.full(shape, float(value))


def random_poisson(shape=(128, 160), lam=20.0, seed=0) -> np.ndarray:
    """Spatially uncorrelated Poisson counts: no structure at any scale above one pixel."""
    return np.random.default_rng(seed).poisson(lam, shape).astype(float)


def gradient(shape=(128, 160), lo=0.1, hi=1.0) -> np.ndarray:
    """Linear left-to-right ramp: heterogeneity at the scale of the whole field."""
    return np.tile(np.linspace(lo, hi, shape[1]), (shape[0], 1))


def correlated(shape=(256, 256), sigma_px=4.0, seed=0) -> np.ndarray:
    """Gaussian-filtered white noise. Its ACF is exp(-r^2 / (4 sigma^2)), so the 1/e length is 2*sigma."""
    noise = np.random.default_rng(seed).normal(size=shape)
    out = ndi.gaussian_filter(noise, sigma_px, mode="wrap")
    return out - out.min()


def clustered(shape=(200, 240), spacing_px=40, radius_px=6, background=0.0, level=1.0
              ) -> tuple[np.ndarray, dict]:
    """Discs on a square grid. Returns the map and the ground truth (count, diameter, spacing, area fraction)."""
    img = np.full(shape, float(background))
    yy, xx = np.indices(shape)
    centres = [(y, x) for y in range(spacing_px // 2, shape[0] - radius_px, spacing_px)
               for x in range(spacing_px // 2, shape[1] - radius_px, spacing_px)]
    mask = np.zeros(shape, bool)
    for cy, cx in centres:
        mask |= (yy - cy) ** 2 + (xx - cx) ** 2 <= radius_px ** 2
    img[mask] = level
    truth = {"n": len(centres), "diameter_px": 2.0 * np.sqrt(mask.sum() / len(centres) / np.pi),
             "nominal_diameter_px": 2 * radius_px, "nnd_px": float(spacing_px),
             "area_fraction": float(mask.mean()), "mask": mask}
    return img, truth


def electrode_sem(shape=(240, 320), seed=0) -> tuple[np.ndarray, dict]:
    """Toy SE-like image: a few large smooth discs, many small bright discs, dark gaps.

    Returns the image (0-1) and boolean ground-truth masks for 'large', 'small' and 'inter'.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.indices(shape)
    large = np.zeros(shape, bool)
    for cy, cx in [(60, 70), (60, 230), (170, 150), (190, 280), (180, 40)]:
        large |= (yy - cy) ** 2 + (xx - cx) ** 2 <= 28 ** 2
    small = np.zeros(shape, bool)
    for cy in range(8, shape[0], 16):
        for cx in range(8, shape[1], 16):
            small |= (yy - cy) ** 2 + (xx - cx) ** 2 <= 5 ** 2
    small &= ~ndi.binary_dilation(large, iterations=4)
    img = np.full(shape, 0.12)
    img[small] = 0.85
    img[large] = 0.55
    img = ndi.gaussian_filter(img, 0.8) + rng.normal(0, 0.02, shape)
    return np.clip(img, 0, 1), {"large": large, "small": small, "inter": ~(large | small)}
