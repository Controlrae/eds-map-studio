"""Generate the SYNTHETIC demo set in examples/synthetic (fixed seeds, no measured data).

    python examples/make_demo_data.py

Six small Level A samples: three where the carbon + fluorine domains are many and small ("fine") and
three where they are few and large ("clumped"). Both groups are given about the same total C/F domain area.
Each folder holds one map per element (Poisson counts, 0.5 um/px) and one electron-like image (0.25 um/px).
Nothing here models a real electrode; it only gives the program input whose main difference is known.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi

UM_PER_PX = 0.5                 # element maps; the electron image is twice as fine
SEM_SHAPE = (192, 256)          # 48 x 64 um
MAP_SHAPE = (96, 128)
# group: (number of C/F domains, domain radius in electron-image px)
GROUPS = {"fine": (72, 5), "clumped": (8, 15)}
N_PER_GROUP = 3
NOTE = "SYNTHETIC demo data made by examples/make_demo_data.py - not a measurement"


def place_discs(rng, shape, n, radius, taken, gap) -> np.ndarray:
    """Up to n random discs that keep `gap` px away from everything already in `taken` (updated in place)."""
    yy, xx = np.indices(shape)
    out = np.zeros(shape, bool)
    placed = tries = 0
    while placed < n and tries < 4000:
        tries += 1
        cy, cx = rng.uniform(0, shape[0]), rng.uniform(0, shape[1])
        d2 = (yy - cy) ** 2 + (xx - cx) ** 2
        if (taken & (d2 <= (radius + gap) ** 2)).any():
            continue
        disc = d2 <= radius ** 2
        out |= disc
        taken |= disc
        placed += 1
    return out


def make_sample(group: str, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_cbd, r_cbd = GROUPS[group]
    taken = np.zeros(SEM_SHAPE, bool)
    large = place_discs(rng, SEM_SHAPE, 5, 24, taken, 3)
    cbd = place_discs(rng, SEM_SHAPE, n_cbd, r_cbd, taken, 1)
    small = place_discs(rng, SEM_SHAPE, 260, 4, taken, 1)

    sem = np.full(SEM_SHAPE, 0.12)
    sem[cbd] = 0.30
    sem[small] = 0.85
    sem[large] = 0.58
    grain = ndi.gaussian_filter(rng.normal(size=SEM_SHAPE), 1.2)
    sem = ndi.gaussian_filter(sem, 0.8) + 0.10 * grain * ~large + rng.normal(0, 0.012, SEM_SHAPE)

    def expected(mask, on, off):
        """Mean count per map pixel: 2x2 binning of the mask, blurred by about one pixel."""
        frac = mask.reshape(MAP_SHAPE[0], 2, MAP_SHAPE[1], 2).mean(axis=(1, 3))
        return off + (on - off) * ndi.gaussian_filter(frac, 0.8)

    active = large | small
    maps = {"C": expected(cbd, 45, 6), "O": expected(active, 28, 3),
            "F": expected(cbd, 14, 2), "Ni": expected(active, 60, 4)}
    out = {el: np.clip(rng.poisson(lam), 0, 255).astype(np.uint8) for el, lam in maps.items()}
    out["electron"] = (np.clip(sem, 0, 1) * 255).astype(np.uint8)
    return out


def write_demo(root: Path) -> list[Path]:
    folders = []
    for g, group in enumerate(GROUPS):
        for i in range(N_PER_GROUP):
            d = Path(root) / f"syn_{group}_{i + 1}"
            d.mkdir(parents=True, exist_ok=True)
            data = make_sample(group, seed=100 * g + i)
            np.savetxt(d / "C.csv", data.pop("C"), fmt="%d", delimiter=",")     # one map as CSV
            for name, arr in data.items():
                tifffile.imwrite(d / f"{name}.tif", arr, description=NOTE, metadata=None)
            folders.append(d)
    return folders


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Write the synthetic demo samples")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "synthetic")
    made = write_demo(ap.parse_args().out)
    size = sum(f.stat().st_size for d in made for f in d.iterdir())
    print(f"{len(made)} synthetic samples, {size / 1000:.0f} kB")
