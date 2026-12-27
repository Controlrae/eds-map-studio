"""Configuration: defaults, YAML load/merge, dump for reproducibility."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "acquisition": {
        "kv": 15.0,                # accelerating voltage, kV (user supplied; not in the report files)
        "detector": "SE",          # "SE" or "BSE" - changes how the electron image is interpreted
        "sample_description": "",  # free text, e.g. "layered oxide / PVDF / carbon black, top view"
        "expected_elements": [],   # elements that should exist in the sample, e.g. [Ni, Co, Mn, O, C, F]
    },
    "input": {
        "level": "auto",           # auto | A | B
        "scalebar_um": 25.0,       # value printed next to the scale bar (not read automatically)
        "um_per_px": None,         # override for map pixel size; None = from scale bar (B) / required (A)
        "electron_um_per_px": None,
        "map_order": ["C", "O", "F", "Ni"],  # Level B: element of each map image, in document order
    },
    "preprocess": {
        "method": "gaussian",      # none | gaussian | bin
        "gaussian_sigma_px": 1.0,
        "bin_factor": 2,
        "sensitivity": True,       # also compute metrics for the other two methods
    },
    "registration": {
        "enabled": True,
        "reference": ["Ni", "O"],  # maps summed as reference for aligning the electron image
        "max_shift_px": 8,
        "min_gain": 0.02,          # apply a shift only if |r| improves by at least this much
    },
    "segmentation": {
        "sem_sigma_um": 0.4,           # Gaussian pre-smoothing of the electron image
        "large_open_radius_um": 3.5,   # particles surviving an opening of this radius = "large"
        "smooth_radius_um": 1.5,       # local-texture window used to find large (smooth) particles
        "min_region_area_um2": 20.0,
        "min_large_area_fraction": 0.08,  # report a large/small split only if smooth regions cover this much
    },
    "threshold": {"method": "otsu"},   # otsu | fixed ; fixed uses "value" (0-1 of map maximum)
    "quadrat": {"sizes_um": [2, 4, 8, 16, 32]},
    "autocorr": {"level": 0.36788},    # correlation length = first radius where ACF <= this (1/e)
    "agglomerate": {"elements": ["C", "F"], "min_area_px": 4, "connectivity": 2},
    "coloc": {
        "pairs": [["C", "F"], ["F", "Ni"], ["C", "Ni"]],
        "n_shuffle": 200,
        "block_px": 8,             # block size of the block-shuffle control
        "seed": 0,
    },
    "artifacts": {
        "overlap_pair": ["F", "Ni"],
        "overlap_r_warn": 0.3,
        "shadow_r_warn": 0.3,
        # densities / mean A, Z used only for the Kanaya-Okayama range estimate
        "materials": {
            "carbon (rho 2.0)": {"A": 12.01, "Z": 6.0, "rho": 2.0},
            "PVDF (rho 1.78)": {"A": 10.67, "Z": 5.33, "rho": 1.78},
            "LiNi0.6Co0.2Mn0.2O2 (rho 4.7)": {"A": 24.23, "Z": 11.55, "rho": 4.7},
        },
    },
    "stats": {"min_n_per_group": 3, "alpha": 0.05},
    "figure": {"dpi": 600, "font": "Arial", "font_pt": 8, "single_col_mm": 90, "double_col_mm": 190,
               "cmap": "cividis"},
    # per-sample information keyed by sample name (file stem or folder name)
    #   group: comparison group ; wt_pct: map sum spectrum table typed in by the user
    "samples": {},
}


def _merge(base: dict, new: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (new or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k not in ("samples", "materials"):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path, encoding="utf-8") as f:
            cfg = _merge(cfg, yaml.safe_load(f) or {})
    if overrides:
        cfg = _merge(cfg, overrides)
    det = str(cfg["acquisition"]["detector"]).upper()
    if det not in ("SE", "BSE"):
        raise ValueError(f"acquisition.detector must be SE or BSE, got {det!r}")
    cfg["acquisition"]["detector"] = det
    return cfg


def dump_config(cfg: dict, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)


def sample_info(cfg: dict, name: str) -> dict:
    info = cfg.get("samples", {}).get(name) or cfg.get("samples", {}).get(str(name)) or {}
    return {"group": str(info.get("group", name)), "wt_pct": info.get("wt_pct") or {},
            "wt_sigma": info.get("wt_sigma") or {}}
