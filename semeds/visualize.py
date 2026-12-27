"""Figures: static publication panels (matplotlib) and interactive pseudo-3D views (Plotly).

A top-view EDS map is two-dimensional. Every "3D" view here plots intensity (or electron-image
brightness) on the z axis; none of them is a reconstruction of real height or depth.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

MM = 1 / 25.4
OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"]
REGION_COLOURS = {"large": "#E69F00", "small": "#56B4E9", "inter": "#000000", "particle": "#E69F00"}
NOT_3D = "2D top-view map: z is signal intensity, not height or depth"


def set_style(cfg: dict) -> None:
    f = cfg["figure"]
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [f["font"], "Arial", "DejaVu Sans"],
        "font.size": f["font_pt"], "axes.labelsize": f["font_pt"], "axes.titlesize": f["font_pt"],
        "xtick.labelsize": f["font_pt"], "ytick.labelsize": f["font_pt"], "legend.fontsize": f["font_pt"] - 1,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.0,
        "savefig.dpi": f["dpi"], "figure.dpi": 100, "pdf.fonttype": 42, "svg.fonttype": "none",
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    })


def _size(cfg: dict, cols: str, aspect: float) -> tuple[float, float]:
    w = cfg["figure"]["double_col_mm" if cols == "double" else "single_col_mm"] * MM
    return w, w * aspect


def save(fig, path: Path, cfg: dict) -> Path:
    path = Path(path)
    fig.savefig(path, dpi=cfg["figure"]["dpi"], bbox_inches="tight")
    plt.close(fig)
    return path


def _nice_bar(width_um: float) -> float:
    target = width_um * 0.22
    for v in (1, 2, 5, 10, 20, 25, 50, 100, 200, 500):
        if v >= target * 0.6:
            return float(v)
    return float(round(target))


def add_scalebar(ax, shape: tuple[int, int], um_per_px: float) -> None:
    bar_um = _nice_bar(shape[1] * um_per_px)
    bar_px = bar_um / um_per_px
    x0, y0 = shape[1] * 0.05, shape[0] * 0.93
    ax.plot([x0, x0 + bar_px], [y0, y0], color="white", lw=2.2, solid_capstyle="butt", zorder=5)
    ax.plot([x0, x0 + bar_px], [y0, y0], color="black", lw=1.0, solid_capstyle="butt", zorder=6)
    ax.text(x0 + bar_px / 2, y0 - shape[0] * 0.025, f"{bar_um:g} µm", color="white", ha="center",
            va="bottom", fontsize=plt.rcParams["font.size"] - 1, zorder=6,
            bbox={"facecolor": "black", "alpha": 0.55, "pad": 1.0, "edgecolor": "none"})


def _imshow(ax, img, um, cmap, title, vmax=None):
    im = ax.imshow(img, cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    add_scalebar(ax, img.shape, um)
    return im


# ----------------------------------------------------------------------------- static figures
def fig_overview(maps: dict, sem, um: float, cfg: dict, unit: str):
    n = len(maps) + (sem is not None)
    ncol = min(n, 3)
    nrow = int(np.ceil(n / ncol))
    asp = next(iter(maps.values())).shape[0] / next(iter(maps.values())).shape[1]
    fig, axes = plt.subplots(nrow, ncol, figsize=_size(cfg, "double", asp * nrow / ncol * 1.12), squeeze=False)
    axs = list(axes.ravel())
    k = 0
    if sem is not None:
        _imshow(axs[0], sem, um, "gray", f"Electron image ({cfg['acquisition']['detector']})", vmax=1)
        k = 1
    for el, img in maps.items():
        im = _imshow(axs[k], img, um, cfg["figure"]["cmap"], el)
        cb = fig.colorbar(im, ax=axs[k], fraction=0.046, pad=0.02)
        cb.set_label(unit)
        cb.outline.set_linewidth(0.4)
        k += 1
    for a in axs[k:]:
        a.axis("off")
    fig.tight_layout(pad=0.4)
    return fig


def fig_segmentation(sem, regions: dict, um: float, cfg: dict):
    asp = sem.shape[0] / sem.shape[1]
    fig, axes = plt.subplots(1, 2, figsize=_size(cfg, "double", asp / 2 * 1.1))
    _imshow(axes[0], sem, um, "gray", "Electron image", vmax=1)
    rgb = np.dstack([sem] * 3) * 0.55
    from matplotlib.colors import to_rgb
    handles = []
    for name, mask in regions.items():
        c = np.array(to_rgb(REGION_COLOURS.get(name, "#CC79A7")))
        rgb[mask] = rgb[mask] * 0.45 + c * 0.55
        handles.append(plt.Line2D([], [], marker="s", ls="", color=c, label=f"{name} ({mask.mean() * 100:.0f}%)"))
    axes[1].imshow(np.clip(rgb, 0, 1), interpolation="nearest")
    axes[1].set_title("Segmentation")
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    for s in axes[1].spines.values():
        s.set_visible(False)
    add_scalebar(axes[1], sem.shape, um)
    axes[1].legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=len(handles))
    fig.tight_layout(pad=0.4)
    return fig


def fig_quadrat(curves: dict, cfg: dict):
    fig, axes = plt.subplots(1, 2, figsize=_size(cfg, "double", 0.38))
    for i, (el, df) in enumerate(curves.items()):
        if df.empty:
            continue
        c = OKABE_ITO[i % len(OKABE_ITO)]
        axes[0].plot(df["size_um"], df["cv"], "o-", color=c, ms=3, label=el)
        axes[0].plot(df["size_um"], df["cv_random"], ":", color=c, lw=0.8)
        axes[1].plot(df["size_um"], df["mixing_index"], "o-", color=c, ms=3, label=el)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Quadrat size (µm)")
    axes[0].set_ylabel("CV of quadrat means")
    axes[0].set_title("Solid: measured. Dotted: spatially random reference")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Quadrat size (µm)")
    axes[1].set_ylabel("Mixing index, 1 − CV(L)/CV(pixel)")
    axes[1].set_ylim(0, 1.02)
    axes[1].legend()
    fig.tight_layout(pad=0.5)
    return fig


def fig_acf(profiles: dict, um: float, level: float, cfg: dict):
    fig, ax = plt.subplots(figsize=_size(cfg, "single", 0.75))
    for i, (el, prof) in enumerate(profiles.items()):
        ax.plot(np.arange(len(prof)) * um, prof, "-", color=OKABE_ITO[i % len(OKABE_ITO)], label=el)
    ax.axhline(level, color="0.4", ls="--", lw=0.6)
    ax.text(ax.get_xlim()[1], level, " 1/e", va="center", ha="left", color="0.4")
    ax.axhline(0, color="0.7", lw=0.5)
    ax.set_xlabel("Lag distance (µm)")
    ax.set_ylabel("Radially averaged autocorrelation")
    ax.legend()
    fig.tight_layout(pad=0.5)
    return fig


def fig_histograms(maps: dict, cfg: dict, unit: str, thresholds: dict | None = None):
    fig, axes = plt.subplots(1, len(maps), figsize=_size(cfg, "double", 0.28), squeeze=False)
    for i, (el, img) in enumerate(maps.items()):
        ax = axes[0, i]
        ax.hist(img.ravel(), bins=64, color=OKABE_ITO[i % len(OKABE_ITO)], lw=0)
        if thresholds and el in thresholds:
            ax.axvline(thresholds[el], color="k", ls="--", lw=0.7)
        ax.set_title(el)
        ax.set_xlabel(unit)
        ax.set_yticks([])
    axes[0, 0].set_ylabel("Pixel count")
    fig.tight_layout(pad=0.5)
    return fig


def fig_agglomerates(maps: dict, thresholds: dict, tables: dict, um: float, cfg: dict):
    els = list(tables)
    asp = maps[els[0]].shape[0] / maps[els[0]].shape[1]
    fig, axes = plt.subplots(len(els), 2, figsize=_size(cfg, "double", asp * len(els) / 2 * 1.05), squeeze=False)
    for i, el in enumerate(els):
        _imshow(axes[i, 0], maps[el], um, cfg["figure"]["cmap"], f"{el}: domains above threshold (outlined)")
        axes[i, 0].contour(maps[el] > thresholds[el], [0.5], colors="white", linewidths=0.35)
        d = tables[el]["eq_diameter_um"].to_numpy()
        ax = axes[i, 1]
        if d.size:
            ax.hist(d, bins=np.geomspace(max(d.min(), 1e-3), d.max() * 1.01, 20) if d.max() > d.min() else 10,
                    color=OKABE_ITO[i], lw=0)
            ax.set_xscale("log")
        ax.set_xlabel("Equivalent diameter (µm)")
        ax.set_ylabel("Number of domains")
        ax.set_title(f"{el}: n = {d.size}")
    fig.tight_layout(pad=0.5)
    return fig


def fig_coloc(coloc: dict, cfg: dict):
    pairs = list(coloc)
    fig, axes = plt.subplots(1, 2, figsize=_size(cfg, "double", 0.36))
    x = np.arange(len(pairs))
    r = [coloc[p]["pearson_r"] for p in pairs]
    axes[0].bar(x - 0.2, r, 0.38, color=OKABE_ITO[0], label="measured")
    nm = [coloc[p].get("block_shuffle_r_mean", np.nan) for p in pairs]
    ns = [coloc[p].get("block_shuffle_r_sd", np.nan) for p in pairs]
    axes[0].bar(x + 0.2, nm, 0.38, yerr=ns, color="0.7", label="block-shuffled control (mean ± SD)",
                error_kw={"lw": 0.6})
    axes[0].axhline(0, color="k", lw=0.5)
    axes[0].set_xticks(x, pairs)
    axes[0].set_ylabel("Pearson r")
    axes[0].legend()
    w = 0.2
    axes[1].bar(x - 1.5 * w, [coloc[p]["manders_m1"] for p in pairs], w, color=OKABE_ITO[0], label="M1")
    axes[1].bar(x - 0.5 * w, [coloc[p].get("manders_m1_null_mean", np.nan) for p in pairs], w, color="0.75",
                label="M1 control")
    axes[1].bar(x + 0.5 * w, [coloc[p]["manders_m2"] for p in pairs], w, color=OKABE_ITO[1], label="M2")
    axes[1].bar(x + 1.5 * w, [coloc[p].get("manders_m2_null_mean", np.nan) for p in pairs], w, color="0.55",
                label="M2 control")
    axes[1].set_xticks(x, pairs)
    axes[1].set_ylabel("Manders coefficient")
    axes[1].set_ylim(0, 1)
    axes[1].legend(ncol=2)
    fig.tight_layout(pad=0.5)
    return fig


def fig_partition(part, cfg: dict):
    fig, ax = plt.subplots(figsize=_size(cfg, "single", 0.75))
    regions = list(dict.fromkeys(part["region"]))
    els = list(dict.fromkeys(part["element"]))
    w = 0.8 / len(regions)
    for j, reg in enumerate(regions):
        sub = part[part["region"] == reg].set_index("element").reindex(els)
        ax.bar(np.arange(len(els)) + (j - (len(regions) - 1) / 2) * w, sub["enrichment"], w,
               color=REGION_COLOURS.get(reg, OKABE_ITO[j]), edgecolor="k", lw=0.4, label=reg)
    ax.axhline(1, color="0.4", ls="--", lw=0.6)
    ax.set_xticks(np.arange(len(els)), els)
    ax.set_ylabel("Region mean / whole-map mean")
    ax.legend()
    fig.tight_layout(pad=0.5)
    return fig


def fig_smoothing(raw, variants: dict, um_by_variant: dict, element: str, cfg: dict, unit: str):
    names = list(variants)
    asp = raw.shape[0] / raw.shape[1]
    fig, axes = plt.subplots(2, len(names), figsize=_size(cfg, "double", (asp + 0.55) / len(names) * 1.1),
                             squeeze=False, gridspec_kw={"height_ratios": [asp, 0.5]})
    for i, name in enumerate(names):
        img = variants[name]
        _imshow(axes[0, i], img, um_by_variant[name], cfg["figure"]["cmap"], f"{element}: {name}")
        axes[1, i].hist(img.ravel(), bins=64, color=OKABE_ITO[i], lw=0)
        axes[1, i].set_xlabel(unit)
        axes[1, i].set_yticks([])
    fig.tight_layout(pad=0.5)
    return fig


def fig_compare_samples(table, metrics: list[tuple[str, str, str]], cfg: dict):
    """Bar panels of selected metrics per sample. metrics = [(metric, element, axis label), ...]."""
    n = len(metrics)
    ncol = min(n, 3)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=_size(cfg, "double", 0.3 * nrow), squeeze=False)
    for ax, (metric, el, label) in zip(axes.ravel(), metrics):
        sub = table[(table["metric"] == metric) & (table["element"] == el)]
        ax.bar(sub["sample"].astype(str), sub["value"].astype(float), color=OKABE_ITO[0], width=0.6)
        ax.set_ylabel(label)
        ax.set_xlabel("Sample")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.tight_layout(pad=0.5)
    return fig


# ----------------------------------------------------------------------------- interactive (Plotly)
def _axes(um: float, shape: tuple[int, int]):
    return np.arange(shape[1]) * um, np.arange(shape[0]) * um


def _scene(zlabel: str, zaspect: float = 0.25) -> dict:
    return {"xaxis_title": "x (µm)", "yaxis_title": "y (µm)", "zaxis_title": zlabel,
            "aspectmode": "manual", "aspectratio": {"x": 1.33, "y": 1.0, "z": zaspect},
            "yaxis": {"autorange": "reversed"}}


def plotly_surfaces(maps: dict, um: float, unit: str, title: str = "") -> go.Figure:
    """One intensity surface per element (x, y in um; z = intensity)."""
    els = list(maps)
    ncol = 2 if len(els) > 1 else 1
    nrow = int(np.ceil(len(els) / ncol))
    fig = make_subplots(rows=nrow, cols=ncol, specs=[[{"type": "surface"}] * ncol for _ in range(nrow)],
                        subplot_titles=els, horizontal_spacing=0.02, vertical_spacing=0.05)
    for i, el in enumerate(els):
        x, y = _axes(um, maps[el].shape)
        fig.add_trace(go.Surface(x=x, y=y, z=maps[el], colorscale="Cividis", showscale=(i == 0),
                                 colorbar={"title": unit, "len": 0.5}), row=i // ncol + 1, col=i % ncol + 1)
        fig.update_layout(**{f"scene{i + 1 if i else ''}": _scene(unit)})
    fig.update_layout(title=f"{title} - intensity surfaces<br><sup>{NOT_3D}</sup>", height=420 * nrow,
                      margin={"l": 0, "r": 0, "b": 0, "t": 70})
    return fig


def plotly_overlay(sem, maps: dict, um: float, unit: str, detector: str, title: str = "") -> go.Figure:
    """Elemental map draped as colour over the electron-image brightness surface, with an element selector."""
    x, y = _axes(um, sem.shape)
    fig = go.Figure()
    els = list(maps)
    for i, el in enumerate(els):
        fig.add_trace(go.Surface(x=x, y=y, z=sem, surfacecolor=maps[el], colorscale="Cividis", visible=(i == 0),
                                 colorbar={"title": f"{el} {unit}", "len": 0.6}, name=el))
    buttons = [{"label": el, "method": "update", "args": [{"visible": [j == i for j in range(len(els))]}]}
               for i, el in enumerate(els)]
    fig.update_layout(
        title=(f"{title} - element colour over {detector} image brightness<br><sup>z is electron-image "
               "brightness (a.u.), a visual cue for topography only - not measured height</sup>"),
        scene=_scene(f"{detector} brightness (a.u.)", 0.18), height=650, margin={"l": 0, "r": 0, "b": 0, "t": 80},
        updatemenus=[{"buttons": buttons, "x": 0.02, "y": 0.98, "xanchor": "left"}])
    return fig


def plotly_stack(maps: dict, um: float, unit: str, title: str = "", z_positions: list[float] | None = None,
                 z_label: str = "layer (element), not depth") -> go.Figure:
    """Flat layers, one per element, for side-by-side comparison.

    With `z_positions` in um (e.g. FIB-SEM serial sections or cross-section slices) the same function shows
    layers at their true depth; without it the layers are simply stacked by element.
    """
    fig = go.Figure()
    els = list(maps)
    zs = z_positions if z_positions is not None else list(range(len(els)))
    for i, el in enumerate(els):
        img = maps[el]
        x, y = _axes(um, img.shape)
        norm = img / img.max() if img.max() > 0 else img
        fig.add_trace(go.Surface(x=x, y=y, z=np.full(img.shape, float(zs[i])), surfacecolor=norm,
                                 colorscale="Cividis", cmin=0, cmax=1, showscale=(i == 0), opacity=0.92,
                                 colorbar={"title": "normalised<br>to layer max", "len": 0.6}, name=el,
                                 hovertemplate=f"{el}<br>x=%{{x:.1f}} um<br>y=%{{y:.1f}} um<extra></extra>"))
    scene = _scene(z_label, 0.9)
    if z_positions is None:
        scene["zaxis"] = {"tickvals": zs, "ticktext": els}
    sub = NOT_3D if z_positions is None else "layers placed at supplied z positions"
    fig.update_layout(title=f"{title} - stacked element layers<br><sup>{sub}</sup>", scene=scene, height=750,
                      margin={"l": 0, "r": 0, "b": 0, "t": 70})
    return fig


def write_html(fig: go.Figure, path: Path) -> Path:
    path = Path(path)
    fig.write_html(path, include_plotlyjs="directory", full_html=True)
    return path
