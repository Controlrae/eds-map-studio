"""Input: Level A (raw per-element TIFF/CSV exports) and Level B (AZtec report docx / PNG images)."""
from __future__ import annotations

import io as _io
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

ELEMENTS = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br "
            "Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er "
            "Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi").split()
RAW_EXT = {".tif", ".tiff", ".csv", ".txt"}
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}


@dataclass
class SampleData:
    name: str
    level: str                      # "A" or "B"
    intensity_kind: str             # human-readable statement of what the numbers are
    um_per_px: float                # pixel size of the elemental maps
    maps: dict[str, np.ndarray]     # element -> 2D float array (B: 0-1 display intensity, A: as exported)
    electron: np.ndarray | None = None      # 2D float 0-1, native grid
    electron_um_per_px: float | None = None
    meta: dict = field(default_factory=dict)
    extras: dict = field(default_factory=dict)   # images kept only for the report (titles, spectrum)


# ----------------------------------------------------------------------------- Level B helpers
def composite_white(im: Image.Image) -> np.ndarray:
    """RGB uint8 array with transparency flattened onto white."""
    im = im.convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    return np.asarray(Image.alpha_composite(bg, im).convert("RGB"))


def _longest_run(mask: np.ndarray) -> tuple[int, int]:
    best, start = (0, 0), None
    for i, v in enumerate(list(mask) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start > best[1]:
                best = (start, i - start)
            start = None
    return best


def find_data_region(rgb: np.ndarray) -> tuple[int, int, int, int] | None:
    """Bounding box (r0, r1, c0, c1) of the image/map area, excluding the title and scale bar.

    The data area is the largest block of rows and columns that are mostly non-white.
    """
    nonwhite = rgb.min(axis=2) < 240
    r0, rl = _longest_run(nonwhite.mean(axis=1) > 0.5)
    c0, cl = _longest_run(nonwhite.mean(axis=0) > 0.5)
    if rl < 16 or cl < 16:
        return None
    return r0, r0 + rl, c0, c0 + cl


def find_scalebar_px(rgb: np.ndarray, below_row: int) -> int | None:
    """Length in px of the longest dark horizontal line below the data area (the scale bar)."""
    dark = rgb[below_row:].max(axis=2) < 110
    best = 0
    for row in dark:
        best = max(best, _longest_run(row)[1])
    return best if best >= 10 else None


def classify_region(region: np.ndarray) -> str:
    """'electron' (grayscale), 'map' (single hue on black) or 'other' (spectrum, logo...)."""
    reg = region.astype(int)
    spread = reg.max(axis=2) - reg.min(axis=2)
    if np.mean(spread <= 3) > 0.99:
        return "electron" if reg[..., 0].std() > 5 else "other"
    v = reg.max(axis=2)
    lit = v > 30
    if lit.sum() < 50:
        return "other"
    ratio = reg[lit] / v[lit][:, None]
    binary = np.all((ratio < 0.08) | (ratio > 0.92), axis=1)   # each channel either off or fully on
    if binary.mean() > 0.98 and np.ptp(np.round(ratio[binary]), axis=0).max() == 0:
        return "map"
    return "other"


def _docx_images(path: Path) -> list[tuple[str, Image.Image]]:
    """Images of a docx in document order."""
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        doc = z.read("word/document.xml").decode("utf-8", "replace")
        rels = z.read("word/_rels/document.xml.rels").decode("utf-8", "replace") \
            if "word/_rels/document.xml.rels" in names else ""
        target = {}
        for m in re.finditer(r"<Relationship\b[^>]*>", rels):
            tag = m.group(0)
            rid, tgt = re.search(r'Id="([^"]+)"', tag), re.search(r'Target="([^"]+)"', tag)
            if rid and tgt:
                target[rid.group(1)] = tgt.group(1)
        out, seen = [], set()
        for rid in re.findall(r'r:embed="([^"]+)"', doc):
            t = target.get(rid)
            if not t:
                continue
            cands = [t.lstrip("/"), "word/" + t.lstrip("/")]
            name = next((c for c in cands if c in names), None)
            if name and name not in seen:
                seen.add(name)
                out.append((name, Image.open(_io.BytesIO(z.read(name)))))
        if not out:   # fall back to every media file in name order
            for name in sorted(n for n in names if Path(n).suffix.lower() in IMG_EXT and "media" in n):
                out.append((name, Image.open(_io.BytesIO(z.read(name)))))
        return out


def _load_level_b(name: str, images: list[tuple[str, Image.Image]], cfg: dict, source: str) -> SampleData:
    icfg = cfg["input"]
    scalebar_um = float(icfg["scalebar_um"])
    maps_found, electron, extras, files = [], None, {"titles": {}, "other": []}, []
    for fname, im in images:
        rgb = composite_white(im)
        box = find_data_region(rgb)
        kind = classify_region(rgb[box[0]:box[1], box[2]:box[3]]) if box else "other"
        files.append({"file": fname, "size_px": [rgb.shape[1], rgb.shape[0]], "mode": im.mode,
                      "bit_depth": 8 if im.mode in ("RGB", "RGBA", "L", "P") else None, "kind": kind,
                      "data_region": list(box) if box else None})
        if kind == "other":
            if rgb.shape[0] * rgb.shape[1] > 20000 and rgb.std() > 10:
                extras["other"].append(rgb)
            continue
        r0, r1, c0, c1 = box
        bar = find_scalebar_px(rgb, r1)
        files[-1]["scalebar_px"] = bar
        if kind == "electron" and electron is None:
            electron = {"img": rgb[r0:r1, c0:c1, 0].astype(float) / 255.0, "bar": bar, "full": rgb}
        elif kind == "map":
            reg = rgb[r0:r1, c0:c1].astype(float)
            colour = tuple(int(x) for x in np.round(reg.reshape(-1, 3).max(axis=0) / 255.0))
            maps_found.append({"img": reg.max(axis=2) / 255.0, "bar": bar, "colour": colour, "full": rgb,
                               "title": rgb[:r0], "file": fname})
    order = list(icfg["map_order"])
    assignment = ("by document order using input.map_order (titles are burned into the images and are not "
                  "read automatically - check the title strips in the report)")
    by_name = [_element_from_stem_ci(Path(m["file"]).stem, order) for m in maps_found]
    if maps_found and all(by_name) and len(set(by_name)) == len(by_name):
        order = by_name
        assignment = "by file name (element symbol in each file name, case-insensitive)"
    if len(maps_found) != len(order):
        raise ValueError(f"{name}: found {len(maps_found)} elemental map images but input.map_order lists "
                         f"{len(order)} elements {order}. Edit input.map_order to match the document.")
    shapes = {m["img"].shape for m in maps_found}
    crop_note = None
    if len(shapes) != 1:
        hs, ws = [s[0] for s in shapes], [s[1] for s in shapes]
        if max(hs) - min(hs) > 2 or max(ws) - min(ws) > 2:
            raise ValueError(f"{name}: elemental maps have different sizes {shapes}")
        for m in maps_found:     # exports that differ by a pixel or two: keep the common top-left area
            m["img"] = m["img"][:min(hs), :min(ws)]
        crop_note = f"map sizes differed by <= 2 px ({sorted(shapes)}); cropped to {min(ws)} x {min(hs)} px"
    bars = {m["bar"] for m in maps_found}
    bar = maps_found[0]["bar"]
    if icfg.get("um_per_px"):
        um_px, src = float(icfg["um_per_px"]), "config override"
    elif bar and len(bars) == 1:
        um_px, src = scalebar_um / bar, f"scale bar {bar} px = {scalebar_um:g} um"
    else:
        raise ValueError(f"{name}: could not measure the scale bar; set input.um_per_px")
    maps = {el: m["img"] for el, m in zip(order, maps_found)}
    for el, m in zip(order, maps_found):
        extras["titles"][el] = m["title"]
    e_img = e_um = None
    if electron is not None:
        e_img = electron["img"]
        if icfg.get("electron_um_per_px"):
            e_um = float(icfg["electron_um_per_px"])
        elif electron["bar"]:
            e_um = scalebar_um / electron["bar"]
        else:   # assume the same field of view as the maps
            e_um = um_px * maps_found[0]["img"].shape[1] / e_img.shape[1]
        extras["electron_full"] = electron["full"]
    meta = {
        "source": source, "files": files, "um_per_px_source": src, "scalebar_px": bar,
        "um_per_px_range_pm1px": [scalebar_um / (bar + 1), scalebar_um / (bar - 1)] if bar else None,
        "map_colours": {el: m["colour"] for el, m in zip(order, maps_found)},
        "map_max_value": {el: float(m["img"].max()) for el, m in zip(order, maps_found)},
        "element_assignment": assignment + (f"; {crop_note}" if crop_note else ""),
    }
    return SampleData(name=name, level="B",
                      intensity_kind="display-scaled 8-bit intensity (0-1), NOT raw counts; "
                                     "each map appears to be scaled to its own maximum",
                      um_per_px=um_px, maps=maps, electron=e_img, electron_um_per_px=e_um,
                      meta=meta, extras=extras)


# ----------------------------------------------------------------------------- Level A
def _element_from_name(stem: str) -> str | None:
    tokens = [t for t in re.split(r"[^A-Za-z]+", stem) if t]
    for t in tokens:                 # e.g. "Ni La1_2" -> Ni ; "C K series" -> C
        if t in ELEMENTS:
            return t
    return None


TIFF_EXT = {".tif", ".tiff"}


def is_colour_image(path: Path) -> bool:
    """True for 8-bit colour pictures (RGB/RGBA/palette), e.g. AZtec 'image' exports saved as TIFF.

    Such a file is a rendered picture, not per-pixel data, whatever its extension.
    """
    if path.suffix.lower() in IMG_EXT:
        return True
    if path.suffix.lower() not in TIFF_EXT:
        return False
    try:
        with Image.open(path) as im:
            return im.mode in ("RGB", "RGBA", "P", "CMYK", "LA", "PA")
    except Exception:
        return False


def _read_raw(path: Path) -> np.ndarray:
    if path.suffix.lower() in TIFF_EXT:
        try:
            import tifffile
            arr = np.asarray(tifffile.imread(path))
        except Exception:        # e.g. LZW-compressed TIFF without the imagecodecs package
            with Image.open(path) as im:
                arr = np.asarray(im)
    else:
        text = path.read_text(encoding="utf-8", errors="replace")
        delim = "," if "," in text.splitlines()[0] else None
        arr = np.genfromtxt(_io.StringIO(text), delimiter=delim)
        arr = arr[~np.all(np.isnan(arr), axis=1)][:, ~np.all(np.isnan(arr), axis=0)]
    arr = np.squeeze(arr).astype(float)
    if arr.ndim == 3:                # colour TIFF: use the brightest channel
        arr = arr[..., :3].max(axis=2) if arr.shape[-1] in (3, 4) else arr.max(axis=0)
    if arr.ndim != 2:
        raise ValueError(f"{path.name}: expected a 2D map, got shape {arr.shape}")
    return np.nan_to_num(arr)


def _load_level_a(name: str, folder: Path, cfg: dict) -> SampleData:
    icfg = cfg["input"]
    if not icfg.get("um_per_px"):
        raise ValueError(f"{name}: Level A input needs input.um_per_px in the config "
                         "(pixel size is not read from the raw files)")
    maps, electron, files = {}, None, []
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() not in RAW_EXT:
            continue
        if is_colour_image(p):
            files.append({"file": p.name, "kind": "skipped (8-bit colour picture, not raw data)"})
            continue
        low = p.stem.lower()
        if any(k in low for k in ("electron", "sem", "bse", "se image", "image")) and electron is None \
                and _element_from_name(p.stem) is None:
            arr = _read_raw(p)
            rng = np.ptp(arr) or 1.0
            electron = (arr - arr.min()) / rng
            files.append({"file": p.name, "kind": "electron", "size_px": list(arr.shape[::-1])})
            continue
        el = _element_from_name(p.stem)
        if el is None:
            continue
        arr = _read_raw(p)
        maps[el] = arr
        files.append({"file": p.name, "kind": "map", "element": el, "size_px": list(arr.shape[::-1]),
                      "min": float(arr.min()), "max": float(arr.max()),
                      "integer_valued": bool(np.allclose(arr, np.round(arr)))})
    if not maps:
        raise ValueError(f"{name}: no per-element TIFF/CSV maps found in {folder}")
    shapes = {m.shape for m in maps.values()}
    if len(shapes) != 1:
        raise ValueError(f"{name}: elemental maps have different sizes {shapes}")
    um_px = float(icfg["um_per_px"])
    e_um = None
    if electron is not None:
        e_um = float(icfg["electron_um_per_px"]) if icfg.get("electron_um_per_px") \
            else um_px * next(iter(maps.values())).shape[1] / electron.shape[1]
    all_int = all(f.get("integer_valued") for f in files if f["kind"] == "map")
    kind = ("raw exported values (integer-valued: consistent with X-ray counts)" if all_int
            else "raw exported values (non-integer: quantitative map or processed counts)")
    return SampleData(name=name, level="A", intensity_kind=kind, um_per_px=um_px, maps=maps,
                      electron=electron, electron_um_per_px=e_um,
                      meta={"source": str(folder), "files": files, "um_per_px_source": "config"},
                      extras={"titles": {}, "other": []})


# ----------------------------------------------------------------------------- public API
def load_sample(path: str | Path, cfg: dict) -> SampleData:
    path = Path(path)
    level = str(cfg["input"].get("level", "auto")).upper()
    if path.is_file() and path.suffix.lower() == ".docx":
        if level == "A":
            raise ValueError("A .docx report is Level B input")
        return _load_level_b(path.stem, _docx_images(path), cfg, str(path))
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.is_file())
        pictures = [p for p in files if is_colour_image(p)]
        raw = [p for p in files if p.suffix.lower() in RAW_EXT and p not in pictures]
        if level == "A" and not raw:
            raise ValueError(f"{path.name}: input.level is A but the folder holds no raw data files "
                             f"({len(pictures)} file(s) are 8-bit colour pictures, i.e. Level B)")
        if level == "A" or (level == "AUTO" and raw):
            return _load_level_a(path.name, path, cfg)
        if pictures:
            return _load_level_b(path.name, [(p.name, Image.open(p)) for p in pictures], cfg, str(path))
    raise ValueError(f"Cannot interpret {path} as a sample (expected .docx, or a folder of TIFF/CSV or PNG)")


def discover_samples(root: str | Path) -> list[Path]:
    """A file -> itself. A folder -> its .docx files and data sub-folders, or itself if it holds data."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"input not found: {root}")
    if root.is_file():
        return [root]
    found = sorted(p for p in root.iterdir()
                   if p.is_file() and p.suffix.lower() == ".docx" and not p.name.startswith("~$"))
    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        try:
            exts = {q.suffix.lower() for q in sub.iterdir() if q.is_file()}
        except OSError:
            continue
        if exts & (RAW_EXT | IMG_EXT):
            found.append(sub)
    if not found:
        exts = {q.suffix.lower() for q in root.iterdir() if q.is_file()}
        if exts & (RAW_EXT | IMG_EXT):
            found = [root]
    return found


def _element_from_stem_ci(stem: str, order: list[str]) -> str | None:
    """Element named by a file stem, ignoring case and a leading sample number: '1ni' -> Ni, '3_C' -> C."""
    tail = re.sub(r"^[\d\s_\-.]+", "", stem).strip().lower()
    tokens = [t for t in re.split(r"[^a-z]+", tail) if t]
    if not tokens:
        return None
    for el in order:
        if tokens[0] == el.lower():
            return el
    return None
