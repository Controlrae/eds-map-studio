"""IO, registration, segmentation and the full batch on synthetic Level A / Level B inputs."""
import zipfile

import numpy as np
import pytest
from PIL import Image, ImageDraw

from semeds import synthetic as S
from semeds.config import load_config
from semeds.io import classify_region, discover_samples, find_data_region, load_sample
from semeds.preprocess import register_electron, shift_image, to_grid
from semeds.segment import segment_electron

COLOURS = {"C": (1, 0, 0), "O": (1, 1, 0), "F": (0, 1, 0), "Ni": (0, 0, 1)}


def _report_image(data_rgb: np.ndarray, bar_px: int, title_h: int = 28) -> Image.Image:
    """White canvas with a title strip, the data block and a scale bar below, like an AZtec report image."""
    h, w = data_rgb.shape[:2]
    canvas = np.full((title_h + h + 30, w + 10, 3), 255, np.uint8)
    canvas[title_h:title_h + h, 5:5 + w] = data_rgb
    im = Image.fromarray(canvas)
    d = ImageDraw.Draw(im)
    d.text((w // 2, 8), "Title", fill=(0, 0, 0))
    y = title_h + h + 8
    d.line([(10, y), (10 + bar_px - 1, y)], fill=(0, 0, 0), width=1)
    d.line([(10, y - 4), (10, y)], fill=(0, 0, 0))
    d.line([(10 + bar_px - 1, y - 4), (10 + bar_px - 1, y)], fill=(0, 0, 0))
    return im


def _synthetic_sample():
    sem, truth = S.electrode_sem(shape=(240, 320))
    shape = (120, 160)
    particles = to_grid((truth["large"] | truth["small"]).astype(float), shape)
    rng = np.random.default_rng(0)
    blobs, _ = S.clustered(shape=shape, spacing_px=32, radius_px=5)
    maps = {"Ni": particles, "O": 0.8 * particles + 0.1, "C": 0.9 * blobs + 0.05,
            "F": 0.6 * blobs + 0.2 * rng.random(shape)}
    return sem, truth, {k: np.clip(v, 0, 1) for k, v in maps.items()}


@pytest.fixture
def level_b_folder(tmp_path):
    sem, truth, maps = _synthetic_sample()
    d = tmp_path / "sampleB"
    d.mkdir()
    g = (sem * 255).astype(np.uint8)
    _report_image(np.dstack([g] * 3), bar_px=80).save(d / "0_electron.png")
    for i, el in enumerate(["C", "O", "F", "Ni"]):
        v = np.round(maps[el] / maps[el].max() * 255).astype(np.uint8)
        rgb = np.dstack([v * c for c in COLOURS[el]]).astype(np.uint8)
        _report_image(rgb, bar_px=40).save(d / f"{i + 1}_{el}.png")
    spec = np.zeros((100, 300, 3), np.uint8)
    spec[..., 2] = 90
    spec[40:60, 50:250] = (255, 255, 0)
    Image.fromarray(spec).save(d / "9_spectrum.png")
    return d, maps, truth


def test_level_b_loader_recovers_geometry_and_intensity(level_b_folder):
    d, maps, _ = level_b_folder
    s = load_sample(d, load_config(overrides={"input": {"scalebar_um": 20.0}}))
    assert s.level == "B" and "NOT raw counts" in s.intensity_kind
    assert list(s.maps) == ["C", "O", "F", "Ni"]
    assert s.um_per_px == pytest.approx(20.0 / 40)
    assert s.electron_um_per_px == pytest.approx(20.0 / 80)
    assert s.electron.shape == (240, 320)
    for el in maps:
        assert s.maps[el].shape == (120, 160)
        assert np.allclose(s.maps[el], maps[el] / maps[el].max(), atol=1 / 255)   # 8-bit, scaled to own max
    assert s.meta["map_colours"]["O"] == (1, 1, 0)
    kinds = [f["kind"] for f in s.meta["files"]]
    assert kinds.count("map") == 4 and kinds.count("electron") == 1 and kinds.count("other") == 1


def test_level_b_docx_and_wrong_map_count(level_b_folder, tmp_path):
    d, maps, _ = level_b_folder
    files = sorted(p.name for p in d.iterdir())
    rels = "".join(f'<Relationship Id="r{i}" Type="image" Target="/media/{n}"/>' for i, n in enumerate(files))
    doc = "".join(f'<a:blip r:embed="r{i}"/>' for i in range(len(files)))
    path = tmp_path / "rep.docx"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("word/document.xml", f"<w:document>{doc}</w:document>")
        z.writestr("word/_rels/document.xml.rels", f"<Relationships>{rels}</Relationships>")
        for n in files:
            z.write(d / n, f"media/{n}")
    s = load_sample(path, load_config())
    assert s.name == "rep" and list(s.maps) == ["C", "O", "F", "Ni"] and s.um_per_px == pytest.approx(25 / 40)
    with pytest.raises(ValueError, match="map_order"):
        load_sample(path, load_config(overrides={"input": {"map_order": ["C", "O", "F"]}}))
    assert discover_samples(tmp_path) == [path, d]


def test_level_a_loader(tmp_path):
    import tifffile
    d = tmp_path / "sampleA"
    d.mkdir()
    counts = {"C": S.random_poisson((60, 80), 5, 1), "Ni": S.random_poisson((60, 80), 30, 2)}
    np.savetxt(d / "C K series.csv", counts["C"], delimiter=",", fmt="%d")
    tifffile.imwrite(d / "Ni La1_2.tif", counts["Ni"].astype(np.uint16))
    tifffile.imwrite(d / "Electron Image 1.tif", (np.random.default_rng(0).random((120, 160)) * 255).astype(np.uint8))
    with pytest.raises(ValueError, match="um_per_px"):
        load_sample(d, load_config())
    s = load_sample(d, load_config(overrides={"input": {"um_per_px": 0.4}}))
    assert s.level == "A" and "counts" in s.intensity_kind and set(s.maps) == {"C", "Ni"}
    assert np.array_equal(s.maps["C"], counts["C"]) and np.array_equal(s.maps["Ni"], counts["Ni"])
    assert s.um_per_px == 0.4 and s.electron_um_per_px == pytest.approx(0.2)


def test_colour_tiff_pictures_are_level_b_not_raw(level_b_folder, tmp_path):
    """AZtec 'image' exports saved as LZW colour TIFF must never be reported as Level A raw data."""
    d, maps, _ = level_b_folder
    t = tmp_path / "tiffs"
    t.mkdir()
    for src, dst in [("1_C.png", "1c.tiff"), ("2_O.png", "1o.tiff"), ("3_F.png", "1f.tiff"), ("4_Ni.png", "1ni.tiff")]:
        im = Image.open(d / src).convert("RGBA")
        if dst == "1ni.tiff":
            im = im.crop((0, 0, im.width - 6, im.height))       # drops the 5 px margin and one data column
        im.save(t / dst, compression="tiff_lzw")
    s = load_sample(t, load_config())                            # file order is c, f, ni, o - not map_order
    assert s.level == "B" and "NOT raw counts" in s.intensity_kind
    assert list(s.maps) == ["C", "F", "Ni", "O"] and "file name" in s.meta["element_assignment"]
    assert s.electron is None and {m.shape for m in s.maps.values()} == {(120, 159)}
    for el in maps:
        ref = (maps[el] / maps[el].max())[:, :159]
        assert np.allclose(s.maps[el], ref, atol=1 / 255), el    # each file went to the right element
    with pytest.raises(ValueError, match="no raw data"):
        load_sample(t, load_config(overrides={"input": {"level": "A"}}))


def test_classify_and_region():
    gray = np.dstack([np.random.default_rng(0).integers(0, 255, (50, 60)).astype(np.uint8)] * 3)
    assert classify_region(gray) == "electron"
    red = np.zeros((50, 60, 3), np.uint8); red[..., 0] = np.random.default_rng(1).integers(0, 255, (50, 60))
    assert classify_region(red) == "map"
    mixed = np.zeros((50, 60, 3), np.uint8); mixed[..., 2] = 90; mixed[10:30, 10:40] = (255, 255, 0)
    assert classify_region(mixed) == "other"
    assert find_data_region(np.full((40, 40, 3), 255, np.uint8)) is None


def test_registration_recovers_known_shift():
    sem, truth, maps = _synthetic_sample()
    cfg = load_config()
    _, info0 = register_electron(sem, maps, cfg)
    assert (info0["dy"], info0["dx"]) == (0, 0) and info0["r_zero"] > 0.5
    moved = shift_image(sem, 8, -6)                      # 4 px down, 3 px left on the map grid
    fixed, info = register_electron(moved, maps, cfg)
    assert info["applied"] and (info["dy"], info["dx"]) == (-4, 3)
    assert info["r_best"] == pytest.approx(info0["r_zero"], abs=0.03)
    assert np.corrcoef(fixed[10:-10, 10:-10].ravel(), to_grid(sem, fixed.shape)[10:-10, 10:-10].ravel())[0, 1] > 0.97


def test_segmentation_on_synthetic_electrode():
    sem, truth = S.electrode_sem()
    regions, info = segment_electron(sem, 0.25, load_config())
    assert info["split_large_small"] and set(regions) == {"large", "small", "inter"}
    total = sum(m.astype(int) for m in regions.values())
    assert (total == 1).all()                              # regions are a partition of the image
    iou = lambda a, b: (a & b).sum() / (a | b).sum()       # noqa: E731
    assert iou(regions["large"], truth["large"]) > 0.75
    assert info["n_large_regions"] == 5
    assert info["large_eq_diameter_median_um"] == pytest.approx(56 * 0.25, rel=0.2)
    assert (regions["inter"] & truth["inter"]).sum() / regions["inter"].sum() > 0.9   # inter is really gap


def test_segmentation_without_two_particle_sizes():
    """A texture-less image (pure noise) must not be split into large and small particles."""
    rng = np.random.default_rng(1)
    noise = np.clip(rng.normal(0.5, 0.15, (200, 200)), 0, 1)
    regions, info = segment_electron(noise, 0.25, load_config())
    assert not info["split_large_small"] and set(regions) == {"particle", "inter"}
    assert (regions["particle"] ^ regions["inter"]).all()


def test_full_batch_on_synthetic_level_b(level_b_folder, tmp_path):
    from semeds.report import run_batch
    d, maps, truth = level_b_folder
    cfg = load_config(overrides={"figure": {"dpi": 60}, "coloc": {"n_shuffle": 20},
                                 "acquisition": {"expected_elements": ["Ni", "Co", "O", "C", "F"]},
                                 "samples": {"sampleB": {"group": "g1", "wt_pct": {"Ni": 50, "O": 25, "C": 22, "F": 3}}}})
    out = run_batch([d], cfg, tmp_path / "out")
    assert not out["errors"]
    tidy = out["tidy"]
    main = tidy[tidy["preprocess_main"]]
    get = lambda metric, el, **kw: main[(main["metric"] == metric) & (main["element"] == el)  # noqa: E731
                                        & (main["region"] == kw.get("region", ""))]["value"].iloc[0]
    assert set(tidy["preprocess"]) == {"none", "gaussian", "bin"} and (tidy["group"] == "g1").all()
    assert get("pearson_r", "C-F") > 0.7                   # F was built on the same blobs as C
    assert abs(get("pearson_r", "F-Ni")) < 0.3
    n_blobs = S.clustered(shape=(120, 160), spacing_px=32, radius_px=5)[1]["n"]
    assert n_blobs == 20 and get("n_domains", "C") == n_blobs   # 4 x 5 lattice of the synthetic C map
    assert get("enrichment_vs_map_mean", "Ni", region="inter") < 0.5 < get("enrichment_vs_map_mean", "Ni", region="large")
    assert get("wt_pct_user_entered", "Ni") == 50
    res = out["results"][0]
    checks = {a["check"]: a for a in res.artifacts}
    assert checks["missing expected elements"]["value"] == "Co" and checks["input level"]["flag"]
    for f in ["report.html", "metrics_tidy.csv", "group_statistics.csv", "config_used.yaml", "summary_figures.pdf",
              "sampleB/fig_overview.png", "sampleB/3d_surfaces.html", "sampleB/3d_overlay.html",
              "sampleB/3d_stack.html", "sampleB/fig_segmentation.png", "sampleB/agglomerates_C.csv"]:
        assert (tmp_path / "out" / f).exists(), f
    html = (tmp_path / "out" / "report.html").read_text(encoding="utf-8")
    assert "Level B" in html and "hypothesis" in html and "그룹 간 통계 검정을 수행하지 않았습니다" in html
