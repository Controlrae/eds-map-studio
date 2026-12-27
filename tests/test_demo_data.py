"""The committed synthetic demo set loads as Level A, and the known difference between its groups is recovered."""
import sys
from pathlib import Path

import numpy as np
import pytest

from semeds.config import load_config
from semeds.io import discover_samples, load_sample
from semeds.report import analyze_inputs

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))
import make_demo_data as demo  # noqa: E402


def test_demo_generator_writes_loadable_level_a_samples(tmp_path):
    folders = demo.write_demo(tmp_path)
    assert len(folders) == 6 and discover_samples(tmp_path) == sorted(folders)
    s = load_sample(folders[0], load_config(EXAMPLES / "demo_config.yaml"))
    assert s.level == "A" and set(s.maps) == {"C", "O", "F", "Ni"} and "counts" in s.intensity_kind
    assert s.maps["C"].shape == demo.MAP_SHAPE and s.electron.shape == demo.SEM_SHAPE
    assert s.electron_um_per_px == pytest.approx(demo.UM_PER_PX / 2)
    assert np.array_equal(s.maps["Ni"], demo.make_sample("fine", seed=0)["Ni"])      # fixed seed, same map


def test_committed_demo_set_recovers_the_built_in_domain_size():
    cfg = load_config(EXAMPLES / "demo_config.yaml", {"coloc": {"n_shuffle": 0}, "preprocess": {"sensitivity": False}})
    results, errors, _ = analyze_inputs([EXAMPLES / "synthetic"], cfg, log=lambda *_: None)
    assert not errors and len(results) == 6
    for r in results:
        n, radius = demo.GROUPS[r.group]
        built_in = 2 * radius * demo.UM_PER_PX / 2                    # radius is given in electron-image px
        agg = r.main.agg_summary["C"]
        assert agg["eq_diameter_median_um"] == pytest.approx(built_in, rel=0.25)
        assert agg["n_domains"] <= n                                  # discs that touch are counted as one domain
        assert r.main.coloc["C-F"]["pearson_r"] > 0.9 and r.main.coloc["C-Ni"]["pearson_r"] < 0
