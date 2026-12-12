"""Tests for the scout dataset-health monitor (analysis/scout_health.py)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.scout_health import (
    SENSING_NA_MAX,
    classify_geometry,
    geometry_table,
    load_results,
    parse_geom,
    report,
    sensitivity,
)

_COLS = ["geometry_group", "na", "status", "resonance_lam", "cl_db_per_m",
         "is_core_trustworthy"]
_NA = [1.33, 1.3475, 1.365, 1.3825, 1.40]


def _geom(name, lams, status=None, cl=None, trusted=True):
    """Build one geometry's 5-n_a results frame, with p/dr/tau parsed in."""
    status = status or ["resolved"] * len(_NA)
    cl = cl if cl is not None else [1e4] * len(_NA)
    rows = []
    for na, lam, st, c in zip(_NA, lams, status, cl):
        rows.append((name, na, st, lam, c, trusted))
    df = pd.DataFrame(rows, columns=_COLS)
    geo = df["geometry_group"].map(parse_geom).apply(pd.Series)
    return pd.concat([df, geo], axis=1)


def test_parse_geom():
    g = parse_geom("g042_p2.329_dr0.418_tau55.8")
    assert g == {"idx": 42, "p": 2.329, "dr": 0.418, "tau": 55.8}
    assert np.isnan(parse_geom("garbage")["p"])


def test_sensitivity_sign_and_slope():
    na = np.array([1.33, 1.35, 1.37])
    assert sensitivity(na, np.array([1.40, 1.42, 1.44])) > 0      # red-shift
    assert sensitivity(na, np.array([1.44, 1.42, 1.40])) < 0      # blue-shift
    assert np.isnan(sensitivity(np.array([1.33]), np.array([1.4])))  # too few


def test_good_is_monotone_sensing_band_even_when_high_na_collapses():
    # sensing band red-shifts cleanly; n_a=1.40 drops back AND its loss collapses
    # -> still GOOD (the collapse must not count against the verdict).
    g = _geom("g000_p2.5_dr0.6_tau50",
              lams=[1.40, 1.41, 1.42, 1.44, 1.39],
              cl=[1e4, 1e4, 1e4, 1e4, 5e2])            # collapse at the top
    v = classify_geometry(g)
    assert v["label"] == "GOOD"
    assert v["high_na_collapsed"] is True
    assert v["high_na_cl_ratio"] < 0.3
    assert v["sensitivity_um_per_riu"] > 0


def test_anom_when_sensing_band_blue_shifts():
    g = _geom("g001_p1.9_dr0.6_tau50", lams=[1.50, 1.48, 1.46, 1.44, 1.42])
    v = classify_geometry(g)
    assert v["label"] == "ANOM"
    assert v["sensitivity_um_per_riu"] < 0


def test_partial_when_a_sensing_na_is_unresolved():
    g = _geom("g002_p2.3_dr0.6_tau50",
              lams=[1.40, 1.41, np.nan, 1.44, 1.39],
              status=["resolved", "resolved", "out_of_range",
                      "resolved", "weak_resonance"])
    assert classify_geometry(g)["label"] == "PARTIAL"


def test_dead_when_no_sensing_na_resolves():
    g = _geom("g003_p2.3_dr0.6_tau50",
              lams=[np.nan] * 5,
              status=["non_sensing", "out_of_range", "non_core",
                      "non_sensing", "weak_resonance"])
    assert classify_geometry(g)["label"] == "DEAD"


def _write(ckpt_dir, g):
    g[_COLS].to_csv(ckpt_dir / (g["geometry_group"].iloc[0] + ".results.csv"),
                    index=False)


def test_geometry_table_and_report_end_to_end(tmp_path):
    ck = tmp_path / "shard00" / "checkpoints"
    ck.mkdir(parents=True)
    _write(ck, _geom("g000_p2.5_dr0.6_tau50", [1.40, 1.41, 1.42, 1.44, 1.39],
                     cl=[1e4, 1e4, 1e4, 1e4, 5e2]))     # GOOD + collapse
    _write(ck, _geom("g001_p1.9_dr0.6_tau50", [1.50, 1.48, 1.46, 1.44, 1.42]))  # ANOM
    tbl = geometry_table(load_results(str(tmp_path)))
    assert set(tbl["label"]) == {"GOOD", "ANOM"}
    txt = report(str(tmp_path), n_target=1024)
    assert "DATASET HEALTH" in txt
    assert f"sensing band n_a<={SENSING_NA_MAX}" in txt
    assert "high-n_a collapse" in txt


def test_load_results_empty_dir(tmp_path):
    assert len(load_results(str(tmp_path))) == 0
    assert "no checkpoints yet" in report(str(tmp_path))
