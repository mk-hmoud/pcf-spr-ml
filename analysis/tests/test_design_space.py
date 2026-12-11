"""Tests for the design-space yield map (analysis/design_space.py)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis.design_space import (
    ANOM,
    GOOD,
    UNDET,
    WEAK,
    classify,
    classify_row,
    format_map,
    rate_by_bin,
    summarize_yield,
    with_params,
)
from analysis.scout_qc import AcceptanceCriteria

CRIT = AcceptanceCriteria()   # sens band [2004, 86805]


# --------------------------------------------------------------------------- #
# classify_row
# --------------------------------------------------------------------------- #
def test_classify_row_good():
    assert classify_row(True, 5000.0, 3, CRIT) == GOOD


def test_classify_row_weak_below_band():
    assert classify_row(True, 900.0, 3, CRIT) == WEAK


def test_classify_row_anom_when_not_monotonic():
    assert classify_row(False, 5000.0, 3, CRIT) == ANOM


def test_classify_row_undet_too_few_points():
    assert classify_row(True, 5000.0, 1, CRIT) == UNDET
    assert classify_row(np.nan, np.nan, 1, CRIT) == UNDET


def test_classify_row_undet_when_monotonic_but_no_sens():
    assert classify_row(True, np.nan, 2, CRIT) == UNDET


# --------------------------------------------------------------------------- #
# classify / summarize / with_params
# --------------------------------------------------------------------------- #
def _qc():
    return pd.DataFrame({
        "geometry_group": ["g0", "g1", "g2", "g3"],
        "n_usable_na":    [3, 3, 3, 1],
        "monotonic":      [True, True, False, np.nan],
        "sens_max_local_nm_per_riu": [5000.0, 900.0, 5000.0, np.nan],
    })


def test_classify_assigns_all_four_classes():
    out = classify(_qc(), CRIT)
    assert out["cls"].tolist() == [GOOD, WEAK, ANOM, UNDET]


def test_summarize_yield_excludes_undet_from_denominator():
    s = summarize_yield(classify(_qc(), CRIT))
    assert s["counts"] == {GOOD: 1, WEAK: 1, ANOM: 1, UNDET: 1}
    assert s["n_determinable"] == 3
    assert s["good_frac"] == pytest.approx(1 / 3)
    assert s["anom_frac"] == pytest.approx(1 / 3)


def test_with_params_joins_geometry_axes():
    geoms = [{"geometry_group": g, "p": p, "dr": 0.6, "tau": 40.0}
             for g, p in zip(["g0", "g1", "g2", "g3"], [2.5, 2.3, 1.9, 2.1])]
    m = with_params(_qc(), geoms, CRIT)
    assert set(["p", "dr", "tau", "cls"]).issubset(m.columns)
    assert m.loc[m.geometry_group == "g2", "p"].iloc[0] == pytest.approx(1.9)


# --------------------------------------------------------------------------- #
# rate_by_bin + format
# --------------------------------------------------------------------------- #
def test_rate_by_bin_counts_good_and_anom():
    geoms = [{"geometry_group": g, "p": p, "dr": 0.6, "tau": 40.0}
             for g, p in zip(["g0", "g1", "g2", "g3"], [2.5, 2.3, 1.9, 2.1])]
    m = with_params(_qc(), geoms, CRIT)
    tbl = rate_by_bin(m, "p", [1.8, 2.0, 2.2, 2.4, 2.6])
    # g2 (p=1.9, ANOM) is the only geom in [1.8,2.0) -> 100% anomaly there.
    lo_bin = tbl[tbl["p_bin"] == "[1.8,2)"].iloc[0]
    assert lo_bin["n_det"] == 1 and lo_bin["anom_pct"] == pytest.approx(100.0)


def test_format_map_runs_and_reports_yield():
    geoms = [{"geometry_group": g, "p": p, "dr": 0.6, "tau": 40.0}
             for g, p in zip(["g0", "g1", "g2", "g3"], [2.5, 2.3, 1.9, 2.1])]
    m = with_params(_qc(), geoms, CRIT)
    txt = format_map(m, boxes=[("p>=2.2", m["p"] >= 2.2)])
    assert "DESIGN-SPACE MAP" in txt and "p>=2.2" in txt
