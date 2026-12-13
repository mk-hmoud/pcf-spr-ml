"""Tests for the direct resonance / sensitivity surrogate."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis.surrogate.resonance import (
    GBMResonance,
    RES_FEATURES,
    RES_TARGETS,
    build_resonance_labels,
    evaluate_resonance,
    sensitivity_per_geom,
)

_RCOLS = ["geometry_group", "na", "status", "resonance_lam", "cl_db_per_m"]
_NA = [1.33, 1.3475, 1.365, 1.3825, 1.40]


def _results(name, lams, status=None):
    status = status or ["resolved"] * len(_NA)
    return pd.DataFrame(
        [(name, na, st, lam, 1e4) for na, lam, st in zip(_NA, lams, status)],
        columns=_RCOLS)


def _write(ck, df):
    df.to_csv(ck / (df["geometry_group"].iloc[0] + ".results.csv"), index=False)


def test_build_labels_parses_geometry_and_drops_collapse_na(tmp_path):
    ck = tmp_path / "shard00" / "checkpoints"
    ck.mkdir(parents=True)
    _write(ck, _results("g000_p2.500_dr0.600_tau50.0", [1.40, 1.41, 1.42, 1.44, 1.39]))
    lab = build_resonance_labels([str(tmp_path)])
    # n_a=1.40 (collapse) dropped -> 4 sensing rows
    assert len(lab) == 4
    assert set(RES_FEATURES + RES_TARGETS).issubset(lab.columns)
    row = lab.iloc[0]
    assert row["p_um"] == 2.5 and row["dr"] == 0.6 and row["tau_nm"] == 50.0
    assert 1.40 not in set(lab["na"])


def test_build_labels_keeps_only_resolved(tmp_path):
    ck = tmp_path / "shard00" / "checkpoints"
    ck.mkdir(parents=True)
    _write(ck, _results("g001_p2.0_dr0.5_tau40.0", [1.4, 1.41, np.nan, 1.44, 1.39],
                        status=["resolved", "resolved", "out_of_range",
                                "resolved", "weak_resonance"]))
    lab = build_resonance_labels([str(tmp_path)])
    assert len(lab) == 3                       # the two non-resolved dropped
    assert (lab["na"] <= 1.3825 + 1e-9).all()


def test_sensitivity_per_geom_slope():
    df = pd.DataFrame({
        "geometry_group": ["g"] * 4,
        "na": [1.33, 1.3475, 1.365, 1.3825],
        "resonance_lam_um": [1.40, 1.41, 1.42, 1.43],   # +0.03 um over 0.0525 RIU
    })
    s = sensitivity_per_geom(df)
    assert len(s) == 1
    # slope ~ 0.03um/0.0525 RIU = 571 nm/RIU
    assert 560 < s["sensitivity_nm_per_riu"].iloc[0] < 580


def test_sensitivity_needs_min_na():
    df = pd.DataFrame({"geometry_group": ["g", "g"], "na": [1.33, 1.34],
                       "resonance_lam_um": [1.4, 1.41]})
    assert len(sensitivity_per_geom(df, min_na=3)) == 0


def _synthetic_labels(n_geom=30, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for gi in range(n_geom):
        p = rng.uniform(2.0, 2.6); dr = rng.uniform(0.4, 0.75); tau = rng.uniform(30, 60)
        # resonance is a smooth function of geometry + na (so a model can learn it)
        base = 1.2 + 0.25 * (p - 2.0) + 0.3 * dr
        slope = 1.5 + 2.0 * dr                       # um/RIU, geometry-dependent
        for na in [1.33, 1.3475, 1.365, 1.3825]:
            lam = base + slope * (na - 1.33) + rng.normal(0, 0.002)
            rows.append((f"g{gi:03d}_p{p:.3f}_dr{dr:.3f}_tau{tau:.1f}",
                         p, dr, tau, na, lam, 1e4))
    return pd.DataFrame(rows, columns=["geometry_group"] + RES_FEATURES + RES_TARGETS)


def test_gbm_fit_predict_shape():
    lab = _synthetic_labels()
    m = GBMResonance(n_estimators=50, seed=0).fit(lab)
    pred = m.predict(lab[RES_FEATURES].to_numpy())
    assert pred.shape == (len(lab), len(RES_TARGETS))


def test_evaluate_resonance_recovers_learnable_sensitivity():
    # On synthetic data where the resonance IS a smooth function of geometry,
    # the grouped-CV sensitivity R2 must be clearly positive.
    lab = _synthetic_labels(n_geom=40, seed=1)
    df, summary = evaluate_resonance(lab, lambda: GBMResonance(n_estimators=100),
                                     k=4, seed=0)
    assert len(df) == 4
    assert summary["sensitivity_r2"][0] > 0.3
    assert summary["resonance_lam_mae_nm"][0] < 60


def test_resonance_mlp_runs_if_torch():
    torch = pytest.importorskip("torch")
    from analysis.surrogate.resonance import ResonanceMLP
    lab = _synthetic_labels(n_geom=24, seed=2)
    geoms = sorted(lab["geometry_group"].unique())
    tr = lab[lab["geometry_group"].isin(geoms[:18])]
    va = lab[lab["geometry_group"].isin(geoms[18:])]
    m = ResonanceMLP(epochs=50, device="cpu", seed=0).fit(tr, va)
    pred = m.predict(va[RES_FEATURES].to_numpy())
    assert pred.shape == (len(va), len(RES_TARGETS))
    assert np.isfinite(pred).all()
