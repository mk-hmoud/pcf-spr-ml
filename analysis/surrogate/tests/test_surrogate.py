"""Tests for the surrogate data pipeline, metrics and baselines.

Pure synthetic / tiny fixtures -- no COMSOL, no real dataset, so these run in
milliseconds alongside a live data-generation job.
"""
import numpy as np
import pytest

from analysis.surrogate.dataset import (
    FEATURES, TARGETS, build_pointwise, confinement_loss_db_per_m,
    grouped_split,
)
from analysis.surrogate.metrics import (
    physics_report, r2_score, regression_report, resonance_wavelengths,
)
from analysis.surrogate.baseline import LinearLeastSquares, Standardizer
from analysis.surrogate._synthetic import synthetic_spectra as _raw_spectra


def test_confinement_loss_formula():
    # CL = 8.686 * 2pi/lambda_m * Im(neff); check one value at 1 um, Im=1e-3
    cl = confinement_loss_db_per_m(1e-3, 1.0)
    assert np.isclose(cl, 8.686 * 2 * np.pi / 1e-6 * 1e-3, rtol=1e-9)


def test_build_pointwise_parses_units_and_derives_cl():
    raw = _raw_spectra()
    pts = build_pointwise(raw, selected_only=True)
    # units stripped to floats
    assert pts["p_um"].dtype == float and pts["tau_nm"].dtype == float
    assert pts["p_um"].min() >= 1.8 and pts["tau_nm"].min() >= 30.0
    # only the selected branch survives (half the rows had is_selected_mode=False)
    assert len(pts) == raw["is_selected_mode"].sum()
    assert set(FEATURES + TARGETS).issubset(pts.columns)
    assert (pts["cl_db_per_m"] > 0).all()


def test_build_pointwise_na_cap():
    raw = _raw_spectra(n_na=4)
    pts = build_pointwise(raw, na_max=1.36)
    assert pts["na"].max() <= 1.36 + 1e-9


def test_grouped_split_is_disjoint_and_deterministic():
    pts = build_pointwise(_raw_spectra(n_geom=10))
    tr, va, te = grouped_split(pts, seed=42)
    gtr, gva, gte = (set(d["geometry_group"]) for d in (tr, va, te))
    assert gtr and gva and gte
    assert gtr.isdisjoint(gva) and gtr.isdisjoint(gte) and gva.isdisjoint(gte)
    # deterministic
    tr2, _, _ = grouped_split(pts, seed=42)
    assert set(tr2["geometry_group"]) == gtr
    # different seed -> (very likely) different partition
    tr3, _, _ = grouped_split(pts, seed=7)
    assert set(tr3["geometry_group"]) != gtr or len(gtr) == 0


def test_r2_perfect_and_mean():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert np.isclose(r2_score(y, y), 1.0)
    assert np.isclose(r2_score(y, np.full_like(y, y.mean())), 0.0)


def test_regression_report_shape():
    y = np.random.default_rng(0).normal(size=(50, len(TARGETS)))
    rep = regression_report(y, y, TARGETS)
    assert list(rep["target"]) == TARGETS
    assert np.allclose(rep["r2"], 1.0)


def test_resonance_interior_vs_edge_flag():
    raw = _raw_spectra(interior=True)
    pts = build_pointwise(raw)
    res = resonance_wavelengths(pts, "cl_db_per_m")
    assert not res["edge"].any()            # interior peaks -> none edge-pinned
    raw_e = _raw_spectra(interior=False)     # peak pushed toward/under window edge
    res_e = resonance_wavelengths(build_pointwise(raw_e), "cl_db_per_m")
    assert res_e["edge"].any()


def test_physics_report_recovers_known_sensitivity_when_pred_equals_true():
    pts = build_pointwise(_raw_spectra(interior=True))
    frame = pts[["geometry_group", "na", "lam_um"]].copy()
    frame["cl_true"] = pts["cl_db_per_m"].to_numpy()
    frame["cl_pred"] = pts["cl_db_per_m"].to_numpy()  # perfect prediction
    rep = physics_report(frame)
    assert rep["n_edge_excluded"] == 0
    assert rep["cl_r2"] == pytest.approx(1.0)
    assert rep["resonance_lam_mae_nm"] == pytest.approx(0.0, abs=1e-6)
    # synthetic red-shift slope was 2000 nm/RIU; perfect pred -> r2 ~ 1
    assert rep["sensitivity_r2"] == pytest.approx(1.0, abs=1e-6)


def test_linear_baseline_fits_linear_target_exactly():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))
    w = rng.normal(size=(5, 2))
    Y = X @ w + 0.5
    std = Standardizer().fit(X)
    pred = LinearLeastSquares().fit(std.transform(X), Y).predict(std.transform(X))
    assert np.allclose(pred, Y, atol=1e-8)
