"""Tests for the grouped-CV harness and hyperparameter search."""
from __future__ import annotations

import numpy as np

from analysis.surrogate.baseline import KNNRegressor
from analysis.surrogate.cv import (
    FOLD_METRICS, _BaselineAdapter, cross_validate, grouped_kfold,
    search_hyperparams,
)
from analysis.surrogate.dataset import build_pointwise
from analysis.surrogate._synthetic import synthetic_spectra

import pytest


def _pts():
    return build_pointwise(synthetic_spectra())


def test_grouped_kfold_is_a_disjoint_cover():
    groups = [f"g{i:02d}" for i in range(8)]
    folds = grouped_kfold(groups, k=4, seed=1)
    assert len(folds) == 4
    union = set().union(*folds)
    assert union == set(groups)                        # covers everything
    assert sum(len(f) for f in folds) == len(groups)   # disjoint (no overlap)


def test_grouped_kfold_rejects_too_many_folds():
    with pytest.raises(ValueError):
        grouped_kfold(["a", "b"], k=5)


def test_cross_validate_reports_spectrum_metrics_only():
    pts = _pts()
    df, summary = cross_validate(lambda: _BaselineAdapter(KNNRegressor(k=4)),
                                 pts, k=4, seed=0)
    assert len(df) == 4
    assert set(summary) == set(FOLD_METRICS)
    # the invalid derive-from-spectrum metrics must NOT be reported here
    assert "sensitivity_r2" not in summary
    # neff_real should be comfortably learnable on the smooth synthetic data
    assert summary["neff_real_r2"][0] > 0.5


def test_cross_validate_folds_use_disjoint_test_geometries():
    pts = _pts()
    seen = []
    cross_validate(lambda: _BaselineAdapter(KNNRegressor(k=4)), pts, k=4, seed=0,
                   on_fold=lambda i, m, rec: seen.append(rec["n_test_geom"]))
    assert sum(seen) == pts["geometry_group"].nunique()


def test_search_hyperparams_picks_a_config():
    pts = _pts()
    grid = [{"k": 2}, {"k": 6}]
    best, table = search_hyperparams(
        lambda cfg: (lambda: _BaselineAdapter(KNNRegressor(**cfg))),
        pts, grid, select_metric="neff_real_r2", k=3, seed=0)
    assert set(best) == {"k"} and best["k"] in (2, 6)
    assert isinstance(best["k"], int)                  # not floated by pandas
    assert len(table) == 2
    assert f"cv_neff_real_r2" in table.columns
