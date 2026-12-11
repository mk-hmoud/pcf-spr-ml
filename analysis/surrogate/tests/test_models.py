"""Smoke/learning tests for the XGBoost and neural surrogates.

They train on tiny synthetic data (CPU) and assert the model actually learns a
smooth target on held-out geometries. Skipped if the optional ML deps are absent.
"""
import numpy as np
import pytest

from analysis.surrogate.dataset import FEATURES, TARGETS, build_pointwise, grouped_split
from analysis.surrogate.evaluate import score
from analysis.surrogate._synthetic import synthetic_spectra


def _splits(n_geom=14, seed=0):
    pts = build_pointwise(synthetic_spectra(n_geom=n_geom, n_lam=25, interior=True))
    return grouped_split(pts, seed=seed)


def test_xgboost_surrogate_learns():
    pytest.importorskip("xgboost")
    from analysis.surrogate.xgb import XGBSurrogate
    train, val, test = _splits()
    model = XGBSurrogate(n_estimators=200, max_depth=4, early_stopping_rounds=20).fit(train, val)
    pred = model.predict(test[FEATURES].to_numpy())
    reg, _ = score(test, pred)
    r2 = dict(zip(reg["target"], reg["r2"]))
    # neff_real is a smooth function of the inputs -> should be learned well
    assert r2["neff_real"] > 0.9


def test_neural_surrogate_learns():
    pytest.importorskip("torch")
    from analysis.surrogate.neural import NeuralSurrogate
    train, val, test = _splits()
    model = NeuralSurrogate(ensemble=1, epochs=200, width=64, n_fourier=32,
                            device="cpu", seed=0).fit(train, val)
    pred = model.predict(test[FEATURES].to_numpy())
    reg, _ = score(test, pred)
    r2 = dict(zip(reg["target"], reg["r2"]))
    assert r2["neff_real"] > 0.9


def test_neural_ensemble_reports_uncertainty():
    pytest.importorskip("torch")
    from analysis.surrogate.neural import NeuralSurrogate
    train, val, test = _splits()
    model = NeuralSurrogate(ensemble=3, epochs=60, width=32, n_fourier=16,
                            device="cpu", seed=1).fit(train, val)
    mean, std = model.predict_with_uncertainty(test[FEATURES].to_numpy())
    assert mean.shape == (len(test), len(TARGETS))
    assert std.shape == mean.shape
    assert np.all(std >= 0) and np.any(std > 0)  # members disagree somewhere
