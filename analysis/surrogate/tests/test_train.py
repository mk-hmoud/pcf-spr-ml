"""Integration test for the training orchestrator + model persistence."""
from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd
import pytest

from analysis.surrogate._synthetic import synthetic_spectra
from analysis.surrogate.dataset import FEATURES
from analysis.surrogate.resonance import RES_FEATURES, RES_TARGETS
from analysis.surrogate.train import run_training


def _make_run_dir(tmp_path):
    """A tiny run dir with the checkpoints layout: per-geometry spectra (for the
    spectrum head) and properly-named results (for the resonance head)."""
    ck = tmp_path / "checkpoints"
    ck.mkdir(parents=True)
    spec = synthetic_spectra()
    for gg, sub in spec.groupby("geometry_group"):
        sub.to_csv(ck / f"{gg}.spectra.csv", index=False)
    # results with full gNNN_pX_drY_tauZ names so p/dr/tau parse
    rng = np.random.default_rng(0)
    for gi in range(8):
        p = 2.0 + 0.07 * gi; dr = 0.45 + 0.03 * gi; tau = 40 + gi
        name = f"g{gi:03d}_p{p:.3f}_dr{dr:.3f}_tau{tau:.1f}"
        rows = []
        for na in [1.33, 1.3475, 1.365, 1.3825, 1.40]:
            lam = 1.3 + 0.2 * (p - 2.0) + (1.5 + 2 * dr) * (na - 1.33)
            rows.append((name, na, "resolved", lam + rng.normal(0, 1e-3), 1e4))
        pd.DataFrame(rows, columns=["geometry_group", "na", "status",
                                    "resonance_lam", "cl_db_per_m"]
                     ).to_csv(ck / f"{name}.results.csv", index=False)
    return tmp_path


def test_run_training_end_to_end(tmp_path):
    run = _make_run_dir(tmp_path / "run")
    out = tmp_path / "artifacts"
    rep = run_training([str(run)], str(out), model="baseline",
                       resonance_model="gbm", cv=2, epochs=10, seed=0)

    # artifacts written
    assert (out / "metrics.json").exists()
    assert (out / "spectrum.pkl").exists()
    assert (out / "resonance.pkl").exists()

    # metrics captured both heads
    md = json.loads((out / "metrics.json").read_text())
    assert "spectrum_test" in md and "cl_r2" in md["spectrum_test"]
    assert md["spectrum_cv"]["neff_real_r2"]["mean"] > 0.4
    assert "resonance_test" in md
    assert md["resonance_test"]["resonance_lam_mae_nm"] < 100   # learnable synthetic

    # saved spectrum model loads and predicts (feed it the cleaned pointwise frame)
    from analysis.surrogate.dataset import build_pointwise
    with open(out / "spectrum.pkl", "rb") as fh:
        sm = pickle.load(fh)
    from analysis.surrogate.dataset import TARGETS
    X = build_pointwise(synthetic_spectra())[FEATURES].iloc[:5].to_numpy()
    assert sm.predict(X).shape == (5, len(TARGETS))


def test_run_training_skips_resonance_when_too_few_labels(tmp_path):
    # Only spectra, no results.csv -> resonance head cleanly skipped, no crash.
    run = tmp_path / "run"
    ck = run / "checkpoints"
    ck.mkdir(parents=True)
    for gg, sub in synthetic_spectra().groupby("geometry_group"):
        sub.to_csv(ck / f"{gg}.spectra.csv", index=False)
    rep = run_training([str(run)], str(tmp_path / "out"), model="baseline",
                       cv=2, seed=0)
    assert rep["resonance_cv"] is None
    assert (tmp_path / "out" / "spectrum.pkl").exists()


def test_neural_surrogate_persistence_round_trip(tmp_path):
    torch = pytest.importorskip("torch")
    from analysis.surrogate.neural import NeuralSurrogate
    from analysis.surrogate.dataset import build_pointwise, grouped_split
    pts = build_pointwise(synthetic_spectra())
    tr, va, te = grouped_split(pts, seed=1)
    m = NeuralSurrogate(ensemble=2, seed=0, epochs=30, device="cpu").fit(tr, va)
    X = te[FEATURES].to_numpy()
    p0 = m.predict(X)
    path = str(tmp_path / "spectrum.pt")
    m.save(path)
    p1 = NeuralSurrogate.load(path, device="cpu").predict(X)
    assert np.abs(p0 - p1).max() == 0.0


def test_resonance_mlp_persistence_round_trip(tmp_path):
    torch = pytest.importorskip("torch")
    from analysis.surrogate.resonance import ResonanceMLP
    from analysis.surrogate.tests.test_resonance import _synthetic_labels
    lab = _synthetic_labels(24, 2)
    geoms = sorted(lab["geometry_group"].unique())
    tr = lab[lab["geometry_group"].isin(geoms[:18])]
    va = lab[lab["geometry_group"].isin(geoms[18:])]
    m = ResonanceMLP(epochs=40, device="cpu", seed=0).fit(tr, va)
    X = va[RES_FEATURES].to_numpy()
    p0 = m.predict(X)
    path = str(tmp_path / "resonance.pt")
    m.save(path)
    p1 = ResonanceMLP.load(path, device="cpu").predict(X)
    assert np.abs(p0 - p1).max() == 0.0
    assert p1.shape[1] == len(RES_TARGETS)
