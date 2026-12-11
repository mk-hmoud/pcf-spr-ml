"""Zero-dependency baseline surrogates + an end-to-end evaluation harness.

These establish an honest error floor and exercise the whole pipeline (load ->
pointwise -> grouped split -> predict -> regression + physics metrics) before any
heavier model (gradient-boosted trees / Gaussian process / neural) is added. They
use only numpy/scipy, so they run in seconds and do not compete with a live
data-generation job for memory.

Run:
    python -m analysis.surrogate.baseline data/scout_shakedown3 [more runs ...]
"""
from __future__ import annotations

import argparse

import numpy as np
from scipy.spatial import cKDTree

from analysis.surrogate.dataset import (
    FEATURES, TARGETS, build_pointwise, confinement_loss_db_per_m,
    grouped_split, load_spectra,
)
from analysis.surrogate.metrics import physics_report, regression_report


class Standardizer:
    """Zero-mean/unit-std per column, fit on training features."""

    def fit(self, X):
        X = np.asarray(X, float)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        return self

    def transform(self, X):
        return (np.asarray(X, float) - self.mean_) / self.std_


class LinearLeastSquares:
    """Ordinary least squares with an intercept, one solve per target."""

    def fit(self, X, Y):
        X = np.asarray(X, float)
        A = np.hstack([X, np.ones((len(X), 1))])
        self.coef_, *_ = np.linalg.lstsq(A, np.asarray(Y, float), rcond=None)
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        A = np.hstack([X, np.ones((len(X), 1))])
        return A @ self.coef_


class KNNRegressor:
    """k-nearest-neighbours mean in standardized feature space (KD-tree)."""

    def __init__(self, k: int = 8):
        self.k = k

    def fit(self, X, Y):
        self.tree_ = cKDTree(np.asarray(X, float))
        self.Y_ = np.asarray(Y, float)
        return self

    def predict(self, X):
        k = min(self.k, len(self.Y_))
        _, idx = self.tree_.query(np.asarray(X, float), k=k)
        if k == 1:
            idx = idx[:, None]
        return self.Y_[idx].mean(axis=1)


def _eval_model(name, model, Xtr_s, Ytr, Xte_s, test):
    model.fit(Xtr_s, Ytr)
    pred = model.predict(Xte_s)
    reg = regression_report(test[TARGETS].to_numpy(), pred, TARGETS)
    phys_frame = test[["geometry_group", "na", "lam_um"]].copy()
    phys_frame["cl_true"] = test["cl_db_per_m"].to_numpy()
    phys_frame["cl_pred"] = confinement_loss_db_per_m(pred[:, TARGETS.index("neff_imag")],
                                                      test["lam_um"].to_numpy())
    phys = physics_report(phys_frame)
    return reg, phys


def evaluate(run_dirs, k: int = 8, seed: int = 42, na_max: float | None = None):
    raw = load_spectra(run_dirs)
    pts = build_pointwise(raw, selected_only=True, na_max=na_max)
    train, val, test = grouped_split(pts, seed=seed)
    n_geom = pts["geometry_group"].nunique()

    std = Standardizer().fit(train[FEATURES].to_numpy())
    Xtr_s = std.transform(train[FEATURES].to_numpy())
    Xte_s = std.transform(test[FEATURES].to_numpy())
    Ytr = train[TARGETS].to_numpy()

    results = {}
    for name, model in [("linear", LinearLeastSquares()), (f"knn(k={k})", KNNRegressor(k))]:
        results[name] = _eval_model(name, model, Xtr_s, Ytr, Xte_s, test)

    print("=" * 66)
    print("SURROGATE BASELINE  (grouped by geometry -> unseen-geometry test)")
    print("=" * 66)
    print(f"rows: {len(pts)}  geoms: {n_geom}  "
          f"(train {train['geometry_group'].nunique()} / "
          f"val {val['geometry_group'].nunique()} / "
          f"test {test['geometry_group'].nunique()})")
    if na_max is not None:
        print(f"operating-band cap: na <= {na_max}")
    print("accuracy bar to beat (PLOS One 2025): neff R2 0.998 | CL R2 0.961 | sens R2 0.868")
    for name, (reg, phys) in results.items():
        print(f"\n-- {name} --")
        for _, r in reg.iterrows():
            print(f"  {r['target']:10s} R2={r['r2']:+.4f}  MAE={r['mae']:.3e}  RMSE={r['rmse']:.3e}")
        print(f"  CL          R2={phys['cl_r2']:+.4f}")
        print(f"  resonance-lambda MAE {phys['resonance_lam_mae_nm']:.1f} nm  "
              f"(shared-offset frac {phys['resonance_resid_offset_frac']:.2f}; "
              f"{phys['n_edge_excluded']} edge-pinned (geom,na) excluded)")
        print(f"  sensitivity R2={phys['sensitivity_r2']:+.4f}  "
              f"MAE {phys['sensitivity_mae_nm_per_riu']:.0f} nm/RIU  "
              f"over {phys['n_geom']} interior-resonance test geoms")
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dirs", nargs="+", help="scout run directories (with spectra)")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--na-max", type=float, default=None,
                    help="operating-band cap, e.g. 1.40")
    args = ap.parse_args()
    evaluate(args.run_dirs, k=args.k, seed=args.seed, na_max=args.na_max)


if __name__ == "__main__":
    import os
    import sys
    _REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if _REPO not in sys.path:
        sys.path.insert(0, _REPO)
    main()
