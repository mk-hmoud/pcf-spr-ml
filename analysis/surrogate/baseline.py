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

from analysis.surrogate.dataset import FEATURES, TARGETS
from analysis.surrogate.evaluate import prepare, print_report, score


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


def evaluate(run_dirs, k: int = 8, seed: int = 42, na_max: float | None = None):
    splits = prepare(run_dirs, na_max=na_max, seed=seed)
    _, train, val, test = splits

    std = Standardizer().fit(train[FEATURES].to_numpy())
    Xtr_s, Xte_s = std.transform(train[FEATURES].to_numpy()), std.transform(test[FEATURES].to_numpy())
    Ytr = train[TARGETS].to_numpy()

    results = {}
    for name, model in [("linear", LinearLeastSquares()), (f"knn(k={k})", KNNRegressor(k))]:
        model.fit(Xtr_s, Ytr)
        reg, phys = score(test, model.predict(Xte_s))
        results[name] = (reg, phys)
        print_report(f"BASELINE [{name}] (grouped -> unseen-geometry test)", reg, phys,
                     splits=splits, extra=(f"operating-band cap na<={na_max}" if na_max else ""))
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
