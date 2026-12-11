"""Gradient-boosted-tree surrogate (XGBoost) -- the strong CPU baseline.

Not the production model (trees are piecewise-constant, so they are not usefully
differentiable for the Step-3 inverse-design loop), but the baseline every paper
in this niche is expected to report, and it tells us the difficulty floor on each
target. One regressor per target, early-stopped on the validation geometries.

    python -m analysis.surrogate.xgb data/scout_shakedown3 --na-max 1.40
"""
from __future__ import annotations

import argparse

import numpy as np

from analysis.surrogate.dataset import FEATURES, TARGETS
from analysis.surrogate.evaluate import prepare, print_report, score


class XGBSurrogate:
    """One ``XGBRegressor`` per target (n_eff_real, n_eff_imag)."""

    def __init__(self, n_estimators=600, max_depth=6, learning_rate=0.05,
                 subsample=0.8, colsample_bytree=0.8, early_stopping_rounds=30,
                 device="cpu", seed=42):
        self.params = dict(
            n_estimators=n_estimators, max_depth=max_depth,
            learning_rate=learning_rate, subsample=subsample,
            colsample_bytree=colsample_bytree, tree_method="hist",
            device=device, random_state=seed,
            early_stopping_rounds=early_stopping_rounds, eval_metric="rmse",
        )

    def fit(self, train, val):
        from xgboost import XGBRegressor
        Xtr, Xva = train[FEATURES].to_numpy(), val[FEATURES].to_numpy()
        self.models_ = []
        for t in TARGETS:
            m = XGBRegressor(**self.params)
            m.fit(Xtr, train[t].to_numpy(),
                  eval_set=[(Xva, val[t].to_numpy())], verbose=False)
            self.models_.append(m)
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        return np.column_stack([m.predict(X) for m in self.models_])


def evaluate(run_dirs, na_max=None, seed=42, device="cpu", **kw):
    splits = prepare(run_dirs, na_max=na_max, seed=seed)
    _, train, val, test = splits
    model = XGBSurrogate(device=device, seed=seed, **kw).fit(train, val)
    reg, phys = score(test, model.predict(test[FEATURES].to_numpy()))
    best = [getattr(m, "best_iteration", None) for m in model.models_]
    print_report("XGBOOST SURROGATE (baseline; grouped -> unseen-geometry test)",
                 reg, phys, splits=splits,
                 extra=f"device={device}  best_iteration per target={best}"
                       + (f"  operating-band cap na<={na_max}" if na_max else ""))
    return model, reg, phys


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--na-max", type=float, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    args = ap.parse_args()
    evaluate(args.run_dirs, na_max=args.na_max, seed=args.seed, device=args.device)


if __name__ == "__main__":
    import os
    import sys
    _REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if _REPO not in sys.path:
        sys.path.insert(0, _REPO)
    main()
