"""Grouped K-fold cross-validation for the surrogate models.

A single train/val/test split (``evaluate.prepare``) gives one point estimate on
one held-out geometry set -- fine for a smoke test, not for a publication claim.
This runs **grouped K-fold CV**: the geometries are partitioned into K disjoint
folds, each fold is held out as the test set in turn while the rest train, and
every headline metric is reported as mean +/- std across folds. Because the folds
are disjoint *geometries* (never rows), every fold measures generalization to
structures unseen in training -- the only honest number for a forward surrogate
whose job is to replace COMSOL on new designs.

Model-agnostic: ``model_factory`` is any zero-arg callable returning a fresh
model with ``fit(train, val)`` and ``predict(X)`` -- the neural, XGBoost and
baseline surrogates all qualify.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.surrogate.dataset import FEATURES, SENSING_NA_MAX
from analysis.surrogate.evaluate import BAR, score

#: headline metrics aggregated across folds. Resonance/sensitivity are NOT here:
#: they cannot be derived from the predicted spectrum (the continuity residual is
#: not in the data -- see resonance.py) and are scored separately by the direct
#: resonance surrogate (``evaluate_resonance``). The spectrum model is judged on
#: what it actually predicts: n_eff and the derived confinement-loss spectrum.
FOLD_METRICS = ["neff_real_r2", "neff_imag_r2", "core_frac_r2", "cl_r2"]


def grouped_kfold(groups, k: int, seed: int = 42) -> list[set]:
    """Partition the unique geometry labels into ``k`` disjoint test folds."""
    uniq = np.array(sorted(set(map(str, groups))))
    if k < 2:
        raise ValueError("k must be >= 2")
    if k > len(uniq):
        raise ValueError(f"k={k} > {len(uniq)} geometries")
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    return [set(f.tolist()) for f in np.array_split(uniq, k)]


def _inner_split(rest: pd.DataFrame, val_frac: float, seed: int, group="geometry_group"):
    """Grouped train/val split of the non-test geometries (for early stopping)."""
    geoms = np.array(sorted(rest[group].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(geoms)
    n_val = max(1, int(round(val_frac * len(geoms)))) if len(geoms) > 1 else 0
    val_g = set(geoms[:n_val])
    val = rest[rest[group].isin(val_g)]
    train = rest[~rest[group].isin(val_g)]
    if not len(val):                      # degenerate (1 geom): reuse train as val
        val = train
    return train.reset_index(drop=True), val.reset_index(drop=True)


def _fold_record(reg, phys, fold, n_test_geom):
    r = reg.set_index("target")["r2"]
    return {
        "fold": fold,
        "neff_real_r2": float(r.get("neff_real", np.nan)),
        "neff_imag_r2": float(r.get("neff_imag", np.nan)),
        "core_frac_r2": float(r.get("core_frac", np.nan)),
        "cl_r2": phys["cl_r2"],
        "n_test_geom": int(n_test_geom),
    }


def cross_validate(model_factory, pts: pd.DataFrame, k: int = 5, seed: int = 42,
                   inner_val_frac: float = 0.15,
                   sensing_na_max: float | None = SENSING_NA_MAX,
                   on_fold=None) -> tuple[pd.DataFrame, dict]:
    """Run grouped K-fold CV. Returns ``(per_fold_df, summary)`` where ``summary``
    maps each metric to ``(mean, std)`` over folds (NaNs ignored)."""
    folds = grouped_kfold(pts["geometry_group"], k, seed)
    rows = []
    for i, test_geoms in enumerate(folds):
        is_test = pts["geometry_group"].astype(str).isin(test_geoms)
        test = pts[is_test]
        rest = pts[~is_test]
        train, val = _inner_split(rest, inner_val_frac, seed + i)
        model = model_factory()
        model.fit(train, val)
        reg, phys = score(test, model.predict(test[FEATURES].to_numpy()),
                          sensing_na_max=sensing_na_max)
        rec = _fold_record(reg, phys, i, test["geometry_group"].nunique())
        rows.append(rec)
        if on_fold is not None:
            on_fold(i, model, rec)
    df = pd.DataFrame(rows)
    summary = {m: (float(np.nanmean(df[m])), float(np.nanstd(df[m])))
               for m in FOLD_METRICS}
    return df, summary


def search_hyperparams(make_model, pts: pd.DataFrame, grid: list[dict],
                       select_metric: str = "cl_r2", k: int = 4, seed: int = 42,
                       sensing_na_max: float | None = SENSING_NA_MAX,
                       maximize: bool = True) -> tuple[dict, pd.DataFrame]:
    """Grouped-CV hyperparameter search. ``make_model(cfg)`` returns a zero-arg
    factory for config ``cfg``; each grid config is scored by the CV mean of
    ``select_metric``. Returns ``(best_cfg, results_df)`` sorted best-first."""
    rows = []
    for cfg in grid:
        _, summary = cross_validate(make_model(cfg), pts, k=k, seed=seed,
                                    sensing_na_max=sensing_na_max)
        mean = summary[select_metric][0]
        rows.append({**cfg, f"cv_{select_metric}": mean,
                     f"cv_{select_metric}_std": summary[select_metric][1]})
    res = pd.DataFrame(rows).sort_values(f"cv_{select_metric}",
                                         ascending=not maximize).reset_index(drop=True)
    best_cfg = {k_: res.iloc[0][k_] for k_ in grid[0].keys()}
    # restore ints that pandas may have floated
    for key, val in grid[0].items():
        if isinstance(val, int):
            best_cfg[key] = int(best_cfg[key])
    return best_cfg, res


def print_cv_report(title: str, df: pd.DataFrame, summary: dict,
                    sensing_na_max=SENSING_NA_MAX):
    line = "=" * 74
    print(line + "\n" + title + "\n" + line)
    print(f"grouped {len(df)}-fold CV  |  "
          f"test geoms/fold: {df['n_test_geom'].min()}-{df['n_test_geom'].max()}  |  "
          f"sensitivity over n_a<={sensing_na_max}")
    print("bar to beat: " + BAR)
    hdr = f"{'metric':26} {'mean':>10} {'std':>9}   per-fold"
    print(hdr)
    for m in FOLD_METRICS:
        mean, std = summary[m]
        vals = " ".join(f"{v:.3f}" for v in df[m])
        print(f"  {m:24} {mean:10.4f} {std:9.4f}   [{vals}]")


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Grouped K-fold CV for a surrogate")
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--model", choices=["neural", "xgb", "baseline"], default="neural")
    ap.add_argument("-k", "--folds", type=int, default=5)
    ap.add_argument("--na-max", type=float, default=None,
                    help="training n_a cap (keep n_a=1.40 collapse rows by default)")
    ap.add_argument("--sensing-na-max", type=float, default=SENSING_NA_MAX)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ensemble", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    from analysis.surrogate.dataset import build_pointwise, load_spectra
    pts = build_pointwise(load_spectra(args.run_dirs), selected_only=True,
                          na_max=args.na_max)
    factory = _make_factory(args)
    df, summary = cross_validate(factory, pts, k=args.folds, seed=args.seed,
                                 sensing_na_max=args.sensing_na_max)
    print_cv_report(f"{args.model.upper()} SURROGATE -- grouped {args.folds}-fold CV",
                    df, summary, sensing_na_max=args.sensing_na_max)


class _BaselineAdapter:
    """Wrap a baseline model (``fit(X, Y)`` on standardized features) in the
    ``fit(train, val)`` / ``predict(X)`` interface the CV runner expects."""

    def __init__(self, inner):
        self.inner = inner

    def fit(self, train, val):
        from analysis.surrogate.baseline import Standardizer
        from analysis.surrogate.dataset import TARGETS
        self.std_ = Standardizer().fit(train[FEATURES].to_numpy())
        self.inner.fit(self.std_.transform(train[FEATURES].to_numpy()),
                       train[TARGETS].to_numpy())
        return self

    def predict(self, X):
        return self.inner.predict(self.std_.transform(np.asarray(X, float)))


def _make_factory(args):
    """Build a zero-arg model factory from parsed CLI args."""
    if args.model == "neural":
        from analysis.surrogate.neural import NeuralSurrogate
        return lambda: NeuralSurrogate(ensemble=args.ensemble, seed=args.seed,
                                       epochs=args.epochs, device=args.device)
    if args.model == "xgb":
        from analysis.surrogate.xgb import XGBSurrogate
        return lambda: XGBSurrogate(seed=args.seed,
                                    device=(args.device or "cpu"))
    from analysis.surrogate.baseline import KNNRegressor
    return lambda: _BaselineAdapter(KNNRegressor())


if __name__ == "__main__":
    import os
    import sys
    _REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if _REPO not in sys.path:
        sys.path.insert(0, _REPO)
    main()
