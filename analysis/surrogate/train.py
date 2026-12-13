"""End-to-end surrogate training: the one command to run Step 2 on a finished
dataset. Orchestrates both surrogate heads and leaves reusable artifacts:

  1. Spectrum surrogate (neural / xgb / baseline): (p,dr,tau,na,lambda) -> n_eff
     (+ core_frac if present), from which the CL spectrum is derived. Scored by
     grouped K-fold CV and on a held-out unseen-geometry test split.
  2. Resonance surrogate (mlp / gbm): (p,dr,tau,na) -> resonance wavelength, with
     sensitivity = d(lambda)/d(na). Scored the same way. (See resonance.py for
     why the resonance is a separate direct-regression head, not derived from
     the predicted spectrum.)

Writes to ``--out``: the fitted models (``spectrum.*`` / ``resonance.*``), a
``metrics.json`` with every CV and test number, and a ``report.txt``. An optional
grouped-CV hyperparameter search tunes the neural spectrum net first.

    python -m analysis.surrogate.train data/scout_prod --out runs/surrogate_v1 \
        --model neural --ensemble 3 --cv 5 --epochs 400
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time

import numpy as np

from analysis.surrogate.cv import (
    cross_validate, print_cv_report, search_hyperparams,
)
from analysis.surrogate.dataset import (
    FEATURES, SENSING_NA_MAX, build_pointwise, grouped_split, load_spectra,
)
from analysis.surrogate.evaluate import score
from analysis.surrogate.resonance import (
    RES_FEATURES, build_resonance_labels, evaluate_resonance,
    sensitivity_per_geom,
)
from analysis.surrogate.metrics import r2_score


# --------------------------------------------------------------------------- #
# Model factories
# --------------------------------------------------------------------------- #
def spectrum_factory(model, *, ensemble, epochs, device, seed, net_kw=None):
    net_kw = net_kw or {}
    if model == "neural":
        from analysis.surrogate.neural import NeuralSurrogate
        return lambda: NeuralSurrogate(ensemble=ensemble, seed=seed, epochs=epochs,
                                       device=device, **net_kw)
    if model == "xgb":
        from analysis.surrogate.xgb import XGBSurrogate
        return lambda: XGBSurrogate(seed=seed, device=(device or "cpu"))
    from analysis.surrogate.cv import _BaselineAdapter
    from analysis.surrogate.baseline import KNNRegressor
    return lambda: _BaselineAdapter(KNNRegressor())


def resonance_factory(model, *, epochs, device, seed):
    if model == "mlp":
        from analysis.surrogate.resonance import ResonanceMLP
        return lambda: ResonanceMLP(epochs=epochs, device=device, seed=seed)
    from analysis.surrogate.resonance import GBMResonance
    return lambda: GBMResonance(seed=seed)


def _save_model(model, path_stem):
    """torch models expose .save() -> single .pt; others pickle to .pkl.
    Returns the actual path written."""
    if hasattr(model, "save"):
        p = path_stem + ".pt"
        model.save(p)
    else:
        p = path_stem + ".pkl"
        with open(p, "wb") as fh:
            pickle.dump(model, fh)
    return p


def _neural_grid():
    """A small, sane grouped-CV search grid for the neural spectrum net."""
    return [
        {"width": 128, "depth": 3, "fourier_scale": 4.0, "lr": 2e-3},
        {"width": 256, "depth": 3, "fourier_scale": 4.0, "lr": 2e-3},
        {"width": 128, "depth": 4, "fourier_scale": 6.0, "lr": 2e-3},
        {"width": 256, "depth": 4, "fourier_scale": 8.0, "lr": 1e-3},
    ]


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run_training(run_dirs, out_dir, *, model="neural", resonance_model="mlp",
                 cv=5, na_max=None, sensing_na_max=SENSING_NA_MAX, ensemble=1,
                 epochs=300, device=None, seed=42, hp_search=False):
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    pts = build_pointwise(load_spectra(run_dirs), selected_only=True, na_max=na_max)
    labels = build_resonance_labels(run_dirs, sensing_na_max=sensing_na_max)
    rep = {
        "run_dirs": list(run_dirs), "model": model,
        "resonance_model": resonance_model, "seed": seed,
        "na_max": na_max, "sensing_na_max": sensing_na_max,
        "n_rows": int(len(pts)), "n_geom": int(pts["geometry_group"].nunique()),
        "n_resonance_labels": int(len(labels)),
        "n_resonance_geom": int(labels["geometry_group"].nunique()) if len(labels) else 0,
    }
    print(f"loaded {len(pts)} pointwise rows / {rep['n_geom']} geoms; "
          f"{len(labels)} resonance labels / {rep['n_resonance_geom']} geoms")

    # 1. optional HP search for the neural spectrum net
    net_kw = {}
    if hp_search and model == "neural":
        print("hyperparameter search (grouped CV, cl_r2)...")
        best, table = search_hyperparams(
            lambda cfg: spectrum_factory("neural", ensemble=1, epochs=epochs,
                                         device=device, seed=seed, net_kw=cfg),
            pts, _neural_grid(), select_metric="cl_r2",
            k=min(cv, 4), seed=seed, sensing_na_max=sensing_na_max)
        net_kw = best
        rep["hp_search"] = {"grid": _neural_grid(), "best": best,
                            "table": table.to_dict(orient="records")}
        print(f"  best: {best}")

    sfac = spectrum_factory(model, ensemble=ensemble, epochs=epochs,
                            device=device, seed=seed, net_kw=net_kw)

    # 2. spectrum grouped-CV
    if cv and cv > 1:
        df, summ = cross_validate(sfac, pts, k=cv, seed=seed,
                                  sensing_na_max=sensing_na_max)
        print_cv_report(f"SPECTRUM [{model}] grouped {cv}-fold CV", df, summ,
                        sensing_na_max=sensing_na_max)
        rep["spectrum_cv"] = {k: {"mean": v[0], "std": v[1]} for k, v in summ.items()}

    # 3. spectrum final fit on train+val, eval on unseen-geometry test
    train, val, test = grouped_split(pts, seed=seed)
    smodel = sfac().fit(train, val)
    reg, phys = score(test, smodel.predict(test[FEATURES].to_numpy()),
                      sensing_na_max=sensing_na_max)
    rep["spectrum_test"] = {
        **{f"{r['target']}_r2": float(r["r2"]) for _, r in reg.iterrows()},
        "cl_r2": phys["cl_r2"],
    }
    rep["spectrum_model_path"] = _save_model(smodel, os.path.join(out_dir, "spectrum"))
    print(f"spectrum test (unseen geoms): "
          f"{', '.join(f'{k}={v:+.3f}' for k, v in rep['spectrum_test'].items())}")

    # 4. resonance grouped-CV + final fit
    if len(labels) and labels["geometry_group"].nunique() >= 5:
        rfac = resonance_factory(resonance_model, epochs=epochs, device=device, seed=seed)
        if cv and cv > 1:
            rdf, rsumm = evaluate_resonance(labels, rfac, k=cv, seed=seed)
            print("RESONANCE [%s] grouped %d-fold CV: sensitivity R2=%.3f+/-%.3f, "
                  "resonance MAE=%.1f+/-%.1f nm"
                  % (resonance_model, cv, rsumm["sensitivity_r2"][0],
                     rsumm["sensitivity_r2"][1], rsumm["resonance_lam_mae_nm"][0],
                     rsumm["resonance_lam_mae_nm"][1]))
            rep["resonance_cv"] = {k: {"mean": v[0], "std": v[1]} for k, v in rsumm.items()}
        rtr, rva, rte = grouped_split(labels, seed=seed)
        rmodel = rfac().fit(rtr, rva)
        pred = rmodel.predict(rte[RES_FEATURES].to_numpy())
        true_s = sensitivity_per_geom(rte).set_index("geometry_group")
        pred_s = sensitivity_per_geom(
            rte.assign(resonance_lam_um=pred[:, 0])).set_index("geometry_group")
        common = [g for g in pred_s.index if g in true_s.index]
        rep["resonance_test"] = {
            "resonance_lam_mae_nm": float(np.abs(
                pred[:, 0] - rte["resonance_lam_um"].to_numpy()).mean() * 1000),
            "sensitivity_r2": (float(r2_score(
                true_s.loc[common, "sensitivity_nm_per_riu"].to_numpy(),
                pred_s.loc[common, "sensitivity_nm_per_riu"].to_numpy()))
                if len(common) > 1 else None),
            "n_test_geom": int(rte["geometry_group"].nunique()),
        }
        rep["resonance_model_path"] = _save_model(rmodel, os.path.join(out_dir, "resonance"))
        print("resonance test (unseen geoms): sensitivity R2=%s, resonance MAE=%.1f nm"
              % (rep["resonance_test"]["sensitivity_r2"],
                 rep["resonance_test"]["resonance_lam_mae_nm"]))
    else:
        print("resonance: too few labelled geometries yet -- skipped")
        rep["resonance_cv"] = None

    rep["elapsed_sec"] = round(time.time() - t0, 1)
    with open(os.path.join(out_dir, "metrics.json"), "w") as fh:
        json.dump(rep, fh, indent=2, default=float)
    with open(os.path.join(out_dir, "report.txt"), "w") as fh:
        fh.write(json.dumps(rep, indent=2, default=float))
    print(f"\nartifacts -> {out_dir}/  (metrics.json, spectrum.*, resonance.*)")
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--out", required=True, help="artifact directory")
    ap.add_argument("--model", choices=["neural", "xgb", "baseline"], default="neural")
    ap.add_argument("--resonance-model", choices=["mlp", "gbm"], default="mlp")
    ap.add_argument("--cv", type=int, default=5, help="grouped CV folds (0/1 to skip)")
    ap.add_argument("--na-max", type=float, default=None)
    ap.add_argument("--sensing-na-max", type=float, default=SENSING_NA_MAX)
    ap.add_argument("--ensemble", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hp-search", action="store_true")
    args = ap.parse_args()
    run_training(args.run_dirs, args.out, model=args.model,
                 resonance_model=args.resonance_model, cv=args.cv,
                 na_max=args.na_max, sensing_na_max=args.sensing_na_max,
                 ensemble=args.ensemble, epochs=args.epochs, device=args.device,
                 seed=args.seed, hp_search=args.hp_search)


if __name__ == "__main__":
    import sys
    _REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if _REPO not in sys.path:
        sys.path.insert(0, _REPO)
    main()
