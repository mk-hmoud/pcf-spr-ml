"""Shared evaluation glue for every surrogate model.

``prepare`` -> load + pointwise + grouped split; ``score`` -> run a model's
predictions through the regression and physics metrics; ``print_report`` -> the
common console summary with the accuracy bar. Keeping this in one place means the
baseline, XGBoost and neural models are all scored identically and comparably.
"""
from __future__ import annotations

from analysis.surrogate.dataset import (
    FEATURES, TARGETS, build_pointwise, confinement_loss_db_per_m,
    grouped_split, load_spectra,
)
from analysis.surrogate.metrics import physics_report, regression_report

BAR = "neff R2 0.998 | CL R2 0.961 | sens R2 0.868  (PLOS One 2025)"


def prepare(run_dirs, na_max=None, seed=42):
    """Load spectra, build the pointwise frame, grouped train/val/test split."""
    pts = build_pointwise(load_spectra(run_dirs), selected_only=True, na_max=na_max)
    train, val, test = grouped_split(pts, seed=seed)
    return pts, train, val, test


def score(test, pred, sensing_na_max=None):
    """Regression + physics metrics for a (n_samples, 2) n_eff prediction on
    ``test``. Returns ``(regression_df, physics_dict)``. ``sensing_na_max`` caps
    the n_a range the resonance/sensitivity metrics use (see ``physics_report``)."""
    reg = regression_report(test[TARGETS].to_numpy(), pred, TARGETS)
    pf = test[["geometry_group", "na", "lam_um"]].copy()
    pf["cl_true"] = test["cl_db_per_m"].to_numpy()
    pf["cl_pred"] = confinement_loss_db_per_m(pred[:, TARGETS.index("neff_imag")],
                                              test["lam_um"].to_numpy())
    return reg, physics_report(pf, sensing_na_max=sensing_na_max)


def print_report(title, reg, phys, splits=None, extra=""):
    print("=" * 66)
    print(title)
    print("=" * 66)
    if splits is not None:
        pts, train, val, test = splits
        print(f"rows: {len(pts)}  geoms: {pts['geometry_group'].nunique()} "
              f"(train {train['geometry_group'].nunique()} / "
              f"val {val['geometry_group'].nunique()} / "
              f"test {test['geometry_group'].nunique()})")
    if extra:
        print(extra)
    print("bar to beat: " + BAR)
    for _, r in reg.iterrows():
        print(f"  {r['target']:10s} R2={r['r2']:+.4f}  MAE={r['mae']:.3e}  RMSE={r['rmse']:.3e}")
    print(f"  CL          R2={phys['cl_r2']:+.4f}")
    print(f"  resonance-lambda MAE {phys['resonance_lam_mae_nm']:.1f} nm  "
          f"(shared-offset frac {phys['resonance_resid_offset_frac']:.2f}; "
          f"{phys['n_edge_excluded']} edge-pinned excluded)")
    print(f"  sensitivity R2={phys['sensitivity_r2']:+.4f}  "
          f"MAE {phys['sensitivity_mae_nm_per_riu']:.0f} nm/RIU  "
          f"over {phys['n_geom']} interior-resonance geoms")
