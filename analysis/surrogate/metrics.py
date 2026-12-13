"""Surrogate evaluation metrics: regression + physics-level.

Pointwise R2 on ``n_eff`` is necessary but not sufficient. What the device
designer cares about is derived and increasingly hard to predict (PLOS One 2025
R2: n_eff 0.998 -> loss 0.961 -> sensitivity 0.868). Sensitivity is a finite
difference of the resonance wavelength across ``na`` (Obstacle 5 in
``docs/caae-to-spr-analysis.md``): differencing amplifies noise unless the
surrogate's per-``na`` errors are *correlated* (a shared offset cancels). So we
report, besides pointwise R2:

* confinement-loss R2 (the resonant quantity);
* resonance-wavelength error per ``(geometry, na)``;
* wavelength-sensitivity error per geometry; and
* the cross-``na`` correlation of resonance-wavelength residuals -- high
  correlation means the offset cancels in the difference and sensitivity is
  recoverable even when absolute error is non-trivial.

Pure numpy/pandas; no ML or COMSOL dependency.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def r2_score(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def regression_report(y_true, y_pred, names) -> pd.DataFrame:
    """Per-target MAE / RMSE / R2 for a 2-D (n_samples, n_targets) prediction."""
    y_true = np.atleast_2d(np.asarray(y_true, float))
    y_pred = np.atleast_2d(np.asarray(y_pred, float))
    if y_true.shape[0] == 1 and y_true.shape[1] == len(names):
        pass
    rows = []
    for j, name in enumerate(names):
        t, p = y_true[:, j], y_pred[:, j]
        rows.append({
            "target": name,
            "mae": float(np.mean(np.abs(t - p))),
            "rmse": float(np.sqrt(np.mean((t - p) ** 2))),
            "r2": r2_score(t, p),
        })
    return pd.DataFrame(rows)


def _parabolic_peak(lam, cl):
    """Sub-grid peak of a sampled curve by 3-point parabolic interpolation around
    the discrete argmax. Returns (lam_peak, cl_peak). Falls back to the grid point
    at a boundary or a degenerate (non-concave) triple, so the result is never
    quantized to the grid spacing (which would hide small errors)."""
    lam = np.asarray(lam, float)
    cl = np.asarray(cl, float)
    order = np.argsort(lam)
    lam, cl = lam[order], cl[order]
    i = int(cl.argmax())
    if i == 0 or i == len(cl) - 1:
        return float(lam[i]), float(cl[i]), True  # edge-pinned: resonance at/beyond window
    y0, y1, y2 = cl[i - 1], cl[i], cl[i + 1]
    denom = (y0 - 2.0 * y1 + y2)
    if denom >= 0:  # not a concave peak -> keep the grid point
        return float(lam[i]), float(cl[i]), False
    delta = 0.5 * (y0 - y2) / denom
    delta = float(np.clip(delta, -1.0, 1.0))
    step = lam[i + 1] - lam[i]
    return float(lam[i] + delta * step), float(y1 - 0.25 * (y0 - y2) * delta), False


def resonance_wavelengths(frame: pd.DataFrame, cl_col: str,
                          lam_col: str = "lam_um",
                          by=("geometry_group", "na")) -> pd.DataFrame:
    """Resonance wavelength = peak confinement loss over the swept grid, refined
    to sub-grid resolution by parabolic interpolation, per ``(geometry, na)``.
    Returns one row per group with ``lam_peak`` (um) and ``cl_peak``."""
    by = list(by)
    out = []
    for key, g in frame.groupby(by):
        lam_peak, cl_peak, edge = _parabolic_peak(g[lam_col].to_numpy(), g[cl_col].to_numpy())
        rec = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        rec["lam_peak"] = lam_peak
        rec["cl_peak"] = cl_peak
        rec["edge"] = edge
        out.append(rec)
    return pd.DataFrame(out)


def sensitivity_per_geom(res: pd.DataFrame, lam_col: str = "lam_peak") -> pd.DataFrame:
    """Wavelength sensitivity S = d(lam_peak)/d(na) per geometry [nm/RIU],
    as the least-squares slope over the available ``na`` points (>=2)."""
    out = []
    for geom, g in res.groupby("geometry_group"):
        g = g.sort_values("na")
        if len(g) < 2:
            continue
        na = g["na"].to_numpy(float)
        lam_nm = g[lam_col].to_numpy(float) * 1000.0  # um -> nm
        slope = float(np.polyfit(na, lam_nm, 1)[0])
        out.append({"geometry_group": geom, "sensitivity_nm_per_riu": slope, "n_na": len(g)})
    return pd.DataFrame(out)


def physics_report(frame: pd.DataFrame, cl_true="cl_true", cl_pred="cl_pred",
                   sensing_na_max: float | None = None) -> dict:
    """Physics-level comparison of predicted vs true confinement-loss spectra.

    ``frame`` has one row per ``(geometry_group, na, lam_um)`` with true and
    predicted confinement loss. Returns a dict of headline numbers.

    ``sensing_na_max``: if set, the resonance-wavelength and sensitivity metrics
    are computed only for ``na <= sensing_na_max``. Above the sensing band the
    SPR decouples and the loss peak collapses, so its located wavelength is an
    unreliable remnant that would corrupt the resonance MAE and the sensitivity
    slope (see :data:`analysis.surrogate.dataset.SENSING_NA_MAX`). The spectral
    CL R2 is always computed over the full frame -- the surrogate is expected to
    reproduce the collapse too.
    """
    cl_r2 = r2_score(frame[cl_true], frame[cl_pred])

    res_t = resonance_wavelengths(frame, cl_true).rename(
        columns={"lam_peak": "lam_true", "edge": "edge_true"})
    res_p = resonance_wavelengths(frame, cl_pred).rename(columns={"lam_peak": "lam_pred"})
    res = res_t.merge(res_p[["geometry_group", "na", "lam_pred"]],
                      on=["geometry_group", "na"])
    if sensing_na_max is not None:
        res = res[res["na"] <= sensing_na_max + 1e-9].reset_index(drop=True)
    # a true peak at the window boundary is edge-pinned: the resonance sits at/outside
    # the swept window, so its wavelength (and any sensitivity derived from it) is not
    # trustworthy -- exclude it rather than score a false match (see docs/lambda-window-scope.md).
    n_edge_excluded = int(res["edge_true"].sum())
    res = res[~res["edge_true"]].reset_index(drop=True)
    res["lam_resid_nm"] = (res["lam_pred"] - res["lam_true"]) * 1000.0
    res_lam_mae_nm = float(res["lam_resid_nm"].abs().mean()) if len(res) else float("nan")

    # cross-na correlation of the resonance-wavelength residual within a geometry:
    # the fraction of residual variance that is a shared per-geometry offset.
    # var(resid) = within-geom offset variance + leftover; offset_frac high -> the
    # error largely cancels in the na-difference that defines sensitivity.
    if len(res) > 1:
        v_tot = float(res["lam_resid_nm"].var(ddof=0))
        geom_mean = res.groupby("geometry_group")["lam_resid_nm"].transform("mean")
        v_within = float((res["lam_resid_nm"] - geom_mean).var(ddof=0))
        offset_frac = (1.0 - v_within / v_tot) if v_tot > 0 else float("nan")
    else:
        offset_frac = float("nan")

    s_t = sensitivity_per_geom(res.rename(columns={"lam_true": "lam_peak"}))
    s_p = sensitivity_per_geom(res.rename(columns={"lam_pred": "lam_peak"}))
    if len(s_t) and len(s_p):
        sens = s_t.rename(columns={"sensitivity_nm_per_riu": "sens_true"}).merge(
            s_p.rename(columns={"sensitivity_nm_per_riu": "sens_pred"})[
                ["geometry_group", "sens_pred"]], on="geometry_group")
    else:
        sens = pd.DataFrame(columns=["geometry_group", "sens_true", "sens_pred"])
    sens_mae = float((sens["sens_pred"] - sens["sens_true"]).abs().mean()) if len(sens) else float("nan")
    sens_r2 = r2_score(sens["sens_true"], sens["sens_pred"]) if len(sens) > 1 else float("nan")

    return {
        "cl_r2": cl_r2,
        "resonance_lam_mae_nm": res_lam_mae_nm,
        "resonance_resid_offset_frac": offset_frac,
        "sensitivity_mae_nm_per_riu": sens_mae,
        "sensitivity_r2": sens_r2,
        "n_geom_na": int(len(res)),
        "n_geom": int(len(sens)),
        "n_edge_excluded": n_edge_excluded,
    }
