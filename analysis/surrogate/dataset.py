"""Load adaptive-sweep spectra and assemble the pointwise surrogate dataset.

The adaptive two-stage sweep (``pipelines/scout_datagen.py``) writes, per shard,
crash-atomic checkpoints under ``<run>/checkpoints/<geom>.spectra.csv`` and a
merged ``<run>/spectra.csv`` once a shard finishes. Each row is one
``(geometry, na, lambda, eigenmode)`` with ``neff_real``/``neff_imag``, geometry
axes and ``is_selected_mode`` (the continuity-tracked branch). We train the
forward surrogate on the selected branch only -- the physically meaningful,
consistently defined target across the SPR anti-crossing (raw ``mode_index`` is a
per-solve sorting artifact and is not stable across geometries).

Nothing here needs COMSOL or any ML dependency: pure pandas/numpy, so it is safe
to run alongside a live data-generation job.
"""
from __future__ import annotations

import glob
import os
import re

import numpy as np
import pandas as pd

#: Surrogate inputs, in a fixed order. ``p``/``lam`` in micrometres, ``tau`` in nm.
FEATURES = ["p_um", "dr", "tau_nm", "na", "lam_um"]
#: Surrogate outputs. Confinement loss is derived from ``neff_imag`` post hoc.
#: ``core_frac`` (power fraction in the core) is predicted too: it is how the
#: selected branch was defined offline, so it is the surrogate's own confidence
#: that the mode it predicts is the core-guided one -- a validity signal the
#: inverse designer can trust-gate on (a predicted core_frac that collapses means
#: the mode has gone radiative / hybridized, not a usable sensing branch).
TARGETS = ["neff_real", "neff_imag", "core_frac"]

#: Top of the sensing band. The Tier-1 SPR decouples near n_a=1.40 (the loss peak
#: collapses to ~14% of its edge value for most geometries -- confirmed in the
#: scout_prod run, see analysis/scout_health.py and the spr-collapse-high-na memo),
#: so the resonance/sensitivity metrics are judged only up to here. We still TRAIN
#: on the n_a=1.40 spectra (the surrogate should learn the decoupling boundary);
#: we just do not derive a sensitivity label across the collapse.
SENSING_NA_MAX = 1.3825

_UNIT_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def _to_float(series: pd.Series) -> pd.Series:
    """Coerce a column that may carry a COMSOL unit suffix (``2.1448[um]``,
    ``54.2[nm]``) or already be numeric into a float Series."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)

    def one(v):
        if isinstance(v, (int, float)):
            return float(v)
        m = _UNIT_RE.search(str(v))
        if not m:
            raise ValueError(f"no numeric value in {v!r}")
        return float(m.group(0))

    return series.map(one).astype(float)


def confinement_loss_db_per_m(neff_imag, lam_um):
    """Confinement loss ``CL = 8.686 * (2*pi/lambda) * Im(n_eff)`` in dB/m.

    ``lam_um`` is the wavelength in micrometres (converted to metres here); this
    is the project-standard formula (CLAUDE.md), identical to Yasli's
    ``40*pi/(ln10*lambda)*Im(n_eff)*1e4`` dB/cm.
    """
    neff_imag = np.asarray(neff_imag, dtype=float)
    lam_m = np.asarray(lam_um, dtype=float) * 1e-6
    return 8.686 * (2.0 * np.pi / lam_m) * neff_imag


def load_spectra(run_dirs, prefer_checkpoints: bool = True) -> pd.DataFrame:
    """Concatenate spectra from one or more run directories.

    For each ``run`` we read ``<run>/checkpoints/*.spectra.csv`` when present
    (so a *live* run's completed geometries are picked up incrementally), else
    the merged ``<run>/spectra.csv``. ``run_dirs`` may be a single path or an
    iterable of paths; a provenance column ``run`` records the source.
    """
    if isinstance(run_dirs, (str, os.PathLike)):
        run_dirs = [run_dirs]
    frames = []
    for run in run_dirs:
        run = os.fspath(run)
        # checkpoints live under <run>/checkpoints (single-dir run) or
        # <run>/shard*/checkpoints (sharded parallel run).
        ckpts = sorted(glob.glob(os.path.join(run, "checkpoints", "*.spectra.csv"))
                       + glob.glob(os.path.join(run, "shard*", "checkpoints", "*.spectra.csv")))
        merged = sorted(glob.glob(os.path.join(run, "spectra.csv"))
                        + glob.glob(os.path.join(run, "shard*", "spectra.csv")))
        used = []
        if prefer_checkpoints and ckpts:
            used = ckpts
        elif merged:
            used = merged
        elif ckpts:
            used = ckpts
        if not used:
            raise FileNotFoundError(f"no spectra (checkpoints or spectra.csv) under {run!r}")
        for f in used:
            df = pd.read_csv(f)
            df["run"] = os.path.basename(os.path.normpath(run))
            frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no spectra found in {list(run_dirs)!r}")
    return pd.concat(frames, ignore_index=True)


def build_pointwise(df: pd.DataFrame, selected_only: bool = True,
                    na_max: float | None = None) -> pd.DataFrame:
    """Assemble the pointwise training frame from raw spectra rows.

    Parameters
    ----------
    df : raw spectra (output of :func:`load_spectra`).
    selected_only : keep only the continuity-tracked branch (``is_selected_mode``).
    na_max : if given, drop rows with ``na`` above this operating-band cap (the
        Tier-1 SPR decouples above ~1.40; see ``docs/lambda-window-scope.md``).

    Returns a frame with :data:`FEATURES` + :data:`TARGETS` + ``geometry_group``,
    ``cl_db_per_m`` (derived) and ``core_frac``, with no NaNs in features/targets.
    """
    out = df
    if selected_only:
        if "is_selected_mode" not in out.columns:
            raise KeyError("spectra frame has no 'is_selected_mode' column")
        out = out[out["is_selected_mode"].astype(bool)]
    out = pd.DataFrame({
        "geometry_group": out["geometry_group"].astype(str).values,
        "p_um": _to_float(out["p"]).values,
        "dr": _to_float(out["dr"]).values,
        "tau_nm": _to_float(out["tau"]).values,
        "na": _to_float(out["na"]).values,
        "lam_um": _to_float(out["sweep_value"]).values,
        "neff_real": _to_float(out["neff_real"]).values,
        "neff_imag": _to_float(out["neff_imag"]).values,
        "core_frac": _to_float(out["core_frac"]).values if "core_frac" in out.columns else np.nan,
    })
    if na_max is not None:
        out = out[out["na"] <= na_max + 1e-9]
    out = out.dropna(subset=FEATURES + TARGETS).reset_index(drop=True)
    out["cl_db_per_m"] = confinement_loss_db_per_m(out["neff_imag"].values, out["lam_um"].values)
    return out


def grouped_split(df: pd.DataFrame, fracs=(0.70, 0.15, 0.15), seed: int = 42,
                  group: str = "geometry_group"):
    """Split rows into (train, val, test) with **disjoint geometries**.

    Geometries -- not rows -- are partitioned, so the test set measures
    generalization to structures never seen in training (the requirement in
    ``docs/caae-to-spr-analysis.md``). Deterministic given ``seed``.
    """
    if not np.isclose(sum(fracs), 1.0):
        raise ValueError(f"fracs must sum to 1, got {fracs} -> {sum(fracs)}")
    groups = np.array(sorted(df[group].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    n = len(groups)
    n_tr = int(round(fracs[0] * n))
    n_va = int(round(fracs[1] * n))
    # guard tiny group counts so no split is accidentally empty
    n_tr = min(max(n_tr, 1), n - 2) if n >= 3 else n_tr
    n_va = min(max(n_va, 1), n - n_tr - 1) if n >= 3 else n_va
    tr = set(groups[:n_tr])
    va = set(groups[n_tr:n_tr + n_va])
    te = set(groups[n_tr + n_va:])
    masks = (df[group].isin(tr), df[group].isin(va), df[group].isin(te))
    return tuple(df[m].reset_index(drop=True) for m in masks)
