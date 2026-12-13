"""Synthetic adaptive-sweep spectra for tests and smoke runs (no COMSOL).

Fabricates an all-modes-style frame with a single ``is_selected_mode`` branch
whose confinement loss is a Gaussian in wavelength that red-shifts with ``na`` at
a per-geometry rate, so grouped splits, resonance extraction and sensitivity all
have ground truth. Deterministic given ``seed``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def synthetic_spectra(n_geom=8, n_na=3, n_lam=21, seed=0, interior=True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for gi in range(n_geom):
        p = 1.8 + 0.1 * gi
        dr = 0.40 + 0.02 * gi
        tau = 30.0 + gi
        slope = 2.0 + 0.15 * gi  # per-geometry wavelength sensitivity (um/RIU)
        for na in np.linspace(1.33, 1.40, n_na):
            lam0 = (1.2 if interior else 1.0) + slope * (na - 1.33)
            lams = np.linspace(1.0, 1.5, n_lam)
            bell = np.exp(-((lams - lam0) ** 2) / (2 * 0.03 ** 2))
            loss = 0.01 * bell + 1e-5
            nr = 1.44 - 0.01 * (lams - 1.0) + 0.002 * gi
            # core confinement dips at resonance (mode hybridizes with the SPP)
            cfrac = 0.85 - 0.30 * bell
            for lam, im, r, cf in zip(lams, loss, nr, cfrac):
                for mode, sel, imag, c in [(0, False, 1e-6, 0.10), (1, True, im, cf)]:
                    rows.append(dict(
                        geometry_group=f"g{gi:02d}_p{p:.3f}", p=f"{p:.4f}[um]",
                        dr=dr, tau=f"{tau:.1f}[nm]", na=na, sweep_value=lam,
                        mode_index=mode, is_selected_mode=sel,
                        neff_real=r, neff_imag=imag, core_frac=c))
    _ = rng  # reserved for optional noise
    return pd.DataFrame(rows)
