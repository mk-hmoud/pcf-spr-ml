"""Direct resonance / sensitivity surrogate: (p, dr, tau, na) -> resonance_lambda.

Why a separate model from the spectral surrogate (``neural.py``/``xgb.py``):
the SPR resonance the scout reports is the dominant confinement-loss peak **on
the continuity-tracked branch**, located by masking branch-jump points using the
cross-wavelength continuity *residual*. That residual is a multi-mode tracking
quantity -- it is not stored in the dataset and cannot be recovered from the
predicted selected-branch spectrum. We verified this empirically: deriving the
resonance from the *ground-truth* spectra (the best case for any spectral
surrogate) gives a negative sensitivity R^2 with every locator tried, whereas a
direct regression onto the scout's trustworthy resonance labels generalizes
(positive, unseen-geometry sensitivity R^2). See the session notes / the
spr-collapse-high-na memo.

So this model learns the scout's resonance wavelength directly as a smooth
function of geometry + analyte, and the **wavelength sensitivity** S =
d(resonance_lambda)/d(na) is read off its predictions over the n_a grid. The
production model is a small differentiable MLP (torch) so Step 3 can backprop a
sensitivity target to geometry; a gradient-boosted baseline is available too.

Labels: only ``status == 'resolved'`` rows in the sensing band (na <=
SENSING_NA_MAX), the core-trustworthy resonances -- the collapse regime above the
band is excluded (its located remnant is not a sensing resonance).
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from analysis.surrogate.dataset import SENSING_NA_MAX, _to_float

#: inputs to the resonance model (geometry + analyte; no wavelength -- the model
#: *predicts* the resonance wavelength)
RES_FEATURES = ["p_um", "dr", "tau_nm", "na"]
#: outputs: the resonance wavelength (um) and its peak confinement loss (dB/m)
RES_TARGETS = ["resonance_lam_um", "cl_peak_db_per_m"]


def build_resonance_labels(run_dirs, sensing_na_max: float | None = SENSING_NA_MAX,
                           status_keep=("resolved",)) -> pd.DataFrame:
    """Collect the scout's trustworthy resonance labels into a training frame.

    Reads every ``*.results.csv`` under the run dirs (sharded or single-dir),
    keeps the resolved sensing-band rows, and parses p/dr/tau from the
    geometry_group name. Returns one row per (geometry, na)."""
    files = []
    for d in run_dirs:
        files += glob.glob(os.path.join(d, "shard*", "checkpoints", "*.results.csv"))
        files += glob.glob(os.path.join(d, "checkpoints", "*.results.csv"))
    frames = []
    for f in sorted(set(files)):
        try:
            frames.append(pd.read_csv(f))
        except (pd.errors.EmptyDataError, OSError):
            continue
    if not frames:
        return pd.DataFrame(columns=["geometry_group"] + RES_FEATURES + RES_TARGETS)
    df = pd.concat(frames, ignore_index=True)
    df = df[df["status"].isin(status_keep)].copy()
    if sensing_na_max is not None:
        df = df[_to_float(df["na"]) <= sensing_na_max + 1e-9]
    gg = df["geometry_group"].astype(str)
    out = pd.DataFrame({
        "geometry_group": gg.values,
        "p_um": gg.str.extract(r"_p([\d.]+)")[0].astype(float).values,
        "dr": gg.str.extract(r"dr([\d.]+)")[0].astype(float).values,
        "tau_nm": gg.str.extract(r"tau([\d.]+)")[0].astype(float).values,
        "na": _to_float(df["na"]).values,
        "resonance_lam_um": _to_float(df["resonance_lam"]).values,
        "cl_peak_db_per_m": _to_float(df["cl_db_per_m"]).values,
    })
    return out.dropna(subset=RES_FEATURES + ["resonance_lam_um"]).reset_index(drop=True)


def sensitivity_per_geom(df: pd.DataFrame, lam_col="resonance_lam_um",
                         min_na: int = 3) -> pd.DataFrame:
    """Wavelength sensitivity S = d(lambda)/d(na) [nm/RIU] per geometry, as the
    least-squares slope over its n_a points (>= ``min_na`` required)."""
    out = []
    for g, sub in df.groupby("geometry_group"):
        sub = sub.sort_values("na")
        if sub[lam_col].notna().sum() >= min_na and sub["na"].nunique() >= min_na:
            na = sub["na"].to_numpy(float)
            lam_nm = sub[lam_col].to_numpy(float) * 1000.0
            out.append({"geometry_group": g,
                        "sensitivity_nm_per_riu": float(np.polyfit(na, lam_nm, 1)[0]),
                        "n_na": int(sub["na"].nunique())})
    return pd.DataFrame(out)


class _ResScaler:
    def fit(self, A):
        A = np.asarray(A, float)
        self.m_, self.s_ = A.mean(0), A.std(0)
        self.s_[self.s_ == 0] = 1.0
        return self

    def fwd(self, A):
        return (np.asarray(A, float) - self.m_) / self.s_

    def inv(self, A):
        return np.asarray(A, float) * self.s_ + self.m_


class ResonanceMLP:
    """Small differentiable MLP (p,dr,tau,na) -> standardized RES_TARGETS.

    Differentiable end to end so Step 3 can backprop a sensitivity objective to
    geometry. Targets z-scored (resonance ~1.5 um, CL ~1e4 dB/m differ by orders
    of magnitude). Early-stopped on the validation geometries."""

    def __init__(self, width=128, depth=3, lr=2e-3, epochs=400, patience=40,
                 batch=2048, device=None, seed=0):
        self.cfg = dict(width=width, depth=depth, lr=lr, epochs=epochs,
                        patience=patience, batch=batch, seed=seed)
        import torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def _build(self, n_in, n_out):
        import torch.nn as nn
        c = self.cfg
        layers, d = [], n_in
        for _ in range(c["depth"]):
            layers += [nn.Linear(d, c["width"]), nn.SiLU()]
            d = c["width"]
        layers += [nn.Linear(d, n_out)]
        return nn.Sequential(*layers)

    def fit(self, train, val):
        import torch
        c = self.cfg
        torch.manual_seed(c["seed"])
        self.xs_ = _ResScaler().fit(train[RES_FEATURES].to_numpy())
        self.ys_ = _ResScaler().fit(train[RES_TARGETS].to_numpy())
        dev = self.device

        def to_t(df):
            X = torch.tensor(self.xs_.fwd(df[RES_FEATURES].to_numpy()),
                             dtype=torch.float32, device=dev)
            Y = torch.tensor(self.ys_.fwd(df[RES_TARGETS].to_numpy()),
                             dtype=torch.float32, device=dev)
            return X, Y

        Xtr, Ytr = to_t(train)
        Xva, Yva = to_t(val)
        self.net_ = self._build(len(RES_FEATURES), len(RES_TARGETS)).to(dev)
        opt = torch.optim.Adam(self.net_.parameters(), lr=c["lr"])
        lossf = torch.nn.MSELoss()
        best, best_state, wait = float("inf"), None, 0
        g = torch.Generator(device="cpu").manual_seed(c["seed"])
        n = len(Xtr)
        for _ in range(c["epochs"]):
            self.net_.train()
            perm = torch.randperm(n, generator=g).to(dev)
            for i in range(0, n, c["batch"]):
                idx = perm[i:i + c["batch"]]
                opt.zero_grad()
                loss = lossf(self.net_(Xtr[idx]), Ytr[idx])
                loss.backward()
                opt.step()
            self.net_.eval()
            with torch.no_grad():
                vl = float(lossf(self.net_(Xva), Yva))
            if vl < best - 1e-7:
                best, wait = vl, 0
                best_state = {k: v.detach().clone()
                              for k, v in self.net_.state_dict().items()}
            else:
                wait += 1
                if wait >= c["patience"]:
                    break
        if best_state is not None:
            self.net_.load_state_dict(best_state)
        self.best_val_ = best
        return self

    def predict(self, X):
        import torch
        self.net_.eval()
        with torch.no_grad():
            Xs = torch.tensor(self.xs_.fwd(np.asarray(X, float)),
                              dtype=torch.float32, device=self.device)
            out = self.net_(Xs).cpu().numpy()
        return self.ys_.inv(out)

    def save(self, path):
        import torch
        torch.save({"kind": "resonance_mlp", "features": RES_FEATURES,
                    "targets": RES_TARGETS, "cfg": dict(self.cfg),
                    "net": {k: v.detach().cpu() for k, v in self.net_.state_dict().items()},
                    "xs": (self.xs_.m_, self.xs_.s_),
                    "ys": (self.ys_.m_, self.ys_.s_),
                    "best_val": getattr(self, "best_val_", None)}, path)

    @classmethod
    def load(cls, path, device=None):
        import torch
        blob = torch.load(path, map_location="cpu", weights_only=False)
        if blob.get("kind") != "resonance_mlp":
            raise ValueError(f"{path} is not a resonance MLP ({blob.get('kind')})")
        self = cls.__new__(cls)
        self.cfg = dict(blob["cfg"])
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net_ = self._build(len(RES_FEATURES), len(RES_TARGETS)).to(self.device)
        self.net_.load_state_dict({k: v.to(self.device) for k, v in blob["net"].items()})
        self.xs_ = _ResScaler(); self.xs_.m_, self.xs_.s_ = blob["xs"]
        self.ys_ = _ResScaler(); self.ys_.m_, self.ys_.s_ = blob["ys"]
        self.best_val_ = blob.get("best_val")
        return self


class GBMResonance:
    """Gradient-boosted-tree baseline (one regressor per target). Not
    differentiable -- a strong non-neural reference for the resonance task."""

    def __init__(self, n_estimators=400, max_depth=3, learning_rate=0.05, seed=0):
        self.kw = dict(n_estimators=n_estimators, max_depth=max_depth,
                       learning_rate=learning_rate, random_state=seed)

    def fit(self, train, val=None):
        from sklearn.ensemble import GradientBoostingRegressor
        Xtr = train[RES_FEATURES].to_numpy()
        self.models_ = []
        for t in RES_TARGETS:
            m = GradientBoostingRegressor(**self.kw)
            m.fit(Xtr, train[t].to_numpy())
            self.models_.append(m)
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        return np.column_stack([m.predict(X) for m in self.models_])


def evaluate_resonance(labels: pd.DataFrame, model_factory, k: int = 5,
                       seed: int = 42, min_na: int = 3) -> tuple[pd.DataFrame, dict]:
    """Grouped K-fold CV for a resonance model. Per fold: resonance-lambda MAE
    and sensitivity R^2 (per-geometry slope, predicted vs scout-label). Returns
    ``(per_fold_df, summary)`` with mean/std."""
    from analysis.surrogate.cv import grouped_kfold
    from analysis.surrogate.metrics import r2_score
    from analysis.surrogate.cv import _inner_split

    folds = grouped_kfold(labels["geometry_group"], k, seed)
    true_s = sensitivity_per_geom(labels, min_na=min_na).set_index("geometry_group")
    rows = []
    for i, test_geoms in enumerate(folds):
        is_test = labels["geometry_group"].astype(str).isin(test_geoms)
        test, rest = labels[is_test], labels[~is_test]
        train, val = _inner_split(rest, 0.15, seed + i)
        model = model_factory().fit(train, val)
        pred = model.predict(test[RES_FEATURES].to_numpy())
        tp = test.copy()
        tp["resonance_lam_um"] = pred[:, RES_TARGETS.index("resonance_lam_um")]
        mae_nm = float((tp["resonance_lam_um"].to_numpy()
                        - test["resonance_lam_um"].to_numpy()).__abs__().mean() * 1000)
        pred_s = sensitivity_per_geom(tp, min_na=min_na).set_index("geometry_group")
        common = [g for g in pred_s.index if g in true_s.index]
        if len(common) > 1:
            sr2 = r2_score(true_s.loc[common, "sensitivity_nm_per_riu"].to_numpy(),
                           pred_s.loc[common, "sensitivity_nm_per_riu"].to_numpy())
        else:
            sr2 = float("nan")
        rows.append({"fold": i, "resonance_lam_mae_nm": mae_nm,
                     "sensitivity_r2": sr2, "n_test_geom": test["geometry_group"].nunique(),
                     "n_sens_geom": len(common)})
    df = pd.DataFrame(rows)
    summary = {m: (float(np.nanmean(df[m])), float(np.nanstd(df[m])))
               for m in ["resonance_lam_mae_nm", "sensitivity_r2"]}
    return df, summary
