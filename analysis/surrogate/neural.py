"""Neural forward surrogate (PyTorch) -- the production model.

Chosen over trees because Step 3 (inverse design) runs the surrogate in a
gradient-based feedback loop: a neural net is differentiable end to end, so the
designer can backprop geometry <- d(objective)/d(geometry). Design points:

* **Fourier features** on the coordinate inputs (``na``, ``lambda``): a plain MLP
  has spectral bias and smears the sharp SPR resonance; random Fourier features
  are the standard fix for high-frequency targets.
* **target standardization**: ``neff_imag`` ~1e-3 while ``neff_real`` ~1.44, so
  both targets are z-scored before the MSE or the loss ignores the imaginary part.
* **deep ensemble**: train K nets from different seeds; the mean is the prediction
  and the spread is the predictive uncertainty the designer needs (CAAE-analysis
  requirement). K=1 is a single net.

    python -m analysis.surrogate.neural data/scout_shakedown3 --na-max 1.40 --epochs 300
"""
from __future__ import annotations

import argparse

import numpy as np

from analysis.surrogate.dataset import FEATURES, TARGETS
from analysis.surrogate.evaluate import prepare, print_report, score

# coordinate inputs that carry the sharp (resonant / derivative) structure
_COORD = ["na", "lam_um"]


def _torch():
    import torch  # imported lazily so the rest of the package needs no torch
    return torch


class _ZScore:
    """numpy z-score transform fit on training data."""

    def fit(self, A):
        A = np.asarray(A, float)
        self.mean_ = A.mean(0)
        self.std_ = A.std(0)
        self.std_[self.std_ == 0] = 1.0
        return self

    def forward(self, A):
        return (np.asarray(A, float) - self.mean_) / self.std_

    def inverse(self, A):
        return np.asarray(A, float) * self.std_ + self.mean_


class _Net:
    """A single Fourier-feature MLP mapping FEATURES -> standardized TARGETS."""

    def __init__(self, n_fourier=64, fourier_scale=4.0, width=128, depth=3,
                 lr=2e-3, epochs=300, batch=4096, patience=30, device=None, seed=0):
        self.cfg = dict(n_fourier=n_fourier, fourier_scale=fourier_scale,
                        width=width, depth=depth, lr=lr, epochs=epochs,
                        batch=batch, patience=patience, seed=seed)
        torch = _torch()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def _build(self, n_in):
        torch = _torch()
        nn = torch.nn
        c = self.cfg
        torch.manual_seed(c["seed"])
        # fixed Gaussian random Fourier basis over the standardized coordinate dims
        self.B_ = torch.randn(len(_COORD), c["n_fourier"]) * c["fourier_scale"]
        layers, d = [], n_in + 2 * c["n_fourier"]
        for _ in range(c["depth"]):
            layers += [nn.Linear(d, c["width"]), nn.SiLU()]
            d = c["width"]
        layers += [nn.Linear(d, len(TARGETS))]
        return nn.Sequential(*layers)

    def _featurize(self, Xs_t):
        torch = _torch()
        coord = Xs_t[:, [FEATURES.index(c) for c in _COORD]]
        proj = 2 * np.pi * coord @ self.B_.to(Xs_t)
        return torch.cat([Xs_t, torch.sin(proj), torch.cos(proj)], dim=1)

    def fit(self, train, val):
        torch = _torch()
        c = self.cfg
        self.xs_ = _ZScore().fit(train[FEATURES].to_numpy())
        self.ys_ = _ZScore().fit(train[TARGETS].to_numpy())
        dev = self.device

        def to_t(df):
            X = torch.tensor(self.xs_.forward(df[FEATURES].to_numpy()), dtype=torch.float32, device=dev)
            Y = torch.tensor(self.ys_.forward(df[TARGETS].to_numpy()), dtype=torch.float32, device=dev)
            return X, Y

        Xtr, Ytr = to_t(train)
        Xva, Yva = to_t(val)
        self.net_ = self._build(len(FEATURES)).to(dev)
        self.B_ = self.B_.to(dev)
        opt = torch.optim.Adam(self.net_.parameters(), lr=c["lr"])
        lossf = torch.nn.MSELoss()
        best, best_state, wait = float("inf"), None, 0
        n = len(Xtr)
        g = torch.Generator(device="cpu").manual_seed(c["seed"])
        for _ in range(c["epochs"]):
            self.net_.train()
            perm = torch.randperm(n, generator=g).to(dev)
            for i in range(0, n, c["batch"]):
                idx = perm[i:i + c["batch"]]
                opt.zero_grad()
                loss = lossf(self.net_(self._featurize(Xtr[idx])), Ytr[idx])
                loss.backward()
                opt.step()
            self.net_.eval()
            with torch.no_grad():
                vl = float(lossf(self.net_(self._featurize(Xva)), Yva))
            if vl < best - 1e-6:
                best, wait = vl, 0
                best_state = {k: v.detach().clone() for k, v in self.net_.state_dict().items()}
            else:
                wait += 1
                if wait >= c["patience"]:
                    break
        if best_state is not None:
            self.net_.load_state_dict(best_state)
        self.best_val_ = best
        return self

    def predict(self, X):
        torch = _torch()
        self.net_.eval()
        with torch.no_grad():
            Xs = torch.tensor(self.xs_.forward(np.asarray(X, float)),
                              dtype=torch.float32, device=self.device)
            out = self.net_(self._featurize(Xs)).cpu().numpy()
        return self.ys_.inverse(out)

    def _get_state(self) -> dict:
        """Everything needed to reconstruct a fitted net (no re-training)."""
        return {
            "cfg": dict(self.cfg),
            "net": {k: v.detach().cpu() for k, v in self.net_.state_dict().items()},
            "B": self.B_.detach().cpu(),
            "xs": (self.xs_.mean_, self.xs_.std_),
            "ys": (self.ys_.mean_, self.ys_.std_),
            "best_val": getattr(self, "best_val_", None),
        }

    def _set_state(self, d: dict, device=None):
        torch = _torch()
        self.cfg = dict(d["cfg"])
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net_ = self._build(len(FEATURES)).to(self.device)
        self.net_.load_state_dict({k: v.to(self.device) for k, v in d["net"].items()})
        self.B_ = d["B"].to(self.device)
        self.xs_ = _ZScore(); self.xs_.mean_, self.xs_.std_ = d["xs"]
        self.ys_ = _ZScore(); self.ys_.mean_, self.ys_.std_ = d["ys"]
        self.best_val_ = d.get("best_val")
        return self


class NeuralSurrogate:
    """Deep ensemble of :class:`_Net` (K>=1). Mean = prediction, std = uncertainty."""

    def __init__(self, ensemble=1, seed=42, **net_kw):
        self.members = [_Net(seed=seed + i, **net_kw) for i in range(ensemble)]

    def fit(self, train, val):
        for m in self.members:
            m.fit(train, val)
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.members], axis=0)

    def predict_with_uncertainty(self, X):
        preds = np.stack([m.predict(X) for m in self.members])  # (K, n, 2)
        return preds.mean(0), preds.std(0)

    def save(self, path):
        """Serialize the fitted ensemble to a single file (torch.save)."""
        torch = _torch()
        torch.save({"kind": "neural", "features": FEATURES, "targets": TARGETS,
                    "members": [m._get_state() for m in self.members]}, path)

    @classmethod
    def load(cls, path, device=None):
        torch = _torch()
        blob = torch.load(path, map_location="cpu", weights_only=False)
        if blob.get("kind") != "neural":
            raise ValueError(f"{path} is not a neural surrogate ({blob.get('kind')})")
        self = cls.__new__(cls)
        self.members = []
        for st in blob["members"]:
            m = _Net.__new__(_Net)
            m._set_state(st, device=device)
            self.members.append(m)
        return self


def evaluate(run_dirs, na_max=None, seed=42, ensemble=1, epochs=300, device=None, **kw):
    splits = prepare(run_dirs, na_max=na_max, seed=seed)
    _, train, val, test = splits
    model = NeuralSurrogate(ensemble=ensemble, seed=seed, epochs=epochs,
                            device=device, **kw).fit(train, val)
    reg, phys = score(test, model.predict(test[FEATURES].to_numpy()))
    dev = model.members[0].device
    vmse = np.mean([m.best_val_ for m in model.members])
    print_report("NEURAL SURROGATE (production; grouped -> unseen-geometry test)",
                 reg, phys, splits=splits,
                 extra=f"device={dev}  ensemble={ensemble}  epochs<={epochs}  "
                       f"val-MSE(std targets)={vmse:.4f}"
                       + (f"  operating-band cap na<={na_max}" if na_max else ""))
    return model, reg, phys


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--na-max", type=float, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ensemble", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--device", default=None, help="cuda / cpu (default: auto)")
    args = ap.parse_args()
    evaluate(args.run_dirs, na_max=args.na_max, seed=args.seed,
             ensemble=args.ensemble, epochs=args.epochs, device=args.device)


if __name__ == "__main__":
    import os
    import sys
    _REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if _REPO not in sys.path:
        sys.path.insert(0, _REPO)
    main()
