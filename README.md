# pcf-spr-ml

Machine-learning-driven design of **PCF-SPR** (photonic-crystal-fiber surface-plasmon-resonance) sensors — the thesis monorepo: literature corpus, a COMSOL data-generation engine, the parametric sensor model, and the surrogate/designer.

## Layout
- `corpus/` — federated literature harvest + PRISMA screening; curated outputs in `corpus/out/`.
- `docs/` — design docs (`dataset-design.md` is the Step-1 architecture).
- `server/` — the COMSOL job engine (`simserver`): queues jobs, sweeps parameters, stores **all** eigenmodes + provenance, flattens to a dataset.
- `model/` — the parametric Tier-1 COMSOL model: `tier1.py` (factory→server contract) + `tier1_builder.py` (mph/Java builder) + manifest.
- `analysis/` — post-processing (core-mode tracking) + surrogate/designer (Steps 2-3).
- `pipelines/` — data-generation runners (Sobol geometry batches).
- `data/` — datasets (`data/pilot/pilot_dataset.csv`); `.mph` artifacts are gitignored (rebuild via `model/tier1_builder.py`).

## Setup (on the COMSOL host)
```
python3.13 -m venv .venv && ./.venv/bin/pip install -e ".[dev]"
export PATH=~/comsol64/multiphysics/bin:$PATH   # so mph finds COMSOL
./.venv/bin/python -m pytest server/tests model/tests   # 230 tests
```

## Step-1 pipeline
`model/tier1_builder.py` builds the validated parametric `.mph`; `server` registers it with a manifest and mass-produces simulations (λ×n_a sweeps), storing every eigenmode; `pipelines/` drives Sobol geometry batches. See `docs/dataset-design.md`.

## Surrogate (Step 2)
Forward surrogate that replaces the COMSOL solve: `(p, dr, tau, na, λ) → (neff_real, neff_imag)`
on the continuity-tracked mode branch; confinement loss, resonance and sensitivity derive
from it. Code and plan: `analysis/surrogate/` + `docs/surrogate-plan.md`.

Install the ML deps (CPU-only path):
```
./.venv/bin/pip install -e ".[ml]"
```
**GPU (RTX 5090 / Blackwell, sm_120):** torch must come from the CUDA-12.8 index — the
default wheel has no sm_120 kernels and fails at runtime:
```
./.venv/bin/pip install "torch==2.11.0" --index-url https://download.pytorch.org/whl/cu128
```
Verify the GPU actually executes a kernel (not just `torch.cuda.is_available()`):
```
./.venv/bin/python -c "import torch; a=torch.randn(999,999,device='cuda'); print((a@a).sum().item())"
```
Run / compare the models (grouped by geometry → unseen-geometry test):
```
./.venv/bin/python -m analysis.surrogate.baseline data/scout_prod --na-max 1.40   # linear + kNN floor
./.venv/bin/python -m analysis.surrogate.xgb      data/scout_prod --na-max 1.40   # XGBoost baseline
./.venv/bin/python -m analysis.surrogate.neural   data/scout_prod --na-max 1.40   # neural (production), GPU auto
```

> `optics-sensor-research` (a separate repo) is prior conference-paper work, not part of this thesis.
