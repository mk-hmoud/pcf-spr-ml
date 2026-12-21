# Reproducibility & Self-Challenge Protocol

How we make every experiment reproducible, and how the pipeline challenges its
own results against known physics. Audit date: **2026-12-21**.

Legend: ✅ in place · ⚠️ partial · ❌ gap (remediation listed in §3).

---

## 1. Reproducibility audit

| Requirement | Status | Where |
|---|---|---|
| **Fixed random seeds** | ✅ | Sobol `seed=42` (`pipelines/pilot_datagen.py`, `geometry_sampling.py`); `torch.manual_seed` + CPU generator seed (`analysis/surrogate/neural.py`, `resonance.py`); `random_state=seed`, `np.random.default_rng(seed)` across `surrogate/`, default seed 42. |
| **Version-controlled code** | ✅ | Git; feature branches, reviewed-then-merged (`CLAUDE.md`). History from `dcd2b60`. |
| **Recorded config / hyperparameters** | ⚠️ | `metrics.json` records `run_dirs, model, resonance_model, seed, na_max, sensing_na_max, n_rows, n_geom, elapsed_sec`. **Missing:** epochs, ensemble size, cv-k, lr/arch, git SHA, timestamp, library/COMSOL versions. → §3-G1. |
| **Dataset versions** | ❌ | A run records only the dataset *path* (`data/scout_prod`), which **grew during a run** (946→1024 geoms). No content fingerprint → a past result cannot be tied to the exact data it used. → §3-G2 (highest priority). |
| **Saved model checkpoints** | ✅ | `spectrum.pt`, `resonance.pt` per run (`_save_model`, torch `.pt` / pickle `.pkl`). |
| **Logged metrics** | ✅ | `metrics.json` + `report.txt`: every CV mean/std and held-out test number. |
| **Clear experiment identifiers** | ⚠️ | Run-dir name only (e.g. `surrogate_retest_20261220`), chosen by hand. Not stamped into the artifact. → §3-G1. |

**Bottom line.** The *stochastic* reproducibility (seeds, code, checkpoints,
metrics) is solid — rerun the same command on the same data and you get the same
numbers. The gap is **provenance binding**: a run does not yet record *which code
commit* and *which dataset snapshot* produced it, so "reproduce the result from
three weeks ago" currently relies on memory. §3 closes that.

---

## 2. Self-challenge: tests & physics sanity checks (rubric D)

The bar is not "does the Python run" — it is "does changing a physical parameter
produce a physically consistent result, and do we catch it when it doesn't."

### 2.1 What exists ✅

| Layer | Coverage |
|---|---|
| **Unit tests** | 33 test files, 283+ passing (`server/tests` 210, `model/tests`, `analysis/**/tests`, `pipelines/tests`). Run: `./.venv/bin/python -m pytest -q`. |
| **Scientific validation — materials** | Gold Drude-Lorentz vs **Johnson & Christy** (<1% error in k); silica Sellmeier vs **Malitson**; loss formula vs advisor's. `analysis/validation/`. |
| **Scientific validation — device (end-to-end)** | vs **Li et al. 2018** (matched topology/materials): wavelength sensitivity ~5670 vs 5500 nm/RIU (**~3%**), monotonic red-shift, clean PML peaks. `docs/device-validation-li.md`, `test_benchmark.py`. |
| **Physics sanity flags (built in)** | Core-mode continuity residual; **resonance red-shift / monotonicity** → `sensitivity_trustworthy`; resonance **edge-flag** (out-of-window); cross-n_a **resonance-collapse gate**; **core-ness acceptance gate**; circuit-breaker on dead engine (no fake data). `analysis/mode_tracker.py`, `scout_sweep.py`, `scout_qc.py`. |
| **Edge cases** | Empty eigenmode batches (`24fc7e0`); shard recycle on JVM bloat; resumable/crash-atomic checkpoints; scout health/QC tests (`test_scout_health.py`, `test_scout_qc.py`). |
| **Known-physics comparison** | Reproduces the field's **difficulty ordering** n_eff (R²≈0.999) ≫ CL (≈0.99) ≫ sensitivity (≈0.76), matching PLOS One 2025's n_eff≫loss≫sensitivity. A derivative FoM *should* be hardest — observed, not surprising. |

### 2.2 Gaps ⚠️/❌

- ❌ **No standalone physics-assertion test module.** The sanity checks above live
  inside the datagen/QC path; there is no single `test_physics_sanity.py` that
  asserts invariants on any dataset and **fails loudly** when violated. Candidate
  invariants (all independently known to hold):
  - `0 < core_frac ≤ 1`; selected core mode `neff_real < n_silica(λ)` and `> n_analyte`.
  - `neff_imag ≥ 0` (passive media) ⇒ `CL ≥ 0`.
  - Resonance λ **red-shifts with n_a** in the core/transition bands (allow the
    documented low-pitch blue-shift as an explicit exception, memory `spr-smallpitch-blueshift`).
  - CL has **one** dominant core-mode peak per spectrum (not zero, not many).
  - Sensitivity sign/magnitude within physical envelope (flag |S| > ~5×10⁴ nm/RIU).
  → remediation §3-G3.
- ⚠️ Continuity tracker fails on **multi-SPP** devices (Li validation used a
  core-branch loss-peak extractor); folding that into the main harness is tracked.

---

## 3. Remediation (gap-fixes)

Ordered by value. **G1–G2 are small, high-leverage, and proposed for approval**
(they touch `analysis/surrogate/train.py` and add a helper); G3 is a new test module.

### G2 (highest) — bind each run to a dataset snapshot
Record, in `metrics.json`, a **dataset fingerprint**: the sorted list of
contributing `*.results.csv`/`*.spectra.csv` with per-file mtime+size (cheap) or a
SHA-256 over them (strong), plus `n_geom`/`n_rows` (already captured). This makes
"the dataset as of this run" unambiguous even though `data/scout_prod` keeps
growing. **Then** tag frozen snapshots: when the run completes 1024 geoms, create
an immutable tag (`dataset-v1-tier1-1024`) and reference it by name thereafter.

### G1 — stamp provenance into every run artifact
Add to `rep` in `run_training`: `git_commit` (`git rev-parse HEAD` + dirty flag),
`timestamp` (UTC ISO), `run_id` (e.g. `{date}-{git_short}-{seed}`), the **full**
hyperparameter set (epochs, ensemble, cv-k, lr, batch, arch widths), and
`versions` (python, torch, numpy, COMSOL 6.4). Low-risk, additive to the report.

### G3 — a dedicated physics-sanity test module
`analysis/tests/test_physics_sanity.py`: assert the §2.2 invariants against any
run directory; wire into CI/pytest so a physics-violating dataset fails the suite,
not just a non-executing script.

### G4 — one-command reproduce
A short `REPRODUCE.md` / make target per headline result: exact command, the
dataset tag, expected metrics ± tolerance. "Take an experiment and reproduce it"
becomes a single invocation.

---

## 4. How to reproduce a surrogate result today (current best practice)

```bash
cd /home/mk-hmoud/pcf-spr-ml
export PATH=~/comsol64/multiphysics/bin:$PATH          # only if driving COMSOL
git log -1 --format='%H %ci'                           # record the code commit
./.venv/bin/python -m analysis.surrogate.train \
    data/scout_prod --out analysis/out/<run_id> \
    --model neural --resonance-model mlp --cv 5 \
    --ensemble 3 --epochs 300 --device cuda --seed 42
# → <run_id>/metrics.json, report.txt, spectrum.pt, resonance.pt
```

Same seed + same data snapshot + same commit ⇒ same numbers. Until G1–G2 land,
**record the git commit and the dataset state (n_geom/n_rows, or a tag) by hand**
alongside the run.

---

## 5. Cross-references
- Scientific decisions & references: `docs/scientific-ground-truth.md`
- Decision history: `RESEARCH_DECISIONS.md`
- Dataset architecture: `docs/dataset-design.md`
- Datagen survival: memory `datagen-survival-linger`
