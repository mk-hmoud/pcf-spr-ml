# Step 2 — forward surrogate: plan & status

Replace a COMSOL mode analysis with a fast regressor so the inverse designer
(Step 3) can score candidates in a feedback loop. Per `docs/caae-to-spr-analysis.md`
(§"load-bearing regardless of route"), **all three generative routes need the same
forward surrogate first**, and it must be *spectrum-level, evaluated on unseen
geometries, and ideally uncertainty-aware.* Build the surrogate, then decide the
generative route once we can see how accurate the scorer actually is.

Code: `analysis/surrogate/` (`dataset.py`, `metrics.py`, `baseline.py`, `tests/`).
All pure numpy/pandas/scipy — no heavy ML dependency yet, so the pipeline runs in
seconds and does not compete with the live data-generation job for memory.

## Target contract (v1)

| | |
|---|---|
| **Inputs** | `p` [µm], `dr`, `tau` [nm], `na`, `lambda` [µm] — `FEATURES` |
| **Outputs** | `neff_real`, `neff_imag` of the continuity-tracked ("selected") branch — `TARGETS` |
| **Derived** | confinement loss `CL = 8.686·(2π/λ)·Im(neff)`; resonance λ = peak of CL; sensitivity `S = dλ_peak/dna` |
| **Branch** | the `is_selected_mode` branch only — the physically meaningful, consistently-defined target across the SPR anti-crossing (raw `mode_index` is a per-solve sorting artifact) |
| **Split** | **grouped by `geometry_group`** — train/val/test hold disjoint geometries, so the test set measures generalization to *unseen structures* (what the designer needs) |

Why pointwise `neff` rather than a whole-curve regressor: it is *spectrum-level*
(query any λ to rebuild the full CL spectrum) while staying a simple tabular
regression, and CL / resonance / sensitivity all derive analytically from it —
matching the dataset contract (CL & sensitivity are never stored as labels).

Data volume: ~6.1k selected-branch rows per 40 geoms → **~157k rows at 1024 geoms**.

## Accuracy bar to beat (PLOS One 2025, same device class)

| Quantity | Published test R² | Note |
|---|---|---|
| `neff` (smooth) | 0.998 | easiest |
| confinement loss (resonant) | 0.961 | |
| sensitivity (derivative) | 0.868 | **the hard one** |

`metrics.py` reports all three plus, for the sensitivity problem (Obstacle 5 —
sensitivity is a finite difference across `na`, so differencing amplifies noise
unless per-`na` errors are *correlated*), the **cross-`na` shared-offset fraction**
of the resonance-wavelength residual: a high offset fraction means the error
cancels in the `na`-difference and sensitivity is recoverable even when absolute
λ error is non-trivial.

## Baseline floor (validated on shakedown3, grouped split, `na ≤ 1.40`)

Zero-dependency reference models establish the floor and exercise the whole
harness end to end (`python -m analysis.surrogate.baseline data/scout_shakedown3 --na-max 1.40`):

| model | neff_real R² | neff_imag R² | CL R² |
|---|---|---|---|
| linear LSQ | 0.93 | 0.52 | 0.61 |
| kNN (k=8) | 0.87 | 0.65 | 0.73 |

So even trivial models get `neff_real` most of the way, while the **resonant
`neff_imag`/CL has large headroom** to the 0.96 bar — exactly where a real model
earns its keep. (shakedown3 is only 40 geoms / 6 test geoms — indicative, not final.)

## Open question surfaced during the build (needs a decision before the sensitivity metric is trusted)

On shakedown3, **every `(geom, na)` in the test split is "edge-pinned"**: the
*selected branch's* loss peaks at the zoom-window boundary, so resonance λ (and
sensitivity) cannot be read from it — the metric honestly reports
`n_edge_excluded` and NaN rather than a false perfect score. This is Obstacle 4
(mode ambiguity) + the known λ-window edge-pinning (`docs/lambda-window-scope.md`):
the *scout's* resonance (max CL over **all** modes) is interior, but the
*continuity-tracked core branch's* own loss can peak elsewhere. **Decision needed:**
is the surrogate's loss-spectrum target (a) the tracked core-branch loss, or (b)
the max-over-modes CL the scout uses? (b) matches the measured device spectrum and
the pipeline's own `resonance_lam`; (a) is a single smooth branch, easier to learn.
Likely answer: predict per-mode `neff` for the tracked branch **and** carry the
max-over-modes CL as the resonance reference — revisit on the real PML dataset,
which may be far less edge-pinned than pre-PML shakedown3.

## Model roadmap (heavy fitting deferred until the dataset is done / resources free)

1. **Now (done):** dataset loader (reads live checkpoints incrementally), grouped
   splits, metrics, baselines, tests. Reusable regardless of model family.
2. **Primary candidate — gradient-boosted trees** (XGBoost/LightGBM): strong
   tabular accuracy on ~157k×5, fast, light, quantile heads give uncertainty.
   First model to try against the three-R² bar.
3. **Uncertainty variants:** GP (sparse/inducing-point — exact GP won't scale to
   157k; the Physica Scripta 2026 SOTA uses a GP surrogate) or a deep ensemble.
4. Decide the Step-3 generative route **only after** seeing the sensitivity R²: if
   it lands near 0.87, Option A (hybrid representation) is the only viable one.

Dependencies for step 2+ are not yet installed (only numpy/pandas/scipy present) —
add `scikit-learn`/`xgboost` when we start fitting, not before (keeps the
data-generation environment minimal while it runs).
