# Scale-up scope — Tier-1 surrogate training dataset (Step-1, milestones 4–5)

Goal (per `dataset-design.md` §6): produce the real **Tier-1** training set — a
space-filling Sobol sweep of the hex solid-core + external-gold PCF-SPR model, with
**full confinement-loss spectra per (geometry, n_a)**. Start with a ~200-geometry
pilot, **audit label quality**, then scale to thousands. Tier-2/3 are separate.

## Engine readiness — what's already done
- **PML Tier-1 model** → full confinement loss, clean single peaks (commit a6f8d17).
- **Adaptive scout→zoom λ-windows** per (geom, n_a), contract 0.5–2.2 µm: **32/36
  resolved** on the 12-geom pilot (`docs/lambda-window-scope.md`).
- **simserver**: DB-backed queue, **resumable**, stores **all eigenmodes** per
  (geom, n_a, λ), writes a growing CSV after each job.
- Materials validated piecewise + **device-level validation** done (Li et al.).

## Parameter space (`dataset-design.md` §4a)
- **Geometry (3-D Sobol):** `p` ∈ [1.8, 2.6] µm, `dr`=d/Λ ∈ [0.40, 0.75]
  (capped <0.8 so holes stay inside r_clad=1.4·p), `tau` ∈ [30, 60] nm.
- **n_a (job axis):** literature range 1.30–1.45; pilot used {1.33, 1.36, 1.39}.
- **λ:** adaptive per (geom, n_a) via scout→zoom within [0.5, 2.2] µm.

## Measured throughput → wall-clock
~36 (geom, n_a) pairs in **48 min** on the PML model (one worker, cores=8) ⇒
**~80 s/pair** (scout 12 λ + zoom 19 λ). **One COMSOL licence ⇒ one worker ⇒
serial** (confirm seat count; if >1 seat, multiple workers parallelise — the queue
supports it with only a bounded rebuild cost, §9.1).

| budget | pairs | wall-clock (serial) |
|---|---|---|
| 200 geom × 3 n_a | 600 | ~13 h |
| 200 geom × 5 n_a | 1000 | ~22 h |
| 500 geom × 5 n_a | 2500 | ~2.3 days |

Storage is trivial (~pairs × 31 λ × 8 modes rows; 200×5 ≈ 250k rows, a few MB CSV).

## Open decisions (need a call before launch)
1. **Spectrum label (central).** The adaptive scout+zoom *locates* the resonance but
   yields ~31 **non-uniform** λ points/pair. The surrogate predicts the loss
   spectrum, so decide what to store:
   - **A.** Scout+zoom grids as-is — compact, non-uniform (surrogate handles irregular
     grids, or we resample offline).
   - **B. (recommended)** A uniform dense re-sweep (~40–60 pts) over each located
     window — clean surrogate input; +~1.5–2× solves/time.
   - **C.** Scalar labels only (resonance λ + peak CL + FWHM) — smallest/fastest, but
     loses spectral shape → weak for a "predict the spectrum" surrogate.
2. **n_a grid:** 3 (pilot) vs **≥5** (richer sensitivity learning; linear cost).
3. **Geometry budget N** for the first real run: **200** (audit gate), then thousands.
4. **Worker parallelism:** confirm single COMSOL seat ⇒ serial over days.

## Prerequisites before mass production
- **Mesh-convergence study (de-risk #3) — DONE (2026-12-06).** Added an `hmax`
  bulk element-size control to `tier1_builder`; convergence check on 2 geometries
  (default p=2.3 and large p=2.5) at their na=1.33 resonance: **CL changes <0.1%
  from hmax=p/6 to p/32** (element count 11.5k→75.6k). The solution is
  mesh-independent because the geometry-conforming mesh always resolves the thin
  40 nm gold where the loss lives, regardless of bulk hmax — this also retroactively
  validates the earlier default-mesh runs. **Locked `hmax = p/10`** (converged with
  margin, ~35% fewer elements than p/15 → faster at scale).
- **Full-spectra export.** `scout_datagen.py` writes only the resonance *summary*
  (`scout_results.csv`); the per-λ all-modes spectra live in `scout.db`. Add a
  combined flattened spectra CSV (the pilot's `pilot_dataset.csv` shape) as the
  training artifact. Small.
- *(minor, non-blocking)* the 2 tracking-artifact points (g05/g09@1.36) will recur
  occasionally at scale — the family-CL gate + branch seed flag them, acceptable;
  fold per-geometry windows into `run_provenance`.

## Recommended plan
1. **Mesh convergence**: add `hmax` control, 1–2 geom study, lock settings.
2. Make the **spectrum-label + n_a-grid** decisions (tie to the Step-2 surrogate).
3. **200-geometry adaptive pilot** (detached, resumable, ~13–22 h) → **audit**:
   mode-selection sanity, resonance monotonicity (`sensitivity_trustworthy`), peak CL
   within the literature envelope (QC below).
4. If the audit passes → **scale to thousands** (same infra, more Sobol points /
   compute-days).
5. **Step 2 (surrogate).**

## QC / audit gate (milestone 4 — before scaling past 200)
- Per-geometry tracker QC: continuity residual, resonance edge flag, sensitivity
  monotonicity (`sensitivity_trustworthy`), out-of-band family-CL gate.
- Mode-selection spot-checks (core_frac distribution; is the picked mode the core?).
- Loss sanity vs the literature envelope (reported max wavelength sensitivity
  ~3,000–50,000 nm/RIU, §4a) — sims far outside it signal a bug.
