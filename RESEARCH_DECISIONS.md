# Research Decision Log

Chronological record of every **significant** research/engineering decision, so a
decision from months ago can be understood and defended. Newest first.

**Entry template**

```
### [ID] YYYY-MM-DD — <one-line decision>   ·   status: active | superseded | deferred
**Decision.** what we did.
**Why.** the reasoning.
**Alternatives / rejected.** what else was considered and why not.
**Evidence.** commit(s) / doc / test that pin it.
```

**Status legend.** `active` = in force; `superseded` = replaced (points to successor);
`deferred` = decided-to-postpone, with trigger.

> This log was **backfilled 2026-12-21** from git history (`dcd2b60`…`35438be`),
> `CLAUDE.md`, and `docs/`. Entries before that date are reconstructed from commit
> messages and findings docs — faithful to the recorded rationale, not invented.
> From here on, add an entry **in the same commit** as the decision it records.

---

### [D-024] 2026-12-21 — Adopt the advisor's rigor protocol (ground-truth, reproducibility, decision log) · active
**Decision.** Stand up three audit artifacts: `docs/scientific-ground-truth.md`
(every scientific decision with reference + verification status), `docs/reproducibility.md`
(reproducibility audit + protocol + validation/self-challenge inventory), and this log.
**Why.** Advisor requirement: no scientific assumption without evidence; every
experiment reproducible; every major decision recorded. Thesis-grade auditability.
**Alternatives / rejected.** Leaving the rigor implicit across code/docs — rejected:
not auditable by a committee, and gaps (dataset versioning, provenance) stay hidden.
**Evidence.** `docs/scientific-ground-truth.md`, `docs/reproducibility.md`, this file.

### [D-023] 2026-12-20 — Keep the low-pitch "explore" band but treat it as a distinct regime · active
**Decision.** Retain pitch stratum [1.8–2.0] µm in the design space; characterise
its weak sensitivity-prediction separately rather than dropping it or forcing one
model to fit it.
**Why.** Out-of-fold breakdown: core/transition sens-R²≈0.73/0.78 but explore≈0.66
with ~3× MAE and 48% blue-shift (negative S) — a real, under-sampled physics regime,
not a bug. The inverse designer targets high sensitivity, which lives in core/transition.
**Alternatives / rejected.** (a) Drop low pitch — rejected, loses physics coverage;
(b) one monotone sensitivity head — rejected, mixes red/blue-shift regimes.
**Confirmed 2026-12-21 (dataset v1, 1024 geoms).** The "finish the run first"
prediction held: with explore grown 65→102 (≥3-n_a) geoms, its sensitivity R²
rose **0.66→0.86** (MAE 1554→1061, res MAE 45.6→36.1 nm) — from the *worst*
stratum to the *best*. Overall CV sensitivity R² 0.763→**0.826**. So the weakness
was **under-sampling, not intrinsic physics**; the residual *absolute* error in
explore (MAE 1061) reflects its genuinely wide/bimodal true-S (46% blue-shift),
which the λ-window de-censoring + regime-aware steps target next — not the R².
**Evidence.** memory `spr-smallpitch-blueshift`; prior retest
`analysis/out/surrogate_retest_20261220/`; v1 retest + breakdown
`analysis/out/surrogate_v1_1024/` (`metrics.json`, `stratum_sensitivity.md`).

### [D-022] 2026-12-16 — Datagen survives logout/crash/reboot via systemd user service + linger · active
**Decision.** Run datagen under a systemd **user** unit with lingering enabled, on
top of crash-atomic checkpoints + an auto-relaunch watchdog.
**Why.** Shared lab box reaps jobs on logout and reboots often (confirmed cause:
evening power outages). Must survive unattended.
**Alternatives / rejected.** `nohup`/`tmux` — rejected, don't survive reboot;
root systemd — rejected, no sudo.
**Evidence.** `05be390`; memory `datagen-survival-linger`; `pipelines/scout_watchdog.sh`.

### [D-021] 2026-12-14 — Interleave sampler strata so any run prefix is representative · active
**Decision.** Emit Sobol geometries round-robin across pitch strata (not stratum
block by block), each stratum a scrambled Sobol with a seed offset.
**Why.** Datagen gets interrupted constantly; a prefix of the run must already span
the pitch range so partial data is usable and unbiased.
**Alternatives / rejected.** Sequential strata — rejected, early stop → only high
pitch (exactly what happened in an early run: 581 core / 5 transition / 0 explore).
**Evidence.** `f18628f`; `pipelines/geometry_sampling.py`.

### [D-020] 2026-12-14 — Auto-recycle a shard whose COMSOL JVM bloats · active
**Decision.** Watchdog restarts a shard process when its RSS crosses a cap.
**Why.** The COMSOL/JVM worker leaks memory over a long sweep on a RAM-contended box.
**Alternatives / rejected.** One long-lived process — rejected, OOM risk on shared 30 GB.
**Evidence.** `b8a2f5c`, `39c2006` (RSS time-series logging).

### [D-019] 2026-12-13 — Surrogate uses geometry-grouped CV + an unseen-geometry test · active
**Decision.** All surrogate evaluation groups rows by `geometry_group`; CV folds and
the held-out test never share a geometry.
**Why.** With λ as a feature, a random split puts adjacent-λ rows of the *same*
geometry in train and test → leakage → optimistic R². The field's standard random
splits over-report; grouped splits are the honest measure.
**Alternatives / rejected.** Random 75/25 (the PLOS One 2025 baseline's method) —
rejected as leaky; we keep it only as a *contrast* to show the inflation.
**Evidence.** `ef223b0`, `d369b2c`; `analysis/surrogate/cv.py`; lit-review §2.1, §8.

### [D-018] 2026-12-13 — Two surrogate heads: spectrum (pointwise) + resonance (per-geometry) · active
**Decision.** Spectrum head maps (p,dr,τ,n_a,λ)→(neff_real, neff_imag, core_frac),
CL derived; resonance head maps (p,dr,τ,n_a)→resonance λ, sensitivity = per-geometry
slope. Neural = Fourier-feature MLP ensemble (CUDA); XGBoost baseline.
**Why.** Predicting the full loss *spectrum* and deriving FoMs from it is the thesis's
methodological contribution over the field's scalar-at-one-λ regressors.
**Alternatives / rejected.** Single scalar regressor at fixed λ (field standard) —
rejected, cannot yield FoMs honestly; tabular trees only — kept as baseline.
**Evidence.** `0c5e3ef`, `83e9f82`, `b82c634` (core_frac target); lit-review §8.1.

### [D-017] 2026-12-12 — Circuit breaker: a dead engine aborts instead of faking completion · active
**Decision.** If the COMSOL engine dies, the shard aborts loudly rather than emitting
empty/placeholder results.
**Why.** Silent fake-completion would poison the dataset with missing physics.
**Alternatives / rejected.** Skip-and-continue — rejected, corrupts labels invisibly.
**Evidence.** `51c782f`, `24fc7e0` (empty eigenmode batches handled).

### [D-016] 2026-12-11 — Pitch-stratified, yield-weighted Sobol for scale-up · active
**Decision.** Weight geometry sampling by a measured design-space *yield map* (which
(p,dr,τ) regions produce valid sensors), with pitch strata core 0.60 / transition
0.25 / explore 0.15.
**Why.** Uniform Sobol wastes budget on low-yield corners; weighting concentrates
COMSOL runs where valid sensors live.
**Alternatives / rejected.** Uniform Sobol (pilot method) — kept for the pilot,
rejected for scale-up; LHS — Sobol chosen for low-discrepancy + expandability.
**Evidence.** `2a2ad2e`, `7f646da` (yield map); `analysis/design_space.py`.

### [D-015] 2026-12-11 — Acceptance gate on peak-local sensitivity, trimmed to sensing band · active
**Decision.** Accept a geometry by sensitivity measured *at the resonance peak* over
a trimmed analyte sensing band, not a band-averaged value.
**Why.** Band-average dilutes the resonant signal and mis-accepts flat geometries.
**Evidence.** `a297e07`, `2eff354`; `analysis/scout_sweep.py`.

### [D-014] 2026-12-06 — Lock mesh at `hmax = p/10` (convergence-verified) · active
**Decision.** Cap max element size at pitch/10.
**Why.** Mesh-convergence study: CL converged to **< 0.1 %** at p/10; finer is wasted cost.
**Alternatives / rejected.** Coarser (unconverged) / finer (needlessly slow).
**Evidence.** `fa3bef4`.

### [D-013] 2026-12-06 — Cylindrical analyte-filled PML for full confinement loss · active
**Decision.** Add a cylindrical PML as the outermost ring, filled with the analyte so
it matches its neighbour; `Im(n_eff)` becomes radiation+SPR loss with clean single peaks.
**Why.** Without it, `Im(n_eff)` captured SPR absorption only, not true confinement loss.
**Evidence.** `a6f8d17`; CLAUDE.md "The physics"; **invalidated the 4608-row pilot**
(predates PML → must regenerate before training).
**Note.** This is why the pilot is *not* the training set — a dataset-version boundary.

### [D-012] 2026-12-06 — Primary device validation = Li et al. 2018 (Yaşlı 2021 unobtainable) · active
**Decision.** Certify the engine end-to-end against **Li et al. 2018, *Micromachines*
9(12) 640** — our exact topology/materials. Result: sensitivity ≈5670 vs 5500 nm/RIU (~3%).
**Why.** The advisor's own 2021 device could not be obtained; Li 2018 matches us on
topology, materials, and regime, isolating the geometry-build + solve + extraction.
**Alternatives / rejected.** Malakar 2025 single-core (did first, `df01352`) — kept
only as a *semi-quantitative long-λ consistency check*, not primary (different topology).
**Evidence.** `cbca4a6`; `docs/device-validation-li.md`; `analysis/validation/benchmark.py`.

### [D-011] 2026-12-05 — Cross-n_a resonance-validity gate + branch seeding · active
**Decision.** Seed each n_a's resonance scout from the previous n_a's branch, and gate
out resonances that collapse or leave the band across n_a.
**Why.** Enforces physical cross-n_a consistency (the resonance should move smoothly,
red-shift with n_a); catches the high-n_a decoupling case.
**Evidence.** `7760345`, `fdf2e7a`, `fdf2e7a`; memory `spr-collapse-high-na`.

### [D-010] 2026-12-04 — Core-mode ID by n_eff-continuity tracking, offline on all-modes data · active
**Decision.** Store all 8 eigenmodes; pick the core mode offline by walking the
continuous n_eff branch through the SPR anti-crossing (core_frac only a tie-breaker).
**Why.** "Which eigenmode is the core" changes across a sweep near resonance;
core_frac-alone jumps branches. A documented, field-wide hazard.
**Alternatives / rejected.** Max-core_frac per λ — rejected, branch-jumps at anti-crossing.
**Evidence.** `ec311db`, `88f0795`; `analysis/mode_tracker.py` (12 tests).

### [D-009] 2026-12-04 — Per-geometry λ-windows (resonance must sit inside the sweep) · active, with deferred follow-up
**Decision.** Scope a λ-window per geometry from the tracker's edge flags; extend the
global `l` contract 2.0→2.2 µm to fit large-pitch/thick-gold resonances.
**Why.** Fixed window edge-pins resonances (pilot: most geoms edge-pinned), censoring
sensitivity labels.
**Deferred follow-up.** Widen red bound ~2.2→2.6 µm to fully de-censor — *trigger:*
after the current run, verify materials valid to 2.6 µm first.
**Evidence.** `194e023`, `b49c4a1`, `ceb6182`; `docs/sensitivity-label-lambda-window.md`;
memory `sensitivity-label-gap`.

### [D-008] 2026-12-06 — Crash-atomic, resumable per-geometry checkpoints · active
**Decision.** Write each geometry's results atomically (`*.results.csv` + `*.spectra.csv`);
on restart, skip already-done geometries.
**Why.** Survive interruption without re-solving completed geometries or writing partial files.
**Evidence.** `301bd0f`, `ba25435`.

### [D-007] 2026-12-05 — Two-stage adaptive sweep (scout → zoom) · active
**Decision.** Coarse scout to locate the resonance, then a dense zoom around it.
**Why.** A uniform fine λ-grid everywhere is wasteful; resonance is narrow.
**Evidence.** `b5fbea1`, `563a04d`.

### [D-006] 2026-12-05 — Device validation as a first-class harness, not an eyeball check · active
**Decision.** A reusable `ReferenceDevice`/`validate()` harness compares model
resonance λ(n_a) and sensitivity to a published device with tolerances.
**Why.** "Looks right" is not certification; a tolerance-checked comparison is.
**Evidence.** `c78c07b`; `analysis/validation/benchmark.py` (`test_benchmark.py`).

### [D-005] 2026-11-29 — Store ALL eigenmodes + derive CL/sensitivity post-hoc (never stored labels) · active
**Decision.** One row per (geometry, n_a, λ, eigenmode); store neff_real/imag/core_frac
for all modes. CL and sensitivity are computed downstream, never frozen as labels.
**Why.** Mode selection and FoM definitions evolve; freezing labels early bakes in
mistakes. Raw modes let us re-derive without re-simulating.
**Evidence.** `dcd2b60`; CLAUDE.md "Dataset — what's stored".

### [D-004] 2026-11-29 — Materials as complex relative permittivity (Drude-Lorentz Au / Sellmeier silica) · active
**Decision.** Gold = Drude-Lorentz complex ε (Vial 2005 coeffs); silica = Sellmeier
(Malitson); analyte = n_a²; air = 1 — all set as `relpermittivity`, not n/k.
**Why.** Setting n/k alone does not solve correctly in this build; complex ε carries
metal loss. Validated vs Johnson & Christy (<1% k) and Malitson.
**Evidence.** `dcd2b60`; `analysis/validation/`; CLAUDE.md "The physics".

### [D-003] 2026-11-29 — Tier-1 topology: hex solid-core, N_RINGS=1, external gold ring · active
**Decision.** 6 air holes at hexagon vertices, external gold ring at `r_clad = 1.4·p`,
analyte shell + PML outside.
**Why.** Fabricable (external coating, not interior-metallized holes — the field's
fabrication bottleneck); minimal working single-peak sensor for a tractable Tier-1.
**Alternatives / rejected.** Interior-coated holes — rejected (unfabricable);
multi-ring — deferred (see §D1 of ground-truth, a flagged simplification).
**Evidence.** `dcd2b60`; `model/tier1.py`, `model/tier1_builder.py`; lit-review §1.
**Caveat.** `r_clad=1.4·p`, N_RINGS=1 are **our choices, not paper-mandated** —
tracked in `docs/scientific-ground-truth.md §D`.

### [D-002] 2026-11-29 — Separate a physics-agnostic COMSOL engine from the parametric model · active
**Decision.** `server/` (generic sweep/store/flatten engine, knows no PCF physics) is
decoupled from `model/` (the Tier-1 physics + manifest).
**Why.** The engine is reusable for any model; physics lives in one contract file.
Cleaner testing (210 engine tests independent of physics).
**Evidence.** `dcd2b60`; repo layout in CLAUDE.md.

### [D-001] 2026-11-29 — Three-step plan: real-COMSOL dataset → surrogate → inverse designer · active
**Decision.** The dataset of real COMSOL simulations is the moat; then a spectrum-level
surrogate; then an inverse designer in a feedback loop. Publication-grade rigor over speed.
**Why.** The field is data-starved and methodologically behind nanophotonic inverse
design; a large honest dataset + spectrum surrogate is the defensible contribution.
**Evidence.** `dcd2b60`; CLAUDE.md; `docs/plan.md`, `docs/literature-review.md §8`.
