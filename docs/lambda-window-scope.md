# Task #3 scope — per-geometry λ windows (scoped from the tracker's edge flags)

**Status:** scoping, 2026-12-04. Input = the core-mode tracker
(`analysis/mode_tracker.py`) run over the 4608-row pilot (12 geometries × 3 n_a ×
16 λ × 8 modes). **Prerequisite:** the tracker (done — gives `is_core`, resonance
λ, `resonance_at_edge`, and per-geometry sensitivity QC). This doc turns those QC
flags into a concrete build spec.

## TL;DR

The original task #3 ("widen/adapt the λ window per geometry") is **necessary but
not sufficient**. Running the tracker's edge flags across the pilot shows the
flagged spectra have **three distinct causes**, only one of which is a window
problem:

1. **Coarse step + broad peaks (dominant).** SPR loss peaks here are 400–520 nm
   wide (half-max spans 10–13 of 16 λ points). At a 40 nm step, resonance-λ =
   argmax(CL) jitters by ±1–3 points (±40–120 nm), which **swamps** the true
   red-shift (~50–100 nm/RIU over Δn_a = 0.03, i.e. ~1.5–3 nm between n_a steps).
   This is what makes "sensitivity" look non-monotonic/negative — it is argmax
   quantization noise, not physics.
2. **Fundamental red-shifts past the upper edge** (3/12 geometries). The real
   window problem: λ_max = 1.8 µm is too low for large-pitch/thick-gold geoms.
3. **Single-point boundary spikes** (≥1 geometry). A lone artefactual CL value at
   a window boundary outranks the real (broad) peak.

**Recommendation:** a **two-stage adaptive sweep** (coarse *scout* to locate the
resonance, then a fine *zoom* centred on it), gated by a **robust resonance
picker** (prominence + width, not bare argmax). This fixes causes 1–3 together
and is cheaper at scale than one wide fixed window. The picker upgrade is a
**blocking prerequisite** and lives in the tracker.

## Evidence — per-geometry classification

Resonance λ (µm) of the tracked core mode, `[n_a=1.33, 1.36, 1.39]`; "edge" = the
resonance sits at a swept-window boundary.

| geom | p / dr / tau | res λ [1.33,1.36,1.39] | edges | class |
|---|---|---|---|---|
| g00 | 2.145 / 0.685 / 54.2 | 1.28, 1.28, 1.32 | — | **OK** |
| g06 | 2.571 / 0.714 / 35.2 | 1.48, 1.52, 1.56 | — | **OK** |
| g10 | 2.338 / 0.670 / 38.4 | 1.44, 1.48, 1.48 | — | **OK** |
| g01 | 2.496 / 0.553 / 45.0 | 1.68, **1.80**, 1.68 | high | **WINDOW-UP** |
| g05 | 2.387 / 0.412 / 57.5 | **1.80**, **1.80**, 1.72 | high×2 | **WINDOW-UP** |
| g09 | 2.504 / 0.456 / 45.1 | **1.80**, **1.80**, 1.76 | high×2 | **WINDOW-UP** |
| g08 | 2.055 / 0.607 / 35.7 | 1.60, 1.60, **1.20** | low | **SPIKE** (lone 277k dB/m at 1.20; real feature ≈1.4, weak) |
| g04 | 1.835 / 0.650 / 40.7 | 1.40, 1.44, **1.20** | low | **OUT/WEAK** (U-shape, no in-window peak at 1.39; CL ~2–3k) |
| g02 | 2.262 / 0.579 / 51.8 | 1.52, 1.72, 1.52 | — | **BROAD-PEAK JITTER** (all three are clean broad peaks) |
| g11 | 1.890 / 0.567 / 58.9 | 1.40, 1.52, 1.32 | — | **BROAD-PEAK JITTER** |
| g07 | 2.020 / 0.524 / 48.5 | 1.56, 1.68, 1.44 | — | **BROAD-PEAK JITTER** |
| g03 | 1.909 / 0.483 / 31.0 | 1.80, 1.20, 1.24 | high+low | **PATHOLOGICAL** (small pitch, 31 nm gold: multiple strong avoided crossings; tracker residual 0.054, also masked) |

Counts: **OK 3, WINDOW-UP 3, broad-peak jitter 3, spike/out 2, pathological 1.**

Only **3/12** are pure window problems. The tracker's edge flag catches those
plus, as side effects, the spike (g08) and the pathological case (g03). The
broad-peak-jitter geometries (g02/g07/g11) are **not** edge-flagged at all — they
are flagged only by the sensitivity-monotonicity QC — which is exactly why bare
argmax is the deeper issue.

## Root causes → what each needs

| cause | geometries | fix | where |
|---|---|---|---|
| broad peak + coarse step → argmax jitter | g02, g07, g11 (and degrades all) | fine step near resonance; fit peak centroid, not argmax | sweep design + picker |
| fundamental past λ_max | g01, g05, g09 | extend/shift window upward | sweep design |
| resonance below λ_min / weak | g04, g08(na=1.39) | extend window downward or flag non-sensing | sweep design + picker |
| single-point spike | g08 | reject low-prominence/low-width maxima | picker |
| pathological multi-crossing | g03 | residual gate (have it) + manual/physics review | picker + review |

## Why not just widen one fixed window

A single `[1.2, 2.1] µm @ 40 nm` window (23 pts, +44% solves) would catch the
WINDOW-UP geoms but:
- leaves the **dominant** cause (argmax jitter from the coarse step) unfixed —
  sensitivity stays quantized at ~1333 nm/RIU and non-monotonic;
- wastes ~90% of points on geoms whose resonance is at 1.28 µm (g00);
- scales badly: the resonance spans 1.28 → ≥1.8 µm *across geometries*, so a
  window wide enough for all is mostly empty for each.

## Recommended approach — two-stage adaptive sweep

Per `(geometry, n_a)`:

**Stage 1 — scout (coarse, wide).** `[1.10, 2.20] µm`, ~12 pts (~100 nm step).
Run the tracker; pick the resonance with the **robust picker** (below). Cheap,
locates the fundamental even for the WINDOW-UP geoms.
- If the scout peak is at a scout boundary → shift the scout window by ±0.3 µm and
  retry (bounded, e.g. ≤2 retries).
- If no prominent peak → flag the geometry as non-sensing in that n_a band; no
  zoom.

**Stage 2 — zoom (fine, focused).** Centre on the scout resonance ± ~0.15 µm,
15–20 pts (~10–20 nm step). Resolves resonance λ to ~10 nm and sensitivity to
~300 nm/RIU (vs 1333 now) — enough to see the true red-shift between n_a steps.
Fit the peak **centroid / parabolic vertex**, not argmax, for a sub-step λ.

**Cost.** ≈ 12 (scout) + 18 (zoom) = ~30 pts/spectrum vs 16 now, with far better
resolution and correctness. At scale-up: scout can be coarser and the zoom run
only where sensing is confirmed; the geometry axis (not the λ axis) dominates
total solve count, so this is affordable.

## Blocking prerequisite — robust resonance picker (in the tracker)

`find_resonance()` currently returns bare `argmax(CL)`. Before the adaptive sweep
can self-steer, add to `analysis/mode_tracker.py`:
- **prominence + min-width gate** — reject maxima that are a single point or not
  prominent over their neighbourhood (kills g08's 1.20 spike);
- **parabolic/centroid refinement** of the peak λ (sub-step resolution);
- **branch-jump gate** — already have `track_residual`; exclude high-residual
  points from the peak search (done ad-hoc in scoping; make it the default);
- keep returning `at_edge` so the scout can decide to shift.

These are small, testable additions to the module we just shipped.

## COMSOL-native options considered (do we need custom code?)

Checked whether COMSOL 6.4 has built-in functions that would replace the custom
work above, before building more Python. Summary: the sweep vehicle is native and
already used; adaptivity has no native equivalent for our study type; and the one
genuinely useful native lever is a stronger *tracking* metric.

| Need | COMSOL-native option | Verdict |
|---|---|---|
| λ sweep | **Parametric Sweep** | ✅ already used (`configure_sweep` on the `ModeAnalysis` study) — keep |
| Help the solver hold the core mode | **Continuation** + per-step mode-search `shift` | 🟡 cheap native aid worth testing; does **not** fix anti-crossings |
| Adaptive points near resonance | **Adaptive Frequency Sweep (AWE)** | ❌ not applicable (see below) |
| Cross-sweep mode tracking | *(none built-in)* — **mode-overlap integral** | 🟢 strongest native lever; upgrade path for the tracker |

### Continuation + per-step shift
The study uses a *fixed* `shift = neff1` (silica index; `tier1_builder.py:147`).
A parametric sweep can carry the previous solution forward and update the
eigensolver's "search for modes around" shift to the **previous step's core
n_eff**, biasing the solve toward the core mode. Cheap and native, worth a test —
but COMSOL's own forums confirm it does not solve identity tracking at the SPR
anti-crossing (the fundamental tracks while n_eff varies slowly; hybrid modes lose
identity after a few-nm step). Keep storing all `neigs` modes regardless — that is
the offline safety net.

### Adaptive Frequency Sweep (AWE) — not applicable
AWE (Asymptotic Waveform Evaluation) is the feature that *sounds* like "adaptive
sweep concentrating points near resonance," but it is built for **driven
Frequency-Domain** studies: it needs a harmonic excitation and an AWE expression
that is a transfer function (e.g. `abs(S21)`/`abs(S11)`), from which it builds a
Padé reduced-order model. Our resonance comes from a **Mode Analysis eigenvalue**
solve for n_eff(λ) — there is no driven transfer function for AWE to reduce, so it
cannot be pointed at it. It is also module-licensed and, per the docs, "unreliable
if either end of the range is close to a resonance" — exactly our regime.
**Conclusion:** the adaptive scout→zoom logic has no native drop-in and stays in
our Python/mph orchestration (or, if wanted in-model, a COMSOL Model Method).

### Mode-overlap integral — the native tracking upgrade
COMSOL has **no built-in cross-sweep mode tracker** for mode analysis. Its own
blog *"Tracking Eigenmodes over Parametric Sweeps"* (Y. Li, 2024) recommends a
**normalized mode-overlap integral** to match modes between steps:

```
M(i,j) = |∫ u_i · u_j* dV|^2 / ( (∫ u_i·u_i* dV) (∫ u_j·u_j* dV) )
```

`M ∈ [0,1]`: 1 for a mode with itself, 0 for orthogonal (distinct modes at the
same parameter), and ≈1 for the *same physical mode* at adjacent parameter values
(the blog's waveguide example matches E^x/E^y modes across an **effective-index
dispersion** plot — our exact use case). Match consecutive steps by a threshold on
`M` / maximum-overlap assignment.

Why this matters for us: it compares **field patterns**, a stronger identity signal
than scalars. Our current `core_frac` (`model/tier1.py:59`,
`intop_all(Poavz·[core region])/intop_all(Poavz)`) is effectively a *lite,
single-reference* overlap — it measures how core-like a mode is, not whether two
modes across a λ step are the *same* mode. A true step-to-step overlap would
disambiguate the hard anti-crossings our n_eff-continuity tracker currently flags
(e.g. the pathological g03).

**Implementation cost / caveats (why it's an upgrade, not a drop-in):**
- It needs **both** solutions' fields available together. The geometry is fixed
  across the λ sweep (only wavelength changes), so the mesh is shared — a direct
  `intop_all(ewfd.Ex*withsol('sol1',ewfd.Ex,setval('l',prev))+ ...)` style overlap
  is feasible via `withsol()` (or a Join/"previous solution" dataset). This is more
  plumbing than our current scalar outputs and must be verified live.
- The blog is conceptual (no COMSOL syntax). Concrete expressions live in the
  linked **Learning Center article 89591** ("Tracking Eigenmodes in Parameter
  Sweeps") and example model *Optically Anisotropic Waveguide* (57481) — fetch
  those before implementing.
- Our offline `mode_tracker.py` stays the safety net and the place this plugs in:
  add a per-mode-pair overlap output from COMSOL, then let the tracker prefer
  max-overlap over pure n_eff-continuity where both are available.

**Decision:** keep the native parametric sweep; optionally add the continuation
shift (small win); do **not** pursue AWE; treat the **mode-overlap integral as the
preferred future hardening** of the tracker (feeds the robust-picker prerequisite).

Sources: COMSOL 6.4 RF docs — Adaptive Frequency Sweep (AWE)
`doc.comsol.com/6.4/.../rf_ug_modeling.05.49.html`; COMSOL 6.4 solver reference —
Adaptive Frequency Sweep `comsol_ref_solver.36.036.html`; COMSOL blog — *Tracking
Eigenmodes over Parametric Sweeps* `comsol.com/blogs/tracking-eigenmodes-over-parameter-sweeps`
(+ Learning Center 89591, model 57481); forum threads 40923 and 251032 (mode
switching / storing the fundamental during a sweep).

## Deliverables / checklist

- [x] Robust resonance picker in `mode_tracker.py` (**local-baseline prominence** +
      width + shoulder spike gate, parabolic centroid refinement, branch-jump
      residual mask) + tests. Reports `found` / `n_peaks`; pilot: honest 3/12
      trustworthy (g00, g06, g10), the g08 single-point spike no longer mis-picked.
      The prominence gate measures a peak's rise above its *deepest* adjacent valley
      (best side), not scipy's symmetric prominence (rise above the *higher* base):
      an SPR peak climbs steeply from baseline on the blue side but trails a high
      red-tail, so the symmetric form under-rates it when the window ends on that
      tail. This cleared all the false `non_sensing` below (see regression test
      `test_picker_finds_broad_peak_with_high_red_tail`, the real g01 na=1.33 shape).
- [ ] (optional, native hardening) Try continuation + per-step `shift` in the
      study; evaluate a COMSOL **mode-overlap integral** output (Learning Center
      89591) as a stronger tracking signal than `core_frac` for anti-crossings.
- [x] Scout-sweep + zoom generator and planner in `analysis/scout_sweep.py`
      (coarse wide grid, edge-retry with window shift, fine zoom centred on the
      scout peak, all clamped to the model contract; engine injected as a
      `solve_fn` so the loop is unit-tested without COMSOL — 18 tests). Live
      simserver runner in `pipelines/scout_datagen.py` (same 12 Sobol geometries
      as the pilot, for a head-to-head comparison).
- [ ] Per-geometry window record stored in **run provenance** (scout range, zoom
      range, n points, resolved resonance λ, sensing/non-sensing). Interim:
      `scout_datagen.py` writes `scout_results.csv` with status + resolved λ per
      (geometry, n_a); still to fold into the `run_provenance` table.
- [x] Re-run the pilot's 12 geometries two-stage.
      - **First live run (2026-12-04, archived `data/scout_run1/`): 26/36 resolved,
        64 solves, 46 min.** Surfaced false `non_sensing` (6/12 at na=1.33).
      - **Second live run (2026-12-05, `data/scout/`, after the local-baseline
        prominence fix): 32/36 resolved, 51 min.** All 6 false `non_sensing` cleared.
        The 4 still unresolved are all *genuine*, not picker bugs: g05/1.36 and
        g09/1.36 `out_of_range` (resonance genuinely past the 2.0 µm contract edge);
        g03/1.39 `non_sensing` (corrupted tracking, `max_residual`≈0.039 — a real
        multi-branch failure, correctly not silently "resolved"); g04/1.39
        `non_sensing` (a 245k dB/m single-point boundary spike, no in-band peak).
- [x] **Seed the zoom tracker from the scout branch.** The 2nd run showed only
      **20/32 resolved were trustworthy** (interior zoom peak, `n_peaks`≥1); the
      other **12 were fallback-to-edge** (`n_peaks`=0, refined λ pinned to a zoom
      boundary). Mechanism (confirmed on g01 na=1.33, `data/scout/scout.db` job 8):
      at resonance the core power *splits* across hybrid modes — the highest-
      `core_frac` modes (cf≈0.70) are the **low-loss** branch (7–15k dB/m) while the
      high-loss SPP-coupled branch (CL≈68–79k) has low `core_frac` (0.01–0.2). The
      zoom grid sits *entirely inside* the anti-crossing, so its independent
      "anchor = global-max `core_frac`" locks the wrong (low-loss) hybrid and tracks
      a monotonic flank → fallback-to-edge. The scout gets it right because it
      anchors *away* from resonance and follows that branch in. **Fix shipped:**
      `mode_tracker.BranchSeed` + `track_spectrum(..., seed=)`; the zoom now anchors
      at the point nearest the scout's clean anchor on the mode whose n_eff
      continues the scout branch, not on `core_frac` (`scout_sweep.run_two_stage`
      passes `branch_seed_from_track(scout_track)` into the zoom). Tests:
      `test_seed_recovers_high_loss_branch`, `test_unseeded_zoom_anchors_wrong_branch_inside_crossing`.
      **Result (replay through the real `run_two_stage` against the 2nd run's solved
      jobs — identical to a fresh solve, since the seed changes only offline
      tracking, not the λ grids COMSOL evaluates): 32/36 resolved, now 30 interior /
      2 fallback.** Canonical `data/scout/scout_results.csv` (unseeded kept as
      `scout_results_unseeded.csv`). The 2 residual fallbacks (g01/1.36, g04/1.33)
      are on the correct high-loss branch but peak at a zoom boundary → a zoom
      re-centre/widen refinement, not a branch error.
- [x] **Cross-na branch consistency (shipped, but a no-op on this pilot).**
      `run_two_stage` now processes a geometry's n_a ascending and seeds each n_a's
      *scout* from the previous n_a's branch (`na_seed`, carried forward only from a
      cleanly-tracked scout — `max_residual ≤ residual_warn`), enforcing one branch
      across the n_a family. Tests: `test_cross_na_seeding_holds_one_branch_across_the_family`
      (a decoy branch captures a standalone n_a scout, but the family run stays on
      the resonance). **On the pilot it changed nothing**: replaying the seeded
      orchestration against the 2nd run's solved jobs needed 0 new solves and gave
      byte-identical results — because the scout, over the wide [1.1,2.0] µm window,
      *already* tracks one physical branch across n_a (the seed only confirms the
      anchor it was already choosing). Kept because it is correct infrastructure for
      the scale-up (hundreds of geometries, where scout branch hops across n_a are
      likely) and composes with the zoom seed.
- [x] **Resonance-validity gate (cross-n_a CL magnitude).** With both seeds in,
      the across-n_a non-monotonicity that remains is **physics, not tracking**: for
      several geometries the strong SPR resonance is present and red-shifts cleanly
      at n_a=1.33→1.36 (70–150k dB/m) but **collapses 5–50× and leaves the [1.1,2.0]
      µm band at n_a=1.39**, where only a weak blue feature survives (g07: 20k@1.43;
      g08: ~2.7k flat + a rejected 299k spike; g11: 18k@1.35 — vs 70–150k at the
      lower n_a). **Shipped:** `TrackerConfig.resonance_min_family_cl_frac` (default
      0.05); `scout_sweep._apply_family_cl_gate` re-labels a resolved resonance
      whose peak CL is below that fraction of the geometry's brightest n_a as
      `weak_resonance` (status `WEAK_RESONANCE`, wavelength kept for the record),
      and the offline tracker's per-geometry QC adds `resonance_out_of_band` and
      folds it into `sensitivity_trustworthy`. **Deliberately conservative** — on
      the pilot it fires on exactly one point, g08/1.39 (2759 dB/m = 2% of its 130k
      family max), the one unambiguous collapse; it does NOT touch the genuinely
      weak-but-real resonances (g00/1.39 ≈ 4.5k, g06/1.39 ≈ 0.8k, both monotonic) or
      the real-but-anomalous blue-shifted peaks (g07/1.39, g11/1.39), which are left
      for the advisor. Pilot status after the gate: 31 resolved, 2 non_sensing, 2
      out_of_range, 1 weak_resonance (`data/scout/scout_results.csv`). A peak that
      is real but anomalous (blue-shift with n_a) is a physics question, not a thing
      to gate away — hence the low 5% floor. Tests:
      `test_family_gate_relabels_collapsed_resonance`,
      `test_family_gate_spares_a_uniformly_weak_geometry`,
      `test_sensitivity_flags_out_of_band_collapse`.
- [ ] Device-level validation (task after this): reproduce Yaşlı 2021 with the
      adaptive sweep.

## Open question for the advisor

Right at the SPR anti-crossing the fundamental core mode maximally hybridizes with
the plasmonic mode: core power redistributes across several eigenmodes
(`core_frac`≈0.70 on the low-loss hybrid, ≤0.2 on the high-loss one — see job 8
above), so "the core mode" is genuinely ambiguous *at* resonance. The n_eff-
continuity tracker resolves this by anchoring away from resonance and following one
branch through — which is why the scout is correct and the independently-anchored
zoom is not. The modelling question: for the surrogate's loss label, is "the
resonance" always the CL peak on the branch that is core-like *off*-resonance
(current definition), or should a higher-order plasmonic branch entering the window
be labelled as a second resonance? This only matters for geometries where a second
branch carries comparable loss; the zoom-seeding fix above will show which (if any)
those are.

## Open question for the advisor — second

Second question, raised by the live runs: for several geometries (g07, g08, g11)
the strong SPR resonance red-shifts cleanly from n_a=1.33 to 1.36 (peak CL 70–150k
dB/m) but **collapses by 5–50× and disappears from the [1.1,2.0] µm band at
n_a=1.39** — and the loss does *not* rise at the red edge, so it has not simply
shifted past 2.0 µm; the coupling weakens and the in-band spectrum goes nearly flat
(g08 n_a=1.39: ~2–2.7k dB/m across the window). Is this a real loss of SPR phase-
matching at high analyte index (expected for these geometries), or an artefact to
chase (a resonance gone too sharp for even the zoom grid, or a mode-character change
as n_a² nears the cladding index)? The labelling hinges on it: those (geometry,
n_a=1.39) points should likely be labelled "non-sensing / resonance out of band",
not given the weak-bump wavelength the current picker returns.

## Status update — 2026-12-06 (after adding the Tier-1 PML)

**Context.** Two things changed since the Dec-5 run above:
1. Device-level validation (the "task after this" in the checklist) is **done** —
   against Li et al. 2018, not Yaşlı 2021 (unobtainable). See
   `docs/device-validation-li.md`.
2. A **cylindrical PML was added to `tier1_builder`** (commit a6f8d17), so
   `imag(neff)` is now a FULL confinement loss (radiation + SPR) with clean single
   peaks, replacing the old SPR-absorption-only loss.

**Implication for this task.** The adaptive-sweep *code* (scout/zoom planner +
picker + seeds + family gate, 24 tests) is model-agnostic and unchanged. But the
Dec-5 live results in `data/scout/` were produced on the **no-PML** model and are
now **stale**: the resonance λ move under the PML (e.g. the default geometry's
na=1.33 peak is now 1.470 µm), so the per-geometry windows must be regenerated.

**Action.** Rebuilt the Tier-1 `.mph` with the PML
(`data/models/tier1_hex_solidcore_pml.mph`) and re-ran the two-stage scout over the
same 12 Sobol geometries → `data/scout_pml/`.
_Result (2026-12-06, 48 min): **30 resolved / 3 out-of-range / 2 weak / 1
non-sensing** — equivalent coverage to the no-PML 31/2/2/1. Resolved resonances
span **1.279–1.863 µm**. Commonly-resolved points shifted a **median 17 nm (max
226 nm)** under the PML, confirming the windows genuinely move and the re-run was
necessary. Only 2 status changes vs no-PML (g03@1.33 resolved→out-of-range;
g04@1.39 non-sensing→weak). **All 3 out-of-range sit at the `l = 2.0 µm` contract
edge** (g03@1.33, g05@1.36, g09@1.36, all `scout_lam = 2.0`) → extending the
contract to ~2.2 µm is the concrete fix (advisor Q2). The adaptive machinery works
unchanged on the PML model; the picker/seeds/gate needed no adjustment._

**Remaining after the re-run** (the task is otherwise built & tested):
- [ ] Fold per-geometry windows into the **`run_provenance`** table (still only in
      `scout_results.csv`) — the one open infra checklist item above.
- [x] **Out-of-band cases — contract extended to `l` max = 2.2 µm** (`tier1.py`;
      manifest-coverage test still green). Subset re-run of the 3 edge geometries
      (`--geoms 3,5,9`, new flag in `scout_datagen.py`) → `data/scout_pml_ext/`:
      **g03's whole family now resolves** (was 1 out-of-range + 1 non-sensing), so
      the full-set tally is now **32 resolved / 2 out-of-range / 2 weak / 0
      non-sensing** (from 30/3/2/1). TWO caveats: (a) **g05@1.36 and g09@1.36 stay
      out-of-range even at 2.2 µm — a TRACKING artifact, not a contract problem**:
      their 1.33/1.39 neighbors resolve at ~1.84 µm, so a 1.36 resonance past 2.2 µm
      is implausible; a monotonic red-edge flank pins the picker to whatever the
      window max is (it tracked 2.0→2.2). Extending further will not help — this is a
      branch-seed/picker follow-up. (b) **g03 resolves but BLUE-shifts with n_a**
      (2.015→1.841→1.345) — the known pathological small-pitch/thin-gold geometry;
      resolved by the picker but physically anomalous → advisor Q (see below).
- [ ] (optional) native mode-overlap tracking signal (deferred checklist item).
- Then → **scale to hundreds of Sobol geometries** with this same infra.

**Tracker caveat (from the Li validation).** The n_eff-continuity picker works for
Tier-1 (single clean SPR peak; 31/36 resolved) but **fails on multi-SPP devices**
(branch-jumps, edge-pins — see `docs/device-validation-li.md`). Tier-1 scale-up is
unaffected; for any future multi-resonance geometry the fallback is the
core-branch loss-peak extractor used for Li (per λ, max CL among modes with
`0.15 < core_frac < 0.95`). Folding that into `validate()`/the tracker is a
separate follow-up.

## Status update — 2026-12-11 (operating band fixed to the sensing window)

**Context.** The 40-geometry `scout_shakedown3` run (first with the core-ness
accept gate, `na ∈ {1.33,1.355,1.38,1.405,1.43}`) failed the `scout_qc`
acceptance gate: core-trustworthy jumped to 100% (the gate fix worked) but
monotonic-red-shift was only 45% and **0 of 40 geometries resolved a core mode at
n_a = 1.43**. The open "advisor Q2" above (does the resonance leave the window, or
collapse in place, at high analyte index?) is now **answered empirically**.

**Wide-λ diagnostic (sweep extended to 3.0 µm, past the 2.2 µm contract).** Three
geometries × n_a {1.33, 1.405, 1.43}, materials valid well past 2.2 µm (Malitson
silica to 6.7 µm; gold Drude-Lorentz analytic; analyte `na²` non-dispersive):

- **COLLAPSE-IN-PLACE, not red-shift-out.** For normal sensing geoms (g01 p=2.50,
  g06 p=2.57) the SPR is strong + in-band at n_a=1.33 (~1.47 µm, 76k/8k dB/m, with
  the core_frac *dip* of a real anti-crossing), collapses to ~1–7 % of that by
  1.405, and is gone by 1.43. The 2.2→3.0 µm region is a **rising PML/radiation
  background** (high core_frac, no anti-crossing), **not** a hidden resonance —
  so extending the red contract limit would NOT recover it. g06's apparent
  "34k @ 2.90 µm" was a single-point spike artifact, not a peak.
- **The collapsed high-n_a humps are high core_frac (0.73–0.93)** → they PASS the
  core-ness gate. *core-trustworthy ≠ is-the-SPR.* They also squeak past the live
  5 % family-CL floor (g01 1.405 = 6 % of family max), stay "resolved" at a
  semi-random λ, and break monotonicity — the real cause of the gate FAIL.
- **Small-pitch geoms (g27 p=1.82; pilot analog g03) keep strong resonances that
  BLUE-shift with n_a** (2.04→1.09→1.47 µm). In-band, not a window problem — the
  documented pathological anomaly; still an advisor / mode-overlap-tracker item.

**Corpus check (is n_a=1.43 even standard?).** `corpus/out/ranges.jsonl`,
`analyte_ri_max` across N=331 physical records: **median 1.40**; only **24 %**
reach ≥1.43 (22 % among the gold-metal subset, N=202). So 1.43 is an upper-quartile
range used by a *different* design class (D-shaped, internal-channel, higher-RI
chemical/gas targets), not our external-gold-ring solid-core hex. Our sensing band
(≈1.33–1.40) **matches the field median exactly** — the collapse at ~1.40 is
standard physics, not a defect.

**Decision & changes.**
1. **Operating band = [1.33, 1.40].** `pipelines/scout_parallel.py` `--na` default
   trimmed to `1.33,1.3475,1.365,1.3825,1.40` (5 evenly-spaced, median-aligned).
   The bounded analyte operating window is a one-line justification in the thesis,
   grounded in the corpus — not a limitation to hide.
2. **Gate recalibrated** (`analysis/scout_qc.py`): `AcceptanceCriteria` gains
   `na_operating_max=1.40` (pairs above it are out of spec by design, excluded
   from monotonic/sensitivity scoring, not counted as failures) and
   `min_family_cl_frac=0.20` (within a geometry, drop a pair whose peak CL
   collapsed below 20 % of its brightest kept pair — a decoupled non-SPR feature;
   relative, so a uniformly-weak real sensor is spared). Re-scoring shakedown3:
   **monotonic 45 %→72 %**, core-trustworthy 100 %.

**Residuals after recalibration (NOT label-quality bugs).** Of 36 determinable
geoms: 26 monotonic, 10 not. The 10 split into ~4 genuine blue-shift anomalies
(g03/g19/g27/g39, the small-pitch pathology → advisor) and ~6 low-sensitivity
geoms (<~2000 nm/RIU avg slope) whose few-nm per-step red-shift is near the zoom
grid resolution, so one step jitters sign. The in-band sensitivity check (50 %)
compares our *average* slope over a low-RI window against a corpus band built from
reported *max* sensitivities — structurally biased low; a fairer per-geometry
sensitivity measure (local slope at the top of the band) is the open follow-up.
Net: labeling is now trustworthy; the remaining gate shortfall is about the
**geometry design box** (much of the current Sobol box yields low-sensitivity or
blue-shift geoms) and the **sensitivity yardstick**, not data quality.
