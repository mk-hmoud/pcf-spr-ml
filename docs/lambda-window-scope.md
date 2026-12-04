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

- [x] Robust resonance picker in `mode_tracker.py` (prominence + width + shoulder
      spike gate, parabolic centroid refinement, branch-jump residual mask) +
      tests. Reports `found` / `n_peaks`; pilot: honest 3/12 trustworthy (g00, g06,
      g10), the g08 single-point spike no longer mis-picked.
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
- [ ] Re-run the pilot's 12 geometries two-stage; confirm monotonic red-shift and
      stable nm/RIU on g02/g07/g11, and in-window resonances for g01/g05/g09.
- [ ] Device-level validation (task after this): reproduce Yaşlı 2021 with the
      adaptive sweep.

## Open question for the advisor

g02/g07/g11 show a clean resonance that does **not** red-shift monotonically with
n_a at 40 nm resolution. The working hypothesis is pure argmax quantization (broad
peaks), which the fine zoom will settle. If, after zooming, the non-monotonicity
persists, the alternative is **multiple resonance branches** (e.g. a higher-order
plasmonic mode entering the window) — which would change how we define "the"
resonance label for the surrogate. Flagging now; the zoom data will decide.
