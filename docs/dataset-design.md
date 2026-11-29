# Dataset design — large real PCF-SPR simulation corpus (Step 1)

**Author:** M. Khalil · **Date:** 2026-11-16 · **Status:** design, pre-implementation

This is the design for **Step 1** of the thesis pipeline (acquire a large dataset
of real simulations → train a surrogate → close an inverse-design loop). Step 1 is
the *moat*: the literature screen (`corpus/`, 116 included ML-PCF-SPR studies) found
dataset size reported in only 15/116 studies, grouped evaluation in 2/116, any
uncertainty in 4/116, experimental/real validation in 11/116. A large, cleanly
labelled, spectrum-level, provenance-tracked real dataset is the thing nobody has
and nobody can cheaply replicate — Shahanur Shagor's 2026 preprint
(`10.21203/rs.3.rs-10905069`) does the whole methodology **on synthetic data only**
precisely because real data is expensive. So the dataset *is* the contribution; the
surrogate and the design loop are what it enables.

This document is the contract that decisions downstream (surrogate architecture,
evaluation protocol, inverse loop) depend on. Fix the schema here; retrofitting it
later is expensive.

---

## 1. Existing assets (what Step 1 builds on)

Two repos already exist and cover most of the hard work.

### `optics-sensor-research` — the **model factory**
A pure-Python, fabrication-aware design-space + COMSOL model builder.
- `src/design/parameter_space.py` — `FiberSpec`: lattice (hex/square/kagome/
  fractal_leaf, pitch, rings, D-shape cut, corner radius), global perturbation
  (scaling, rotation), local noise (position jitter, radius noise, ellipticity,
  interface roughness), topological defects (missing/merged holes, core type),
  plasmonic layer (metal type/thickness/grain, coating location/uniformity,
  adhesion + protective sub-layers), analyte (RI, thermo-optic, fill pattern),
  background (silica Sellmeier, GeO₂ dopant), spectral range, temperature.
- `src/design/geometry.py` — concrete `FiberGeometry` (shapes, layers).
- `src/factory/comsol_builder.py` — builds a 2-D COMSOL model via the Java/`mph`
  API (concentric PML/analyte/gold/core circles + hole shapes + materials +
  physics + mesh). **Early-stage and unvalidated.**

Strength: can express arbitrary topology and fabrication imperfection — richer
than any design space in the 116-paper corpus. Risk: a ~30-D space built
programmatically per sample → high build/mesh/convergence failure rates and most
of the volume is degenerate.

### `simulation-server` — the **execution engine**
A mature multi-researcher COMSOL job server (milestones through M9). Verified
*live* against real COMSOL 6.2 via `mph`.
- **Manifest contract** (`manifest.py`, see `fixtures/spr_pcf_side_hole.manifest.json`):
  parameters with `{unit, min, max, geometry: bool}`, named `outputs` as COMSOL
  expressions (clients can't inject raw expressions), a `sweep_parameter`, a
  `mode_selection` strategy, `timeout_seconds`.
- **Backend** (`backend/mph_backend.py`): load → set_parameters → build → mesh →
  solve → evaluate → release, verified live; `FakeBackend` for dev.
- **Queue / worker / supervisor**: atomic model-affinity claim, worker pool,
  per-model watchdog (process-tree kill via `psutil`), memory-threshold
  self-recycle, requeue-with-backoff, drain/resume (a worker must *exit* to free
  a COMSOL licence — idling doesn't).
- **In-COMSOL parametric sweeps** (M7): a Parametric study iterates one parameter
  inside one solve; results land in the `"...//Parametric Solutions 1"` dataset
  (not the default, which holds only the last point — a known trap).
- **Batches** (M8): one job per geometry (rebuild unavoidable), shared `batch_id`,
  flattened `GET /batches/{id}/dataset.csv` (one row per job/sweep-point).
- **Mode selection** (M7): `nearest_neff_to_target` works live;
  `core_power_fraction` is an explicit **stub** (needs a core-domain selection).

### Key physics findings already recorded (do not re-derive)
- Physics interface tag is **`emw`** (read from the model, never hardcode a prefix).
- Study is **Eigenfrequency → 6 eigenmodes per solve**; `evaluate('real(emw.neff)')`
  returns a `(6,)` array. Modes cluster tightly (~1.4388–1.4429) → **mode
  selection is mandatory and is the main data-quality risk.**
- `build()`+`mesh()` are near-instant when mesh is cached; `solve()` ~7–9 s.
- Changing a **non-geometry** parameter skips the geometry rebuild (big speedup).
- COMSOL licence is bound to the worker *process* lifetime; concurrency is
  effectively unlimited — **RAM/CPU is the bottleneck**, so worker count is set by
  RAM. (Deployment: Windows VM in the lab; a 5090 is for ML in Steps 2–3, *not*
  COMSOL, which is CPU/RAM-bound.)

### The gap between them
The factory wants arbitrary topologies; the server wants one fixed *parametric*
`.mph` per registered model it can mass-produce from reliably. Reconciling these is
the whole design (§2).

---

## 2. Core decision — factory builds validated parametric models; server mass-produces

**Do not feed the raw `FiberSpec` space into Step 1.** A surrogate needs dense,
reliable, cleanly-labelled coverage of a well-defined space — not a thin cloud of
half-failed solves over a 30-D fabrication zoo. Instead:

> **The factory's job is to build and *validate* a small number of parametric
> `.mph` models. The server's job is to mass-produce data from them.** This is the
> clean contract between the two repos that does not yet exist.

A "parametric model" = fixed topology, with the physically-meaningful continuous
quantities exposed as COMSOL global parameters + sweep axes. The server already
excels at exactly this.

### Three tiers — keep them separate experiments
Mixing a clean surrogate dataset with fabrication-robustness probes dilutes both.

| Tier | Purpose | Mechanism | Space |
|---|---|---|---|
| **1 — Clean core dataset** (thesis spine) | The large, dense, reliable training set | Factory builds ONE *validated* parametric `.mph`; server sweeps it | one topology (start: hex solid-core + external gold), continuous axes: Λ, d/Λ, t_Au, n_a, λ (+ metal as categorical) |
| **2 — Topology families** (generalization) | Cross-topology generalization — a real contribution | 2–3 more validated parametric `.mph` (D-shaped, dual-core, multi-channel), each a registered model | same continuous axes per family |
| **3 — Fabrication perturbations** (robustness) | The fabrication-tolerance / Monte-Carlo gap | `FiberSpec` *noise* params as perturbations **around selected nominal designs**, not free axes | small cloud around chosen Tier-1/2 points |

Tier 1 is the thesis; Tiers 2–3 are breadth and robustness once Tier 1 is solid.

---

## 3. Execution unit — the geometry-group block

Per sampled geometry: **one build + mesh, then a cheap 2-D in-COMSOL sweep of
`analyte n_a × wavelength λ`.** Both `n_a` and λ are non-geometry → no rebuild,
likely no remesh, so the expensive step happens once per geometry and the many
`(n_a, λ)` solves are cheap.

- **Sampling:** **Sobol / LHS** over the continuous geometry axes — *not* a grid.
  Sobol is low-discrepancy *and* incrementally extensible, which is exactly what
  the later active-learning loop needs (uncertainty appends new Sobol points →
  server enqueues → dataset grows with stable group IDs).
- **Loop nesting:** `geometry (Sobol) → n_a sweep → λ sweep`. Each geometry = one
  **group** → a 2-D `(n_a × λ)` block of spectra.
- **Server change needed:** today's in-COMSOL sweep is **1-D** (`sweep_parameter`).
  A 2-D sweep (`n_a × λ`) in one build is *possible* (COMSOL Parametric study takes
  multiple `pname`/`plistarr`) — **but see §9.1:** reading the code showed `n_a` is a
  non-geometry param, so making it the *job* axis does **not** force a rebuild, and
  the recommended path (Design A) needs **no sweep-engine change at all**. This bullet's
  premise ("2-D is far cheaper than an `n_a` batch axis") is superseded by §9.1.

---

## 4. Dataset schema — where the thesis novelty is locked in

Decide this now; it cannot be retrofitted. Each of these is something the 116-paper
corpus gets wrong.

1. **Full spectra, not scalars.** Store Re(n_eff) and Im(n_eff) per wavelength;
   derive confinement loss `CL(λ) = 8.686 · (2π/λ) · Im(n_eff)` [dB/m]. Keep the
   whole loss curve. Scalar figures (λ_res, peak loss, FWHM, amplitude/wavelength
   sensitivity, FOM) are **derived post-hoc** from the spectrum + `n_a` sweep —
   never stored as primitive simulation targets (Shagor's lesson: sensitivity is a
   relational, sweep-derived quantity, ill-posed as a row-wise label).
2. **Stable geometry-group ID on every row.** All `(n_a, λ)` rows of one geometry
   share it. This is what makes grouped train/cal/test splits possible and kills
   the leakage bug 114/116 papers have. **Non-negotiable; design in from row one.**
3. **Store ALL 6 eigenmodes' n_eff, not just the selected one.** Mode selection on
   tightly-clustered modes is the #1 data-quality risk; keeping every mode lets you
   **re-select offline instead of re-simulating**. Also store selected-mode
   diagnostics: n_eff gap to neighbours, `core_power_fraction` (once implemented),
   and a QC flag.
4. **Provenance + fidelity.** COMSOL version, model + manifest version, mesh
   settings, solve status / convergence metric, solve time, and a **fidelity tag**
   (coarse vs fine mesh). Run a cheap coarse pass broadly + a fine pass on a subset
   → multi-fidelity data (another gap) *and* convergence validation for free. This
   provenance is the reproducibility win that makes the dataset citeable.

Proposed row grain: **one row per `(geometry_group_id, n_a, λ, fidelity)`**, with
mode data either as 6 columns per quantity or a nested array, plus the derived
scalars attached per `(geometry, n_a)` sweep.

---

## 4a. Tier-1 parameter ranges — grounded in the E1 device literature (n=795)

Extracted from the abstracts of 795 PCF-SPR device papers (corpus E1 + E-noml +
includes) via `corpus/extract_ranges.py`. Noise filtered (analyte RI < 1.0,
pitch = 140 µm, sensitivity = 3e8 dropped as extraction artefacts).

| Param | Reported in | Grounded Tier-1 range | Confidence |
|---|---|---|---|
| **Metal** | 397/795 | **Au** (294/397 = 74%); Ag = first categorical extension; bimetallic Au/Ag = a Tier-2 family | high |
| **Analyte RI `n_a`** | 337/795 | **1.30–1.43** core (min median 1.33, max median 1.40), extend to **1.45** | high |
| **Metal thickness `t_Au`** | 44/795 | **30–60 nm** (median 40, IQR 35–50) | medium (sparse but matches canonical Au-SPR) |
| **Wavelength `λ`** | ~63/795 | **simulate 500–2000 nm** (p05 500 → p95 3500; window must not clip the resonance as it red-shifts with `n_a`) | medium |
| **Pitch `Λ`** | 6/795 abstracts → **7 full-text designs** | **2.0–2.5 µm** for the hex/D-shaped core (Tier-1); concentric circular/square topologies run larger (3.6–6 µm, Tier-2) | medium (full text) |
| **Hole ratio `d/Λ`** | 0/795 abstracts → **7 full-text designs** | **0.4–0.8** canonical (full span 0.25–0.80); dual-size designs mix a small (~0.35) and large (~0.70) hole | medium (full text) |

**Methodological finding:** sensor-performance axes (analyte RI, metal, thickness,
wavelength) are abstract-visible and well grounded; **geometry axes (pitch, d/Λ)
are essentially absent from abstracts** (6 and 0 of 795), so they were resolved by
reading the full-text parameter tables of the top canonical Au PCF-SPR papers
(arXiv + Europe PMC open-access full text) rather than by abstract mining.

**Geometry ground truth (full-text parameter tables, 7 canonical Au designs):**

| Paper (cites) | Lattice | Λ (µm) | d/Λ | t_Au (nm) |
|---|---|---|---|---|
| Lu 2018 (198) | D-shaped, dual-hole | 2.3 | 0.35 & 0.70 | 40 |
| Tan 2013 (95) | hexagonal, 5-ring | 2.0 | 0.80 | — |
| Ahmed 2021 (84) | concentric circular | 3.95 / 6.05 | 0.25 | ~40 (opt. 29–49) |
| Ashrafian 2025 (79) | square | 3.6 | — | ~40 |
| Ramola 2025 (71) | quasi-D | 2.5 | 0.40 | ~40 |
| Al Mahfuz 2019 (71) | hexagonal, bimetallic | 2.0 (swept 2.0–2.4) | 0.65 (swept 0.6–0.7) | 40 (swept 40–50), Ti 10 |
| Rakibul 2025 (62) | circular, 2-ring hollow | 5.7 | — (radius-parameterised) | — |

The **hex/D-shaped solid-core** family (the Tier-1 topology) clusters tightly at
**Λ 2.0–2.5 µm** and **d/Λ 0.4–0.8**, with published sweeps spanning Λ 2.0–2.4 and
d/Λ 0.6–0.7 — i.e. the axes are *locally* explored but never space-filled, which is
exactly the opening for a dense surrogate dataset. Larger pitches (3.6–6 µm) belong
to concentric-ring / square topologies and are a Tier-2 concern, not the core sweep.
Au thickness sits at **40 nm** across every design, confirming the §4a `t_Au` row.

**Sensitivity envelope (QC, not an input):** reported max wavelength sensitivity
spans ~3,000–50,000 nm/RIU (median 13,500, IQR 7k–28k), exceptional designs to
~100k. Use as a sanity check on the simulation pipeline (sims landing far outside
this band signal a bug) and as the realistic target band for the Step-3 inverse
design.

## 5. De-risk before mass production (cheap insurance)

1. **Mode selection.** Implement `core_power_fraction` (needs a core-domain
   selection in the model); keep all modes as the fallback. Mis-selecting the core
   mode poisons labels silently — this is the single biggest threat to dataset
   quality.
2. **Validate each topology model against a published design** — reproduce a known
   sensor's loss curve / sensitivity to within a stated tolerance before trusting
   it at scale. Cheap, and becomes a methods-section asset.
3. **Mesh-convergence study** per fidelity to choose settings and record
   convergence metrics.

---

## 6. First milestones
1. **Factory:** produce one *validated* parametric `.mph` (hex solid-core +
   external gold) + its server manifest, with `n_a` and λ as sweep axes and all 6
   modes as outputs.
2. **Server:** extend the 1-D in-COMSOL sweep to the **2-D `n_a × λ` sweep**;
   extend the export schema with group-ID, all-modes, provenance, fidelity, QC.
3. **Validate** that model against a literature design (de-risk item 2).
4. **Pilot:** ~200 Sobol geometries; audit label quality (mode selection,
   convergence, loss-curve sanity) **before** scaling to thousands.
5. **Scale** Tier 1; then Tier 2 families; Tier 3 perturbations as a separate study.

---

## 7. Concrete changes per repo

**`optics-sensor-research` (factory)**
- Add a path that emits a *validated parametric* `.mph` + a `simulation-server`
  manifest for a chosen topology (not per-sample programmatic builds for Tier 1).
- Constrain Tier-1 output to the continuous axes (Λ, d/Λ, t_Au, n_a, λ, metal).
- Keep the full `FiberSpec` richness for Tier-3 perturbation rendering only.
- Finish `comsol_builder` physics/mesh setup + a core-domain selection (for
  `core_power_fraction`).

**`simulation-server` (engine)** — concrete file-level spec in **§9**; summary:
- Sweep: **Design A** (`n_a` = job axis, λ = existing 1-D `sweep_parameter`) — no
  sweep-engine change (§9.1). True 2-D (Design C) only if cube-atomicity is needed.
- Output set extended to all 6 modes (`real/imag(emw.neff)` per mode): stop
  collapsing in the worker, add `results.mode_index` (§9.2.1).
- Export schema: geometry-group ID (`jobs.geometry_group`), per-mode rows,
  provenance (`run_provenance` table: COMSOL/mph/manifest version, mesh, convergence,
  solve time), fidelity tag, QC flag (§9.2.2–4).
- Derived-metric layer (λ_res, peak loss, FWHM, sensitivities, FOM) computed from
  the stored spectra per `(geometry, n_a)` sweep — kept separate from raw outputs.

---

## 8. Open decisions (pending)
- **Tier-1 performance AND geometry ranges — RESOLVED** (§4a). Performance axes
  grounded in 795 E1 abstracts; geometry axes (Λ 2.0–2.5 µm, d/Λ 0.4–0.8 for the
  hex/D-shaped core) grounded in the full-text parameter tables of 7 canonical Au
  PCF-SPR designs. Remaining geometry nuance (core-defect size `d_c`, ring count)
  is a Tier-1 build-time choice, not a literature gap.
- **Sweep mapping — RESOLVED** (§9.1): Design A (`n_a` = job axis, λ = 1-D
  `sweep_parameter`), no sweep-engine change; Design C (true 2-D) deferred unless
  cube-atomicity is needed.
- **Budget**: N geometries × |n_a| × |λ| × fidelities, given VM RAM/worker count.
  Factor in the all-modes row-count (§9.2.1: ×|modes| vs a packed-array column).
- **Mode-selection strategy of record** (`core_power_fraction` vs
  `nearest_neff_to_target`) once the former is implemented and compared — blocked on
  a factory `.mph` with a core selection (§9.4). Storing all modes (§9.2.1) makes
  this a non-destructive, re-decidable choice.
- **Active-learning hook**: how uncertainty-selected Sobol points re-enter the
  queue with consistent group IDs (design later, but keep the schema compatible).

---

## 9. Step-1 build spec — 2-D sweep & schema vs. the real `simserver` code

Concrete realisation of §3 (execution unit) and §4 (schema) against the actual
files, after reading them. **Code facts this is grounded in:**
- The dev fixture already models the axes we need: `l`(=λ) is `sweep_parameter`,
  `na` is a **scalar, non-geometry** param, `p`/`tg` are `geometry:true`
  (`fixtures/spr_pcf_side_hole.manifest.json`).
- `Worker._needs_rebuild` rebuilds **only when a geometry-flagged param changes**
  (`worker.py:114-115`) — changing `na` never rebuilds.
- Under an in-COMSOL sweep, `evaluate()` returns a flat `n_points × n_modes`
  array, **outer-major** (all 6 modes for point 0, then point 1…)
  (`backend/mph_backend.py:73`); the worker then **collapses 6 modes → 1** via
  `mode_selection` (`worker.py:185-188`).

### 9.1 Mapping the 2-D grid onto the engine — revises §3

§3 assumed a true 2-D in-COMSOL sweep is "far cheaper than making `n_a` a batch
axis (rebuild)". **That premise is wrong:** `n_a` is non-geometry, so a per-`n_a`
job does *not* rebuild — the worker reuses the build across consecutive
same-geometry jobs. So the real choice is:

- **Design A (recommended): `n_a` is the job axis, λ the in-COMSOL 1-D sweep.**
  Per Sobol geometry → one batch of `|n_a|` jobs with identical geometry params,
  enqueued contiguously; `sweep_parameter = wl`. The worker builds+meshes on the
  first job and **reuses it for the rest** (no geometry change). **Zero
  sweep-engine change** — this is exactly what the fixture already encodes. Finer
  parallelism, finer retry, atomic one-spectrum result sets.
  - *Rebuild economics:* build+mesh ≈ seconds; a `|λ|`-point mode sweep ≈ minutes.
    Even the worst case (every job rebuilds — e.g. many workers interleaving
    geometries) is a **few-% overhead**, bounded by "always rebuild"; the skip
    only ever saves, never costs.
  - *Caveat:* reuse needs same-geometry jobs to land consecutively on one worker.
    Claim order is FIFO within a model (`queue.py:159`:
    `ORDER BY (model_id=?) DESC, priority DESC, created_at ASC`) — **no geometry
    affinity.** One worker per model ⇒ automatic reuse; many workers ⇒ geometries
    interleave and you pay the bounded rebuild. *Optional later:* a geometry-affinity
    claim (prefer a job whose geometry == last built) — a queue change, not needed
    for correctness.
- **Design C (only if cube-atomicity is wanted): true 2-D sweep, `n_a` outer × λ
  inner, one job per geometry.** Guarantees exactly one build per geometry and one
  atomic data cube. Costs: extend `configure_sweep` (COMSOL `pname`/`plistarr`
  already take multiple params, `mph_backend.py:60-65`), generalise
  `_slice_for_point` to a 2-D index (`point = i_na·|λ| + i_λ`), 2-D
  `mode_selection`, and a **much larger per-job watchdog** (`|n_a|·|λ|` solves
  under one `timeout_seconds`); coarser parallelism/retry.

**Build A first** — it is essentially free and already modelled by the fixture;
reach for C only if measured rebuild cost or cube-atomicity demands it. **The
schema below is identical either way.**

### 9.2 Schema changes (concrete, against `db.py` / `queue.py` / `worker.py` / `dataset.py`)

Today one `results` row = one *selected* mode per sweep point (`db.py:41-48`,
`worker.py:185-188`). Four changes realise §4:

1. **Store every mode — add `results.mode_index`** (realises §4.3).
   - `db.py`: `_add_column_if_missing(conn,"results","mode_index","mode_index INTEGER NOT NULL DEFAULT 0")`
     and `CREATE INDEX idx_results_point ON results(job_id, sweep_index, mode_index, output_name)`.
   - `queue.write_result`: add `mode_index: int = 0`, include in the INSERT.
   - `worker.py`: replace `_resolve_point_value(...)` + single write with a **loop
     over all `point_values`**, `write_result(..., mode_index=k)`. Keep the
     `mode_selection` record (which index was picked) as *advisory* metadata, not a
     destructive collapse → re-select the core mode **offline, never re-simulate**
     (kills the #1 data-quality risk).
   - *Row-count note:* `|geom|·|n_a|·|λ|·|modes|·|outputs|` rows (e.g.
     2000·14·100·6·2 ≈ 3.4×10⁷). SQLite copes, but if `|geom|` grows, pack the 6
     modes as a JSON array per `(point, output)` → 6× fewer rows at the cost of a
     less-flat schema. Decide by target `|geom|`.
2. **Geometry-group ID — add `jobs.geometry_group`** (realises §4.2).
   - Computed **at enqueue** = stable hash of `{topology_id + geometry-flagged
     params only}` (`p`/`d`/`tg`…), **not** of `n_a`/`λ`.
   - `db.py`: `_add_column_if_missing(conn,"jobs","geometry_group","geometry_group TEXT")`;
     `queue.enqueue_job`: accept + store it. All `|n_a|·|λ|` rows of one geometry
     share it → GroupKFold / held-out-geometry eval (the spine only 2/116 prior
     works have).
3. **Provenance + fidelity per job** (realises §4.4) — a side table, cleaner than
   widening `jobs`:
   `CREATE TABLE run_provenance(job_id INTEGER REFERENCES jobs(id), comsol_version TEXT,
   mph_version TEXT, manifest_hash TEXT, mesh_tag TEXT, mesh_elements INTEGER,
   converged INTEGER, solve_time_s REAL, n_modes INTEGER, backend TEXT)`.
   - `worker.py` already times the solve (`149-151`); capture the rest around it and
     write once per job. `mph_backend` exposes COMSOL/mph version + mesh element
     count (small additions).
   - `mesh_tag` **is** the multi-fidelity axis (coarse broadly + fine on a subset).
   - QC flag (resonance-found, sensitivity in §4a envelope) lives here or in the
     derived layer.
4. **Flattening carries the new keys** (`dataset.py`). In `batch_dataset_rows`,
   extend the per-point key `(job_id, sweep_index)` → `(job_id, sweep_index,
   mode_index)` and the fieldnames; LEFT JOIN `geometry_group` (from `jobs`), the
   chosen-mode flag (from `mode_selection`), and `run_provenance`. The existing
   `__imag` handling and scalar-param extraction stay. Output: one tidy row per
   `(geometry_group, n_a, λ, mode, fidelity)`, exactly §4's grain.

### 9.3 Manifest for the validated hex model (replaces the dev fixture)

Grounded in §4a ranges + the existing `ParameterSpec`/`ModeSelection` schema:

```jsonc
parameters:
  wl:    {unit "um", min 0.5,  max 2.0,  geometry false}  // sweep axis = λ 500–2000 nm (§4a)
  na:    {unit "1",  min 1.30, max 1.45, geometry false}  // job axis (Design A)
  pitch: {unit "um", geometry true}   // build envelope ⊇ 2.0–2.5 µm (§4a)
  d:     {unit "um", geometry true}   // (or d_over_pitch); d/Λ 0.4–0.8 (§4a)
  t_au:  {unit "nm", min 30, max 60, geometry true}       // 40 nm centre (§4a)
sweep_parameter: wl
outputs:
  neff_real: "real(emw.neff)"
  neff_imag: "imag(emw.neff)"
  core_frac: "<core-power-fraction expr>"   // once the .mph has a core selection
mode_selection: {strategy "nearest_neff_to_target", neff_output "neff_real",
                 neff_target_expression "<core n_eff guess>"}
```

The fixture's `na` max (1.45) and `l` range (0.5–2.0 µm) already match §4a — the
envelope is right; what's missing is a **validated geometry + a core selection**.
Metal stays categorical (a factory topology/material choice), not a continuous
manifest param.

**Built (2026-11-17, `optics-sensor-research` branch `parametric-tier1-model`):**
the Tier-1 contract + manifest now exist as `src/factory/tier1.py` →
`models/tier1_hex_solidcore.manifest.json`, **validated against the real
`simserver.Manifest` schema** (a sample λ-sweep job validates; out-of-range /
missing-unit / illegal-sweep inputs are correctly rejected). Concrete naming vs
the sketch above: COMSOL param names are `l`(=λ, sweep), `na`, `p`(=Λ), `dr`(=d/Λ),
`tau`(=t_Au); physics tag is **`ewfd`** (COMSOL's default for Electromagnetic
Waves, Frequency Domain — the factory builder uses it), so outputs are
`real/imag(ewfd.neff)` plus `core_frac = intop_core(ewfd.Poavz)/intop_all(ewfd.Poavz)`.
Topology: **solid-core** hex (no central hole), 3 rings, single hole size `dr`,
external gold ring. `core_frac` is stored per mode so the core mode is identified
**offline** (§9.2.1) — the manifest's advisory `mode_selection` stays
`nearest_neff_to_target` (the server's implemented strategy), so no stubbed
`core_power_fraction` is needed. **Still to do:** rewrite the COMSOL builder so
geometry features reference `p`/`dr` (today they bake sampled numbers — not
sweepable) and add the `sel_core` + `intop_*` operators, then validate the built
`.mph` against live COMSOL on the lab VM.

### 9.4 The one hard dependency to call out

Robust mode tracking across the SPR anti-crossing. `nearest_neff_to_target` — the
**only implemented** strategy (`mode_selection.py:49-60`) — can jump to the wrong
branch exactly at resonance, where core and SPP `n_eff` converge.
`core_power_fraction` is robust but **stubbed**: it needs a named core selection +
integration operator in the `.mph` (the current fixture's `selections()` is empty,
`fixtures/README.md` "M1 findings"). → **Factory deliverable:** ship the hex `.mph`
*with* a core selection so `core_frac` can be computed and `core_power_fraction`
implemented and verified. Until then, 9.2.1 (store all modes) is the safety net.

### 9.5 Change-set summary

| File | Change |
|---|---|
| `db.py` | `+results.mode_index`, `+jobs.geometry_group`, `+run_provenance` table, `+idx_results_point` (all via `_add_column_if_missing`) |
| `queue.py` | `write_result(mode_index=…)`; `enqueue_job(geometry_group=…)`; provenance write helper |
| `worker.py` | store **all** modes (loop, `mode_index`); capture + write provenance per job |
| `dataset.py` | `mode_index` in row key + fieldnames; join `geometry_group` / chosen-mode / provenance |
| `backend/mph_backend.py` | expose COMSOL/mph version + mesh element count (evaluate already returns all modes) |
| factory (`optics-sensor-research`) | emit validated hex `.mph` **with a core selection**; Sobol geometry list; enqueue per-geometry `n_a` batches (Design A) |

*No change needed* to the `Manifest`/`ParameterSpec` schema itself — it already
carries the `geometry` flag, `sweep_parameter`, and `mode_selection` this needs.

**Build status (2026-11-17, branch `surrogate-dataset-schema`):** the
`simulation-server` schema changes above are **implemented and tested** (210
tests green; migration verified against an old-schema DB with data, idempotent):
- `results.mode_index`, `jobs.geometry_group`, `mode_selection.selected_mode_index`,
  the `run_provenance` table, and `idx_results_point` — added in SCHEMA (fresh DBs)
  and via `_add_column_if_missing` (deployed DB). The point index is created
  **after** the `mode_index` migration (SCHEMA order would fail on an existing
  `results` table — caught and fixed).
- Worker now stores **all** eigenmodes per point and records the selected index as
  advisory metadata (no more collapse); writes a `run_provenance` row per job.
- `dataset.py` flattens at the `(job, sweep_index, mode_index)` grain with
  `geometry_group` + `is_selected_mode`; `web.py`/`cli.py` views made mode-aware;
  `FakeBackend(n_modes=…)` added so the multi-mode path is tested without COMSOL.
- **Deferred (not blocking):** (1) mesh-fidelity capture — `run_provenance.mesh_tag`
  / `mesh_elements` columns exist but aren't populated yet (no verified `mph`
  mesh-stats call; `comsol_version`/`mph_version` are captured); (2) the factory
  deliverable (§9.4) — validated hex `.mph` with a core selection.

---

### Why this design
It reuses what is already built (the server is ~80% of the hard part), fixes the one
architectural gap (factory→server contract), refuses the `FiberSpec`-zoo trap for the
core dataset, and bakes the thesis's four differentiators — **spectrum-level,
geometry-grouped, uncertainty-ready, provenance/multi-fidelity** — into the data
model from the start, so nothing has to be retrofitted. It does on *real physics*
what Shagor (2026) could only do on synthetic data.
