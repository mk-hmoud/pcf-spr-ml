# Project plan — ML-generated PCF-SPR sensor designs

Derived from `literature-review.md`, `caae-to-spr-analysis.md`, and the systematic
harvest in `../review/`. Sequenced so that **the cheapest things that could kill the
project happen first**.

**Assumptions I'm making** — correct me and the plan shifts: you have COMSOL access with
enough license-hours to run ~10⁴ solves; you're working largely solo; the output is a
publication (or thesis chapter), not a product; no fabrication partner yet.

---

## Phase 0 — Close the literature *(1–2 weeks, run in background throughout)*

**Goal:** know whether the plan is already published before you build it.

1. Add the missing vocabulary blocks to `harvest.py` (hollow-core/anti-resonant fibre,
   "random forest"/"XGBoost"/"AI" without the phrase "machine learning", PSO/GA without
   ML wording) and re-run. Expect ~40% more core records.
2. Screen the core corpus in `review/out/screening.csv`.
3. Interlibrary-loan the priority list. **Two papers gate everything:**
   - `10.1109/jlt.2024.3364071` — CAAE generative PCF design. Confirm its image
     resolution and whether metal was ever considered.
   - `10.1109/jsen.2023.3344121` — bidirectional SPR-PCF inverse design with a tandem net.
4. Backward/forward citation chase from the papers you include.

> **Gate 0:** if someone has already done generative topology design *with* plasmonics,
> stop and re-scope to Option C (a proper Tier-2 inverse model) before investing further.

## Phase 1 — Baseline and the motivating experiment *(2–4 weeks)*

**Goal:** produce the result that justifies the whole project, using almost no new compute.

1. Clone `sunnychugh/ML_PCF`; get a published pipeline running end to end.
2. Reproduce a representative published PCF-SPR setup — the PLOS One 6-input / tree-ensemble
   configuration is the best-documented target.
3. **The experiment:** re-evaluate it under a *geometry-grouped* split (all wavelengths of
   one geometry stay together) and under extrapolation splits (unseen analyte RI, unseen
   wavelength band). Quantify the drop against the published random-split numbers.
4. Alongside, evaluate with **ranking metrics** — Spearman correlation, precision@k on the
   top candidates — not just R².

> **Gate 1:** if grouped splits *don't* degrade performance, the central premise is wrong.
> That's a real finding, publish it as a short note, and pivot to the generative work
> without the methodological critique.

This phase is publishable on its own as a methods letter, and it de-risks everything
after it. Do not skip it.

## Phase 2 — Data pipeline *(4–8 weeks — the highest-risk phase)*

**Goal:** generate labelled data unattended and reliably. This is where projects like
this actually fail, and it is engineering, not research.

1. **COMSOL LiveLink automation** — parameterised geometry, meshing, solve, extract.
2. **Mode classification/tracking.** Critical. Core and SPP modes anticross exactly at
   resonance; naive "take eigenmode 1" silently corrupts labels in the only region that
   matters. Track by field overlap with the core region, not by eigenvalue order.
3. **Failure and convergence logging.** Non-converged solves are informative — they map
   the boundary of the design space. Record, don't discard.
4. **Semi-analytical low-fidelity tier.** Effective-index method for the core plus planar
   multilayer SPP dispersion gives resonance wavelength with no FEM. Cheap, differentiable,
   and a far better low-fidelity tier than coarse-mesh FEM.
5. **Sampling:** expandable LHS (see arXiv:2509.00159) over a design space already filtered
   for fabricability — min feature size, no interior metal coating, hole diameters within
   stack-and-draw tolerance.
6. Freeze a **held-out benchmark set** now, before any modelling, and never train on it.

> **Gate 2:** can you run 500 geometries overnight, unattended, with correct mode labels?
> If not, fix this before writing any model code. Everything downstream inherits these labels.

**Output:** the dataset. Release it — no public PCF-SPR benchmark exists, and this is a
citable contribution independent of whether the generative work succeeds.

## Phase 3 — The surrogate *(4–8 weeks)*

**Goal:** a scorer good enough to *rank* candidates, that knows when it doesn't know.

1. **Representation — the hybrid.** Lattice topology as graph or image (generative later);
   plasmonic stack as a parametric vector (metal, thickness, boundary, overlayer). This
   avoids the 300:1 length-scale problem that would sink a pure-image approach.
2. **Output the full loss-vs-wavelength spectrum**, then derive Sλ, FOM, resolution, FWHM
   from it. Do not regress the scalars directly — this is the main technical novelty.
3. **Uncertainty.** Deep ensemble is the pragmatic default; GP if the dataset stays small.
   Needed for Phase 4's loop, not optional.
4. **Out-of-distribution detection** so the surrogate can abstain rather than guess.
5. Evaluate on the frozen benchmark: grouped and extrapolation splits, ranking metrics,
   and calibration of the uncertainty.

> **Gate 3:** is precision@k on the top candidates high enough to be a useful filter?
> If yes, proceed. If ranking is near-random, the generative loop cannot work — fall back
> to surrogate-assisted NSGA-II over a bounded parameter space (Option C).

## Phase 4 — Generator and the active-learning loop *(8–12 weeks)*

**Goal:** designs no human proposed, verified by FEM.

1. Generative model over lattice topology — autoencoder latent space is the proven route
   here (CAAE precedent); keep the plasmonic stack parametric.
2. **Close the loop:** generate → surrogate ranks and flags uncertainty → send both the
   *best* and the *most uncertain* to COMSOL → retrain. The surrogate becomes accurate
   where the generator explores; it never needs global validity.
3. Hard fabrication constraints inside the generator, not as post-hoc filtering.
4. Optional but strong: adjoint or direct-COMSOL **polish** of the top handful. The
   surrogate proposes; the solver refines.

> **Gate 4:** does the loop beat a well-tuned hand design under FEM verification?
> "Comparable but automatic and topologically novel" is still a result. "Worse" means
> report the negative result honestly — it's more useful to the field than another
> R²=0.99 paper.

## Phase 5 — Verification and write-up

1. **Every claimed number FEM-verified.** The surrogate filters; COMSOL adjudicates.
2. Report a **Pareto front** over sensitivity / FOM / resolution / fabricability — not a
   single headline sensitivity figure.
3. Release code, dataset, and benchmark splits.
4. If at all possible, find a fabrication collaborator. Almost the entire field is
   simulation-only; even modest experimental validation changes where this can publish.

---

## Publication strategy

The work splits naturally into three papers, in dependency order:

| From | Paper |
|---|---|
| Phase 1 | Methods letter: evaluation protocols in ML-for-PCF-SPR are leaky; here's the corrected picture |
| Phases 2–3 | The spectrum-level, uncertainty-aware surrogate **plus the open benchmark dataset** |
| Phase 4 | Generative topology design for PCF-SPR — the headline result |

Each is publishable if the next one fails. That's the point of the ordering.

## What would change this plan

- **No COMSOL capacity** → lean much harder on the semi-analytical tier; possibly an open
  FEM mode solver for bulk data with COMSOL reserved for verification only.
- **A fabrication partner appears** → reorder to put experimental validation earlier; it's
  worth more than an extra modelling increment.
- **Gate 0 fails** → Option C, and the surrogate/benchmark contribution carries the work.
- **Hard deadline under ~6 months** → do Phases 0–3 only and publish the surrogate +
  dataset. Phase 4 is not a six-month proposition.
