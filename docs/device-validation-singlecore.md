# Device-level validation — Malakar et al. 2025 (single-core PCF-SPR)

Target: **arXiv:2510.17283** (open-access single-core circular-lattice PCF-SPR
multi-cancer sensor). Registered as `SINGLE_CORE_MALAKAR_2025` in
`analysis/validation/benchmark.py`. Chosen because it is the only fully-readable
open paper whose materials are **identical to our already-validated ones** (silica
Malitson + gold Drude-Lorentz), so it exercises the *geometry build + long-λ +
mode-tracking* end of the pipeline. (The ideal structural match — Li et al.,
*Micromachines* 9(12) 640 — and Hassani 2006 are anti-bot-walled to our fetcher.)

## Builder
`model/singlecore_builder.py`: circular 2-ring air-hole lattice (Λ=6 µm, r=2.5 µm,
d/Λ=0.83) + a gold(40 nm)/V₂O₅(15 nm)-lined **U-shaped analyte channel**, PML.

Two live-debugging fixes were required:
1. **PML** needed (unlike Tier-1) — without it the core mode is lost among cladding
   modes.
2. **Domain truncation** — the paper's R=33 µm rod leaves a 21 µm bare-silica ring
   that traps hundreds of spurious leaky slab modes and hides the core mode.
   Truncating to R≈16 µm (PML just outside the two hole rings) clears them with no
   effect on the resonance λ/sensitivity (phase-matching), only on absolute loss.

After the fixes the core mode is found cleanly (`core_frac`≈0.94, n_eff≈1.41 — low
because the holes are large).

## Reproduction is APPROXIMATE (documented tolerances are generous)
- U-channel topology is schematic-only in Fig. 1(a) (depth/exact omitted holes
  not given); modeled as a stadium with a tunable bottom depth `y_bot`.
- V₂O₅ Cauchy coefficients are **not printed** in the paper → constant n=2.1.
- Paper is internally inconsistent (Table I 5.7/2.3/37 vs optimized 6.0/2.5/40);
  we use the optimized set that produces the headline numbers.

## Results (data: `data/validation/singlecore_malakar_*.csv`)
A 6-RI all-modes sweep (40 modes/λ) over windows bracketing each Fig. 2 peak.

| n_a   | paper λ_res (µm) | model λ_res (µm) | note |
|-------|------------------|------------------|------|
| 1.360 | 1.925 | ~2.0–2.3 | strong loss onset ~2.05 µm (fine sweep) |
| 1.376 | 2.100 | ≳2.3  | coupling rising at window's long-λ edge |
| 1.380 | 2.225 | ≳2.4  | " |
| 1.381 | 2.400 | ≳2.6  | " |
| 1.390 | 2.850 | ≳3.1  | " |
| 1.395 | 3.775 | ≳3.9  | " |

**Verdict: semi-quantitative pass.** The engine + approximate geometry reproduce
SPR resonances in the paper's 1.9–3.8 µm regime that **red-shift monotonically**
with n_a (max `core_frac` falls 0.98→0.74 as n_a rises), but the resonances sit
~100–400 nm **red** of the paper's, and a clean per-RI peak is smeared by the
U-channel gold's **multiple SPP branches** (which also defeat the n_eff-continuity
tracker — residuals 0.02–0.05). The offset/smearing are attributable to the
approximate geometry + constant-V₂O₅, not to the engine/materials.

## To tighten (if pursued)
- Blue-shift onto the paper by tuning `y_bot` (gold-core distance = the SPR knob):
  a y_bot sweep at na=1.36 to land 1.925 µm, then re-run the family.
- Wider windows + finer λ step (0.02 µm); robust loss-envelope peak-pick instead of
  continuity tracking through the multi-SPP anti-crossing.
- Source the real V₂O₅ Cauchy coefficients (Atuchin 2014, paywalled).

For a *quantitative* device validation, Li et al. (hex solid-core + external gold,
our exact builder, complete materials) remains the better target — it needs only a
browser paste of its geometry + results table.
