# Sensitivity-label gap: the λ-window / n_a-resolution bottleneck

**Status:** investigated 2026-12-16, **deferred — revisit later**. No code or
run config changed as a result of this note. Measured on the in-flight
`data/scout_prod` run at 586/1024 done geometries.

Related: [`lambda-window-scope.md`](lambda-window-scope.md) (the original fixed-
vs-adaptive window decision), [`dataset-design.md`](dataset-design.md) §4a
(ranges), memories `spr-collapse-high-na`, `spr-smallpitch-blueshift`.

---

## TL;DR

The forward confinement-loss surrogate is essentially solved (CL R² ≈ 0.99 on
unseen geometries, beats the PLOS One 2025 bar of 0.961). The **resonance
sensitivity** head is stuck at **R² ≈ 0.72** (bar: 0.868) and — critically — a
learning curve shows it **does not improve with more geometries**. The ceiling
is the **sensitivity label**, not the sample size:

- Sensitivity = slope dλ/dn_a fit over only **4 n_a points** in the sensing band.
- **35 % of geometries have <4 usable points**, because their resonance falls
  red of the λ-scan high bound (2.2 µm) or on a non-core branch.

The cheapest high-leverage fix is to **widen the red end of the λ contract**
(2.2 → ~2.6 µm) in a *future* run / targeted re-sim pass — recovering ~114 of
210 deficient geometries with **no new geometries and no finer n_a grid**.

---

## The problem

Surrogate early-look at 586 geoms (neural ensemble, GPU, grouped CV +
unseen-geometry test):

| target | neural | XGB (fast) | lit. bar (PLOS 2025) |
|--------|-------:|-----------:|---------------------:|
| n_eff real R² | 0.999 | 0.995 | 0.998 |
| confinement-loss R² | **0.991** | 0.943 | 0.961 |
| sensitivity R² | **0.72** | 0.71 | **0.868** |
| resonance λ MAE | 14–18 nm | 26 nm | — |

Forward head: great. Sensitivity head: below bar and the limiting deliverable
(it is the quantity the prior SIU paper, doc 11636469, was about).

## Finding 1 — sensitivity is NOT sample-count limited

Learning curve (neural, ensemble=1, 3-fold grouped CV, 3 random geom subsamples
per N, averaged):

| geoms | CL R² | sensitivity R² | resonance MAE |
|------:|------:|---------------:|--------------:|
| 100 | 0.958 | 0.31 | 30 nm |
| 200 | 0.977 | 0.70 | 21 nm |
| 300 | 0.982 | 0.68 | 20 nm |
| 400 | 0.986 | 0.67 | 18 nm |
| 500 | 0.987 | 0.72 | 18 nm |
| 586 | 0.987 | 0.72 | 18 nm |

- **Forward CL saturates by ~400–500 geoms** (per pitch band).
- **Sensitivity is flat at ~0.72 from N=200 onward** — more geometries of the
  same kind do not help. The limiter is elsewhere.

> ⚠️ **Representativeness caveat.** The in-flight run uses the *frozen contiguous*
> `stratified` sampler, so the 586 done geoms are **~99 % the high-pitch core
> stratum** (581 core / 5 transition / 0 explore). Every number here is a
> **high-pitch-band** measurement. Low-pitch (where the blue-shift physics lives)
> is not sampled yet and could shift both curves. Re-run this analysis when the
> run completes, and prefer the **interleaved** sampler for future runs so any
> prefix is representative.

## Finding 2 — the sensitivity label is built from only 4 n_a points

n_a grid: **1.33, 1.3475, 1.365, 1.3825, 1.40**, uniform spacing 0.0175 RIU.
Sensing band (≤ `SENSING_NA_MAX` = 1.3825; 1.40 excluded as the SPR-collapse
point) = **4 points over a 0.0525 RIU span**. Every sensitivity label is a
straight-line slope through ≤4 points, each carrying ~18 nm of resonance-location
noise → per-geom slope uncertainty of a few hundred nm/RIU on signals of a few
thousand nm/RIU (~5–10 % label noise), which caps R² right around the observed
0.72. No amount of extra geometries fixes a noisy label.

Points actually available per geometry (after the tracker's "resolved" QC):

| n_a points in band | # geoms | share |
|-------------------:|--------:|------:|
| 4 (full) | 383–385 | 65 % |
| 3 | 130 | 22 % |
| 2 | 58 | 10 % |
| 1 | 16 | 3 % |

## Finding 3 — why points are lost, and which are recoverable

Sensing-band points (2,380 across 594 geoms), by drop reason:

| bucket (status) | points | share | recoverable by wider λ? |
|-----------------|-------:|------:|-------------------------|
| resolved (good) | 2,062 | 87 % | — already good |
| **off-window, peak red of 2.2 µm** (`out_of_range`) | **126** | 5 % | **✅ yes — widen red bound** |
| physics (`non_core` + `non_sensing`) | 162 | 7 % | ❌ no — wrong branch / no real peak |
| transient (`no_data`, engine returned no modes) | 30 | 1 % | ⟳ re-run, not a window issue |

Plus **49 "resolved" points sit at their zoom-window edge** → reported but with
degraded peak-location precision (re-centering the zoom would sharpen them).

Off-window peaks skew to **high pitch** (larger Λ red-shifts the resonance past
the 2.2 µm bound) — a systematic high-pitch × low-n_a gap, and exactly the corner
we have most of right now.

## Recoverability (geom level, 594 geoms)

- 385 already have the full 4 resolved sensing points.
- 210 are short of 4. Widening the red bound would:
  - promote **64 geoms to a full 4-point slope**, and
  - push **~50 more from ≤2 → ≥3 points** (unusable → usable slope).
  - → **~114 of 210 deficient geoms (54 %) recovered**, no new geometries.
- **30 geoms stay <3 even after recovery** — genuinely physics-limited (no clean
  sensing resonance exists); a real coverage boundary, not a fixable gap.

---

## Recommended solution

**Do NOT change the running contract.** The λ bounds are part of the sweep
config; changing them mid-run makes early (narrow-window) and late (wide-window)
geoms inconsistent and pollutes the dataset. Keep `data/scout_prod` internally
consistent and finish it as-is.

Then, ranked by leverage-per-cost:

1. **Widen the red bound of the λ contract, 2.2 → ~2.6 µm** — the primary fix.
   - Apply in **(a)** a small *targeted re-sim pass* over just the ~126
     `out_of_range` + ~30 `no_data` points after this run (≈ 5 % of sims, not a
     full re-run), and **(b)** the next / interleaved run from the start.
   - Recovers ~114 geoms' sensitivity labels and fixes the 49 edge-sitting
     precision cases. No extra n_a points, no extra geometries.
   - **Precondition:** the 2.2 µm cap is `tier1.PARAMETERS['l']['max']`, set
     because "the COMSOL model is only valid for λ in this range." Confirm the
     Tier-1 materials stay valid to ~2.6 µm (Sellmeier silica + Drude-Lorentz
     gold are normally valid well past 2.6 µm — verify, don't assume) before
     raising it.
2. **Finer / narrower second λ zoom** — cut the ~18 nm resonance-location noise
   (zoom is 51 pts over ±0.25 µm ≈ 10 nm resolution; 18 nm MAE ≈ 2 steps).
   Tightens every slope; only adds λ points inside existing sweeps, so far
   cheaper than adding n_a values.
3. **Finer n_a grid, 4 → ~8 sensing points** — most direct, most expensive. Each
   extra n_a is a full adaptive λ sweep, so ~9 total n_a ≈ **+80 % sim time per
   geometry** (throughput ~5.9 → ~3.3 geoms/h). Last resort, and better run on
   the spare lab machines than on the main run.

## Open questions / to check when we pick this up

- Re-run the learning curve once the run completes (low-pitch filled) — does the
  forward saturation point move, and does sensitivity change?
- Validate Tier-1 material models at 2.2–2.6 µm before widening the contract.
- Decide: targeted re-sim of `data/scout_prod` vs. roll the wider bound only
  into the next (interleaved) run.
- The 30 physics-limited geoms: confirm they are genuine no-resonance cases, not
  a tracker QC false-negative.

## Reproduce

```
# early-look surrogate (neural ensemble, GPU):
python -m analysis.surrogate.train data/scout_prod --out runs/neural_586g \
    --model neural --resonance-model mlp --ensemble 3 --cv 5 --epochs 400 --device cuda
# learning curve + bucket analysis: scratch scripts used on 2026-12-16
# (learning_curve.py; status/reason aggregation over */checkpoints/*.results.csv)
```
