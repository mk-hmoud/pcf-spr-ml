"""Geometry sampling for the Tier-1 scale-up.

The pilot/shakedown used a uniform Sobol draw over the full design box
(``scout_datagen.pilot_geometries``). The shakedown3 design-space map
(``analysis/design_space.py``) showed that box is NOT uniformly productive: the
small-pitch corner is anomaly-prone (62 % blue-shift anomalies at p<2.0 vs 0 % at
p>=2.4) and mostly low-sensitivity, while p>=2.2 yields ~67-80 % well-behaved
sensors. So for the real dataset we sample the SAME box but weight the density by
pitch -- concentrating solves where the yield is high while still COVERING the
small-pitch corner (it holds the highest-sensitivity designs, e.g. shakedown3's
g20 at p=1.86, and the failure boundary the surrogate must learn).

Stratification is on pitch only: it is the dominant, unambiguous axis in the map
(the anomaly gradient is monotone and clean). ``dr``/``tau`` are drawn full-range
within each stratum -- the dr effect is real but secondary (and noisier at N=40),
and the surrogate/designer need full dr/tau coverage. Stratifying on a weak,
noisy axis would overfit the sampler to shakedown noise.
"""
from __future__ import annotations

import warnings

import numpy as np

# Design box (p [um], dr=d/Lambda, tau [nm]) -- identical to the pilot's box so
# the two are directly comparable. dr high is 0.75 (<0.8) so holes stay inside
# r_clad = 1.4*p (see pilot_geometries / CLAUDE.md tuned design).
BOX_LO = (1.8, 0.40, 30.0)
BOX_HI = (2.6, 0.75, 60.0)

# Yield-weighted pitch strata from the shakedown3 map: (p_lo, p_hi, weight).
# Weights concentrate density on the productive p>=2.2 half while keeping real
# (not token) coverage of the transition and small-pitch-explore bands. Compare
# to the width-proportional (uniform) split 50/25/25: this over-weights the
# core and under-weights explore.
PITCH_STRATA = (
    (2.2, 2.6, 0.60),    # core -- ~67-80 % GOOD, 0-22 % anomaly
    (2.0, 2.2, 0.25),    # transition -- mixed
    (1.8, 2.0, 0.15),    # explore -- low yield but holds the high-S corner + boundary
)


def allocate(n: int, weights) -> list[int]:
    """Split ``n`` across strata by ``weights`` (largest-remainder, sums to n)."""
    wsum = float(sum(weights))
    if wsum <= 0:
        raise ValueError("weights must sum to > 0")
    raw = [n * w / wsum for w in weights]
    base = [int(np.floor(x)) for x in raw]
    leftover = n - sum(base)
    order = sorted(range(len(weights)), key=lambda i: raw[i] - base[i], reverse=True)
    for k in range(leftover):
        base[order[k % len(order)]] += 1
    return base


def stratified_geometries(n_geom: int, seed: int = 42, strata=PITCH_STRATA,
                          box_lo=BOX_LO, box_hi=BOX_HI,
                          interleave: bool = True) -> list[dict]:
    """Pitch-stratified, yield-weighted Sobol geometries over the design box.

    Returns a deterministic length-``n_geom`` list of
    ``{"geometry_group","p","dr","tau"}`` dicts with a stable global index in each
    ``geometry_group`` -- so the parallel launcher's index partitioning
    reconstructs the same geometry for a given index. Each stratum draws its own
    scrambled Sobol (seed offset by stratum) so strata are independent yet
    reproducible.

    With ``interleave=True`` (the default) the strata are INTERLEAVED rather than
    emitted in contiguous core->transition->explore blocks: each point gets a
    fractional within-stratum rank ``(r + 0.5) / cnt`` and the global order sorts
    on that, so any *prefix* of the list holds the strata in ~their target
    proportions. This matters because a partially-finished run (an interrupted or
    early-stopped sweep) is then an unbiased subsample of the design space, not an
    all-high-pitch head followed by an all-low-pitch tail. It changes ONLY the
    order: the full length-``n_geom`` set and its per-stratum counts are identical
    to the contiguous layout, and ``gi`` is assigned AFTER interleaving so the
    embedded index still equals the list position the launcher partitions on.

    ``interleave=False`` keeps the legacy contiguous core->transition->explore
    layout. This is frozen on purpose: an in-flight run resumes by
    ``geometry_group`` name and partitions shards by list index, so a run started
    under the old order MUST keep reconstructing that exact order on every
    relaunch -- reordering mid-run would remap every index and corrupt resume.
    New runs should use the interleaved order; the ``scout_datagen`` ``stratified``
    sampling mode maps to the legacy order and ``stratified_interleaved`` to the
    new one, so the mode string a run records in its manifest pins its order."""
    from scipy.stats import qmc

    counts = allocate(n_geom, [s[2] for s in strata])
    drawn: list[tuple] = []  # (frac_rank, si, p, dr, tau)
    for si, ((p_lo, p_hi, _w), cnt) in enumerate(zip(strata, counts)):
        if cnt <= 0:
            continue
        lo = np.array([p_lo, box_lo[1], box_lo[2]])
        hi = np.array([p_hi, box_hi[1], box_hi[2]])
        with warnings.catch_warnings():
            # Non-power-of-2 Sobol draws warn about balance; a scrambled draw is
            # still a valid low-discrepancy sample for our purpose.
            warnings.simplefilter("ignore")
            unit = qmc.Sobol(d=3, scramble=True, seed=seed + si + 1).random(cnt)
        for r, (p, dr, tau) in enumerate(qmc.scale(unit, lo, hi)):
            p, dr, tau = round(float(p), 4), round(float(dr), 4), round(float(tau), 1)
            drawn.append(((r + 0.5) / cnt, si, p, dr, tau))
    # Interleave by fractional within-stratum rank; tie-break on stratum index so
    # ties resolve core-first and the result stays deterministic. The sort is
    # stable, so within a stratum the Sobol order is preserved. When interleave is
    # off, ``drawn`` is already in legacy contiguous order (stratum-major, Sobol
    # order within each) -- leave it untouched so the output is byte-identical to
    # the pre-interleave sampler.
    if interleave:
        drawn.sort(key=lambda t: (t[0], t[1]))
    geoms: list[dict] = []
    for gi, (_key, _si, p, dr, tau) in enumerate(drawn):
        geoms.append({
            "geometry_group": "g%03d_p%.3f_dr%.3f_tau%.1f" % (gi, p, dr, tau),
            "p": p, "dr": dr, "tau": tau,
        })
    return geoms
