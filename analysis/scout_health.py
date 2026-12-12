"""Live dataset-health monitor for the scout datagen run.

The two-stage scout run writes one crash-atomic checkpoint per geometry
(``<root>/shard*/checkpoints/<geom>.results.csv``). This module reads those
*as they land* and reports whether the dataset growing on disk is physically
sensible -- so a *systematic* design problem (resonances piling up at a window
edge, sensitivities going the wrong way, a whole pitch band coming out dead)
surfaces in hours instead of after a multi-day run finishes.

It is read-only and depends only on numpy/pandas -- safe to run against a live
run without touching the engine or competing for its memory.

The verdict is judged over the **sensing band** (n_a <= SENSING_NA_MAX), because
the SPR resonance decouples near the top of the contract (n_a ~ 1.40): the loss
peak collapses and its located wavelength becomes an unreliable remnant that
breaks monotonicity. Those high-n_a points are real physics (we keep the
spectra -- they bound the surrogate's collapse regime), but they must not
pollute the design-quality verdict. The collapse is reported separately.

Design-quality labels (per geometry, over its resolved sensing-band n_a family):
  GOOD    -- every sensing n_a resolved on a trustworthy core branch AND the
             resonance red-shifts monotonically with n_a (positive sensitivity).
  ANOM    -- resolved, but the family is non-monotonic or blue-shifts (negative
             sensitivity): real physics at small pitch (see the small-pitch
             memo), kept as data but flagged as a poor sensing design.
  PARTIAL -- some sensing n_a resolved, some not (mixed family).
  DEAD    -- no sensing n_a resolved (all non_sensing/out_of_range/non_core/no_data).

``resonance_lam`` is in micrometres and ``na`` is dimensionless, so sensitivity
here is d(lam)/d(na) in **um/RIU**; the report also prints it as nm/RIU.
"""

from __future__ import annotations

import glob
import os
import re

import numpy as np
import pandas as pd

_GEOM_RE = re.compile(r"g(\d+)_p([\d.]+)_dr([\d.]+)_tau([\d.]+)")

# Top of the sensing band: at/above this n_a the SPR typically decouples (loss
# peak collapses), so the verdict is judged only up to here. The loss ratio
# across this boundary is reported as the "high-n_a collapse" diagnostic.
SENSING_NA_MAX = 1.3825
_COLLAPSE_RATIO = 0.3   # CL(top n_a)/CL(sensing edge) below this = collapsed

# Pitch bands we tracked during design (the yield is strongly pitch-dependent:
# small pitch blue-shifts / decouples, large pitch sings cleanly).
_PITCH_BINS = [(0.0, 2.0), (2.0, 2.2), (2.2, 2.4), (2.4, 9.9)]


def parse_geom(geometry_group: str) -> dict:
    """Pull the (index, p, dr, tau) a geometry_group name encodes."""
    m = _GEOM_RE.match(str(geometry_group))
    if not m:
        return {"idx": None, "p": np.nan, "dr": np.nan, "tau": np.nan}
    return {"idx": int(m.group(1)), "p": float(m.group(2)),
            "dr": float(m.group(3)), "tau": float(m.group(4))}


def load_results(root: str) -> pd.DataFrame:
    """Concatenate every geometry's results.csv under ``root`` (all shards).

    Returns a per-(geometry, n_a) frame with p/dr/tau parsed from the name.
    Empty frame if nothing has landed yet."""
    files = sorted(glob.glob(os.path.join(root, "shard*", "checkpoints",
                                          "*.results.csv")))
    files += sorted(glob.glob(os.path.join(root, "checkpoints",
                                           "*.results.csv")))  # single-dir layout
    frames = []
    for f in files:
        try:
            df = pd.read_csv(f)
        except (pd.errors.EmptyDataError, OSError):
            continue
        if not len(df):
            continue
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    geo = out["geometry_group"].map(parse_geom).apply(pd.Series)
    return pd.concat([out, geo], axis=1)


def sensitivity(na: np.ndarray, lam_um: np.ndarray) -> float:
    """Least-squares d(lam)/d(na) [um/RIU] over a resolved family (>=2 points)."""
    if len(na) < 2 or np.ptp(na) == 0:
        return np.nan
    return float(np.polyfit(na, lam_um, 1)[0])


def _high_na_collapse(g: pd.DataFrame, sensing_na_max: float) -> float:
    """CL ratio across the sensing edge: CL(top n_a)/CL(highest sensing n_a).

    Small (< _COLLAPSE_RATIO) means the SPR has decoupled above the band. NaN if
    either endpoint has no loss value."""
    r = g.set_index("na")
    hi = g.loc[g["na"] > sensing_na_max, "na"]
    lo = g.loc[g["na"] <= sensing_na_max, "na"]
    if hi.empty or lo.empty:
        return np.nan
    c_hi = r.loc[hi.max(), "cl_db_per_m"]
    c_lo = r.loc[lo.max(), "cl_db_per_m"]
    if pd.isna(c_hi) or pd.isna(c_lo) or c_lo <= 0:
        return np.nan
    return float(c_hi / c_lo)


def classify_geometry(g: pd.DataFrame, sensing_na_max: float = SENSING_NA_MAX) -> dict:
    """Design-quality verdict for one geometry, judged over the sensing band."""
    band = g[g["na"] <= sensing_na_max]
    n_na = band["na"].nunique()
    res = band[band["status"] == "resolved"]
    trusted = res[res["is_core_trustworthy"].astype(str).isin(["True", "true"])
                  | (res["is_core_trustworthy"] == True)]  # noqa: E712
    n_res = res["na"].nunique()
    label = "DEAD"
    sens = np.nan
    if n_res == 0:
        label = "DEAD"
    elif n_res < n_na:
        label = "PARTIAL"
    else:
        # full sensing family resolved -> GOOD iff monotone red-shift
        fam = (trusted if len(trusted) == len(res) else res).sort_values("na")
        sens = sensitivity(fam["na"].to_numpy(float),
                           fam["resonance_lam"].to_numpy(float))
        dif = np.diff(fam["resonance_lam"].to_numpy(float))
        monotone_up = np.all(dif > 0) if len(dif) else False
        label = "GOOD" if (monotone_up and sens > 0) else "ANOM"
    ratio = _high_na_collapse(g, sensing_na_max)
    return {"geometry_group": g["geometry_group"].iloc[0],
            "idx": g["idx"].iloc[0], "p": g["p"].iloc[0], "dr": g["dr"].iloc[0],
            "tau": g["tau"].iloc[0], "n_na_sensing": n_na, "n_resolved_sensing": n_res,
            "label": label, "sensitivity_um_per_riu": sens,
            "high_na_cl_ratio": ratio,
            "high_na_collapsed": bool(ratio < _COLLAPSE_RATIO)
            if not np.isnan(ratio) else False,
            "res_lam_min": res["resonance_lam"].min() if n_res else np.nan,
            "res_lam_max": res["resonance_lam"].max() if n_res else np.nan}


def geometry_table(results: pd.DataFrame) -> pd.DataFrame:
    """One row per geometry with its design-quality verdict."""
    if not len(results):
        return pd.DataFrame()
    rows = [classify_geometry(g) for _, g in results.groupby("geometry_group")]
    return pd.DataFrame(rows).sort_values("idx").reset_index(drop=True)


def _fmt_pct(n, d):
    return f"{n:4d} ({100*n/d:4.0f}%)" if d else f"{n:4d} (  - )"


def report(root: str, n_target: int = 1024) -> str:
    """Build the full human-readable health report for ``root``."""
    results = load_results(root)
    L = []
    if not len(results):
        return "no checkpoints yet under %s" % root
    geo = geometry_table(results)
    n_geom = len(geo)
    L.append(f"DATASET HEALTH  --  {root}")
    L.append(f"  geometries checkpointed : {n_geom}/{n_target} "
             f"({100*n_geom/n_target:.1f}%)")
    L.append(f"  (geometry, n_a) rows    : {len(results)}")

    # per-(geom,na) status mix
    L.append("\n  (geometry, n_a) status mix:")
    for st, c in results["status"].value_counts().items():
        L.append(f"    {st:16} {_fmt_pct(c, len(results))}")

    # design-quality verdict mix (judged over the sensing band, n_a <= cutoff)
    L.append(f"\n  geometry design-quality verdict (sensing band n_a<={SENSING_NA_MAX}):")
    for lab in ["GOOD", "ANOM", "PARTIAL", "DEAD"]:
        L.append(f"    {lab:16} {_fmt_pct(int((geo['label']==lab).sum()), n_geom)}")

    # high-n_a SPR decoupling -- expected physics, tracked (not a defect)
    coll = geo["high_na_cl_ratio"].dropna()
    if len(coll):
        L.append(f"\n  high-n_a collapse (CL above n_a={SENSING_NA_MAX} vs at edge):")
        L.append(f"    median ratio {np.median(coll):.2f}   "
                 f"collapsed (<{_COLLAPSE_RATIO}): "
                 f"{_fmt_pct(int(geo['high_na_collapsed'].sum()), n_geom)}  "
                 f"-- expected: sensing cutoff ~n_a {SENSING_NA_MAX}")

    # yield by pitch band (the key design signal)
    L.append("\n  verdict by pitch band (p, um):")
    L.append(f"    {'band':12} {'n':>4}  {'GOOD':>9} {'ANOM':>9} "
             f"{'PART':>9} {'DEAD':>9}")
    for lo, hi in _PITCH_BINS:
        sub = geo[(geo["p"] >= lo) & (geo["p"] < hi)]
        if not len(sub):
            continue
        row = f"    {f'{lo:.1f}-{hi:.1f}':12} {len(sub):4d}  "
        for lab in ["GOOD", "ANOM", "PARTIAL", "DEAD"]:
            row += f"{_fmt_pct(int((sub['label']==lab).sum()), len(sub)):>9} "
        L.append(row)

    # sensitivity distribution (GOOD + ANOM geometries)
    sens = geo["sensitivity_um_per_riu"].dropna()
    if len(sens):
        q = np.nanpercentile(sens, [5, 50, 95])
        L.append("\n  sensitivity d(lam)/d(na) over sensing band (full-family geoms):")
        L.append(f"    median {q[1]*1000:8.0f} nm/RIU   "
                 f"[5-95%: {q[0]*1000:.0f} .. {q[2]*1000:.0f}]   "
                 f"negative (blue-shift): {int((sens<0).sum())}/{len(sens)}")

    # resonance coverage vs the model band
    rl = results.loc[results["status"] == "resolved", "resonance_lam"].dropna()
    if len(rl):
        L.append("\n  resolved resonance lambda (um):")
        L.append(f"    range {rl.min():.3f} .. {rl.max():.3f}   "
                 f"median {rl.median():.3f}")

    # red flags worth a human glance (high-n_a collapse is expected, not flagged)
    flags = []
    dead_frac = (geo["label"] == "DEAD").mean()
    if dead_frac > 0.25:
        flags.append(f"high DEAD fraction ({dead_frac:.0%}) -- check the engine/gate")
    partial_frac = (geo["label"] == "PARTIAL").mean()
    if partial_frac > 0.4:
        flags.append(f"high PARTIAL fraction ({partial_frac:.0%}) in the sensing band "
                     "-- resonances dropping out below the cutoff, check the lambda window")
    if len(sens) and (sens < 0).mean() > 0.5:
        flags.append("majority blue-shift in the sensing band -- expected only for small pitch")
    # resonances pinned at the scout's wide contract edge (2.2 um), on sensing-band
    # resolved rows only (high-n_a remnants can legitimately sit anywhere)
    rl_sense = results.loc[(results["status"] == "resolved")
                           & (results["na"] <= SENSING_NA_MAX), "resonance_lam"].dropna()
    if len(rl_sense) and (rl_sense >= 2.15).mean() > 0.1:
        flags.append("sensing-band resonances near the 2.2 um contract edge "
                     "-- possible edge-pinning")
    if flags:
        L.append("\n  FLAGS:")
        L.extend("    ! " + f for f in flags)
    else:
        L.append("\n  no red flags.")
    return "\n".join(L)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Scout datagen dataset-health report")
    ap.add_argument("--root", default="data/scout_prod",
                    help="run root holding shard*/checkpoints/")
    ap.add_argument("--n-target", type=int, default=1024,
                    help="total geometries planned (for the %% done figure)")
    ap.add_argument("--csv", default=None,
                    help="also write the per-geometry verdict table here")
    args = ap.parse_args(argv)
    print(report(args.root, args.n_target))
    if args.csv:
        geometry_table(load_results(args.root)).to_csv(args.csv, index=False)
        print(f"\nper-geometry table -> {args.csv}")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
