"""Acceptance-gate QC for an adaptive-sweep dataset (``scout_results.csv``).

This is the objective pass/fail check we run on a scout/shakedown run before
scaling it up. It turns the ad-hoc audit that caught the mode-selection problem
(cladding/radiation peaks mislabelled as resonances) into a reproducible report
with explicit, reviewable thresholds.

What it measures
----------------
* **Resolved fraction** -- status breakdown over all (geometry, n_a) pairs.
* **Core-trustworthy fraction** -- of the resolved pairs, how many cleared the
  core-ness gate (``is_core_trustworthy`` column, added by scout_sweep fix #1).
  For an older dataset without that column it falls back to ``status==resolved``
  and flags core-ness QC as unavailable.
* **Monotonic red-shift** -- per geometry, the SPR resonance must red-shift with
  increasing n_a (the sensing mechanism). Fraction of geometries that do. Scored
  only inside the sensor operating band (``na <= na_operating_max``, default 1.40
  = corpus-median upper analyte RI): above it the external-gold-ring SPR decouples
  and collapses in place (it does NOT red-shift out of the window -- confirmed by
  a wide-lambda diagnostic to 3.0 um; see docs/lambda-window-scope.md), so those
  pairs are out of spec by design, not gate failures. A within-geometry family-CL
  floor additionally drops decoupled (high core_frac but non-SPR) pairs.
* **Wavelength sensitivity** -- per geometry, both the average slope
  S = d(lambda)/d(n_a) [nm/RIU] over the band and the *peak local* sensitivity
  (steepest red-shifting consecutive-pair slope). The corpus envelope is built
  from reported *peak* sensitivities, so the in-band check compares it against the
  peak-local value (the average over a low-RI window structurally understates it).
* **Peak-CL distribution** -- a sanity check on confinement-loss magnitude.

Literature envelope
--------------------
The sensitivity band is grounded in this repo's own harvested corpus: the
reported max sensitivities in ``corpus/out/ranges.jsonl`` (N=422 with a value)
span p05 = 2,004 to p95 = 86,805 nm/RIU, median 13,525, with a tail of clear
extraction errors (up to 3.3e8). We bake the p05-p95 band as the plausibility
envelope and the p99 (~1.4e5) as a hard "almost certainly an artifact" ceiling.
``sensitivity_band_from_corpus`` recomputes these from the jsonl so the band can
be refreshed if the corpus grows. Our sweep reports an *average* slope over the
n_a range, so it should sit at or below each paper's reported *max* -- the band
is a generous plausibility check, not a point target.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

# --- literature sensitivity envelope (corpus-grounded; see module docstring) --- #
# Computed from corpus/out/ranges.jsonl on 2026-12-10 (N=422 reporting a value):
#   p05=2004  p50=13525  p95=86805  p99=142475 nm/RIU.
SENS_BAND_LO_NM_PER_RIU = 2000.0        # corpus p05
SENS_BAND_HI_NM_PER_RIU = 87000.0       # corpus p95
SENS_MEDIAN_NM_PER_RIU = 13500.0        # corpus p50 (context only)
SENS_ARTIFACT_CEILING_NM_PER_RIU = 1.4e5   # corpus p99 -- above this = artifact


def sensitivity_band_from_corpus(ranges_jsonl: str, lo_pct: float = 5.0,
                                 hi_pct: float = 95.0) -> dict:
    """Recompute the sensitivity envelope from ``corpus/out/ranges.jsonl``.

    Returns {n, lo, median, hi, p99, max}. Lets the baked-in band be refreshed
    (or audited) against the corpus rather than trusted blindly.
    """
    vals = []
    with open(ranges_jsonl) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            s = json.loads(line).get("max_sensitivity_nm_per_riu")
            try:
                s = float(s)
            except (TypeError, ValueError):
                continue
            if s > 0:
                vals.append(s)
    v = np.asarray(vals, dtype=float)
    if v.size == 0:
        raise ValueError(f"no usable sensitivity values in {ranges_jsonl}")
    return {
        "n": int(v.size),
        "lo": float(np.percentile(v, lo_pct)),
        "median": float(np.median(v)),
        "hi": float(np.percentile(v, hi_pct)),
        "p99": float(np.percentile(v, 99)),
        "max": float(v.max()),
    }


# --------------------------------------------------------------------------- #
# Acceptance thresholds
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class AcceptanceCriteria:
    """Pass/fail thresholds for the acceptance gate. Deliberately explicit so the
    gate is reviewable rather than a set of numbers typed into a notebook."""
    min_core_trustworthy_frac: float = 0.90   # of resolved pairs
    min_monotonic_frac: float = 0.90          # of geometries with >=2 usable n_a
    min_in_band_frac: float = 0.80            # of monotonic geometries
    sens_lo: float = SENS_BAND_LO_NM_PER_RIU
    sens_hi: float = SENS_BAND_HI_NM_PER_RIU
    # A geometry's resonances count as monotonic if no step red->blue exceeds this
    # (sub-step numerical wiggles are not real reversals).
    mono_tol_nm: float = 1.0
    # Sensor operating band. Analyte RI above this is outside the device's sensing
    # window: the external-gold-ring SPR decouples (collapses in place, does NOT
    # red-shift out of range) above ~1.40, which is also the corpus-median upper
    # analyte RI across the field (N=331; see docs/lambda-window-scope.md). Pairs
    # with n_a above this are EXCLUDED from the monotonic/sensitivity scoring --
    # they are out of spec by design, not gate failures. Set high (e.g. 2.0) to
    # score every n_a (legacy behaviour).
    na_operating_max: float = 1.40
    # Within one geometry, a resolved pair whose peak CL has collapsed below this
    # fraction of that geometry's brightest kept pair is a decoupled/non-SPR
    # feature (typically high core_frac but no anti-crossing -- core-trustworthy
    # yet NOT the sensing resonance), so it is dropped from the scoring. The floor
    # is relative, so it spares a uniformly-weak geometry and only fires on a true
    # in-geometry collapse. 0 disables (legacy behaviour).
    min_family_cl_frac: float = 0.20


# --------------------------------------------------------------------------- #
# Column plumbing
# --------------------------------------------------------------------------- #
HAS_TRUST_COL = "is_core_trustworthy"


def _usable_mask(df: pd.DataFrame) -> tuple[pd.Series, bool]:
    """Rows usable as training labels: resolved AND (if the core-ness column
    exists) core-trustworthy. Returns (mask, core_qc_available)."""
    resolved = df["status"] == "resolved"
    if HAS_TRUST_COL in df.columns:
        trust = df[HAS_TRUST_COL].fillna(False).astype(bool)
        return (resolved & trust), True
    return resolved, False


# --------------------------------------------------------------------------- #
# Per-metric computation (pure; operate on frames so tests need no COMSOL)
# --------------------------------------------------------------------------- #
def status_summary(df: pd.DataFrame) -> dict:
    counts = {str(k): int(v) for k, v in df["status"].value_counts().items()}
    total = int(len(df))
    resolved = counts.get("resolved", 0)
    return {"total_pairs": total, "n_geometries": int(df["geometry_group"].nunique()),
            "counts": counts, "resolved": resolved,
            "resolved_frac": (resolved / total) if total else 0.0}


def core_trustworthy_summary(df: pd.DataFrame) -> dict:
    resolved = df[df["status"] == "resolved"]
    n_res = int(len(resolved))
    if HAS_TRUST_COL not in df.columns:
        return {"available": False, "n_resolved": n_res,
                "n_trustworthy": n_res, "trustworthy_frac": float("nan")}
    n_tw = int(resolved[HAS_TRUST_COL].fillna(False).astype(bool).sum())
    return {"available": True, "n_resolved": n_res, "n_trustworthy": n_tw,
            "trustworthy_frac": (n_tw / n_res) if n_res else 0.0}


def per_geometry_sensitivity(df: pd.DataFrame,
                             crit: AcceptanceCriteria) -> pd.DataFrame:
    """Per geometry over its *scored* pairs: monotonic red-shift flag and the
    linear wavelength sensitivity S=d(lambda)/d(n_a) [nm/RIU].

    A pair is scored iff it is usable (resolved AND core-trustworthy) AND inside
    the sensor operating band (``na <= na_operating_max``) AND its peak CL has not
    collapsed below ``min_family_cl_frac`` of the geometry's brightest kept pair.
    Geometries left with fewer than 2 scored n_a get monotonic=NaN (undeterminable).
    ``n_dropped_band`` / ``n_dropped_collapse`` record what each filter removed."""
    usable, _ = _usable_mask(df)
    u = df[usable].copy()
    u["na"] = u["na"].astype(float)
    rows = []
    for gg, g_all in u.groupby("geometry_group"):
        g = g_all.sort_values("na")
        # 1) operating-band cap -- high-n_a pairs are out of the sensing window.
        in_band = g["na"] <= crit.na_operating_max + 1e-9
        n_drop_band = int((~in_band).sum())
        g = g[in_band]
        # 2) family-CL floor -- drop collapsed/decoupled (non-SPR) pairs.
        n_drop_collapse = 0
        if not g.empty:
            cl = pd.to_numeric(g["cl_db_per_m"], errors="coerce")
            g = g[cl.notna()]
            cl = pd.to_numeric(g["cl_db_per_m"], errors="coerce")
            if crit.min_family_cl_frac > 0 and not g.empty:
                fam_max = float(cl.max())
                if fam_max > 0:
                    keep = cl >= crit.min_family_cl_frac * fam_max
                    n_drop_collapse = int((~keep).sum())
                    g = g[keep]
        g = g.sort_values("na")
        n = len(g)
        if n < 2:
            rows.append((gg, n, np.nan, np.nan, np.nan,
                         n_drop_band, n_drop_collapse))
            continue
        lam_nm = g["resonance_lam"].to_numpy(dtype=float) * 1000.0
        na = g["na"].to_numpy(dtype=float)
        steps = np.diff(lam_nm)
        monotonic = bool(np.all(steps >= -crit.mono_tol_nm))
        # Average slope over the band (linear fit) -- a summary number.
        sens = float(np.polyfit(na, lam_nm, 1)[0])
        # Peak LOCAL sensitivity = steepest red-shifting consecutive-pair slope.
        # This is the per-geometry analog of a paper's reported MAX sensitivity
        # (dlambda/dn_a rises toward the top of the band, so the average
        # understates it), which is what the corpus band is built from -- so the
        # in-band check compares like with like. Falls back to the steepest step
        # if none are red-shifting (a flat/blue geometry; it will be out of band).
        pair_slopes = steps / np.diff(na)
        pos = pair_slopes[pair_slopes > 0]
        sens_max_local = float(pos.max()) if pos.size else float(pair_slopes.max())
        rows.append((gg, n, monotonic, sens, sens_max_local,
                     n_drop_band, n_drop_collapse))
    return pd.DataFrame(rows, columns=["geometry_group", "n_usable_na",
                                       "monotonic", "sens_nm_per_riu",
                                       "sens_max_local_nm_per_riu",
                                       "n_dropped_band", "n_dropped_collapse"])


def sensitivity_summary(geo: pd.DataFrame, crit: AcceptanceCriteria) -> dict:
    determinable = geo[geo["n_usable_na"] >= 2]
    n_det = int(len(determinable))
    mono = determinable[determinable["monotonic"] == True]       # noqa: E712
    n_mono = int(len(mono))
    # The corpus band is reported *peak* sensitivities, so compare it against each
    # geometry's *peak local* sensitivity (not the band-average slope).
    spk = mono["sens_max_local_nm_per_riu"]
    in_band = mono[(spk >= crit.sens_lo) & (spk <= crit.sens_hi)]
    s = mono["sens_nm_per_riu"]
    return {
        "n_geometries_determinable": n_det,
        "n_monotonic": n_mono,
        "monotonic_frac": (n_mono / n_det) if n_det else 0.0,
        "n_in_band": int(len(in_band)),
        "in_band_frac": (len(in_band) / n_mono) if n_mono else 0.0,
        "sens_median": float(s.median()) if n_mono else float("nan"),
        "sens_min": float(s.min()) if n_mono else float("nan"),
        "sens_max": float(s.max()) if n_mono else float("nan"),
        "sens_peak_median": float(spk.median()) if n_mono else float("nan"),
        "sens_peak_max": float(spk.max()) if n_mono else float("nan"),
        "n_dropped_band": (int(geo["n_dropped_band"].sum())
                           if "n_dropped_band" in geo else 0),
        "n_dropped_collapse": (int(geo["n_dropped_collapse"].sum())
                               if "n_dropped_collapse" in geo else 0),
    }


def peak_cl_summary(df: pd.DataFrame) -> dict:
    usable, _ = _usable_mask(df)
    cl = df.loc[usable, "cl_db_per_m"].dropna()
    if cl.empty:
        return {"n": 0}
    return {"n": int(len(cl)),
            "median": float(cl.median()),
            "p05": float(cl.quantile(0.05)),
            "p95": float(cl.quantile(0.95)),
            "max": float(cl.max())}


# --------------------------------------------------------------------------- #
# Report + gate
# --------------------------------------------------------------------------- #
@dataclass
class QCReport:
    status: dict
    core: dict
    sensitivity: dict
    peak_cl: dict
    core_qc_available: bool
    per_geometry: pd.DataFrame = field(default=None, repr=False)


@dataclass
class GateCheck:
    name: str
    value: float
    threshold: float
    ok: bool


@dataclass
class GateResult:
    passed: bool
    checks: list


def build_report(results_df: pd.DataFrame,
                 crit: AcceptanceCriteria = None) -> QCReport:
    crit = crit or AcceptanceCriteria()
    _, core_avail = _usable_mask(results_df)
    geo = per_geometry_sensitivity(results_df, crit)
    return QCReport(
        status=status_summary(results_df),
        core=core_trustworthy_summary(results_df),
        sensitivity=sensitivity_summary(geo, crit),
        peak_cl=peak_cl_summary(results_df),
        core_qc_available=core_avail,
        per_geometry=geo,
    )


def evaluate_gate(report: QCReport, crit: AcceptanceCriteria = None) -> GateResult:
    crit = crit or AcceptanceCriteria()
    checks = []
    # Core-trustworthy fraction (only when the dataset carries the column).
    if report.core_qc_available:
        checks.append(GateCheck("core_trustworthy_frac",
                                report.core["trustworthy_frac"],
                                crit.min_core_trustworthy_frac,
                                report.core["trustworthy_frac"]
                                >= crit.min_core_trustworthy_frac))
    checks.append(GateCheck("monotonic_frac", report.sensitivity["monotonic_frac"],
                            crit.min_monotonic_frac,
                            report.sensitivity["monotonic_frac"]
                            >= crit.min_monotonic_frac))
    checks.append(GateCheck("in_band_frac", report.sensitivity["in_band_frac"],
                            crit.min_in_band_frac,
                            report.sensitivity["in_band_frac"]
                            >= crit.min_in_band_frac))
    return GateResult(passed=all(c.ok for c in checks), checks=checks)


def format_report(report: QCReport, gate: GateResult,
                  crit: AcceptanceCriteria = None) -> str:
    crit = crit or AcceptanceCriteria()
    st, co, se, cl = report.status, report.core, report.sensitivity, report.peak_cl
    L = []
    L.append("=" * 64)
    L.append("ADAPTIVE-SWEEP ACCEPTANCE QC")
    L.append("=" * 64)
    L.append("Pairs: %d over %d geometries" % (st["total_pairs"], st["n_geometries"]))
    L.append("Status: " + ", ".join("%s=%d" % (k, v)
                                     for k, v in sorted(st["counts"].items())))
    L.append("  resolved: %d (%.1f%%)" % (st["resolved"], 100 * st["resolved_frac"]))
    if co["available"]:
        L.append("  core-trustworthy (of resolved): %d/%d (%.1f%%)"
                 % (co["n_trustworthy"], co["n_resolved"], 100 * co["trustworthy_frac"]))
    else:
        L.append("  core-trustworthy: UNAVAILABLE (dataset predates the core-ness gate)")
    L.append("")
    L.append("Scoring band: n_a <= %.3f (operating window); family-CL floor %.0f%% "
             "[excluded %d out-of-band + %d collapsed pairs]"
             % (crit.na_operating_max, 100 * crit.min_family_cl_frac,
                se.get("n_dropped_band", 0), se.get("n_dropped_collapse", 0)))
    L.append("Monotonic red-shift: %d/%d geometries (%.1f%%)"
             % (se["n_monotonic"], se["n_geometries_determinable"],
                100 * se["monotonic_frac"]))
    L.append("Sensitivity over monotonic geoms [nm/RIU]: "
             "avg-slope median %.0f (min %.0f, max %.0f); "
             "peak-local median %.0f (max %.0f)"
             % (se["sens_median"], se["sens_min"], se["sens_max"],
                se["sens_peak_median"], se["sens_peak_max"]))
    L.append("  peak-local in corpus band [%.0f-%.0f nm/RIU]: %d/%d (%.1f%%)"
             % (crit.sens_lo, crit.sens_hi, se["n_in_band"], se["n_monotonic"],
                100 * se["in_band_frac"]))
    if cl.get("n"):
        L.append("Peak CL over usable pairs [dB/m]: median %.0f, p95 %.0f, max %.0f"
                 % (cl["median"], cl["p95"], cl["max"]))
    L.append("")
    L.append("-- ACCEPTANCE GATE --")
    for c in gate.checks:
        L.append("  [%s] %-22s %.3f  (need >= %.2f)"
                 % ("PASS" if c.ok else "FAIL", c.name, c.value, c.threshold))
    L.append("VERDICT: %s" % ("PASS -- ok to scale up"
                              if gate.passed else "FAIL -- do not scale"))
    L.append("=" * 64)
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Acceptance-gate QC for a scout run.")
    ap.add_argument("results_csv", help="path to scout_results.csv")
    ap.add_argument("--min-core-frac", type=float, default=0.90)
    ap.add_argument("--min-monotonic-frac", type=float, default=0.90)
    ap.add_argument("--min-in-band-frac", type=float, default=0.80)
    ap.add_argument("--na-operating-max", type=float, default=1.40,
                    help="score monotonic/sensitivity only for n_a <= this "
                         "(sensor operating band; default 1.40 = corpus median)")
    ap.add_argument("--min-family-cl-frac", type=float, default=0.20,
                    help="drop resolved pairs whose peak CL < this fraction of the "
                         "geometry's brightest kept pair (collapsed/non-SPR; 0 disables)")
    ap.add_argument("--refresh-band-from", default=None,
                    help="corpus ranges.jsonl to recompute the sensitivity band from")
    ap.add_argument("--per-geometry", action="store_true",
                    help="also print the per-geometry monotonicity/sensitivity table")
    args = ap.parse_args(argv)

    lo, hi = SENS_BAND_LO_NM_PER_RIU, SENS_BAND_HI_NM_PER_RIU
    if args.refresh_band_from:
        band = sensitivity_band_from_corpus(args.refresh_band_from)
        lo, hi = band["lo"], band["hi"]
        print("corpus band (N=%d): p05=%.0f median=%.0f p95=%.0f p99=%.0f nm/RIU\n"
              % (band["n"], band["lo"], band["median"], band["hi"], band["p99"]))

    crit = AcceptanceCriteria(min_core_trustworthy_frac=args.min_core_frac,
                              min_monotonic_frac=args.min_monotonic_frac,
                              min_in_band_frac=args.min_in_band_frac,
                              sens_lo=lo, sens_hi=hi,
                              na_operating_max=args.na_operating_max,
                              min_family_cl_frac=args.min_family_cl_frac)
    df = pd.read_csv(args.results_csv)
    report = build_report(df, crit)
    gate = evaluate_gate(report, crit)
    print(format_report(report, gate, crit))
    if args.per_geometry:
        print("\nper-geometry:")
        print(report.per_geometry.to_string(index=False))
    return 0 if gate.passed else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
