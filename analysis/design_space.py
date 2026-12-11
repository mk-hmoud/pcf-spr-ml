"""Design-space map: which (p, dr, tau) region of the Sobol box yields
well-behaved, sensitive sensors -- derived from an adaptive-sweep QC result.

No COMSOL. Joins the geometry parameters with the per-geometry acceptance QC
(``analysis.scout_qc.per_geometry_sensitivity``) and classifies each geometry,
then reports class yields by region. The point is to weight the scale-up Sobol
sampling toward the productive sub-region instead of spending solves uniformly on
low-yield corners of the box (shakedown3: the small-pitch corner is anomaly-prone
and mostly non-sensing).

Classes (per geometry, over its scored operating-band pairs):
  GOOD   monotonic red-shift AND peak-local sensitivity inside the corpus band
  WEAK   monotonic but peak-local sensitivity below the band (genuinely low-S)
  ANOM   not monotonic (the small-pitch blue-shift pathology / sub-step jitter)
  UNDET  fewer than 2 scored n_a (undeterminable)
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

# Make the repo root importable when run as a bare script (python analysis/x.py),
# not only as a module (python -m analysis.x), so the CLI's pipelines import works.
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from analysis.scout_qc import AcceptanceCriteria, per_geometry_sensitivity

GOOD, WEAK, ANOM, UNDET = "GOOD", "WEAK", "ANOM", "UNDET"
_CLASS_ORDER = [GOOD, WEAK, ANOM, UNDET]


def classify_row(monotonic, sens_peak, n_usable, crit: AcceptanceCriteria) -> str:
    """Class for one geometry from its QC row. Pure (no COMSOL, no I/O)."""
    if n_usable is None or n_usable < 2 or monotonic is None \
            or (isinstance(monotonic, float) and np.isnan(monotonic)):
        return UNDET
    if not bool(monotonic):
        return ANOM
    if sens_peak is None or (isinstance(sens_peak, float) and np.isnan(sens_peak)):
        return UNDET
    return GOOD if crit.sens_lo <= sens_peak <= crit.sens_hi else WEAK


def classify(geo_qc: pd.DataFrame, crit: AcceptanceCriteria = None) -> pd.DataFrame:
    """Add a ``cls`` column to a ``per_geometry_sensitivity`` frame."""
    crit = crit or AcceptanceCriteria()
    out = geo_qc.copy()
    out["cls"] = [
        classify_row(r.get("monotonic"), r.get("sens_max_local_nm_per_riu"),
                     r.get("n_usable_na"), crit)
        for _, r in out.iterrows()
    ]
    return out


def with_params(geo_qc: pd.DataFrame, geoms: list[dict],
                crit: AcceptanceCriteria = None) -> pd.DataFrame:
    """Join classified QC with the geometry axes (p, dr, tau).

    ``geoms`` is a list of ``{"geometry_group","p","dr","tau"}`` dicts (injected so
    this is testable without the Sobol generator)."""
    gp = pd.DataFrame(geoms)[["geometry_group", "p", "dr", "tau"]]
    return classify(geo_qc, crit).merge(gp, on="geometry_group", how="left")


def summarize_yield(df: pd.DataFrame) -> dict:
    """Class counts and GOOD fraction over the *determinable* (non-UNDET) geoms."""
    counts = {c: int((df["cls"] == c).sum()) for c in _CLASS_ORDER}
    det = int(sum(counts[c] for c in (GOOD, WEAK, ANOM)))
    return {"n": int(len(df)), "counts": counts, "n_determinable": det,
            "good_frac": (counts[GOOD] / det) if det else 0.0,
            "anom_frac": (counts[ANOM] / det) if det else 0.0}


def rate_by_bin(df: pd.DataFrame, col: str, edges) -> pd.DataFrame:
    """GOOD / ANOM rate of determinable geoms in each ``[edge_i, edge_{i+1})`` bin."""
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = df[(df[col] >= lo) & (df[col] < hi)]
        det = s[s["cls"] != UNDET]
        n = len(det)
        rows.append((f"[{lo:g},{hi:g})", len(s), n,
                     (det["cls"] == GOOD).mean() * 100 if n else 0.0,
                     (det["cls"] == ANOM).mean() * 100 if n else 0.0))
    return pd.DataFrame(rows, columns=[col + "_bin", "n", "n_det",
                                       "good_pct", "anom_pct"])


def format_map(df: pd.DataFrame, boxes: list[tuple] = None) -> str:
    """Human-readable design-space map. ``boxes`` = list of (name, boolean mask)."""
    L = ["=" * 60, "DESIGN-SPACE MAP (from adaptive-sweep QC)", "=" * 60]
    full = summarize_yield(df)
    c = full["counts"]
    L.append("Geometries: %d  (GOOD %d / WEAK %d / ANOM %d / UNDET %d)"
             % (full["n"], c[GOOD], c[WEAK], c[ANOM], c[UNDET]))
    L.append("Full-box GOOD yield (of determinable): %.0f%%  |  anomaly rate %.0f%%"
             % (100 * full["good_frac"], 100 * full["anom_frac"]))
    L.append("")
    L.append("Anomaly / GOOD rate by pitch:")
    tbl = rate_by_bin(df, "p", [1.8, 2.0, 2.2, 2.4, 2.6])
    for _, r in tbl.iterrows():
        L.append("  p%-10s n=%2d  GOOD %3.0f%%  anomaly %3.0f%%"
                 % (r["p_bin"], int(r["n_det"]), r["good_pct"], r["anom_pct"]))
    if boxes:
        L.append("")
        L.append("Candidate sampling boxes (GOOD yield of determinable):")
        for name, mask in boxes:
            sub = summarize_yield(df[mask])
            cc = sub["counts"]
            L.append("  %-24s n=%2d  GOOD %2d (%3.0f%%)  WEAK %2d  ANOM %2d"
                     % (name, sub["n_determinable"], cc[GOOD],
                        100 * sub["good_frac"], cc[WEAK], cc[ANOM]))
    L.append("=" * 60)
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Design-space yield map from a scout run.")
    ap.add_argument("results_csv", help="path to scout_results.csv")
    ap.add_argument("--n-geom", type=int, default=40,
                    help="number of Sobol geometries the run drew (for the param join)")
    ap.add_argument("--na-operating-max", type=float, default=1.40)
    ap.add_argument("--min-family-cl-frac", type=float, default=0.20)
    args = ap.parse_args(argv)

    from pipelines.scout_datagen import pilot_geometries
    crit = AcceptanceCriteria(na_operating_max=args.na_operating_max,
                              min_family_cl_frac=args.min_family_cl_frac)
    df = pd.read_csv(args.results_csv)
    geo = per_geometry_sensitivity(df, crit)
    m = with_params(geo, pilot_geometries(args.n_geom), crit)
    boxes = [
        ("p>=2.1", m["p"] >= 2.1),
        ("p>=2.2", m["p"] >= 2.2),
        ("p>=2.1 & dr>=0.55", (m["p"] >= 2.1) & (m["dr"] >= 0.55)),
        ("p>=2.2 & dr>=0.55", (m["p"] >= 2.2) & (m["dr"] >= 0.55)),
    ]
    print(format_map(m, boxes))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
