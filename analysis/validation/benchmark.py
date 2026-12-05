"""Device-level validation against a published PCF-SPR sensor (CLAUDE.md task).

The material physics is already validated piecewise (gold vs Johnson & Christy,
silica vs Malitson, the loss formula). This module adds the *end-to-end* check:
drive the engine at a **published device's** geometry across its analyte
refractive indices, extract the resonance wavelength + sensitivity with the
core-mode tracker, and compare against the numbers the paper reports. Matching a
real device's resonance lambda(n_a) and wavelength sensitivity is what certifies
the whole pipeline (geometry build -> solve -> mode tracking -> loss -> picker).

This module is engine-agnostic and paper-agnostic:

* A :class:`ReferenceDevice` records a paper's geometry/materials (for provenance
  and for building the model) and its **expected** results (resonance lambda per
  analyte RI and/or the headline wavelength sensitivity) with tolerances.
* :func:`validate` takes a flattened *all-modes* sweep DataFrame for that device
  -- produced by running the engine (``simserver`` / ``scout_sweep``) at the
  device geometry over its analyte RIs, exactly the shape the tracker consumes --
  runs :func:`analysis.mode_tracker.track_dataset`, and compares the tracked
  resonance lambda(n_a) and sensitivity against the reference, returning a
  :class:`ValidationReport` (per-RI table + pass/fail, and the tracker's own QC
  so a "pass" is never claimed on untrustworthy tracking).

Reference values are filled from the paper; a device whose ``expected_*`` are
still ``None`` validates to ``passed=None`` (measured values reported, nothing to
compare yet) so the harness is useful before the numbers are in hand.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from analysis.mode_tracker import TrackerConfig, track_dataset


# --------------------------------------------------------------------------- #
# Reference device (a published design + its reported results)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ReferenceDevice:
    """A published PCF-SPR design and the results to reproduce.

    ``geometry`` / ``materials`` are provenance (and the recipe for the model
    builder); ``validate`` uses only ``analyte_ri`` and the ``expected_*``
    fields. ``expected_resonance_um[i]`` is the reported loss-peak wavelength at
    ``analyte_ri[i]`` (microns). ``expected_sensitivity_nm_per_riu`` is the
    paper's headline wavelength sensitivity (compared against the peak measured
    piecewise sensitivity). Leave an ``expected_*`` as ``None`` until known.
    """

    name: str
    citation: str
    analyte_ri: tuple[float, ...]                 # ascending n_a values the paper used
    lambda_range_um: tuple[float, float]          # swept window used
    geometry: dict = field(default_factory=dict)  # Lambda, d, t_gold, lattice, channels...
    materials: dict = field(default_factory=dict)  # silica/gold models, analyte

    expected_resonance_um: tuple[float, ...] | None = None        # per analyte_ri
    expected_sensitivity_nm_per_riu: float | None = None          # headline S_lambda

    lam_tol_um: float = 0.02          # resonance-wavelength match tolerance
    sens_tol_frac: float = 0.15       # fractional tolerance on the sensitivity

    def __post_init__(self):
        if len(self.analyte_ri) < 2:
            raise ValueError("need >= 2 analyte RIs to define a sensitivity")
        if list(self.analyte_ri) != sorted(self.analyte_ri):
            raise ValueError("analyte_ri must be ascending")
        if self.expected_resonance_um is not None and \
                len(self.expected_resonance_um) != len(self.analyte_ri):
            raise ValueError("expected_resonance_um must align with analyte_ri")


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
@dataclass
class ValidationReport:
    name: str
    citation: str
    table: pd.DataFrame            # per-RI: na, measured_um, expected_um, dlam_um, within
    measured_sensitivity_nm_per_riu: list          # piecewise, per adjacent RI pair
    measured_peak_sensitivity_nm_per_riu: float    # max |piecewise| (headline comparator)
    expected_sensitivity_nm_per_riu: float | None
    sensitivity_within: bool | None
    tracker_trustworthy: bool
    passed: bool | None            # True/False, or None when nothing to compare
    notes: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        lines = [f"Device validation: {self.name}",
                 f"  {self.citation}"]
        has_exp = "expected_um" in self.table and self.table["expected_um"].notna().any()
        for _, r in self.table.iterrows():
            if has_exp and pd.notna(r.get("expected_um")):
                mark = "ok " if bool(r["within"]) else "OFF"
                lines.append(
                    f"  n_a={r['na']:.4f}: lambda={r['measured_um']:.4f} um  "
                    f"(paper {r['expected_um']:.4f}, d={r['dlam_um']*1000:+.1f} nm) [{mark}]")
            else:
                lines.append(f"  n_a={r['na']:.4f}: lambda={r['measured_um']:.4f} um")
        lines.append(
            f"  peak S_lambda = {self.measured_peak_sensitivity_nm_per_riu:.1f} nm/RIU"
            + ("" if self.expected_sensitivity_nm_per_riu is None else
               f"  (paper {self.expected_sensitivity_nm_per_riu:.1f}, "
               f"{'ok' if self.sensitivity_within else 'OFF'})"))
        lines.append(f"  tracker trustworthy: {self.tracker_trustworthy}")
        verdict = {True: "PASS", False: "FAIL", None: "NO REFERENCE (measured only)"}[self.passed]
        lines.append(f"  => {verdict}")
        for n in self.notes:
            lines.append(f"  note: {n}")
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Validate
# --------------------------------------------------------------------------- #
def validate(results_df: pd.DataFrame, ref: ReferenceDevice,
             cfg: TrackerConfig = None) -> ValidationReport:
    """Validate one device's swept all-modes data against its paper.

    ``results_df`` must hold exactly one geometry (the device), swept over
    ``ref.analyte_ri`` -- the tracker columns ``geometry_group, na, sweep_value,
    mode_index, neff_real, neff_imag, core_frac``.
    """
    cfg = cfg or TrackerConfig()
    notes: list[str] = []

    geoms = results_df["geometry_group"].unique()
    if len(geoms) != 1:
        raise ValueError(f"expected one device geometry, got {len(geoms)}: {list(geoms)}")

    _, _, _, sens = track_dataset(results_df, cfg)
    if sens.empty:
        raise ValueError("tracker produced no sensitivity summary (grouping columns?)")
    row = sens.iloc[0]

    meas_na = np.asarray(row["na"], dtype=float)
    meas_lam = np.asarray(row["resonance_lam"], dtype=float)

    # Align measured n_a to the reference n_a (match within a small RI tolerance).
    ref_na = np.asarray(ref.analyte_ri, dtype=float)
    measured_um = np.full(len(ref_na), np.nan)
    for i, na in enumerate(ref_na):
        j = int(np.argmin(np.abs(meas_na - na)))
        if abs(meas_na[j] - na) <= 1e-3:
            measured_um[i] = meas_lam[j]
        else:
            notes.append(f"no swept n_a within 1e-3 of reference n_a={na:.4f}")

    exp_um = (np.asarray(ref.expected_resonance_um, dtype=float)
              if ref.expected_resonance_um is not None else np.full(len(ref_na), np.nan))
    dlam = measured_um - exp_um
    within_lam = np.abs(dlam) <= ref.lam_tol_um

    table = pd.DataFrame({
        "na": ref_na, "measured_um": measured_um,
        "expected_um": exp_um, "dlam_um": dlam,
        "within": within_lam,
    })

    meas_sens = list(np.round(np.asarray(row["sensitivity_nm_per_riu"], dtype=float), 1))
    peak_sens = float(np.max(np.abs(meas_sens))) if meas_sens else 0.0

    sens_within = None
    if ref.expected_sensitivity_nm_per_riu is not None:
        es = float(ref.expected_sensitivity_nm_per_riu)
        sens_within = bool(abs(peak_sens - es) <= ref.sens_tol_frac * abs(es))

    trustworthy = bool(row["sensitivity_trustworthy"])
    if not trustworthy:
        notes.append("tracker flagged this device untrustworthy "
                     "(non-monotonic / edge-pinned / unfound / out-of-band)")

    have_lam_ref = ref.expected_resonance_um is not None
    have_sens_ref = ref.expected_sensitivity_nm_per_riu is not None
    if not have_lam_ref and not have_sens_ref:
        passed = None
        notes.append("no reference values set (expected_* are None) -- measured only")
    else:
        checks = []
        if have_lam_ref:
            checks.append(bool(np.all(within_lam[~np.isnan(exp_um)])))
        if have_sens_ref:
            checks.append(bool(sens_within))
        # A real validation must also sit on trustworthy tracking.
        passed = bool(all(checks) and trustworthy)

    return ValidationReport(
        name=ref.name, citation=ref.citation, table=table,
        measured_sensitivity_nm_per_riu=meas_sens,
        measured_peak_sensitivity_nm_per_riu=peak_sens,
        expected_sensitivity_nm_per_riu=ref.expected_sensitivity_nm_per_riu,
        sensitivity_within=sens_within, tracker_trustworthy=trustworthy,
        passed=passed, notes=notes,
    )


# --------------------------------------------------------------------------- #
# Reference registry
# --------------------------------------------------------------------------- #
# Hassani & Skorobogatiy 2006 -- the field's canonical PCF-SPR paper, chosen as
# the end-to-end engine benchmark. Only publicly-verified facts are filled in;
# the geometry numbers and per-n_a resonance wavelengths are PENDING the paper's
# full text (Opt. Express is gold-OA but JS-gated to automated fetchers). Fill
# expected_resonance_um / expected_sensitivity_nm_per_riu and the geometry from
# Fig. 1 + the results section, then `validate` will do the real comparison.
HASSANI_SKOROBOGATIY_2006 = ReferenceDevice(
    name="Hassani & Skorobogatiy 2006 (MOF-SPR, enhanced microfluidics)",
    citation=("A. Hassani & M. Skorobogatiy, Opt. Express 14(24), 11616-11621 (2006); "
              "DOI 10.1364/OE.14.011616"),
    analyte_ri=(1.33, 1.34),            # PENDING exact set from the paper
    lambda_range_um=(0.5, 1.1),         # PENDING exact swept window
    geometry={
        "lattice": "PENDING",           # microstructured, air-filled core for phase matching
        "pitch_um": None,
        "hole_diameter_um": None,
        "gold_thickness_nm": None,
        "gold_location": "inner surface of large metallized analyte channels (per abstract)",
    },
    materials={
        "silica": "PENDING (Sellmeier/Malitson)",
        "gold": "PENDING (Drude: omega_p, omega_tau)",
        "analyte": "aqueous, n ~ 1.33-1.34 (PENDING exact)",
    },
    expected_resonance_um=None,                 # PENDING
    expected_sensitivity_nm_per_riu=None,       # PENDING
)

REFERENCES = {d.name: d for d in (HASSANI_SKOROBOGATIY_2006,)}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _main(argv=None):
    import argparse

    p = argparse.ArgumentParser(
        description="Validate a device's swept data against a published PCF-SPR paper.")
    p.add_argument("--data", required=True,
                   help="flattened all-modes CSV for ONE device swept over its analyte RIs")
    p.add_argument("--reference", default="Hassani & Skorobogatiy 2006 (MOF-SPR, enhanced microfluidics)",
                   help="reference device name (see benchmark.REFERENCES)")
    args = p.parse_args(argv)

    if args.reference not in REFERENCES:
        raise SystemExit(f"unknown reference {args.reference!r}; "
                         f"choices: {list(REFERENCES)}")
    df = pd.read_csv(args.data)
    report = validate(df, REFERENCES[args.reference])
    print(report)
    # Exit non-zero only on an actual FAIL, not on NO-REFERENCE.
    raise SystemExit(1 if report.passed is False else 0)


if __name__ == "__main__":
    _main()
