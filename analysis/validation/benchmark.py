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

# Malakar et al. 2025 -- an open-access (arXiv) single-core circular-lattice
# PCF-SPR multi-cancer sensor, chosen as the end-to-end engine benchmark because
# its full text is fetchable AND it reuses the SAME materials we already validated:
# silica = Malitson, and gold = the identical Drude-Lorentz model in
# model.tier1_builder._MATERIAL_CONSTANTS. So reproducing it exercises only the
# *geometry build* + *long-lambda regime* + *mode tracking* end of the pipeline.
#
# CAVEATS (this is an APPROXIMATE device reproduction, not an exact one):
#   * the U-shaped analyte channel is only schematic in Fig. 1(a); its exact
#     topology / depth / which holes are omitted is not given numerically;
#   * the V2O5 adhesion-layer index (Cauchy n = A + B/lam^2 + C/lam^4) is NOT
#     printed in the paper (it cites Atuchin et al. 2014) -- PENDING sourcing;
#   * the paper is internally inconsistent (Table I geometry 5.7/2.3/37 nm vs the
#     optimized results geometry 6.0/2.5/40 nm). We use the optimized set, which
#     produces the headline numbers.
# Hence lam_tol_um is set generously: the bar is "resonance in the right regime,
# monotonic red-shift with n_a, right-order sensitivity", not a 20 nm match.
#
# The per-RI resonance wavelengths are read from Fig. 2; they are self-consistent
# with the Table II paired sensitivities (skin 15,000; blood 53,571; adrenal
# 98,214 nm/RIU). The headline-sensitivity check is left OFF (expected_* None)
# because validate() computes sensitivity across adjacent *sorted* RIs, a
# different pairing than the paper's (normal,cancer)-per-tissue; the per-RI
# resonance table is the primary comparison and the paired sensitivities are
# checked separately.
SINGLE_CORE_MALAKAR_2025 = ReferenceDevice(
    name="Malakar et al. 2025 (single-core circular-lattice PCF-SPR, multi-cancer)",
    citation=("T. Malakar, M. N. N. Amina, N. S. Lalin, Z. T. Nijhum, 'Optimized "
              "Single-Core PCF-Based SPR Biosensor for High-Performance Early-Stage "
              "Multi-Cancer Detection,' arXiv:2510.17283v3 (2026)."),
    # 6 cell RIs (ascending); tissue pairs: skin (1.360 normal, 1.380 basal),
    # blood (1.376 normal, 1.390 Jurkat), adrenal (1.381 normal, 1.395 PC12).
    analyte_ri=(1.360, 1.376, 1.380, 1.381, 1.390, 1.395),
    lambda_range_um=(1.5, 4.0),            # resonances span 1.925-3.775 um (Fig. 2)
    geometry={
        "lattice": "circular, 2 concentric rings of uniform air holes",
        "core": "solid silica, no central hole",
        "pitch_um": 6.0,                   # optimized (Table V); Table I lists 5.7
        "hole_radius_um": 2.5,             # optimized (Table III); Table I lists 2.3
        "cladding_radius_um": 33.0,
        "pml_um": 9.0,
        "analyte_channel": ("U-shaped microchannel from the top, 6 um opening, formed "
                            "by omitting inner/second-ring holes; topology from Fig.1(a) "
                            "schematic only -- APPROXIMATE"),
        "gold_thickness_nm": 40.0,         # optimized (Table VII); Table I lists 37
        "gold_location": "lining the outer surface of the U-shaped analyte channel",
        "v2o5_thickness_nm": 15.0,         # adhesion layer beneath the gold
    },
    materials={
        "silica": "Sellmeier/Malitson (identical to our validated model)",
        "gold": ("Drude-Lorentz, identical to our validated model "
                 "(einf=5.9673, De=1.09, wD/2pi=2113.6THz, gD/2pi=15.92THz, "
                 "OmgL/2pi=650.07THz, GL/2pi=104.86THz)"),
        "v2o5": ("Cauchy n = A + B/lam^2 + C/lam^4; A,B,C NOT printed in the paper "
                 "(cites Atuchin et al. 2014) -- PENDING / to be sourced"),
        "analyte": "n = cell RI (real, dispersionless)",
    },
    expected_resonance_um=(1.925, 2.100, 2.225, 2.400, 2.850, 3.775),   # Fig. 2
    expected_sensitivity_nm_per_riu=None,  # see note above (pairing mismatch)
    lam_tol_um=0.15,                       # approximate reproduction -> generous
)

# Li et al. 2018 -- the IDEAL end-to-end benchmark: a solid-core hexagonal PCF
# with an EXTERNAL gold ring and the analyte outside it -- exactly our Tier-1
# topology (model.tier1_builder: concentric silica -> gold ring -> analyte shell
# + hex air holes) -- and its materials are byte-for-byte ours (silica Sellmeier
# with the same B/lambda coefficients; gold Drude-Lorentz with the paper's
# einf=5.967, De=1.09 == our einf=5.9673, De=1.09). So reproducing it exercises
# the *geometry build + solve + mode-track + loss-pick* pipeline on a clean,
# fully-specified, single-peak device in our validated visible/NIR silica+gold
# regime -- no exotic layer, no schematic channel, no long-lambda extrapolation.
#
# Geometry (Fig. 1 + text): central air hole r0=0.2 um; first ring 6 holes
# r1=0.4 um at radius d=2.0 um; second ring r2=0.6 um at radius d+Lambda=3.2 um
# (12 hex positions with TWO opposite "vertex" holes omitted -> 10 holes);
# gold t_g=35 nm on the external silica surface; analyte outside the gold.
#
# Results are a clean 10-point monotonic resonance curve (Fig. 8 / text):
# n_a = 1.350..1.395 (step 0.005) -> lambda_res = 0.645..0.893 um. Headline
# sensitivity: average 5500 nm/RIU over 1.350-1.395, max 11,000 nm/RIU over the
# 1.390->1.395 pair. We check the per-RI resonance table (primary); the headline
# sensitivity is LEFT OFF as a hard gate (expected_sensitivity None) because it is
# strongly non-uniform (the curve steepens sharply toward 1.395, so adjacent-pair
# S ranges ~2800 -> 11000 nm/RIU) -- the per-RI lambda match is the real test and
# the sensitivity is reported/compared descriptively.
#
# The one geometry number the paper does not print is the silica outer radius
# (where the gold sits); it is read from Fig. 1 as a thin margin beyond the second
# ring. lam_tol_um is moderate (0.03 um) -- tighter than the approximate
# single-core reproduction, looser than a perfect-geometry match, pending the
# builder smoke test pinning the na=1.36 peak onto the paper's 0.674 um.
LI_2018 = ReferenceDevice(
    name="Li et al. 2018 (hex solid-core PCF-SPR, external gold)",
    citation=("X. Li, S. Li, X. Yan, D. Sun, Z. Liu, T. Cheng, 'High Sensitivity "
              "Photonic Crystal Fiber Refractive Index Sensor with Gold Coated "
              "Externally Based on Surface Plasmon Resonance,' Micromachines 9(12), "
              "640 (2018); DOI 10.3390/mi9120640."),
    analyte_ri=(1.350, 1.355, 1.360, 1.365, 1.370,
                1.375, 1.380, 1.385, 1.390, 1.395),
    lambda_range_um=(0.60, 0.95),          # resonances span 0.645-0.893 um
    geometry={
        "lattice": "hexagonal, 2 rings of unequal-radius air holes + central hole",
        "central_hole_radius_um": 0.2,
        "ring1_radius_um": 0.4, "ring1_center_dist_um": 2.0, "ring1_holes": 6,
        "ring2_radius_um": 0.6, "ring2_center_dist_um": 3.2,
        "ring2_holes": "10 (12 hex positions, 2 opposite vertices omitted)",
        "pitch_um": 1.2,                   # Lambda = ring1->ring2 spacing
        "gold_thickness_nm": 35.0,
        "gold_location": "external silica surface (concentric ring), analyte outside",
        "silica_outer_radius_um": "~4.0 (read from Fig. 1; not printed)",
    },
    materials={
        "silica": ("Sellmeier, B1=0.6961663 B2=0.4079426 B3=0.8974764, "
                   "lam1=0.0684043 lam2=0.1162414 lam3=9.896161 um (our model)"),
        "gold": ("Drude-Lorentz, einf=5.967 De=1.09 (== our einf=5.9673 De=1.09); "
                 "standard Vial 2005 wD/gD/OmgL/GL (our _MATERIAL_CONSTANTS)"),
        "analyte": "n = n_a (real, dispersionless)",
    },
    expected_resonance_um=(0.645, 0.659, 0.674, 0.691, 0.711,
                           0.734, 0.762, 0.796, 0.838, 0.893),   # Fig. 8 / text
    expected_sensitivity_nm_per_riu=None,  # strongly non-uniform; see note above
    lam_tol_um=0.03,
)

REFERENCES = {d.name: d
              for d in (LI_2018, SINGLE_CORE_MALAKAR_2025, HASSANI_SKOROBOGATIY_2006)}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _main(argv=None):
    import argparse

    p = argparse.ArgumentParser(
        description="Validate a device's swept data against a published PCF-SPR paper.")
    p.add_argument("--data", required=True,
                   help="flattened all-modes CSV for ONE device swept over its analyte RIs")
    p.add_argument("--reference",
                   default="Li et al. 2018 (hex solid-core PCF-SPR, external gold)",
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
