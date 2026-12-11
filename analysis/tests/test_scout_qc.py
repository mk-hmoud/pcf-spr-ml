"""Tests for the adaptive-sweep acceptance-gate QC (analysis/scout_qc.py)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis.scout_qc import (
    AcceptanceCriteria,
    build_report,
    core_trustworthy_summary,
    evaluate_gate,
    per_geometry_sensitivity,
    sensitivity_band_from_corpus,
    status_summary,
)

NA = [1.33, 1.355, 1.38, 1.405, 1.43]


def _geom(gg, lams_um, status="resolved", trustworthy=True, cl=40000.0):
    """One geometry's rows (one per n_a)."""
    return pd.DataFrame({
        "geometry_group": gg, "na": NA[:len(lams_um)], "status": status,
        "resonance_lam": lams_um, "cl_db_per_m": cl,
        "is_core_trustworthy": trustworthy,
    })


def _linear(k, base=1.4):
    """resonance_lam [um] = base + k*(na-1.33); slope = 1000*k nm/RIU."""
    return [base + k * (na - 1.33) for na in NA]


# --------------------------------------------------------------------------- #
# Per-metric
# --------------------------------------------------------------------------- #
def test_status_summary_counts():
    df = pd.concat([_geom("g0", _linear(5.0)),
                    _geom("g1", _linear(5.0), status="non_core")],
                   ignore_index=True)
    s = status_summary(df)
    assert s["total_pairs"] == 10 and s["n_geometries"] == 2
    assert s["counts"]["resolved"] == 5 and s["counts"]["non_core"] == 5
    assert s["resolved"] == 5 and s["resolved_frac"] == pytest.approx(0.5)


def test_core_trustworthy_summary_with_column():
    df = pd.concat([_geom("g0", _linear(5.0), trustworthy=True),
                    _geom("g1", _linear(5.0), trustworthy=False)],
                   ignore_index=True)
    c = core_trustworthy_summary(df)
    assert c["available"] is True
    assert c["n_resolved"] == 10 and c["n_trustworthy"] == 5
    assert c["trustworthy_frac"] == pytest.approx(0.5)


def test_core_trustworthy_summary_backward_compatible():
    df = _geom("g0", _linear(5.0)).drop(columns=["is_core_trustworthy"])
    c = core_trustworthy_summary(df)
    assert c["available"] is False
    assert c["n_trustworthy"] == c["n_resolved"] == 5


def test_sensitivity_slope_and_monotonic_flag():
    crit = AcceptanceCriteria()
    df = _geom("g0", _linear(5.0))                 # slope = 5 000 nm/RIU
    geo = per_geometry_sensitivity(df, crit)
    row = geo.iloc[0]
    assert row["monotonic"] == True                 # noqa: E712
    assert row["sens_nm_per_riu"] == pytest.approx(5000.0, rel=1e-6)


def test_non_monotonic_geometry_flagged():
    crit = AcceptanceCriteria()
    lams = _linear(5.0)
    lams[2] = lams[0] - 0.1       # an IN-BAND n_a (1.38) blue-shifts hard
    geo = per_geometry_sensitivity(_geom("g0", lams), crit)
    assert geo.iloc[0]["monotonic"] == False         # noqa: E712


# --------------------------------------------------------------------------- #
# Operating-band cap + family-CL floor (the gate recalibration)
# --------------------------------------------------------------------------- #
def test_defaults_are_operating_band():
    crit = AcceptanceCriteria()
    assert crit.na_operating_max == pytest.approx(1.40)
    assert crit.min_family_cl_frac == pytest.approx(0.20)


def test_operating_band_cap_excludes_high_na():
    # Clean red-shift over the in-band n_a (1.33,1.355,1.38) but the 1.405/1.43
    # points blue-shift hard (the SPR has collapsed above the operating band).
    lams = _linear(5.0)
    lams[3] = lams[0] - 0.2      # na=1.405 jumps blue
    lams[4] = lams[0] - 0.3      # na=1.43  jumps bluer
    df = _geom("g0", lams)
    # With the default 1.40 cap the out-of-band pairs are excluded -> monotonic.
    row = per_geometry_sensitivity(df, AcceptanceCriteria()).iloc[0]
    assert row["monotonic"] == True                  # noqa: E712
    assert row["n_usable_na"] == 3 and row["n_dropped_band"] == 2
    # Scoring every n_a (legacy) -> the blue jumps make it non-monotonic.
    legacy = AcceptanceCriteria(na_operating_max=2.0, min_family_cl_frac=0.0)
    assert per_geometry_sensitivity(df, legacy).iloc[0]["monotonic"] == False  # noqa: E712


def test_family_cl_floor_drops_collapsed_in_band_peak():
    # Strong red-shift at 1.33/1.355 but an in-band (1.38) pair whose CL collapsed
    # to 4% of the family max AND sits at a wrong (blue) wavelength -> dropped as
    # a decoupled non-SPR feature, so the geometry scores monotonic on the rest.
    lams = _linear(5.0)[:3]
    lams[2] = lams[0] - 0.1                          # the collapsed pair blue-shifts
    df = _geom("g0", lams, cl=[80000.0, 80000.0, 3000.0])
    row = per_geometry_sensitivity(df, AcceptanceCriteria()).iloc[0]
    assert row["n_dropped_collapse"] == 1 and row["n_usable_na"] == 2
    assert row["monotonic"] == True                  # noqa: E712


def test_family_cl_floor_spares_uniformly_weak_geometry():
    # All three in-band pairs are weak but comparable (relative floor) -> none
    # dropped; a uniformly-weak but real sensor is not gated away.
    df = _geom("g0", _linear(5.0)[:3], cl=[900.0, 850.0, 800.0])
    row = per_geometry_sensitivity(df, AcceptanceCriteria()).iloc[0]
    assert row["n_dropped_collapse"] == 0 and row["n_usable_na"] == 3


# Three in-band n_a (NA[:3] = 1.33, 1.355, 1.38; d(na)=0.025) with the red-shift
# accelerating toward the top: +2 nm then +53 nm. Average slope is below the
# corpus floor, peak local slope (53 nm / 0.025 = 2120 nm/RIU) is above it.
_RISING = [1.400, 1.402, 1.455]


def test_peak_local_sensitivity_beats_average_for_rising_sensor():
    row = per_geometry_sensitivity(_geom("g0", _RISING), AcceptanceCriteria()).iloc[0]
    assert row["monotonic"] == True                                  # noqa: E712
    assert row["sens_nm_per_riu"] < 2004                             # avg understates
    assert row["sens_max_local_nm_per_riu"] == pytest.approx(53 / 0.025, rel=1e-3)
    assert row["sens_max_local_nm_per_riu"] > 2004                   # peak is in band


def test_in_band_gate_uses_peak_local_not_average():
    # 10 rising-sensor geoms: avg-slope out of band, peak-local in band -> PASS.
    df = pd.concat([_geom("g%02d" % i, _RISING) for i in range(10)], ignore_index=True)
    gate = evaluate_gate(build_report(df))
    band = next(c for c in gate.checks if c.name == "in_band_frac")
    assert band.ok is True and band.value == pytest.approx(1.0)


def test_untrustworthy_rows_excluded_from_usable():
    crit = AcceptanceCriteria()
    # All n_a resolved but none trustworthy -> no usable pairs -> undeterminable.
    df = _geom("g0", _linear(5.0), trustworthy=False)
    geo = per_geometry_sensitivity(df, crit)
    assert geo.empty or np.isnan(geo.iloc[0]["monotonic"])


# --------------------------------------------------------------------------- #
# Gate
# --------------------------------------------------------------------------- #
def _clean_dataset(n_good=10):
    """n_good monotonic in-band geometries, all core-trustworthy."""
    return pd.concat([_geom("g%02d" % i, _linear(5.0)) for i in range(n_good)],
                     ignore_index=True)


def test_gate_passes_on_clean_dataset():
    report = build_report(_clean_dataset())
    gate = evaluate_gate(report)
    assert gate.passed is True
    assert {c.name for c in gate.checks} == {
        "core_trustworthy_frac", "monotonic_frac", "in_band_frac"}


def test_gate_fails_on_low_core_trustworthy_fraction():
    # 5 clean geoms + 5 whose pairs are resolved-but-not-trustworthy.
    good = _clean_dataset(5)
    bad = pd.concat([_geom("b%02d" % i, _linear(5.0), trustworthy=False)
                     for i in range(5)], ignore_index=True)
    report = build_report(pd.concat([good, bad], ignore_index=True))
    gate = evaluate_gate(report)
    assert gate.passed is False
    tw = next(c for c in gate.checks if c.name == "core_trustworthy_frac")
    assert tw.ok is False and tw.value == pytest.approx(0.5)


def test_gate_fails_on_out_of_band_sensitivity():
    # Monotonic but far below the corpus band (slope 300 nm/RIU).
    df = pd.concat([_geom("g%02d" % i, _linear(0.3)) for i in range(10)],
                   ignore_index=True)
    report = build_report(df)
    gate = evaluate_gate(report)
    assert gate.passed is False
    band = next(c for c in gate.checks if c.name == "in_band_frac")
    assert band.ok is False


def test_gate_skips_core_check_when_column_absent():
    df = _clean_dataset().drop(columns=["is_core_trustworthy"])
    report = build_report(df)
    gate = evaluate_gate(report)
    assert {c.name for c in gate.checks} == {"monotonic_frac", "in_band_frac"}
    assert report.core_qc_available is False


# --------------------------------------------------------------------------- #
# Corpus-grounded band
# --------------------------------------------------------------------------- #
def test_sensitivity_band_from_corpus(tmp_path):
    p = tmp_path / "ranges.jsonl"
    vals = [1000, 2000, 5000, 10000, 20000, 50000, 100000]
    lines = [{"id": "x%d" % i, "max_sensitivity_nm_per_riu": v}
             for i, v in enumerate(vals)]
    lines.append({"id": "nulls", "max_sensitivity_nm_per_riu": None})   # skipped
    lines.append({"id": "neg", "max_sensitivity_nm_per_riu": -5})       # skipped
    p.write_text("\n".join(__import__("json").dumps(x) for x in lines))
    band = sensitivity_band_from_corpus(str(p), lo_pct=5, hi_pct=95)
    assert band["n"] == len(vals)                    # nulls/neg dropped
    assert band["median"] == pytest.approx(10000.0)
    assert band["lo"] < band["median"] < band["hi"]


def test_corpus_band_matches_repo_corpus_if_present():
    """Regression guard: the baked-in band should still bracket the live corpus
    median (skips cleanly if the corpus file is not in this checkout)."""
    import os
    from analysis.scout_qc import (SENS_BAND_HI_NM_PER_RIU,
                                    SENS_BAND_LO_NM_PER_RIU)
    path = os.path.join(os.path.dirname(__file__), "..", "..",
                        "corpus", "out", "ranges.jsonl")
    if not os.path.exists(path):
        pytest.skip("corpus/out/ranges.jsonl not in this checkout")
    band = sensitivity_band_from_corpus(path)
    assert band["n"] > 100
    assert SENS_BAND_LO_NM_PER_RIU <= band["median"] <= SENS_BAND_HI_NM_PER_RIU
