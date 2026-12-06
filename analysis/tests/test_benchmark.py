"""Tests for the device-level validation harness.

A synthetic device whose loss peaks sit at prescribed wavelengths per analyte RI
stands in for a real swept dataset, so the compare-to-paper logic is exercised
without COMSOL.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis.validation.benchmark import (
    LI_2018, REFERENCES, SINGLE_CORE_MALAKAR_2025, ReferenceDevice, validate)


def _device_df(name, na_to_lam, lam_range=(1.2, 1.9), n=61, sigma=0.03,
               amp=50000.0, base=1000.0):
    """One-mode-per-lambda swept spectra with a Gaussian CL peak at a chosen
    wavelength for each analyte RI (tracker-compatible all-modes frame)."""
    lams = np.linspace(*lam_range, n)
    neff = np.linspace(1.45, 1.42, n)
    rows = []
    for na, peak in na_to_lam.items():
        cl = base + amp * np.exp(-((lams - peak) ** 2) / (2 * sigma ** 2))
        imag = cl / (8.686 * (2 * np.pi / (lams * 1e-6)))
        for i, l in enumerate(lams):
            rows.append(dict(geometry_group=name, na=float(na),
                             sweep_value=round(float(l), 4), mode_index=0,
                             neff_real=neff[i], neff_imag=imag[i], core_frac=0.9))
    return pd.DataFrame(rows)


def _ref(**kw):
    base = dict(
        name="synthetic", citation="unit test",
        analyte_ri=(1.33, 1.34, 1.35), lambda_range_um=(1.2, 1.9),
    )
    base.update(kw)
    return ReferenceDevice(**base)


def test_validate_passes_on_matching_device():
    df = _device_df("dev", {1.33: 1.50, 1.34: 1.55, 1.35: 1.60})
    ref = _ref(expected_resonance_um=(1.50, 1.55, 1.60),
               expected_sensitivity_nm_per_riu=5000.0)
    rep = validate(df, ref)
    assert rep.passed is True
    assert rep.table["within"].all()
    assert rep.tracker_trustworthy
    assert rep.sensitivity_within
    # ~50 nm shift per 0.01 RIU step -> 5000 nm/RIU.
    assert rep.measured_peak_sensitivity_nm_per_riu == pytest.approx(5000, rel=0.1)


def test_validate_fails_when_a_resonance_is_off():
    # Device's n_a=1.35 peak lands 120 nm from the paper's value -> out of tol.
    df = _device_df("dev", {1.33: 1.50, 1.34: 1.55, 1.35: 1.48})
    ref = _ref(expected_resonance_um=(1.50, 1.55, 1.60))
    rep = validate(df, ref)
    assert rep.passed is False
    assert not bool(rep.table.iloc[2]["within"])     # the 1.35 row misses


def test_validate_no_reference_reports_measured_only():
    df = _device_df("dev", {1.33: 1.50, 1.34: 1.55, 1.35: 1.60})
    rep = validate(df, _ref())                        # expected_* left None
    assert rep.passed is None
    assert np.isfinite(rep.table["measured_um"]).all()
    assert any("no reference" in n for n in rep.notes)


def test_validate_fails_sensitivity_even_if_wavelengths_match():
    df = _device_df("dev", {1.33: 1.50, 1.34: 1.55, 1.35: 1.60})
    # Wavelengths match, but claim a wildly different headline sensitivity.
    ref = _ref(expected_resonance_um=(1.50, 1.55, 1.60),
               expected_sensitivity_nm_per_riu=20000.0)
    rep = validate(df, ref)
    assert rep.table["within"].all()
    assert rep.sensitivity_within is False
    assert rep.passed is False


def test_validate_not_trustworthy_blocks_pass():
    # Non-monotonic resonance (1.33->1.60, 1.34->1.50, 1.35->1.55): even if the
    # paper's expected values were set to these, trustworthy=False blocks a pass.
    df = _device_df("dev", {1.33: 1.60, 1.34: 1.50, 1.35: 1.55})
    ref = _ref(expected_resonance_um=(1.60, 1.50, 1.55))
    rep = validate(df, ref)
    assert not rep.tracker_trustworthy
    assert rep.passed is False


def test_validate_rejects_multi_geometry_frame():
    df = pd.concat([_device_df("devA", {1.33: 1.50, 1.34: 1.55, 1.35: 1.60}),
                    _device_df("devB", {1.33: 1.52, 1.34: 1.57, 1.35: 1.62})],
                   ignore_index=True)
    with pytest.raises(ValueError):
        validate(df, _ref(expected_resonance_um=(1.50, 1.55, 1.60)))


def test_malakar_reference_is_registered_and_well_formed():
    ref = SINGLE_CORE_MALAKAR_2025
    assert ref.name in REFERENCES
    # 6 cell RIs, ascending, each with a Fig. 2 resonance wavelength.
    assert len(ref.analyte_ri) == 6
    assert list(ref.analyte_ri) == sorted(ref.analyte_ri)
    assert ref.expected_resonance_um is not None
    assert len(ref.expected_resonance_um) == len(ref.analyte_ri)
    # resonances red-shift monotonically with n_a (the physics the engine must show)
    assert list(ref.expected_resonance_um) == sorted(ref.expected_resonance_um)
    # V2O5 model is still pending -> flagged as such in the provenance.
    assert "PENDING" in ref.materials["v2o5"]


def test_validate_against_malakar_peaks_passes_within_generous_tol():
    ref = SINGLE_CORE_MALAKAR_2025
    # A synthetic device whose loss peaks land exactly on the paper's Fig. 2 values.
    df = _device_df("malakar",
                    dict(zip(ref.analyte_ri, ref.expected_resonance_um)),
                    lam_range=(1.5, 4.0), n=101, sigma=0.05)
    rep = validate(df, ref)
    assert rep.table["within"].all()
    assert rep.tracker_trustworthy
    assert rep.passed is True            # lam table matches; sensitivity check is off


def test_li_reference_is_registered_and_well_formed():
    ref = LI_2018
    assert ref.name in REFERENCES
    # 10 analyte RIs 1.350..1.395 (step 0.005), ascending, each with a resonance.
    assert len(ref.analyte_ri) == 10
    assert list(ref.analyte_ri) == sorted(ref.analyte_ri)
    assert ref.analyte_ri[0] == pytest.approx(1.350)
    assert ref.analyte_ri[-1] == pytest.approx(1.395)
    assert ref.expected_resonance_um is not None
    assert len(ref.expected_resonance_um) == len(ref.analyte_ri)
    # clean monotonic red-shift with n_a (the physics the engine must reproduce)
    assert list(ref.expected_resonance_um) == sorted(ref.expected_resonance_um)
    # headline sensitivity left off as a hard gate (strongly non-uniform curve)
    assert ref.expected_sensitivity_nm_per_riu is None


def test_validate_against_li_peaks_passes():
    ref = LI_2018
    # A synthetic device whose loss peaks land exactly on the paper's resonances.
    df = _device_df("li2018",
                    dict(zip(ref.analyte_ri, ref.expected_resonance_um)),
                    lam_range=(0.60, 0.95), n=141, sigma=0.012)
    rep = validate(df, ref)
    assert rep.table["within"].all()
    assert rep.tracker_trustworthy
    assert rep.passed is True


def test_reference_device_rejects_bad_spec():
    with pytest.raises(ValueError):
        ReferenceDevice(name="x", citation="y", analyte_ri=(1.33,),
                        lambda_range_um=(1.2, 1.9))                 # <2 RIs
    with pytest.raises(ValueError):
        ReferenceDevice(name="x", citation="y", analyte_ri=(1.35, 1.33),
                        lambda_range_um=(1.2, 1.9))                 # not ascending
    with pytest.raises(ValueError):
        ReferenceDevice(name="x", citation="y", analyte_ri=(1.33, 1.34),
                        lambda_range_um=(1.2, 1.9),
                        expected_resonance_um=(1.5, 1.55, 1.6))     # misaligned
