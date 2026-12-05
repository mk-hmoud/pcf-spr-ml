"""Tests for the offline core-mode tracker.

The decisive test is ``test_follows_core_branch_through_anticrossing``: a
synthetic spectrum where the core mode and an SPP mode cross *in eigen-index*
(the solver sorts by n_eff, so the two swap index at the crossing) but the core
mode stays on a smooth n_eff branch. The naive "max core_frac per lambda" rule
jumps indices at the crossing; the n_eff-continuity tracker must not.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis.mode_tracker import (
    BranchSeed,
    TrackerConfig,
    branch_seed_from_track,
    confinement_loss_db_per_cm,
    confinement_loss_db_per_m,
    track_dataset,
    track_spectrum,
)


# --------------------------------------------------------------------------- #
# Confinement-loss conventions
# --------------------------------------------------------------------------- #
def test_loss_conventions_agree():
    lam_um = np.array([1.2, 1.4, 1.6, 1.8])
    imag = np.array([1e-4, 5e-4, 9.3e-3, 2e-5])
    per_m = confinement_loss_db_per_m(imag, lam_um)
    per_cm = confinement_loss_db_per_cm(imag, lam_um)
    # CLAUDE.md: the two forms are identical. They agree to the precision of the
    # rounded literature constant 8.686 (= 20/ln10 = 8.68589...), ~1e-5 relative.
    np.testing.assert_allclose(per_m, per_cm * 100.0, rtol=2e-5)


def test_loss_known_value():
    # lambda = 1.4 um, Im(neff) = 1e-4  ->  ~3898 dB/m.
    assert confinement_loss_db_per_m(1e-4, 1.4) == pytest.approx(3898.0, rel=1e-3)


# --------------------------------------------------------------------------- #
# Synthetic spectrum builders
# --------------------------------------------------------------------------- #
def _build_rows(lams, modes_per_lam, group="g", na=1.33):
    """modes_per_lam[i] -> list of (neff_real, neff_imag, core_frac) for lambda i.

    mode_index is the *sorted-by-neff-descending* position, mimicking how a COMSOL
    eigensolve orders modes -- so a mode's index changes when another mode
    overtakes it in n_eff.
    """
    rows = []
    for lam, modes in zip(lams, modes_per_lam):
        ordered = sorted(modes, key=lambda m: -m[0])  # descending n_eff
        for k, (nr, ni, cf) in enumerate(ordered):
            rows.append(dict(geometry_group=group, na=na, sweep_value=lam,
                             mode_index=k, neff_real=nr, neff_imag=ni, core_frac=cf))
    return pd.DataFrame(rows)


def _anticrossing_spectrum():
    """Core branch (smooth, high core_frac) crossing a flat lossy SPP branch.

    Core n_eff falls linearly 1.45 -> 1.41; SPP n_eff is ~1.43 and barely moves,
    so the two cross near the middle and swap eigen-index. The SPP carries all
    the loss; at the crossing the core's loss peaks (hybridisation) and core
    power splits briefly.
    """
    lams = np.round(np.linspace(1.20, 1.80, 16), 4)
    core_neff = np.linspace(1.450, 1.410, 16)
    spp_neff = np.full(16, 1.432)
    cross = int(np.argmin(np.abs(core_neff - spp_neff)))
    modes_per_lam = []
    for i, lam in enumerate(lams):
        d = abs(i - cross)
        # Core loss peaks at the crossing; core power dips there as it splits.
        core_loss = 5e-5 + 3e-3 * np.exp(-(d ** 2) / 2.0)
        core_cf = 0.90 - 0.45 * np.exp(-(d ** 2) / 2.0)
        spp_cf = 0.02 + 0.40 * np.exp(-(d ** 2) / 2.0)
        modes_per_lam.append([
            (core_neff[i], core_loss, core_cf),
            (spp_neff[i], 2e-3, spp_cf),
            # two far-off low-core cladding modes for realism
            (core_neff[i] - 0.03, 1e-5, 0.01),
            (core_neff[i] - 0.05, 1e-5, 0.005),
        ])
    return _build_rows(lams, modes_per_lam), lams, core_neff, cross


# --------------------------------------------------------------------------- #
# Core-branch tracking
# --------------------------------------------------------------------------- #
def test_follows_core_branch_through_anticrossing():
    spec, lams, core_neff, cross = _anticrossing_spectrum()
    tr = track_spectrum(spec, group_key=("g", 1.33))

    # The tracked n_eff must equal the (smooth) core branch at every lambda,
    # even where the core mode's eigen-index has been overtaken by the SPP.
    np.testing.assert_allclose(tr.neff_real, core_neff, atol=1e-9)

    # The eigen-index genuinely swaps at the crossing (otherwise the test is
    # vacuous): before the crossing the core has the higher n_eff (index 0),
    # after it the SPP does, pushing the core to index 1.
    assert tr.mode_index[0] == 0
    assert tr.mode_index[-1] == 1

    # Continuity residuals stay tiny (smooth branch, no jumps).
    assert tr.max_residual < 1e-2


def test_naive_maxcorefrac_would_jump_but_tracker_does_not():
    """Documents the bug the tracker fixes: argmax(core_frac) hops indices."""
    spec, lams, core_neff, cross = _anticrossing_spectrum()

    # Naive rule: per lambda, take the row with the largest core_frac.
    naive_mode = spec.loc[spec.groupby("sweep_value").core_frac.idxmax()] \
        .sort_values("sweep_value")["mode_index"].to_numpy()
    # The core is always the most-core-like mode here, so the naive index
    # sequence equals the true core eigen-index -- and that sequence is not
    # constant (it swaps at the crossing). The point of the tracker is that it
    # recovers a smooth *n_eff* regardless; assert the naive index is unstable.
    assert len(set(naive_mode.tolist())) > 1

    tr = track_spectrum(spec, group_key=("g", 1.33))
    # Tracker's n_eff is monotonic-smooth (first difference never flips sign).
    dn = np.diff(tr.neff_real)
    assert np.all(dn < 0)  # core n_eff strictly decreasing with lambda here


def test_resonance_is_loss_peak_not_core_peak():
    spec, lams, core_neff, cross = _anticrossing_spectrum()
    tr = track_spectrum(spec, group_key=("g", 1.33))
    res = tr.resonance()
    # Peak confinement loss sits at the anti-crossing, where core_frac dips.
    assert res.pos == cross
    # Parabola-refined wavelength lands within one sweep step of the peak sample.
    step = float(np.diff(lams).mean())
    assert abs(res.lam - lams[cross]) < step
    assert res.found
    assert res.core_frac < tr.core_frac.max()  # not the most-core-like point
    assert not res.at_edge


def test_degenerate_pair_does_not_break_tracking():
    """Two exactly-degenerate polarisation modes (same n_eff, same core_frac)."""
    lams = np.round(np.linspace(1.2, 1.5, 7), 4)
    core = np.linspace(1.44, 1.42, 7)
    modes_per_lam = [
        [(core[i], 1e-4, 0.88), (core[i], 1e-4, 0.88),  # degenerate core pair
         (core[i] - 0.02, 1e-5, 0.01)]
        for i in range(7)
    ]
    spec = _build_rows(lams, modes_per_lam)
    tr = track_spectrum(spec, group_key=("g", 1.33))
    np.testing.assert_allclose(tr.neff_real, core, atol=1e-9)
    # Smooth linear branch: every informative (non-cold-start) residual ~0.
    assert tr.max_residual < 1e-9


# --------------------------------------------------------------------------- #
# Seeding / QC flags
# --------------------------------------------------------------------------- #
def test_weak_seed_is_flagged():
    lams = np.round(np.linspace(1.2, 1.5, 5), 4)
    # No mode ever exceeds the default seed threshold (0.30).
    modes_per_lam = [[(1.44 - 0.01 * i, 1e-4, 0.15), (1.40 - 0.01 * i, 2e-3, 0.10)]
                     for i in range(5)]
    spec = _build_rows(lams, modes_per_lam)
    tr = track_spectrum(spec, group_key=("g", 1.33))
    assert not tr.seeded_ok
    assert tr.seed_core_frac == pytest.approx(0.15)


def test_resonance_at_edge_flagged():
    """Loss rising monotonically to the long-lambda end -> resonance out of window."""
    lams = np.round(np.linspace(1.2, 1.8, 7), 4)
    core = np.linspace(1.44, 1.42, 7)
    modes_per_lam = [[(core[i], 1e-4 * (i + 1), 0.9), (core[i] - 0.03, 1e-5, 0.01)]
                     for i in range(7)]
    spec = _build_rows(lams, modes_per_lam)
    tr = track_spectrum(spec, group_key=("g", 1.33))
    res = tr.resonance()
    assert res.at_edge
    assert res.pos == len(lams) - 1


# --------------------------------------------------------------------------- #
# Robust resonance picker
# --------------------------------------------------------------------------- #
def _spectrum_from_cl(lams, cl, core_neff=None, core_frac=None):
    """One-mode-per-lambda spectrum with a prescribed confinement-loss curve.

    Back out neff_imag from CL [dB/m] = 8.686*(2pi/lambda)*imag so the tracker's
    own loss computation reproduces ``cl``.
    """
    lams = np.asarray(lams, float); cl = np.asarray(cl, float)
    lam_m = lams * 1e-6
    imag = cl / (8.686 * (2 * np.pi / lam_m))
    if core_neff is None:
        core_neff = np.linspace(1.45, 1.42, len(lams))
    if core_frac is None:
        core_frac = np.full(len(lams), 0.9)
    rows = [dict(geometry_group="g", na=1.33, sweep_value=l, mode_index=0,
                 neff_real=nr, neff_imag=ii, core_frac=cf)
            for l, nr, ii, cf in zip(lams, core_neff, imag, core_frac)]
    return pd.DataFrame(rows)


def test_picker_rejects_single_point_spike():
    """A lone tall spike (1 sample wide) must not be picked as the resonance."""
    lams = np.round(np.linspace(1.2, 1.8, 16), 4)
    # Broad real peak around index 9, plus a 1-point spike at index 2.
    cl = 1000 + 8000 * np.exp(-((np.arange(16) - 9) ** 2) / 4.0)
    cl[2] = 50000.0  # spike, taller than the real peak but one sample wide
    spec = _spectrum_from_cl(lams, cl)
    res = track_spectrum(spec, group_key=("g", 1.33)).resonance()
    assert res.found
    assert abs(res.pos - 9) <= 1          # the broad peak, not the spike at 2
    assert res.pos != 2


def test_picker_finds_broad_peak_with_high_red_tail():
    """Asymmetric SPR peak: steep blue rise, high slowly-decaying red-tail.

    Reproduces the live-scout shape (g01, n_a=1.33) that a symmetric-prominence
    gate wrongly rejected as non-sensing: the loss climbs from ~540 to a genuine
    ~69k peak, then decays only to ~61k at the window's red edge. scipy's
    prominence (peak above the *higher*, red-side base) is ~8k -- under the bar --
    but the peak rises ~68k above its blue-side baseline. The local-baseline gate
    must keep it, as an interior, found resonance.
    """
    lams = np.array([1.1, 1.182, 1.264, 1.346, 1.427, 1.509,
                     1.591, 1.673, 1.754, 1.836, 1.918, 2.0])
    cl = np.array([541, 632, 1346, 3469, 11001, 38368,
                   64399, 68971, 67474, 65116, 62875, 61140], float)
    res = track_spectrum(_spectrum_from_cl(lams, cl), group_key=("g", 1.33)).resonance()
    assert res.found
    assert not res.at_edge
    assert res.pos == 7                     # the 68971 dB/m sample at 1.673 um
    assert res.prominence > 0.25 * (cl.max() - cl.min())


def test_picker_centroid_accuracy_offcenter_peak():
    """Parabolic refinement recovers a peak between two samples."""
    lams = np.round(np.linspace(1.2, 1.8, 31), 4)
    true_lam = 1.517                       # deliberately between grid points
    cl = 1000 + 9000 * np.exp(-((lams - true_lam) ** 2) / (2 * 0.02 ** 2))
    spec = _spectrum_from_cl(lams, cl)
    res = track_spectrum(spec, group_key=("g", 1.33)).resonance()
    step = float(np.diff(lams).mean())
    assert res.found
    # Refined lambda is closer to the truth than the nearest grid sample.
    assert abs(res.lam - true_lam) < step / 2


def test_picker_no_prominent_peak_falls_back():
    """Monotonic-to-edge loss: no interior peak -> found=False, at_edge=True."""
    lams = np.round(np.linspace(1.2, 1.8, 16), 4)
    cl = np.linspace(1000, 9000, 16)       # rising to the red edge
    spec = _spectrum_from_cl(lams, cl)
    res = track_spectrum(spec, group_key=("g", 1.33)).resonance()
    assert not res.found
    assert res.at_edge
    assert res.pos == len(lams) - 1


def test_picker_counts_multiple_peaks():
    """Two comparable resonances -> n_peaks == 2 (multi-resonance hint)."""
    lams = np.round(np.linspace(1.2, 1.8, 31), 4)
    x = np.arange(31)
    cl = 500 + 8000 * np.exp(-((x - 8) ** 2) / 3.0) + 7000 * np.exp(-((x - 22) ** 2) / 3.0)
    spec = _spectrum_from_cl(lams, cl)
    res = track_spectrum(spec, group_key=("g", 1.33)).resonance()
    assert res.found
    assert res.n_peaks == 2
    assert abs(res.pos - 8) <= 1           # picks the taller (first) peak


def test_picker_masks_branch_jump_point():
    """A high-residual (branch-jump) point with huge CL is excluded from search."""
    from analysis.mode_tracker import SpectrumTrack, TrackerConfig
    lams = np.round(np.linspace(1.2, 1.8, 16), 4)
    cl = 1000 + 6000 * np.exp(-((np.arange(16) - 10) ** 2) / 4.0)
    imag = cl / (8.686 * (2 * np.pi / (lams * 1e-6)))
    residual = np.full(16, 1e-4)
    residual[3] = 0.05                      # branch jump
    imag[3] = imag.max() * 20              # with a spurious huge loss
    tr = SpectrumTrack(group_key=("g", 1.33), row_index=np.arange(16), lam=lams,
                       mode_index=np.zeros(16, int),
                       neff_real=np.linspace(1.45, 1.42, 16), neff_imag=imag,
                       core_frac=np.full(16, 0.9), residual=residual,
                       anchor_pos=0, seed_core_frac=0.9, seeded_ok=True,
                       cfg=TrackerConfig())
    res = tr.resonance()
    assert res.pos != 3                     # the masked spike is not chosen
    assert abs(res.pos - 10) <= 1


# --------------------------------------------------------------------------- #
# Branch seeding (continue a prior track through a window inside the crossing)
# --------------------------------------------------------------------------- #
def _crossing_window():
    """A narrow sweep sitting entirely inside the anti-crossing: two hybrid
    branches. The high-core_frac branch (B) is *low* loss here; the low-core_frac
    branch (A) carries a loss peak. Max-core_frac anchoring locks B (wrong); a
    seed continuing branch A must recover the high-loss peak."""
    lams = np.round(np.linspace(1.60, 1.68, 9), 4)
    i = np.arange(9)
    neff_A = 1.412 - 0.0015 * i                     # lower n_eff, high loss
    neff_B = 1.417 - 0.0010 * i                     # higher n_eff, low loss, core-like
    cl_A = 2000 + 65000 * np.exp(-((i - 4) ** 2) / 4.0)   # the real resonance
    cl_B = np.full(9, 1500.0)                              # flat, low
    lam_m = lams * 1e-6
    imag_A = cl_A / (8.686 * (2 * np.pi / lam_m))
    imag_B = cl_B / (8.686 * (2 * np.pi / lam_m))
    modes_per_lam = [[(neff_A[k], imag_A[k], 0.25),      # branch A: low core_frac
                      (neff_B[k], imag_B[k], 0.70)]       # branch B: high core_frac
                     for k in range(9)]
    return _build_rows(lams, modes_per_lam), lams


def test_unseeded_zoom_anchors_wrong_branch_inside_crossing():
    """Documents the bug: inside the crossing, max-core_frac locks the low-loss
    hybrid, so the real high-loss resonance is missed."""
    spec, lams = _crossing_window()
    res = track_spectrum(spec, group_key=("g", 1.33)).resonance()
    assert res.cl_db_per_m < 5000            # tracked the flat low-loss branch B


def test_seed_recovers_high_loss_branch():
    """A seed continuing branch A (lower n_eff) makes the zoom track it and find
    the real resonance, regardless of core_frac."""
    spec, lams = _crossing_window()
    # Prior (wider) branch sampled bluer than the window, on branch A (~1.412).
    seed = BranchSeed(anchor_lam=1.60,
                      lam=np.array([1.50, 1.55, 1.60]),
                      neff=np.array([1.4165, 1.4140, 1.4120]))
    res = track_spectrum(spec, group_key=("g", 1.33), seed=seed).resonance()
    assert res.found
    assert res.cl_db_per_m > 50000           # the real high-loss peak on branch A
    assert abs(res.pos - 4) <= 1             # centred on the resonance


def test_branch_seed_from_track_roundtrip():
    """A seed built from a track carries that track's branch and clean anchor."""
    spec, lams, core_neff, cross = _anticrossing_spectrum()
    tr = track_spectrum(spec, group_key=("g", 1.33))
    seed = branch_seed_from_track(tr)
    assert seed.anchor_lam == pytest.approx(float(tr.lam[tr.anchor_pos]))
    np.testing.assert_allclose(seed.neff, tr.neff_real)


# --------------------------------------------------------------------------- #
# Dataset driver + sensitivity QC
# --------------------------------------------------------------------------- #
def _redshift_dataset(res_positions, group="g"):
    """Three n_a spectra whose loss peak sits at a chosen lambda index each."""
    lams = np.round(np.linspace(1.2, 1.8, 11), 4)
    frames = []
    for na, peak in zip((1.33, 1.36, 1.39), res_positions):
        core = np.linspace(1.44, 1.42, 11)
        modes_per_lam = []
        for i in range(11):
            d = abs(i - peak)
            loss = 1e-4 + 2e-3 * np.exp(-(d ** 2) / 1.5)
            cf = 0.9 - 0.4 * np.exp(-(d ** 2) / 1.5)
            modes_per_lam.append([(core[i], loss, cf), (core[i] - 0.03, 1e-5, 0.01)])
        frames.append(_build_rows(lams, modes_per_lam, group=group, na=na))
    return pd.concat(frames, ignore_index=True), lams


def test_track_dataset_annotates_and_summarises():
    df, lams = _redshift_dataset(res_positions=(3, 4, 5))  # clean red-shift, interior
    annotated, tracks, spec_sum, sens_sum = track_dataset(df)

    # Exactly one core row per (geometry, na, lambda).
    assert "is_core" in annotated.columns
    per_point = annotated[annotated.is_core].groupby(
        ["geometry_group", "na", "sweep_value"]).size()
    assert (per_point == 1).all()
    assert len(tracks) == 3
    assert len(spec_sum) == 3

    # Monotonic red-shift, no edge pins -> trustworthy.
    assert len(sens_sum) == 1
    row = sens_sum.iloc[0]
    assert row.monotonic_redshift
    assert row.sensitivity_trustworthy
    assert all(s > 0 for s in row.sensitivity_nm_per_riu)


def test_sensitivity_flags_nonmonotonic():
    # Resonance goes forward then backward -> a negative sensitivity segment.
    df, lams = _redshift_dataset(res_positions=(3, 6, 4))
    _, _, _, sens_sum = track_dataset(df)
    row = sens_sum.iloc[0]
    assert not row.monotonic_redshift
    assert not row.sensitivity_trustworthy
    assert any(s < 0 for s in row.sensitivity_nm_per_riu)


def test_sensitivity_flags_out_of_band_collapse():
    """A geometry whose resonance collapses at one n_a (CL far below the family
    max) is flagged out-of-band and is not trustworthy, even if monotonic."""
    lams = np.round(np.linspace(1.2, 1.8, 21), 4)
    core = np.linspace(1.45, 1.42, 21)
    frames = []
    for na, peak, amp in zip((1.33, 1.36, 1.39), (1.40, 1.50, 1.60),
                             (60000.0, 60000.0, 600.0)):     # 1.39 collapses
        cl = 300 + amp * np.exp(-((lams - peak) ** 2) / (2 * 0.04 ** 2))
        imag = cl / (8.686 * (2 * np.pi / (lams * 1e-6)))
        for i, l in enumerate(lams):
            frames.append(dict(geometry_group="g", na=na, sweep_value=l,
                               mode_index=0, neff_real=core[i],
                               neff_imag=imag[i], core_frac=0.9))
    _, _, _, sens = track_dataset(pd.DataFrame(frames))
    row = sens.iloc[0]
    assert row.resonance_out_of_band == [False, False, True]
    assert row.monotonic_redshift            # wavelengths still red-shift
    assert not row.sensitivity_trustworthy   # ...but the collapse makes it untrustworthy


def test_missing_column_raises():
    df = pd.DataFrame({"geometry_group": ["g"], "na": [1.33], "sweep_value": [1.2]})
    with pytest.raises(KeyError):
        track_dataset(df)


# --------------------------------------------------------------------------- #
# Real pilot data (smoke): tracker runs and is self-consistent
# --------------------------------------------------------------------------- #
def test_pilot_smoke():
    import os
    path = os.path.join(os.path.dirname(__file__), "..", "..",
                        "data", "pilot", "pilot_dataset.csv")
    if not os.path.exists(path):
        pytest.skip("pilot dataset not present")
    df = pd.read_csv(path)
    annotated, tracks, spec_sum, sens_sum = track_dataset(df)
    assert len(tracks) == df.groupby(["geometry_group", "na"]).ngroups
    # One core row per sweep point, and the flag count matches n_spectra * n_lambda.
    assert annotated.is_core.sum() == df.groupby(
        ["geometry_group", "na", "sweep_value"]).ngroups
    # The clean na=1.33 spectra should mostly seed well.
    assert spec_sum.seeded_ok.mean() > 0.5
