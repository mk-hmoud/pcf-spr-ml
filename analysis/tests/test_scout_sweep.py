"""Tests for the two-stage adaptive sweep generator/planner.

The engine is injected as a synthetic ``solve_fn`` that returns a loss spectrum
with a resonance at a chosen wavelength, so the scout -> edge-retry -> zoom loop
is exercised end to end without COMSOL.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis.mode_tracker import TrackerConfig
from analysis.scout_sweep import (
    EngineDeadError,
    NON_CORE,
    NO_DATA,
    WEAK_RESONANCE,
    Action,
    Located,
    ScoutConfig,
    locate_resonances,
    plan_next,
    results_frame,
    run_two_stage,
    scout_grid,
    scout_jobs,
    scout_window,
    sweep_job,
    zoom_grid,
    zoom_window,
)

GEOM = {"geometry_group": "g00", "p": 2.1, "dr": 0.68, "tau": 54.0}


# --------------------------------------------------------------------------- #
# Grids, clamping, job format
# --------------------------------------------------------------------------- #
def test_scout_window_clamped_to_contract():
    cfg = ScoutConfig(scout_lam_min=1.1, scout_lam_max=2.2,
                      contract_min=0.5, contract_max=2.0)
    lo, hi = scout_window(cfg)
    assert lo == 1.1
    assert hi == 2.0                      # 2.2 clamped down to the contract


def test_scout_grid_shape_and_bounds():
    cfg = ScoutConfig(n_scout=12)
    grid = scout_grid(cfg)
    assert len(grid) == 12
    assert grid[0] >= cfg.contract_min and grid[-1] <= cfg.contract_max
    assert np.all(np.diff(grid) > 0)


def test_zoom_window_centered_and_clamped():
    # Pin contract_max so this clamp test is independent of the model's l contract.
    cfg = ScoutConfig(zoom_half_width=0.15, contract_max=2.0)
    assert zoom_window(1.5, cfg) == (1.35, 1.65)
    # Near the contract edge it clamps instead of running over.
    lo, hi = zoom_window(1.95, cfg)
    assert hi == cfg.contract_max
    assert len(zoom_grid(1.95, cfg)) == cfg.n_zoom


def test_sweep_job_format_matches_pilot():
    cfg = ScoutConfig()
    job = sweep_job(GEOM, 1.33, np.array([1.2, 1.4, 1.6]), cfg)
    assert job["geometry_group"] == "g00"
    p = job["params"]
    assert p["l"] == ["1.2[um]", "1.4[um]", "1.6[um]"]
    assert p["na"] == "1.33"
    assert p["p"] == "2.1[um]" and p["dr"] == "0.68" and p["tau"] == "54[nm]"


def test_scout_jobs_one_per_geom_na():
    cfg = ScoutConfig()
    geoms = [GEOM, {"geometry_group": "g01", "p": 2.3, "dr": 0.5, "tau": 40.0}]
    jobs = scout_jobs(geoms, [1.33, 1.36, 1.39], cfg)
    assert len(jobs) == 2 * 3
    assert {j["geometry_group"] for j in jobs} == {"g00", "g01"}


def test_bad_config_rejected():
    with pytest.raises(ValueError):
        ScoutConfig(n_scout=2)
    with pytest.raises(ValueError):
        ScoutConfig(shift=0)
    with pytest.raises(ValueError):
        ScoutConfig(contract_min=2.0, contract_max=1.0)


# --------------------------------------------------------------------------- #
# Planner (edge-retry decision logic)
# --------------------------------------------------------------------------- #
def _loc(lam, found=True, at_edge=False, edge=""):
    return Located("g00", 1.33, lam, found, at_edge, edge, 5e4, 1)


def test_plan_accepts_interior_peak():
    cfg = ScoutConfig()
    plan = plan_next(_loc(1.5), (1.1, 2.0), cfg, retries_done=0)
    assert plan.action is Action.ACCEPT
    assert plan.center == 1.5


def test_plan_retries_shifting_up_on_high_edge():
    cfg = ScoutConfig(shift=0.3, contract_max=3.0)   # room above
    plan = plan_next(_loc(2.0, at_edge=True, edge="high"), (1.4, 2.0), cfg, 0)
    assert plan.action is Action.RETRY
    assert plan.next_window == (1.7, 2.3)


def test_plan_retries_shifting_down_on_low_edge():
    cfg = ScoutConfig(shift=0.3, contract_min=0.5)
    plan = plan_next(_loc(1.1, at_edge=True, edge="low"), (1.1, 1.7), cfg, 0)
    assert plan.action is Action.RETRY
    assert plan.next_window == (0.8, 1.4)


def test_plan_out_of_range_when_retries_exhausted():
    cfg = ScoutConfig(max_retries=2, contract_max=3.0)
    plan = plan_next(_loc(2.0, at_edge=True, edge="high"), (1.4, 2.0), cfg, retries_done=2)
    assert plan.action is Action.OUT_OF_RANGE


def test_plan_out_of_range_at_contract_bound():
    cfg = ScoutConfig(contract_max=2.0)
    # Window already at the contract's upper bound -> nowhere to shift.
    plan = plan_next(_loc(2.0, at_edge=True, edge="high"), (1.7, 2.0), cfg, retries_done=0)
    assert plan.action is Action.OUT_OF_RANGE


def test_plan_non_sensing_when_no_peak():
    cfg = ScoutConfig()
    plan = plan_next(_loc(1.5, found=False, at_edge=False), (1.1, 2.0), cfg, 0)
    assert plan.action is Action.NON_SENSING


# --------------------------------------------------------------------------- #
# Synthetic engine + full two-stage loop
# --------------------------------------------------------------------------- #
def _make_solver(resonance_um, strength=8000.0, sigma=0.05, baseline=1000.0,
                 core_frac=0.9):
    """A solve_fn that returns a Gaussian loss peak at ``resonance_um`` for each
    job's lambda grid, as a tracker-compatible DataFrame. ``core_frac`` sets the
    (constant) core fraction of the single mode -- low values exercise the
    core-ness accept gate (a bright peak on a non-core branch)."""
    def solve(jobs):
        rows = []
        for job in jobs:
            gg = job["geometry_group"]
            na = float(job["params"]["na"])
            lams = np.array([float(s.split("[")[0]) for s in job["params"]["l"]])
            cl = baseline + strength * np.exp(-((lams - resonance_um) ** 2) / (2 * sigma ** 2))
            imag = cl / (8.686 * (2 * np.pi / (lams * 1e-6)))
            neff = np.linspace(1.45, 1.42, len(lams))
            for i, lam in enumerate(lams):
                rows.append(dict(geometry_group=gg, na=na, sweep_value=lam,
                                 mode_index=0, neff_real=neff[i],
                                 neff_imag=imag[i], core_frac=core_frac))
        return pd.DataFrame(rows)
    return solve


def test_locate_resonances_on_synthetic():
    cfg = ScoutConfig()
    df = _make_solver(1.5)([sweep_job(GEOM, 1.33, scout_grid(cfg), cfg)])
    locs = locate_resonances(df, cfg)
    loc = locs[("g00", 1.33)]
    assert loc.found
    assert loc.resonance_lam == pytest.approx(1.5, abs=0.05)


def test_two_stage_resolves_interior_resonance():
    cfg = ScoutConfig()
    res = run_two_stage([GEOM], [1.33], _make_solver(1.5), cfg)
    assert len(res) == 1
    r = res[0]
    assert r.status == "resolved"
    assert r.attempts == 1                       # no retry needed
    # The zoom refines closer to the true resonance than the scout step.
    assert abs(r.resonance_lam - 1.5) < abs(r.scout_lam - 1.5) + 1e-9
    assert r.resonance_lam == pytest.approx(1.5, abs=0.02)


def test_collect_spectra_gathers_only_the_uniform_zoom_grid():
    # A resolved (geom,na) contributes exactly one zoom spectrum (the uniform
    # training grid); the coarse scout grid is not collected.
    cfg = ScoutConfig(n_zoom=51, zoom_half_width=0.25)
    spectra: list = []
    res = run_two_stage([GEOM], [1.33], _make_solver(1.5), cfg,
                        collect_spectra=spectra)
    assert res[0].status == "resolved"
    assert len(spectra) == 1                       # one zoom grid, not the scout
    spec = spectra[0]
    # the collected frame is the uniform n_zoom grid, with the tracker columns
    assert spec["sweep_value"].nunique() == cfg.n_zoom
    for col in ("geometry_group", "na", "sweep_value", "neff_imag", "core_frac"):
        assert col in spec.columns


def test_collect_spectra_skips_unresolved():
    # An out-of-band/non-sensing (geom,na) yields no training spectrum.
    cfg = ScoutConfig(contract_max=2.0)
    spectra: list = []
    run_two_stage([GEOM], [1.33], _make_solver(1.5, strength=0.0), cfg,
                  collect_spectra=spectra)
    assert spectra == []


# --------------------------------------------------------------------------- #
# Empty-batch robustness (the engine returns no eigenmodes for a batch)
# --------------------------------------------------------------------------- #
_EMPTY_COLS = ["geometry_group", "na", "sweep_value", "mode_index",
               "neff_real", "neff_imag", "core_frac"]


def _empty_solver(jobs):
    """A solve_fn that returns an empty (schema-only) frame -- what the real
    engine yields when a batch produces no dataset rows."""
    return pd.DataFrame(columns=_EMPTY_COLS)


def test_scout_empty_batch_records_no_data_without_crashing():
    # Regression: an empty scout batch used to kill the shard (EmptyDataError /
    # KeyError on a missing (geom,na) key). It must now be recorded as NO_DATA.
    res = run_two_stage([GEOM], [1.33], _empty_solver, ScoutConfig())
    assert len(res) == 1
    assert res[0].status == NO_DATA
    assert res[0].is_core_trustworthy is False


def test_zoom_empty_batch_records_no_data():
    # Scout locates a peak, but the zoom batch comes back empty -> NO_DATA, no crash.
    calls = {"n": 0}

    def solver(jobs):
        calls["n"] += 1
        if calls["n"] == 1:                       # scout: a clean interior peak
            return _make_solver(1.5)(jobs)
        return pd.DataFrame(columns=_EMPTY_COLS)   # zoom: empty

    res = run_two_stage([GEOM], [1.33], solver, ScoutConfig())
    assert res[0].status == NO_DATA


def test_empty_batch_does_not_stop_the_rest_of_the_family():
    # One n_a returns no data; the others still resolve normally.
    def solver(jobs):
        na = float(jobs[0]["params"]["na"])
        if na == 1.36:
            return pd.DataFrame(columns=_EMPTY_COLS)
        return _make_solver(1.5)(jobs)

    res = run_two_stage([GEOM], [1.33, 1.36, 1.39], solver, ScoutConfig())
    by_na = {r.na: r.status for r in res}
    assert by_na[1.36] == NO_DATA
    assert by_na[1.33] == "resolved" and by_na[1.39] == "resolved"


# --------------------------------------------------------------------------- #
# Circuit breaker: a *dead* engine (every batch empty) must abort, not march on
# recording bogus NO_DATA "completions" for the whole geometry set.
# --------------------------------------------------------------------------- #
def _geoms(n):
    return [{"geometry_group": "g%02d" % i, "p": 2.1, "dr": 0.68, "tau": 54.0}
            for i in range(n)]


def test_circuit_breaker_trips_when_engine_is_dead():
    # Every batch empty (engine died): abort after max_consecutive_empty, instead
    # of recording NO_DATA for all 5 geometries.
    cfg = ScoutConfig(max_consecutive_empty=3)
    with pytest.raises(EngineDeadError):
        run_two_stage(_geoms(5), [1.33], _empty_solver, cfg)


def test_circuit_breaker_does_not_checkpoint_the_inflight_geometry():
    # When it trips, the geometry in flight must NOT be checkpointed, so a resumed
    # run re-attempts it (only the geometries fully done before the trip persist).
    cfg = ScoutConfig(max_consecutive_empty=3)
    done = []
    with pytest.raises(EngineDeadError):
        run_two_stage(_geoms(5), [1.33], _empty_solver, cfg,
                      on_geom_done=lambda gg, r, s: done.append(gg))
    # g00, g01 each emit one empty (c=1,2); g02's empty hits c=3 and raises
    # before its family finishes -> only g00, g01 were checkpointed.
    assert done == ["g00", "g01"]


def test_circuit_breaker_resets_on_a_live_batch():
    # Empties interleaved with real solves (a live engine with the occasional
    # genuinely-degenerate geometry) never reach the threshold -> no abort.
    cfg = ScoutConfig(max_consecutive_empty=3)

    def solver(jobs):
        gg = jobs[0]["geometry_group"]
        if int(gg[1:]) % 2 == 1:                 # odd geometries: empty
            return pd.DataFrame(columns=_EMPTY_COLS)
        return _make_solver(1.5)(jobs)           # even geometries: resolve

    res = run_two_stage(_geoms(6), [1.33], solver, cfg)   # must not raise
    by_geom = {r.geometry_group: r.status for r in res}
    assert by_geom["g00"] == "resolved" and by_geom["g01"] == NO_DATA


def test_done_geoms_skips_geometry_entirely():
    # A geometry named in done_geoms is not solved at all (resume: already done).
    calls = []
    inner = _make_solver(1.5)
    def solver(jobs):
        calls.append(jobs)
        return inner(jobs)
    res = run_two_stage([GEOM], [1.33], solver, ScoutConfig(),
                        done_geoms={GEOM["geometry_group"]})
    assert res == []
    assert calls == []                       # nothing was handed to the engine


def test_on_geom_done_fires_once_per_geometry_with_its_spectra():
    # The checkpoint callback fires per geometry, after its family, with that
    # geometry's results and zoom spectra -- the unit a resumed run skips.
    seen = []
    def cb(gg, results, spectra):
        seen.append((gg, len(results), len(spectra)))
    g2 = dict(GEOM, geometry_group="g01_x")
    run_two_stage([GEOM, g2], [1.33, 1.36], _make_solver(1.5), ScoutConfig(),
                  on_geom_done=cb)
    assert [s[0] for s in seen] == [GEOM["geometry_group"], "g01_x"]
    assert all(nres == 2 and nspec == 2 for _, nres, nspec in seen)  # 2 na each


def test_two_stage_retries_then_resolves_when_resonance_past_edge():
    # Resonance at 2.35 um: outside the default scout window (clamped to <=2.0),
    # so the first scout hits the high edge and the window must shift up. Give the
    # contract room above 2.0 so the shifted scout can reach it.
    cfg = ScoutConfig(scout_lam_min=1.1, scout_lam_max=2.0, shift=0.3,
                      max_retries=3, contract_max=2.6, zoom_half_width=0.15)
    res = run_two_stage([GEOM], [1.33], _make_solver(2.35, sigma=0.06), cfg)
    r = res[0]
    assert r.status == "resolved"
    assert r.attempts >= 2                        # needed at least one shift
    assert r.resonance_lam == pytest.approx(2.35, abs=0.05)


def test_two_stage_non_sensing_when_flat():
    cfg = ScoutConfig(contract_max=2.0)   # fixed window, independent of the l contract
    # Flat spectrum (no peak): strength 0 -> constant loss.
    res = run_two_stage([GEOM], [1.33], _make_solver(1.5, strength=0.0), cfg)
    assert res[0].status == Action.NON_SENSING.value


def test_two_stage_out_of_range_when_resonance_unreachable():
    # Resonance just past the contract max: loss still rises to the high edge
    # (so the peak pins at the edge), but the window is already at contract_max
    # with no room to shift -> OUT_OF_RANGE.
    cfg = ScoutConfig(scout_lam_min=1.1, scout_lam_max=2.0, shift=0.3,
                      max_retries=2, contract_max=2.0)
    res = run_two_stage([GEOM], [1.33], _make_solver(2.15, sigma=0.15), cfg)
    assert res[0].status == Action.OUT_OF_RANGE.value


def _make_decoy_solver():
    """Engine with two branches. R is the real resonance: a loss peak that
    red-shifts with n_a (1.40 -> 1.50 -> 1.60) on a lower-n_eff branch. D is a
    decoy: higher n_eff, flat low loss, but *higher* core_frac -- and it only
    appears for n_a > 1.33. So a standalone scout at n_a=1.36/1.39 anchors on D
    (max core_frac) and sees no resonance; only a scout that continues the
    n_a=1.33 R-branch stays on R."""
    res_lam = {1.33: 1.40, 1.36: 1.50, 1.39: 1.60}

    def solve(jobs):
        rows = []
        for job in jobs:
            gg = job["geometry_group"]
            na = round(float(job["params"]["na"]), 2)
            lams = np.array([float(s.split("[")[0]) for s in job["params"]["l"]])
            neff_R = 1.41 - 0.02 * (lams - 1.1)
            cl_R = 1000 + 60000 * np.exp(-((lams - res_lam[na]) ** 2) / (2 * 0.06 ** 2))
            imag_R = cl_R / (8.686 * (2 * np.pi / (lams * 1e-6)))
            for i, lam in enumerate(lams):
                rows.append(dict(geometry_group=gg, na=float(na), sweep_value=lam,
                                 mode_index=0, neff_real=neff_R[i],
                                 neff_imag=imag_R[i], core_frac=0.35))
                if na > 1.33:                      # decoy present only at higher n_a
                    neff_D = 1.46 - 0.005 * (lam - 1.1)
                    imag_D = 1500.0 / (8.686 * (2 * np.pi / (lam * 1e-6)))
                    rows.append(dict(geometry_group=gg, na=float(na), sweep_value=lam,
                                     mode_index=1, neff_real=neff_D,
                                     neff_imag=imag_D, core_frac=0.80))
        return pd.DataFrame(rows)
    return solve


def test_single_na_scout_is_captured_by_the_decoy():
    """Baseline: with no prior branch, the n_a=1.36 scout anchors on the decoy
    (max core_frac) and finds no resonance."""
    cfg = ScoutConfig(contract_max=2.0)   # fixed window, independent of the l contract
    res = run_two_stage([GEOM], [1.36], _make_decoy_solver(), cfg)
    assert res[0].status != "resolved"


def test_cross_na_seeding_holds_one_branch_across_the_family():
    """Running the whole n_a family, each n_a continues the previous n_a's branch,
    so all three resolve on R and the resonance red-shifts monotonically -- even
    though the decoy would capture 1.36 and 1.39 on their own."""
    cfg = ScoutConfig()
    res = run_two_stage([GEOM], [1.33, 1.36, 1.39], _make_decoy_solver(), cfg)
    by_na = {round(r.na, 2): r for r in res}
    assert all(by_na[na].status == "resolved" for na in (1.33, 1.36, 1.39))
    lams = [by_na[na].resonance_lam for na in (1.33, 1.36, 1.39)]
    assert lams[0] < lams[1] < lams[2]                 # monotonic red-shift
    assert lams[0] == pytest.approx(1.40, abs=0.03)
    assert lams[2] == pytest.approx(1.60, abs=0.03)


def test_cross_na_seeding_is_order_independent_of_input_list():
    """n_a values are processed ascending regardless of input order."""
    cfg = ScoutConfig()
    res = run_two_stage([GEOM], [1.39, 1.33, 1.36], _make_decoy_solver(), cfg)
    by_na = {round(r.na, 2): r for r in res}
    assert all(by_na[na].status == "resolved" for na in (1.33, 1.36, 1.39))


def _make_var_solver(res_by_na, strength_by_na, sigma=0.05, baseline=1000.0):
    """A solve_fn whose resonance wavelength and strength vary per n_a."""
    def solve(jobs):
        rows = []
        for job in jobs:
            gg = job["geometry_group"]
            na = round(float(job["params"]["na"]), 2)
            lams = np.array([float(s.split("[")[0]) for s in job["params"]["l"]])
            cl = baseline + strength_by_na[na] * np.exp(
                -((lams - res_by_na[na]) ** 2) / (2 * sigma ** 2))
            imag = cl / (8.686 * (2 * np.pi / (lams * 1e-6)))
            neff = np.linspace(1.45, 1.42, len(lams))
            for i, lam in enumerate(lams):
                rows.append(dict(geometry_group=gg, na=na, sweep_value=lam,
                                 mode_index=0, neff_real=neff[i],
                                 neff_imag=imag[i], core_frac=0.9))
        return pd.DataFrame(rows)
    return solve


def test_family_gate_relabels_collapsed_resonance():
    """A n_a whose resonance has collapsed (CL far below the family max) is
    re-labelled out-of-band, while the strong n_a stay resolved."""
    cfg = ScoutConfig()
    solver = _make_var_solver(res_by_na={1.33: 1.4, 1.36: 1.5, 1.39: 1.6},
                              strength_by_na={1.33: 60000, 1.36: 60000, 1.39: 400})
    res = run_two_stage([GEOM], [1.33, 1.36, 1.39], solver, cfg)
    by_na = {round(r.na, 2): r for r in res}
    assert by_na[1.33].status == "resolved"
    assert by_na[1.36].status == "resolved"
    assert by_na[1.39].status == WEAK_RESONANCE
    assert "out of band" in by_na[1.39].reason
    # The located wavelength/CL are kept for the record, not discarded.
    assert by_na[1.39].resonance_lam is not None


def test_family_gate_spares_a_uniformly_weak_geometry():
    """If the whole family is weak (no bright sibling), nothing is gated -- the
    gate is family-relative, not an absolute floor."""
    cfg = ScoutConfig()
    solver = _make_var_solver(res_by_na={1.33: 1.4, 1.36: 1.5, 1.39: 1.6},
                              strength_by_na={1.33: 500, 1.36: 520, 1.39: 480})
    res = run_two_stage([GEOM], [1.33, 1.36, 1.39], solver, cfg)
    assert all(r.status == "resolved" for r in res)


def test_family_gate_disabled_when_frac_zero():
    cfg = ScoutConfig(tracker=TrackerConfig(resonance_min_family_cl_frac=0.0))
    solver = _make_var_solver(res_by_na={1.33: 1.4, 1.36: 1.5, 1.39: 1.6},
                              strength_by_na={1.33: 60000, 1.36: 60000, 1.39: 400})
    res = run_two_stage([GEOM], [1.33, 1.36, 1.39], solver, cfg)
    assert all(r.status == "resolved" for r in res)


# --------------------------------------------------------------------------- #
# Core-ness: propagated QC fields (fix #1) + accept gate (fix #2)
# --------------------------------------------------------------------------- #
def test_located_carries_core_ness_fields():
    # The tracker's core-ness signals are propagated onto Located (fix #1).
    cfg = ScoutConfig()
    df = _make_solver(1.5)([sweep_job(GEOM, 1.33, scout_grid(cfg), cfg)])
    loc = locate_resonances(df, cfg)[("g00", 1.33)]
    assert loc.core_frac == pytest.approx(0.9, abs=1e-6)
    assert loc.seed_core_frac == pytest.approx(0.9, abs=1e-6)
    assert loc.max_residual >= 0.0


def test_resolved_row_carries_core_ness_qc():
    # A genuine core-mode resonance is resolved and its QC fields are filled in.
    cfg = ScoutConfig()
    r = run_two_stage([GEOM], [1.33], _make_solver(1.5), cfg)[0]
    assert r.status == "resolved" and r.is_core_trustworthy is True
    assert r.resonance_core_frac == pytest.approx(0.9, abs=1e-6)
    assert r.seed_core_frac >= cfg.tracker.seed_min_core_frac
    assert r.max_residual is not None and r.max_residual <= cfg.tracker.residual_warn


def test_accept_gate_rejects_non_core_peak():
    # A prominent, bright peak on a branch with near-zero core fraction is a
    # cladding/radiation feature, not a sensing resonance -> NON_CORE (fix #2).
    cfg = ScoutConfig()
    r = run_two_stage([GEOM], [1.33], _make_solver(1.5, core_frac=0.05), cfg)[0]
    assert r.status == NON_CORE
    assert r.is_core_trustworthy is False
    assert r.seed_core_frac == pytest.approx(0.05, abs=1e-6)
    # The located wavelength/CL are kept for the record, not discarded.
    assert r.resonance_lam is not None and r.cl_db_per_m is not None


def test_non_core_zoom_is_not_collected_as_a_training_spectrum():
    # The zoom is still solved, but a non-core branch yields no training spectrum.
    cfg = ScoutConfig()
    spectra: list = []
    run_two_stage([GEOM], [1.33], _make_solver(1.5, core_frac=0.05), cfg,
                  collect_spectra=spectra)
    assert spectra == []


def test_family_cl_gate_ignores_non_core_peaks():
    # A bright non-core peak must not set the family-CL max (which would then
    # wrongly gate out genuine but dimmer core resonances). Here n_a=1.33 is a
    # real core resonance and n_a=1.36 is a brighter non-core feature: 1.33 must
    # stay resolved, 1.36 must be NON_CORE -- not the other way round.
    def solve(jobs):
        rows = []
        for job in jobs:
            gg = job["geometry_group"]
            na = round(float(job["params"]["na"]), 2)
            lams = np.array([float(s.split("[")[0]) for s in job["params"]["l"]])
            if na == 1.33:
                res, strength, cf = 1.45, 40000.0, 0.9        # core
            else:
                res, strength, cf = 1.55, 200000.0, 0.02      # brighter, non-core
            cl = 1000 + strength * np.exp(-((lams - res) ** 2) / (2 * 0.06 ** 2))
            imag = cl / (8.686 * (2 * np.pi / (lams * 1e-6)))
            neff = np.linspace(1.45, 1.42, len(lams))
            for i, lam in enumerate(lams):
                rows.append(dict(geometry_group=gg, na=float(na), sweep_value=lam,
                                 mode_index=0, neff_real=neff[i],
                                 neff_imag=imag[i], core_frac=cf))
        return pd.DataFrame(rows)

    res = run_two_stage([GEOM], [1.33, 1.36], solve, ScoutConfig())
    by_na = {round(r.na, 2): r for r in res}
    assert by_na[1.33].status == "resolved"
    assert by_na[1.36].status == NON_CORE


def test_results_frame_roundtrip():
    cfg = ScoutConfig()
    res = run_two_stage([GEOM], [1.33, 1.36], _make_solver(1.5), cfg)
    df = results_frame(res)
    assert len(df) == 2
    assert set(["geometry_group", "na", "status", "resonance_lam"]).issubset(df.columns)
