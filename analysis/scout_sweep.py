"""Two-stage adaptive wavelength sweep (Step-1, task #3).

``docs/lambda-window-scope.md`` concluded that a single fixed [1.2, 1.8] um
window at a 40 nm step cannot both contain and resolve the SPR resonance across
geometries: the resonance spans ~1.28 -> >=1.8 um *between* geometries, and the
peaks are broad enough that argmax at 40 nm jitters more than the true n_a
red-shift. The fix is a per-(geometry, n_a) **adaptive sweep**:

  Stage 1 -- SCOUT: a coarse, wide sweep to locate the resonance. If the located
             peak sits at a window edge, shift the window toward that edge and
             re-scout (bounded retries). If no prominent peak appears, flag the
             (geometry, n_a) as non-sensing in this band.
  Stage 2 -- ZOOM: a fine sweep centred on the scout resonance, resolving the
             peak wavelength to sub-step precision for a trustworthy sensitivity.

This module is the sweep *generator* and the scout/zoom *planner*. It reuses the
existing Tier-1 model manifest (``model.tier1``) -- the model-level manifest is
unchanged; what the scout varies is the per-job sweep spec (the lambda list plus
geometry/n_a). Resonance location reuses the core-mode tracker's robust picker
(``analysis.mode_tracker``).

The engine itself (``simserver``) is injected as a ``solve_fn`` callback so the
scout->retry->zoom loop is fully unit-testable without COMSOL; the thin live
runner lives in ``pipelines/scout_datagen.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import pandas as pd

from analysis.mode_tracker import (
    BranchSeed,
    TrackerConfig,
    branch_seed_from_track,
    track_dataset,
)
from model import tier1

# Hard bounds from the model contract -- the COMSOL model is only valid for l in
# this range, so every scout/zoom window is clamped to it.
_L_MIN = float(tier1.PARAMETERS["l"]["min"])
_L_MAX = float(tier1.PARAMETERS["l"]["max"])
_L_UNIT = tier1.PARAMETERS["l"]["unit"]


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ScoutConfig:
    # Stage 1 -- scout (coarse, wide).
    scout_lam_min: float = 1.10
    scout_lam_max: float = 2.20       # clamped to the contract's _L_MAX
    n_scout: int = 12
    # On an edge hit, shift the whole scout window this far toward that edge.
    shift: float = 0.30
    max_retries: int = 2

    # Circuit breaker: abort the whole sweep after this many *consecutive* empty
    # batches (engine returned no eigenmodes). One genuinely-degenerate geometry
    # emits at most ~2 per n_a (scout + zoom), so a run of empties this long means
    # the engine itself has died (lost JVM / OOM-killed server / dropped license),
    # not that the geometries are bad -- keep marching and the sweep would record
    # hundreds of bogus NO_DATA "completions". Reset to 0 on any non-empty batch.
    max_consecutive_empty: int = 10

    # Stage 2 -- zoom (fine, focused).
    zoom_half_width: float = 0.15
    n_zoom: int = 19

    # Contract clamp (overridable for tests / other models).
    contract_min: float = _L_MIN
    contract_max: float = _L_MAX
    lam_unit: str = _L_UNIT

    # Resonance location on scout/zoom data.
    tracker: TrackerConfig = field(default_factory=TrackerConfig)

    def __post_init__(self):
        if not (self.contract_min < self.contract_max):
            raise ValueError("contract_min must be < contract_max")
        if self.n_scout < 3 or self.n_zoom < 3:
            raise ValueError("need >= 3 points per sweep to locate a peak")
        if self.shift <= 0 or self.zoom_half_width <= 0:
            raise ValueError("shift and zoom_half_width must be positive")


class Action(str, Enum):
    ACCEPT = "accept"          # prominent interior peak -> proceed to zoom
    RETRY = "retry"            # peak at an edge -> shift window and re-scout
    OUT_OF_RANGE = "out_of_range"   # edge but no room left in the contract
    NON_SENSING = "non_sensing"     # no prominent peak in the window


# A resolved resonance can still be rejected after the fact by the cross-n_a
# validity gate (see run_two_stage): a peak that has collapsed relative to its
# n_a family is re-labelled with this status, not a plan Action.
WEAK_RESONANCE = "weak_resonance"

# A prominent peak was located and zoomed, but the tracked branch is NOT a core
# mode (see the core-ness gate in run_two_stage): the zoom anchored off any core
# mode (low seed core_frac) or the branch jumped (high continuity residual), so
# the "peak" is a cladding/radiation feature, not a sensing resonance. These peaks
# are the brightest in a family, so the magnitude-based family-CL gate below would
# let them through -- the core-ness gate catches them instead, at accept time.
NON_CORE = "non_core"

# The engine returned no eigenmodes at all for a batch (an empty flattened
# dataset) -- e.g. a degenerate geometry the solver finds nothing in range for, or
# a failed solve. The (geom, na) is recorded with this status and the sweep moves
# on, rather than crashing the whole shard on an empty read (see run_two_stage).
NO_DATA = "no_data"


class EngineDeadError(RuntimeError):
    """Raised by the circuit breaker when too many consecutive batches come back
    empty -- the solve engine has almost certainly died (lost JVM, OOM-killed
    server, dropped license), so the sweep aborts instead of recording a flood of
    bogus NO_DATA "completions" that would falsely mark geometries as done. The
    in-flight geometry is *not* checkpointed, so a resumed run re-attempts it."""


# --------------------------------------------------------------------------- #
# Grids and job specs
# --------------------------------------------------------------------------- #
def _clamp_window(lo: float, hi: float, cfg: ScoutConfig) -> tuple[float, float]:
    """Clamp a [lo, hi] window to the contract, preserving its width where it
    can and never collapsing below a 3-point span."""
    lo = max(lo, cfg.contract_min)
    hi = min(hi, cfg.contract_max)
    if hi <= lo:
        raise ValueError(
            f"window [{lo}, {hi}] is empty after clamping to the contract "
            f"[{cfg.contract_min}, {cfg.contract_max}]"
        )
    return float(lo), float(hi)


def _grid(lo: float, hi: float, n: int, decimals: int = 4) -> np.ndarray:
    return np.round(np.linspace(lo, hi, n), decimals)


def _fmt(lams: np.ndarray, unit: str) -> list[str]:
    """COMSOL-style value-with-unit strings, matching the pilot's job format."""
    return [f"{x:g}[{unit}]" for x in lams]


def scout_window(cfg: ScoutConfig, lo: float = None, hi: float = None) -> tuple[float, float]:
    """The clamped scout window; defaults to the config's wide range."""
    lo = cfg.scout_lam_min if lo is None else lo
    hi = cfg.scout_lam_max if hi is None else hi
    return _clamp_window(lo, hi, cfg)


def scout_grid(cfg: ScoutConfig, window: tuple[float, float] = None) -> np.ndarray:
    lo, hi = window if window is not None else scout_window(cfg)
    return _grid(lo, hi, cfg.n_scout)


def zoom_window(center: float, cfg: ScoutConfig) -> tuple[float, float]:
    return _clamp_window(center - cfg.zoom_half_width, center + cfg.zoom_half_width, cfg)


def zoom_grid(center: float, cfg: ScoutConfig) -> np.ndarray:
    lo, hi = zoom_window(center, cfg)
    return _grid(lo, hi, cfg.n_zoom)


def sweep_job(geometry: dict, na, lam_grid: np.ndarray, cfg: ScoutConfig) -> dict:
    """One simserver job: a lambda-sweep at fixed (geometry, n_a).

    ``geometry`` = ``{"geometry_group": str, "p": float[um], "dr": float,
    "tau": float[nm]}`` (the pilot's geometry axes). The lambda list is the
    in-COMSOL sweep; na/p/dr/tau are single values -- exactly the pilot's shape.
    """
    return {
        "geometry_group": geometry["geometry_group"],
        "params": {
            "l": _fmt(np.asarray(lam_grid, float), cfg.lam_unit),
            "na": f"{float(na):g}",
            "p": f"{float(geometry['p']):g}[um]",
            "dr": f"{float(geometry['dr']):g}",
            "tau": f"{float(geometry['tau']):g}[nm]",
        },
    }


def scout_jobs(geometries, na_values, cfg: ScoutConfig,
               window: tuple[float, float] = None) -> list[dict]:
    """Scout-stage jobs: one coarse lambda sweep per (geometry, n_a)."""
    grid = scout_grid(cfg, window)
    return [sweep_job(g, na, grid, cfg) for g in geometries for na in na_values]


# --------------------------------------------------------------------------- #
# Resonance location (reuses the tracker's robust picker)
# --------------------------------------------------------------------------- #
@dataclass
class Located:
    geometry_group: str
    na: float
    resonance_lam: float
    found: bool
    at_edge: bool
    edge: str           # "low" | "high" | "" -- which edge the peak sits on
    cl_db_per_m: float
    n_peaks: int
    # Core-ness of the tracked branch (fix #1: propagate so each row is filterable).
    core_frac: float = 0.0          # tracked core fraction at the resonance peak
    seed_core_frac: float = 0.0     # core fraction at the track's anchor (seed)
    max_residual: float = 0.0       # max n_eff-continuity residual over the track


def _located_from_track(geom, na, tr, cfg: ScoutConfig) -> Located:
    """Build a ``Located`` from a finished track (its dominant resonance)."""
    res = tr.resonance(cfg.tracker)
    edge = "low" if res.pos == 0 else ("high" if res.pos == tr.n_points - 1 else "")
    return Located(
        geometry_group=geom, na=float(na), resonance_lam=res.lam,
        found=res.found, at_edge=res.at_edge, edge=edge,
        cl_db_per_m=res.cl_db_per_m, n_peaks=res.n_peaks,
        core_frac=res.core_frac, seed_core_frac=tr.seed_core_frac,
        max_residual=tr.max_residual,
    )


def track_and_locate(results_df: pd.DataFrame, cfg: ScoutConfig,
                     seed: BranchSeed = None) -> dict[tuple, tuple]:
    """Track each spectrum and return ``{(geom, na): (Located, SpectrumTrack)}``.

    ``seed`` continues a prior branch into this sweep (used for the zoom); it is
    meant for a single-spectrum frame -- see ``track_dataset``.

    An empty ``results_df`` (the engine returned no eigenmodes for the batch)
    yields an empty mapping, so the caller records the (geom, na) as NO_DATA
    rather than crashing on a column-less summary.
    """
    if results_df is None or len(results_df) == 0:
        return {}
    _, tracks, _, _ = track_dataset(results_df, cfg.tracker, seed=seed)
    return {(geom, float(na)): (_located_from_track(geom, na, tr, cfg), tr)
            for (geom, na), tr in tracks.items()}


def locate_resonances(results_df: pd.DataFrame, cfg: ScoutConfig,
                      seed: BranchSeed = None) -> dict[tuple, Located]:
    """Run the tracker over sweep results and return the resonance per spectrum."""
    return {k: loc for k, (loc, _tr) in
            track_and_locate(results_df, cfg, seed=seed).items()}


# --------------------------------------------------------------------------- #
# Scout planning (edge-retry logic) -- pure, no engine
# --------------------------------------------------------------------------- #
@dataclass
class Plan:
    action: Action
    center: float = None                 # peak wavelength (ACCEPT)
    next_window: tuple[float, float] = None  # (RETRY)
    reason: str = ""


def plan_next(loc: Located, window: tuple[float, float], cfg: ScoutConfig,
              retries_done: int) -> Plan:
    """Decide what to do after a scout sweep for one (geometry, n_a).

    * prominent interior peak -> ACCEPT (zoom here).
    * peak at an edge -> the resonance is at/over that edge; shift the window that
      way and re-scout, unless retries are exhausted or the contract leaves no
      room -> OUT_OF_RANGE.
    * no prominent peak -> NON_SENSING (re-scouting the same window won't help).
    """
    if loc.found and not loc.at_edge:
        return Plan(Action.ACCEPT, center=loc.resonance_lam, reason="interior peak")

    if loc.at_edge:
        lo, hi = window
        if retries_done >= cfg.max_retries:
            return Plan(Action.OUT_OF_RANGE, reason="edge peak, retries exhausted")
        direction = -1.0 if loc.edge == "low" else 1.0
        new_lo, new_hi = lo + direction * cfg.shift, hi + direction * cfg.shift
        # No room left against the contract in that direction?
        if (loc.edge == "high" and hi >= cfg.contract_max) or \
           (loc.edge == "low" and lo <= cfg.contract_min):
            return Plan(Action.OUT_OF_RANGE,
                        reason=f"resonance past the contract {loc.edge} bound")
        try:
            nxt = _clamp_window(new_lo, new_hi, cfg)
        except ValueError:
            return Plan(Action.OUT_OF_RANGE, reason="shifted window empty after clamp")
        return Plan(Action.RETRY, next_window=nxt, reason=f"shift {loc.edge}")

    return Plan(Action.NON_SENSING, reason="no prominent peak")


# --------------------------------------------------------------------------- #
# Two-stage orchestration (engine injected as solve_fn)
# --------------------------------------------------------------------------- #
@dataclass
class ScoutResult:
    geometry_group: str
    na: float
    status: str                  # "resolved" | Action.OUT_OF_RANGE | Action.NON_SENSING
    resonance_lam: float = None  # from the zoom when resolved
    cl_db_per_m: float = None
    scout_lam: float = None      # the scout's located wavelength (pre-zoom)
    attempts: int = 0
    zoom_window: tuple = None
    n_peaks: int = 0
    reason: str = ""
    # Core-ness QC (fix #1): the tracked resonance's core fraction, the anchor's
    # core fraction, the branch-continuity residual, and the accept gate's verdict.
    resonance_core_frac: float = None
    seed_core_frac: float = None
    max_residual: float = None
    is_core_trustworthy: bool = None


def run_two_stage(geometries, na_values, solve_fn, cfg: ScoutConfig = None,
                  collect_spectra: list = None, done_geoms=None,
                  on_geom_done=None) -> list[ScoutResult]:
    """Drive the adaptive sweep for every (geometry, n_a).

    ``solve_fn(jobs) -> DataFrame`` runs the engine on a list of sweep jobs (as
    produced by ``scout_jobs`` / ``sweep_job``) and returns a tracker-compatible
    flattened DataFrame (columns: geometry_group, na, sweep_value, mode_index,
    neff_real, neff_imag, core_frac). In production it wraps ``simserver``; in
    tests it is a synthetic solver. One (geometry, n_a) is solved at a time so
    the edge-retry can re-aim the next scout.

    ``collect_spectra``: if a list is passed, each *zoom* sweep DataFrame (the dense
    uniform grid over the located window -- the surrogate's training spectrum, one
    per core-trustworthy resolved (geometry, n_a)) is appended to it. A zoom whose
    tracked branch fails the core-ness gate (status ``non_core``) is solved but not
    collected -- it is a cladding/radiation feature, not a training spectrum. The
    coarse scout grids are *not* collected (they exist only to locate the
    resonance), so the collected spectra are uniform -- training-label option A in
    docs/scale-up-scope.md.

    Resumability (a geometry is the checkpoint unit, because cross-n_a seeding and the
    family-CL gate span a geometry's whole n_a family):
    - ``done_geoms``: a set of ``geometry_group`` names to skip entirely (already
      checkpointed by a previous, interrupted run).
    - ``on_geom_done(geometry_group, geom_results, geom_spectra)``: called once per
      geometry, *after* its family-CL gate, with that geometry's ScoutResults and its
      list of zoom-spectrum DataFrames -- persist a per-geometry checkpoint here so an
      interrupted run resumes without redoing finished geometries.
    """
    cfg = cfg or ScoutConfig()
    done_geoms = done_geoms or set()
    out: list[ScoutResult] = []
    # Circuit breaker state: consecutive empty batches across the whole run. A
    # live engine resets this on every non-empty batch; only a dead engine can
    # drive it past the threshold (see EngineDeadError / cfg.max_consecutive_empty).
    consecutive_empty = 0

    # Ascending n_a: seed from low to high n_a, the physical red-shift direction,
    # so the anchor (chosen off-resonance for the lower n_a) stays off-resonance
    # for the next, where the branch is least ambiguous.
    na_sorted = sorted(float(na) for na in na_values)

    for g in geometries:
        if g["geometry_group"] in done_geoms:
            continue                       # already checkpointed by an earlier run
        # The branch carried across this geometry's n_a family: each n_a's scout
        # continues the previous n_a's branch, so the whole family stays on one
        # physical mode through the anti-crossing (fixes cross-n_a hybrid hops).
        # Updated only from a cleanly-tracked scout, so a corrupted spectrum
        # (high continuity residual) cannot poison the rest of the family.
        na_seed = None
        geom_results: list[ScoutResult] = []
        geom_spectra: list = []            # this geometry's zoom (uniform) spectra
        for na in na_sorted:
            window = scout_window(cfg)
            attempts = 0
            plan = None
            scout_track = None
            no_data = False
            while True:
                df = solve_fn([sweep_job(g, na, scout_grid(cfg, window), cfg)])
                attempts += 1
                tl = track_and_locate(df, cfg, seed=na_seed)
                if (g["geometry_group"], na) not in tl:
                    consecutive_empty += 1
                    if consecutive_empty >= cfg.max_consecutive_empty:
                        raise EngineDeadError(
                            "%d consecutive empty batches (last: %s n_a=%g scout) "
                            "-- engine is dead, aborting before recording bogus "
                            "NO_DATA completions"
                            % (consecutive_empty, g["geometry_group"], na))
                    no_data = True   # engine returned no eigenmodes for this batch
                    break
                consecutive_empty = 0   # a non-empty batch -> the engine is alive
                loc, scout_track = tl[(g["geometry_group"], na)]
                plan = plan_next(loc, window, cfg, retries_done=attempts - 1)
                if plan.action is Action.RETRY:
                    window = plan.next_window
                    continue
                break

            if no_data:
                geom_results.append(ScoutResult(
                    geometry_group=g["geometry_group"], na=na, status=NO_DATA,
                    attempts=attempts, is_core_trustworthy=False,
                    reason="engine returned no eigenmodes for the scout batch"))
                continue   # next n_a; a no-data scout cannot seed the branch

            if plan.action is Action.ACCEPT:
                zw = zoom_window(plan.center, cfg)
                zdf = solve_fn([sweep_job(g, na, zoom_grid(plan.center, cfg), cfg)])
                # Seed the zoom from the scout branch so it continues the same
                # n_eff branch instead of re-anchoring inside the anti-crossing.
                seed = branch_seed_from_track(scout_track)
                zl = locate_resonances(zdf, cfg, seed=seed)
                if (g["geometry_group"], na) not in zl:
                    consecutive_empty += 1
                    if consecutive_empty >= cfg.max_consecutive_empty:
                        raise EngineDeadError(
                            "%d consecutive empty batches (last: %s n_a=%g zoom) "
                            "-- engine is dead, aborting before recording bogus "
                            "NO_DATA completions"
                            % (consecutive_empty, g["geometry_group"], na))
                    geom_results.append(ScoutResult(
                        geometry_group=g["geometry_group"], na=na, status=NO_DATA,
                        scout_lam=plan.center, attempts=attempts,
                        is_core_trustworthy=False,
                        reason="engine returned no eigenmodes for the zoom batch"))
                    if scout_track is not None and \
                            scout_track.max_residual <= cfg.tracker.residual_warn:
                        na_seed = branch_seed_from_track(scout_track)
                    continue   # next n_a
                consecutive_empty = 0   # a non-empty zoom batch -> engine is alive
                zloc = zl[(g["geometry_group"], na)]
                # Core-ness gate (fix #2): a zoomed peak is a trustworthy sensing
                # resonance only if the zoom anchored on a genuine core mode (seed
                # core_frac at/above the tracker's floor) AND stayed on one branch
                # (low continuity residual). Otherwise it is a cladding/radiation
                # feature -- which, being the brightest, would otherwise *survive*
                # the magnitude-based family-CL gate rather than be caught by it.
                trustworthy = (
                    zloc.seed_core_frac >= cfg.tracker.seed_min_core_frac
                    and zloc.max_residual <= cfg.tracker.residual_warn
                )
                if trustworthy:
                    # Only a core-mode zoom is kept as a training spectrum.
                    geom_spectra.append(zdf)
                    if collect_spectra is not None:
                        collect_spectra.append(zdf)
                    status, reason = "resolved", "scout->zoom ok"
                else:
                    status = NON_CORE
                    reason = ("zoom branch not a core mode "
                              "(seed_core_frac=%.3f<%.2f or residual=%.1e>%.1e): "
                              "cladding/radiation feature, not a sensing resonance"
                              % (zloc.seed_core_frac, cfg.tracker.seed_min_core_frac,
                                 zloc.max_residual, cfg.tracker.residual_warn))
                geom_results.append(ScoutResult(
                    geometry_group=g["geometry_group"], na=na, status=status,
                    resonance_lam=zloc.resonance_lam, cl_db_per_m=zloc.cl_db_per_m,
                    scout_lam=plan.center, attempts=attempts, zoom_window=zw,
                    n_peaks=zloc.n_peaks, reason=reason,
                    resonance_core_frac=zloc.core_frac,
                    seed_core_frac=zloc.seed_core_frac,
                    max_residual=zloc.max_residual, is_core_trustworthy=trustworthy,
                ))
            else:
                geom_results.append(ScoutResult(
                    geometry_group=g["geometry_group"], na=na,
                    status=plan.action.value, scout_lam=loc.resonance_lam,
                    attempts=attempts, reason=plan.reason,
                    resonance_core_frac=loc.core_frac,
                    seed_core_frac=loc.seed_core_frac,
                    max_residual=loc.max_residual, is_core_trustworthy=False,
                ))

            # Carry this n_a's branch to the next, but only if it tracked cleanly
            # (low continuity residual) -- a corrupted spectrum must not seed the
            # rest of the family. Status is irrelevant: an out-of-range resonance
            # still rode a valid off-resonance branch worth continuing.
            if scout_track is not None and \
                    scout_track.max_residual <= cfg.tracker.residual_warn:
                na_seed = branch_seed_from_track(scout_track)

        # Cross-n_a validity gate: re-label a resolved resonance that has
        # collapsed relative to this geometry's brightest n_a (resonance out of
        # band), now that the whole family is known.
        _apply_family_cl_gate(geom_results, cfg)
        if on_geom_done is not None:       # durable per-geometry checkpoint
            on_geom_done(g["geometry_group"], geom_results, geom_spectra)
        out.extend(geom_results)
    return out


def _apply_family_cl_gate(results: list[ScoutResult], cfg: ScoutConfig) -> None:
    """Re-label resolved results whose peak CL has collapsed to a tiny fraction of
    the geometry's brightest resonance -- the SPR peak has left the band and the
    weak feature the picker returned is not a usable sensing resonance. Mutates
    ``results`` in place; keeps the located wavelength/CL for the record."""
    cls = [r.cl_db_per_m for r in results
           if r.status == "resolved" and r.cl_db_per_m is not None]
    if not cls:
        return
    fam_max = max(cls)
    frac = cfg.tracker.resonance_min_family_cl_frac
    if fam_max <= 0 or frac <= 0:
        return
    thr = frac * fam_max
    for r in results:
        if r.status == "resolved" and r.cl_db_per_m is not None and r.cl_db_per_m < thr:
            r.status = WEAK_RESONANCE
            r.reason = (f"peak CL {r.cl_db_per_m:.0f} < {frac:.0%} of family max "
                        f"{fam_max:.0f} dB/m (resonance out of band)")


def results_frame(results: list[ScoutResult]) -> pd.DataFrame:
    return pd.DataFrame([r.__dict__ for r in results])
