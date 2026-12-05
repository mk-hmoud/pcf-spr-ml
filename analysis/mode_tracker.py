"""Offline core-mode tracker (Step-1 data-quality fix, CLAUDE.md "open tasks").

The COMSOL mode analysis returns *all* eigenmodes per sweep point (the dataset
stores ``mode_index`` 0..N for every (geometry, n_a, lambda); see
``docs/dataset-design.md`` 9.2.1). The server's live strategy
``nearest_neff_to_target`` (``simserver.mode_selection``) picks one mode *per
point* with no memory across the wavelength sweep, so at the SPR anti-crossing
-- where the core mode and the surface-plasmon (SPP) mode converge in n_eff and
their power hybridises -- it jumps to the wrong branch. A naive "max core_frac
per lambda" offline rule is just as fragile: right at resonance the core power
splits between the two hybrid modes, so argmax(core_frac) jitters between
eigen-indices from one lambda to the next. Both produce a noisy confinement-loss
spectrum and, downstream, spurious *negative* sensitivity (resonance that
appears to blue-shift as the analyte index rises).

The fix this module implements is **n_eff-continuity tracking**, purely offline
on the stored all-modes data (never re-simulate -- that is the whole point of
storing every mode). The fundamental core mode traces a smooth, slowly varying
n_eff(lambda) branch even though its *eigen-index* hops around as other modes
cross it in the solver's n_eff ordering. We anchor on the unambiguous core mode
(globally highest core_frac in the spectrum) and walk outward in both
directions, at each step choosing the eigenmode whose n_eff is closest to a
short extrapolation of the branch we are already on, with core_frac used only as
a tie-breaker. This follows one physical branch through the index reshuffling.

The module is engine-agnostic: it consumes the flattened dataset
(``data/pilot/pilot_dataset.csv`` and its successors) and emits the same rows
plus a corrected ``is_core`` flag, a per-step continuity residual, and a
per-spectrum / per-geometry QC summary (resonance wavelength, whether it sits at
the swept-window edge, and the monotonicity of the n_a -> resonance red-shift).

Confinement loss is *derived here, never stored as a label* (dataset-design 4,
Shagor's lesson). The two loss conventions in CLAUDE.md are provided and are
asserted equal in the tests:
    CL [dB/m]  = 8.686 * (2*pi/lambda) * Im(n_eff)          (lambda in metres)
    CL [dB/cm] = 40*pi/(ln(10)*lambda) * Im(n_eff) * 1e4    (lambda in microns)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

LN10 = np.log(10.0)


# --------------------------------------------------------------------------- #
# Confinement loss (derived, never a stored label)
# --------------------------------------------------------------------------- #
def confinement_loss_db_per_m(neff_imag, lambda_um):
    """Confinement loss in dB/m. ``lambda_um`` is the wavelength in microns."""
    neff_imag = np.asarray(neff_imag, dtype=float)
    lam_m = np.asarray(lambda_um, dtype=float) * 1e-6
    return 8.686 * (2.0 * np.pi / lam_m) * neff_imag


def confinement_loss_db_per_cm(neff_imag, lambda_um):
    """Confinement loss in dB/cm, in the form used by Yasli 2021.

    Numerically identical to ``confinement_loss_db_per_m(...) / 100`` -- the
    tests assert this to tie the two conventions together.
    """
    neff_imag = np.asarray(neff_imag, dtype=float)
    lam_um = np.asarray(lambda_um, dtype=float)
    return 40.0 * np.pi / (LN10 * lam_um) * neff_imag * 1e4


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TrackerConfig:
    """Column names and tuning knobs for the tracker.

    Defaults match the pilot dataset schema. The tuning knobs are deliberately
    conservative -- n_eff distance dominates and core_frac only breaks ties -- so
    the tracker follows the smooth adiabatic/core branch through the anti-crossing
    rather than hopping to whichever eigenmode happens to carry the most core
    power at a single lambda.
    """

    lam_col: str = "sweep_value"          # wavelength (microns)
    mode_col: str = "mode_index"
    neff_real_col: str = "neff_real"
    neff_imag_col: str = "neff_imag"
    core_frac_col: str = "core_frac"
    group_cols: tuple[str, ...] = ("geometry_group", "na")  # one spectrum per combo

    # Seeding: the anchor must be a convincing core mode or the whole spectrum
    # is flagged (resonance may have swallowed the core, or the geometry does
    # not guide a core mode in this window).
    seed_min_core_frac: float = 0.30

    # Step cost = |neff_real - predicted| + core_frac_penalty * (max_cf - cf).
    # core_frac_penalty is expressed in n_eff units: the default means a mode
    # with zero core power is penalised as if it were 0.004 further away in
    # n_eff than the most-core-like mode at that lambda. Small on purpose.
    core_frac_penalty: float = 0.004

    # Extrapolation order for the predicted next n_eff: 0 hold, 1 linear, 2 quad.
    extrapolate_order: int = 2

    # A chosen |neff - predicted| above this flags a possible branch jump.
    residual_warn: float = 3e-3

    # --- resonance picker (find_resonance) ---------------------------------- #
    # A candidate loss peak must rise at least this fraction of the spectrum's
    # (max - min) CL above its *deepest* adjacent valley (the best of its two
    # sides) to count as a resonance. Measuring against the deeper side, not the
    # higher one, is deliberate: an SPR resonance is asymmetric -- it climbs
    # steeply from near-zero on the blue side but leaves a high, slowly decaying
    # red-tail, so a window that stops on that tail would otherwise under-rate a
    # perfectly genuine peak (scipy's symmetric prominence sees only the small
    # rise above the red plateau). Kills low, flat ripples; does NOT kill a tall
    # single-point spike (that is the width/shoulder gates' job).
    resonance_min_prominence_frac: float = 0.25
    # Minimum peak width in samples (at half-prominence). A soft floor: at this
    # coarse step a 1-sample feature measures ~1.0 whether real or a spike, so
    # the shoulder gate below is the real spike rejector; this only drops
    # pathological sub-sample peaks.
    resonance_min_width_pts: float = 0.5
    # Shoulder gate -- the real single-point-spike rejector. The higher of a
    # peak's two immediate neighbours must itself rise at least this fraction of
    # the peak's prominence above the peak base. A lone spike has both neighbours
    # at baseline (ratio ~0); a real resonance has an elevated shoulder (>~0.2).
    resonance_min_shoulder_frac: float = 0.08
    # Exclude branch-jump points (track residual > residual_warn) from the peak
    # search, so a spurious high-loss value on a wrong branch cannot be picked.
    resonance_mask_branch_jumps: bool = True
    # Resonance-validity gate (cross-n_a). A resolved resonance whose peak CL is
    # below this fraction of the brightest resonance in its (geometry) n_a family
    # is treated as "out of band": the SPR peak has collapsed / left the swept
    # window and the weak feature the picker returned is not a usable sensing
    # resonance. Family-*relative*, not absolute, so it spares genuinely weak but
    # present resonances (whole low-CL geometries) while catching a peak that has
    # essentially vanished next to its siblings (e.g. 2.7k dB/m beside 148k).
    # Deliberately conservative -- it flags only clear collapses, not every
    # weakening; a real-but-anomalous (e.g. blue-shifted) peak stays, for review.
    resonance_min_family_cl_frac: float = 0.05


# --------------------------------------------------------------------------- #
# Per-spectrum result
# --------------------------------------------------------------------------- #
@dataclass
class SpectrumTrack:
    group_key: tuple
    row_index: np.ndarray        # index into the source DataFrame, one per lambda
    lam: np.ndarray
    mode_index: np.ndarray
    neff_real: np.ndarray
    neff_imag: np.ndarray
    core_frac: np.ndarray
    residual: np.ndarray         # |neff_real - predicted|, 0 at the anchor
    anchor_pos: int              # position in the sorted-lambda axis
    seed_core_frac: float
    seeded_ok: bool
    cfg: "TrackerConfig" = field(default_factory=lambda: TrackerConfig())
    cl_db_per_m: np.ndarray = field(default=None)

    def __post_init__(self):
        if self.cl_db_per_m is None:
            self.cl_db_per_m = confinement_loss_db_per_m(self.neff_imag, self.lam)

    @property
    def max_residual(self) -> float:
        if len(self.residual) == 0 or np.all(np.isnan(self.residual)):
            return 0.0
        return float(np.nanmax(self.residual))

    @property
    def n_points(self) -> int:
        return len(self.lam)

    def resonance(self, cfg: "TrackerConfig" = None) -> "ResonanceInfo":
        return find_resonance(self, cfg or self.cfg)


# --------------------------------------------------------------------------- #
# Branch seed (continue a prior track into a new, narrower sweep)
# --------------------------------------------------------------------------- #
@dataclass
class BranchSeed:
    """A hint that anchors a new track onto an already-known n_eff branch.

    Right at the SPR anti-crossing the core power splits across several hybrid
    eigenmodes, so the globally-most-core-like mode is not reliably the
    physically-continuous core branch -- a sweep whose whole grid sits inside the
    anti-crossing (e.g. a fine zoom centred on the resonance) can anchor on the
    wrong hybrid. A ``BranchSeed`` carries a prior (coarser, wider) track's
    n_eff(lambda) branch; the new track anchors at the sweep point nearest
    ``anchor_lam`` on the mode whose n_eff continues that branch, rather than on
    max core_frac. ``lam`` must be ascending (for interpolation)."""

    anchor_lam: float        # lambda of the prior track's clean (max core_frac) anchor
    lam: np.ndarray          # the prior branch's lambda grid (ascending)
    neff: np.ndarray         # the prior branch's Re(n_eff)


def branch_seed_from_track(tr: "SpectrumTrack") -> "BranchSeed":
    """Build a seed from a completed track: its branch and its clean anchor."""
    return BranchSeed(
        anchor_lam=float(tr.lam[tr.anchor_pos]),
        lam=np.asarray(tr.lam, dtype=float),
        neff=np.asarray(tr.neff_real, dtype=float),
    )


# --------------------------------------------------------------------------- #
# Prediction + single-step choice
# --------------------------------------------------------------------------- #
def _predict_neff(hist_lam: list[float], hist_neff: list[float], next_lam: float, order: int) -> float:
    """Extrapolate the branch's n_eff to ``next_lam`` from its history.

    Falls back to a lower order when there is too little history, down to simply
    holding the last value.
    """
    n = len(hist_neff)
    if n == 0:
        raise ValueError("cannot predict with empty history")
    if n == 1 or order <= 0:
        return hist_neff[-1]
    eff_order = min(order, n - 1)
    # Use only the most recent (eff_order + 1) points so a distant, pre-crossing
    # trend does not drag the prediction.
    k = eff_order + 1
    xs = np.asarray(hist_lam[-k:], dtype=float)
    ys = np.asarray(hist_neff[-k:], dtype=float)
    coeffs = np.polyfit(xs, ys, eff_order)
    return float(np.polyval(coeffs, next_lam))


def _choose(modes: pd.DataFrame, predicted: float, cfg: TrackerConfig) -> tuple[int, float]:
    """Pick the eigenmode row best continuing the branch. Returns (iloc, residual)."""
    neff = modes[cfg.neff_real_col].to_numpy(dtype=float)
    cf = modes[cfg.core_frac_col].to_numpy(dtype=float)
    dist = np.abs(neff - predicted)
    cost = dist + cfg.core_frac_penalty * (cf.max() - cf)
    i = int(np.argmin(cost))
    return i, float(dist[i])


# --------------------------------------------------------------------------- #
# Track one spectrum
# --------------------------------------------------------------------------- #
def track_spectrum(spec: pd.DataFrame, cfg: TrackerConfig = TrackerConfig(),
                   group_key: tuple = (), seed: "BranchSeed" = None) -> SpectrumTrack:
    """Track the fundamental core mode across one (geometry, n_a) spectrum.

    ``spec`` holds every eigenmode for one spectrum: rows keyed by
    (lambda, mode_index). Walks outward in both directions by n_eff continuity
    from an anchor. The anchor is normally the globally most-core-like point;
    when a ``seed`` is given (continuing a prior, wider track into this sweep) it
    is instead the sweep point nearest ``seed.anchor_lam``, on the mode whose
    n_eff continues the seeded branch -- which keeps a fine zoom that sits
    entirely inside the anti-crossing on the same branch the scout already found.
    """
    lams = np.sort(spec[cfg.lam_col].unique())
    if len(lams) == 0:
        raise ValueError(f"empty spectrum for group {group_key}")
    by_lam = {lam: spec[spec[cfg.lam_col] == lam] for lam in lams}

    if seed is not None:
        # Anchor where the seeded branch is cleanest (nearest its anchor lambda),
        # on the mode whose n_eff continues that branch here.
        anchor_pos = int(np.argmin(np.abs(lams - seed.anchor_lam)))
        anchor_modes = by_lam[lams[anchor_pos]]
        neff_target = float(np.interp(float(lams[anchor_pos]), seed.lam, seed.neff))
        neff_here = anchor_modes[cfg.neff_real_col].to_numpy(dtype=float)
        anchor_iloc = int(np.argmin(np.abs(neff_here - neff_target)))
    else:
        # Anchor = globally highest core_frac row.
        anchor_lam_val = spec.loc[spec[cfg.core_frac_col].idxmax(), cfg.lam_col]
        anchor_pos = int(np.searchsorted(lams, anchor_lam_val))
        anchor_modes = by_lam[lams[anchor_pos]]
        anchor_iloc = int(np.argmax(anchor_modes[cfg.core_frac_col].to_numpy()))
    seed_cf = float(anchor_modes[cfg.core_frac_col].to_numpy()[anchor_iloc])

    n = len(lams)
    chosen_row = [None] * n       # source-df index per lambda position
    chosen_mode = [None] * n
    chosen_neff_r = [None] * n
    chosen_neff_i = [None] * n
    chosen_cf = [None] * n
    residual = np.zeros(n)

    def record(pos: int, modes: pd.DataFrame, iloc: int, res: float):
        row = modes.iloc[iloc]
        chosen_row[pos] = row.name
        chosen_mode[pos] = int(row[cfg.mode_col])
        chosen_neff_r[pos] = float(row[cfg.neff_real_col])
        chosen_neff_i[pos] = float(row[cfg.neff_imag_col])
        chosen_cf[pos] = float(row[cfg.core_frac_col])
        residual[pos] = res

    # Anchor and the first step in each direction have no slope to extrapolate
    # from (prediction can only hold the last n_eff), so their residual is not a
    # branch-jump signal -> NaN, excluded from max_residual and the jump flag.
    residual[:] = np.nan
    record(anchor_pos, anchor_modes, anchor_iloc, np.nan)

    # Walk forward then backward from the anchor, each direction keeping its own
    # history so the extrapolation always trails the direction of travel.
    for direction in (+1, -1):
        hist_lam = [float(lams[anchor_pos])]
        hist_neff = [chosen_neff_r[anchor_pos]]
        pos = anchor_pos + direction
        while 0 <= pos < n:
            lam = float(lams[pos])
            pred = _predict_neff(hist_lam, hist_neff, lam, cfg.extrapolate_order)
            modes = by_lam[lams[pos]]
            iloc, res = _choose(modes, pred, cfg)
            # Cold-start step (only the anchor in history): prediction was a
            # hold, so its residual is not evidence of a jump.
            record(pos, modes, iloc, res if len(hist_neff) >= 2 else np.nan)
            hist_lam.append(lam)
            hist_neff.append(chosen_neff_r[pos])
            pos += direction

    return SpectrumTrack(
        group_key=group_key,
        row_index=np.array(chosen_row, dtype=object),
        lam=lams.astype(float),
        mode_index=np.array(chosen_mode, dtype=int),
        neff_real=np.array(chosen_neff_r, dtype=float),
        neff_imag=np.array(chosen_neff_i, dtype=float),
        core_frac=np.array(chosen_cf, dtype=float),
        residual=residual,
        anchor_pos=anchor_pos,
        seed_core_frac=seed_cf,
        seeded_ok=seed_cf >= cfg.seed_min_core_frac,
        cfg=cfg,
    )


# --------------------------------------------------------------------------- #
# Resonance extraction + sensitivity QC
# --------------------------------------------------------------------------- #
@dataclass
class ResonanceInfo:
    lam: float                  # wavelength of peak confinement loss (microns),
                                #   parabola-refined to sub-step when interior
    cl_db_per_m: float          # peak loss (refined)
    core_frac: float            # core fraction of the tracked mode at the peak sample
    at_edge: bool               # peak at the first/last swept lambda -> window too narrow
    pos: int                    # nearest sample index of the peak
    found: bool                 # a prominent, wide-enough peak was found (vs fallback)
    prominence: float           # prominence of the chosen peak [dB/m] (0 for fallback)
    width_pts: float            # width of the chosen peak in samples (0 for fallback)
    n_peaks: int                # number of qualifying peaks (>1 hints multi-resonance)


def _parabolic_vertex(x, y):
    """Vertex (x*, y*) of the parabola through three points. Returns (x1,y1) if
    the fit is degenerate or opens upward (not a maximum)."""
    (x0, x1, x2), (y0, y1, y2) = x, y
    denom = (x0 - x1) * (x0 - x2) * (x1 - x2)
    if denom == 0:
        return x1, y1
    a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom
    b = (x2 ** 2 * (y0 - y1) + x1 ** 2 * (y2 - y0) + x0 ** 2 * (y1 - y2)) / denom
    if a >= 0:                       # not a downward parabola -> no interior max
        return x1, y1
    xv = -b / (2 * a)
    if not (x0 <= xv <= x2):         # vertex outside the bracket -> distrust
        return x1, y1
    c = y1 - a * x1 ** 2 - b * x1
    return xv, a * xv ** 2 + b * xv + c


def find_resonance(track: SpectrumTrack, cfg: "TrackerConfig" = None) -> ResonanceInfo:
    """Robust resonance = the dominant confinement-loss peak on the tracked branch.

    Unlike bare argmax this (1) ignores branch-jump points, (2) requires the peak
    to be prominent and more than one sample wide (rejects lone numerical spikes),
    and (3) refines the peak wavelength to sub-step precision with a parabola. When
    no qualifying interior peak exists (loss rising monotonically to an edge, or a
    flat/weak spectrum) it falls back to argmax and reports found=False.
    """
    from scipy.signal import find_peaks, peak_prominences, peak_widths

    cfg = cfg or track.cfg
    cl = np.asarray(track.cl_db_per_m, dtype=float)
    lam = track.lam
    n = len(cl)

    # (1) Mask branch-jump points so they cannot be picked.
    search = cl.copy()
    if cfg.resonance_mask_branch_jumps:
        bad = np.nan_to_num(track.residual, nan=0.0) > cfg.residual_warn
        if bad.any():
            search[bad] = np.nanmin(cl[~bad]) if (~bad).any() else np.nanmin(cl)

    def _result(pos, found, prom=0.0, width=0.0, n_peaks=0):
        # Parabolic refinement for interior peaks only.
        if 0 < pos < n - 1:
            xv, yv = _parabolic_vertex(lam[pos - 1:pos + 2], search[pos - 1:pos + 2])
        else:
            xv, yv = float(lam[pos]), float(cl[pos])
        return ResonanceInfo(
            lam=float(xv), cl_db_per_m=float(max(yv, cl[pos])),
            core_frac=float(track.core_frac[pos]),
            at_edge=(pos == 0 or pos == n - 1),
            pos=int(pos), found=found,
            prominence=float(prom), width_pts=float(width), n_peaks=int(n_peaks),
        )

    if n < 3 or float(np.nanmax(search) - np.nanmin(search)) <= 0:
        return _result(int(np.argmax(search)), found=False)

    peaks, _ = find_peaks(search)
    if len(peaks) == 0:
        # Monotonic to an edge, or flat -> resonance at/over the window edge.
        return _result(int(np.argmax(search)), found=False)
    proms, lbases, rbases = peak_prominences(search, peaks)
    widths = peak_widths(search, peaks, rel_height=0.5)[0]

    # (2) Spike gates FIRST -- drop lone single-sample spikes before they can
    # inflate the prominence scale and crowd out the real (broad) resonance.
    # Width floor plus a shoulder test (the higher immediate neighbour must be
    # elevated, so an isolated spike with both neighbours at baseline is cut).
    nb = np.maximum(search[np.maximum(peaks - 1, 0)],
                    search[np.minimum(peaks + 1, n - 1)])
    shoulder = (nb - (search[peaks] - proms)) / np.where(proms > 0, proms, 1.0)
    keep = (widths >= cfg.resonance_min_width_pts) & \
           (shoulder >= cfg.resonance_min_shoulder_frac)
    peaks, widths, lbases, rbases = peaks[keep], widths[keep], lbases[keep], rbases[keep]
    if len(peaks) == 0:
        return _result(int(np.argmax(search)), found=False)

    # (3) Prominence gate on the LOCAL (deepest-adjacent-valley) prominence:
    # peak height above the *lower* of its two side-bases, not scipy's symmetric
    # prominence (peak above the *higher* base). An SPR resonance climbs steeply
    # from baseline on the blue side but trails a high red-tail; a window ending
    # on that tail gives the symmetric prominence only the small red-side rise
    # and wrongly rejects a huge, genuine peak. The one-sided rise captures the
    # real feature, and ranking by it still selects the dominant resonance. The
    # bar is scaled to the surviving peaks (not the spike-inflated raw max).
    local_prom = search[peaks] - np.minimum(search[lbases], search[rbases])
    ref_range = float(search[peaks].max() - np.nanmin(search))
    min_prom = cfg.resonance_min_prominence_frac * ref_range
    keep = local_prom >= min_prom
    peaks, widths, local_prom = peaks[keep], widths[keep], local_prom[keep]
    if len(peaks) == 0:
        return _result(int(np.argmax(search)), found=False)

    best = int(np.argmax(local_prom))          # dominant qualifying peak
    return _result(int(peaks[best]), found=True,
                   prom=local_prom[best], width=widths[best], n_peaks=len(peaks))


# --------------------------------------------------------------------------- #
# Whole-dataset driver
# --------------------------------------------------------------------------- #
def track_dataset(df: pd.DataFrame, cfg: TrackerConfig = TrackerConfig(),
                  seed: "BranchSeed" = None):
    """Track every spectrum in a flattened dataset.

    Returns ``(annotated_df, tracks, spectrum_summary, sensitivity_summary)``:

    * ``annotated_df`` -- a copy of ``df`` with ``is_core`` (bool) and
      ``track_residual`` (float, NaN off the tracked branch) columns added.
    * ``tracks`` -- ``{group_key: SpectrumTrack}``.
    * ``spectrum_summary`` -- one row per (geometry, n_a): seed quality,
      max continuity residual, resonance wavelength + loss + edge flag.
    * ``sensitivity_summary`` -- one row per geometry: the n_a -> resonance
      sequence, piecewise sensitivity (nm/RIU), and a monotonic-red-shift flag.
    """
    for col in (*cfg.group_cols, cfg.lam_col, cfg.mode_col,
                cfg.neff_real_col, cfg.neff_imag_col, cfg.core_frac_col):
        if col not in df.columns:
            raise KeyError(f"dataset is missing required column {col!r}")

    tracks: dict[tuple, SpectrumTrack] = {}
    is_core = pd.Series(False, index=df.index)
    track_residual = pd.Series(np.nan, index=df.index)
    spec_rows = []

    # A ``seed`` continues a prior branch and is meant for a single-spectrum
    # sweep (the zoom): it is applied to every group here, so only pass one when
    # ``df`` holds one spectrum.
    for key, spec in df.groupby(list(cfg.group_cols), sort=True):
        key = key if isinstance(key, tuple) else (key,)
        tr = track_spectrum(spec, cfg, group_key=key, seed=seed)
        tracks[key] = tr
        is_core.loc[tr.row_index] = True
        track_residual.loc[tr.row_index] = tr.residual
        res = tr.resonance()
        spec_rows.append({
            **{c: v for c, v in zip(cfg.group_cols, key)},
            "n_lambda": tr.n_points,
            "seed_core_frac": tr.seed_core_frac,
            "seeded_ok": tr.seeded_ok,
            "max_residual": tr.max_residual,
            "residual_flag": tr.max_residual > cfg.residual_warn,
            "resonance_lam": res.lam,
            "resonance_cl_db_per_m": res.cl_db_per_m,
            "resonance_core_frac": res.core_frac,
            "resonance_at_edge": res.at_edge,
            "resonance_found": res.found,
            "resonance_prominence": res.prominence,
            "resonance_width_pts": res.width_pts,
            "resonance_n_peaks": res.n_peaks,
        })

    annotated = df.copy()
    annotated["is_core"] = is_core
    annotated["track_residual"] = track_residual
    spectrum_summary = pd.DataFrame(spec_rows)

    sensitivity_summary = _sensitivity_summary(spectrum_summary, cfg)
    return annotated, tracks, spectrum_summary, sensitivity_summary


def _sensitivity_summary(spectrum_summary: pd.DataFrame, cfg: TrackerConfig) -> pd.DataFrame:
    """Per-geometry n_a -> resonance red-shift and its monotonicity (QC)."""
    if "geometry_group" not in cfg.group_cols or "na" not in cfg.group_cols:
        return pd.DataFrame()

    rows = []
    for geom, g in spectrum_summary.groupby("geometry_group", sort=True):
        g = g.sort_values("na")
        na = g["na"].to_numpy(dtype=float)
        lam = g["resonance_lam"].to_numpy(dtype=float)
        edge = g["resonance_at_edge"].to_numpy(dtype=bool)
        found = g["resonance_found"].to_numpy(dtype=bool) if "resonance_found" in g \
            else np.ones(len(na), dtype=bool)
        multi = bool((g["resonance_n_peaks"].to_numpy() > 1).any()) \
            if "resonance_n_peaks" in g else False
        # Resonance-validity gate: a peak that has collapsed to a tiny fraction of
        # the family's brightest resonance is "out of band" (the SPR peak has left
        # the window / decoupled) -- not a usable sensing point.
        cl = g["resonance_cl_db_per_m"].to_numpy(dtype=float) \
            if "resonance_cl_db_per_m" in g else np.full(len(na), np.nan)
        fam_max = np.nanmax(cl) if np.isfinite(cl).any() else 0.0
        out_of_band = (cl < cfg.resonance_min_family_cl_frac * fam_max) \
            if fam_max > 0 else np.zeros(len(na), dtype=bool)
        # Piecewise sensitivity in nm/RIU (lambda is microns -> nm = *1000).
        sens = np.diff(lam) * 1000.0 / np.diff(na) if len(na) > 1 else np.array([])
        any_negative = bool(np.any(sens < 0)) if sens.size else False
        rows.append({
            "geometry_group": geom,
            "na": list(np.round(na, 4)),
            "resonance_lam": list(np.round(lam, 4)),
            "resonance_at_edge": list(edge),
            "resonance_found": list(found),
            "resonance_out_of_band": list(out_of_band),
            "multi_peak": multi,
            "sensitivity_nm_per_riu": list(np.round(sens, 1)),
            "monotonic_redshift": not any_negative,
            # Trustworthy only if every n_a resonance was actually found (a
            # prominent, wide peak -- not a fallback), none collapsed out of band,
            # the red-shift is monotonic, and no endpoint sat at the swept-window
            # edge (edge => out of window).
            "sensitivity_trustworthy": (not any_negative) and (not edge.any())
                                       and bool(found.all())
                                       and (not bool(out_of_band.any())),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Diagnostic plot (optional; matplotlib is a dev dependency)
# --------------------------------------------------------------------------- #
def plot_geometry(df: pd.DataFrame, geometry_group: str, out_path: str,
                  cfg: TrackerConfig = TrackerConfig()):
    """Three-panel diagnostic for one geometry across its n_a values:
    all-mode n_eff with the tracked branch overlaid, the tracked confinement-loss
    spectra, and the tracked mode_index (to show the eigen-index hopping)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    geo = df[df["geometry_group"] == geometry_group]
    nas = sorted(geo["na"].unique())
    fig, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)
    colors = plt.cm.viridis(np.linspace(0, 0.85, len(nas)))

    for na, c in zip(nas, colors):
        spec = geo[geo["na"] == na]
        tr = track_spectrum(spec, cfg, group_key=(geometry_group, na))
        res = tr.resonance()
        axes[0].scatter(spec[cfg.lam_col], spec[cfg.neff_real_col],
                        s=6, color="0.8", zorder=1)
        axes[0].plot(tr.lam, tr.neff_real, "-o", ms=3, color=c, zorder=2,
                     label=f"n_a={na}")
        edge = " (edge!)" if res.at_edge else ""
        axes[1].plot(tr.lam, tr.cl_db_per_m, "-o", ms=3, color=c,
                     label=f"n_a={na}: res {res.lam:.2f}um{edge}")
        axes[1].axvline(res.lam, color=c, ls=":", alpha=0.5)
        axes[2].plot(tr.lam, tr.mode_index, "-o", ms=3, color=c, label=f"n_a={na}")

    axes[0].scatter([], [], s=6, color="0.8", label="all eigenmodes")
    axes[0].set_ylabel("Re(n_eff)")
    axes[0].set_title(f"{geometry_group}: core-mode tracking (n_eff continuity)")
    axes[0].legend(fontsize=8)
    axes[1].set_ylabel("confinement loss [dB/m]")
    axes[1].legend(fontsize=8)
    axes[2].set_ylabel("tracked mode_index")
    axes[2].set_xlabel("wavelength [um]")
    axes[2].set_title("eigen-index of the core mode hops; the branch stays smooth")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _main(argv=None):
    import argparse

    p = argparse.ArgumentParser(description="Offline core-mode tracker (n_eff continuity).")
    p.add_argument("--data", default="data/pilot/pilot_dataset.csv",
                   help="flattened all-modes dataset CSV")
    p.add_argument("--out", default=None,
                   help="write the annotated dataset (adds is_core, track_residual) here")
    p.add_argument("--summary", default=None,
                   help="write the per-spectrum QC summary CSV here")
    p.add_argument("--sensitivity", default=None,
                   help="write the per-geometry sensitivity QC CSV here")
    p.add_argument("--plot-dir", default=None,
                   help="write a per-geometry diagnostic PNG into this directory")
    args = p.parse_args(argv)

    df = pd.read_csv(args.data)
    annotated, tracks, spec_sum, sens_sum = track_dataset(df)

    print(f"tracked {len(tracks)} spectra from {args.data}  ({len(df)} rows)")
    bad_seed = spec_sum[~spec_sum.seeded_ok]
    jumps = spec_sum[spec_sum.residual_flag]
    edges = spec_sum[spec_sum.resonance_at_edge]
    print(f"  weak core seed (cf<{TrackerConfig().seed_min_core_frac}): {len(bad_seed)}")
    print(f"  continuity residual > {TrackerConfig().residual_warn}: {len(jumps)}")
    print(f"  resonance at window edge (widen lambda window, task #3): {len(edges)}")
    not_found = spec_sum[~spec_sum.resonance_found]
    multi = spec_sum[spec_sum.resonance_n_peaks > 1]
    print(f"  no prominent resonance found (weak/out-of-window): {len(not_found)}")
    print(f"  multi-peak spectra (possible 2nd resonance): {len(multi)}")
    if not sens_sum.empty:
        untrust = sens_sum[~sens_sum.sensitivity_trustworthy]
        print(f"  geometries with untrustworthy sensitivity "
              f"(non-monotonic, edge-pinned, or unfound): {len(untrust)}/{len(sens_sum)}")

    if args.out:
        annotated.to_csv(args.out, index=False)
        print(f"  wrote annotated dataset -> {args.out}")
    if args.summary:
        spec_sum.to_csv(args.summary, index=False)
        print(f"  wrote spectrum summary -> {args.summary}")
    if args.sensitivity and not sens_sum.empty:
        sens_sum.to_csv(args.sensitivity, index=False)
        print(f"  wrote sensitivity summary -> {args.sensitivity}")
    if args.plot_dir:
        import os
        os.makedirs(args.plot_dir, exist_ok=True)
        for geom in sorted(df["geometry_group"].unique()):
            out = os.path.join(args.plot_dir, f"{geom}.png")
            plot_geometry(df, geom, out)
        print(f"  wrote {df['geometry_group'].nunique()} diagnostic plots -> {args.plot_dir}")


if __name__ == "__main__":
    _main()
