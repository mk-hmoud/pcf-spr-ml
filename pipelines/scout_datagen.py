"""Live runner for the two-stage adaptive sweep (task #3).

Wires ``analysis.scout_sweep.run_two_stage`` to the real ``simserver`` engine by
supplying a ``solve_fn`` that enqueues one lambda-sweep job, runs the worker, and
returns the flattened results as a DataFrame. All sweep planning, edge-retry, and
resonance location live in ``analysis/scout_sweep.py`` (unit-tested without
COMSOL); this file is only the COMSOL plumbing.

Run it DETACHED (COMSOL/mph solves are slow; a plain ssh-backgrounded job hangs
the channel -- see CLAUDE.md), e.g.:

    export PATH=~/comsol64/multiphysics/bin:$PATH
    setsid bash -c "./.venv/bin/python pipelines/scout_datagen.py \
        --mph data/models/tier1_hex_solidcore.mph \
        --out data/scout > data/scout/run.out 2>&1" < /dev/null >/dev/null 2>&1 &
    # then poll data/scout/run.out

The geometry list defaults to the same 12 Sobol points as the pilot so the
adaptive sweep can be compared against the fixed-window pilot head-to-head.

RESUMABLE: results and spectra are checkpointed to ``scout_results.csv`` /
``spectra.csv`` one geometry at a time (a geometry is the atomic unit -- cross-n_a
seeding and the family-CL gate span its whole n_a family). Re-running with the same
``--out`` reads which geometries are already in ``scout_results.csv`` and skips them,
so an interrupted run (power loss, laptop sleep) continues where it left off; a crash
loses at most the one in-progress geometry. Safe for long unattended laptop runs.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time

import numpy as np
import pandas as pd

# A shard runs this as a bare script (python pipelines/scout_datagen.py), so only
# this file's dir is on sys.path -- installed packages (analysis/model/simserver)
# resolve, but sibling source packages (pipelines.*) do not. Put the repo root on
# the path so the stratified-sampling import below works under bare-script launch.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from analysis.scout_sweep import ScoutConfig, results_frame, run_two_stage
from model import tier1


def pilot_geometries(n_geom: int = 12, seed: int = 42) -> list[dict]:
    """The pilot's Sobol geometry points (p[um], dr, tau[nm]); dr capped <0.8 so
    holes stay inside r_clad=1.4*p (matches pipelines/pilot_datagen.py)."""
    from scipy.stats import qmc

    lo = np.array([1.8, 0.40, 30.0])
    hi = np.array([2.6, 0.75, 60.0])
    pts = qmc.scale(qmc.Sobol(d=3, scramble=True, seed=seed).random(n_geom), lo, hi)
    geoms = []
    for gi, (p, dr, tau) in enumerate(pts):
        p, dr, tau = round(float(p), 4), round(float(dr), 4), round(float(tau), 1)
        geoms.append({
            "geometry_group": "g%02d_p%.3f_dr%.3f_tau%.1f" % (gi, p, dr, tau),
            "p": p, "dr": dr, "tau": tau,
        })
    return geoms


# --------------------------------------------------------------------------- #
# Crash-atomic per-geometry checkpoints
#
# A geometry is checkpointed as two shard files under ``<out>/checkpoints/``:
#   <gg>.spectra.csv   (its uniform zoom spectra; absent if no n_a resolved)
#   <gg>.results.csv   (its ScoutResult summary rows)  <- the COMMIT MARKER
# Each shard is written to a ``.tmp`` sibling, fsync'd, then ``os.replace``'d into
# place -- an atomic rename, so a shard is never half-written, whatever moment power
# is cut. The results shard is written LAST, so a geometry counts as done iff its
# results shard exists, and by then its spectra shard is already fully on disk. A
# geometry interrupted mid-solve leaves no results shard -> it is redone, and its
# spectra shard (if any) is overwritten wholesale, never appended -> no duplicates.
# The monolithic scout_results.csv / spectra.csv are assembled from the shards (also
# atomically); the shards are the source of truth and survive any interruption.
# --------------------------------------------------------------------------- #
def checkpoint_dir(out: str) -> str:
    return os.path.join(out, "checkpoints")


def _atomic_write_csv(df: pd.DataFrame, path: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as fh:
        df.to_csv(fh, index=False)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)          # atomic on the same filesystem


def write_geom_checkpoint(out: str, gg: str, results_df: pd.DataFrame,
                          spectra_df: pd.DataFrame) -> None:
    """Persist one geometry's checkpoint atomically: spectra first, results last."""
    d = checkpoint_dir(out)
    os.makedirs(d, exist_ok=True)
    if spectra_df is not None and not spectra_df.empty:
        _atomic_write_csv(spectra_df, os.path.join(d, gg + ".spectra.csv"))
    _atomic_write_csv(results_df, os.path.join(d, gg + ".results.csv"))


def done_geoms_from_checkpoints(out: str) -> set:
    """Geometry_groups with a committed results shard (crash-safe resume set)."""
    import glob
    suf = ".results.csv"
    return {os.path.basename(f)[:-len(suf)]
            for f in glob.glob(os.path.join(checkpoint_dir(out), "*" + suf))}


def assemble_outputs(out: str, res_path: str, spec_path: str) -> tuple:
    """Concatenate all checkpoint shards into the monolithic CSVs (atomically).
    Returns (n_result_rows, n_spectra_rows)."""
    import glob
    d = checkpoint_dir(out)
    rfiles = sorted(glob.glob(os.path.join(d, "*.results.csv")))
    sfiles = sorted(glob.glob(os.path.join(d, "*.spectra.csv")))
    rframes = [pd.read_csv(f) for f in rfiles]
    sframes = [pd.read_csv(f) for f in sfiles]
    sframes = [s for s in sframes if not s.empty]
    rdf = pd.concat(rframes, ignore_index=True) if rframes else pd.DataFrame()
    _atomic_write_csv(rdf, res_path)
    sdf = pd.concat(sframes, ignore_index=True) if sframes else pd.DataFrame()
    _atomic_write_csv(sdf, spec_path)
    return len(rdf), len(sdf)


def make_simserver_solver(conn, model_key: str, outputs: dict, run_id: str = "run",
                          log=print):
    """Build a ``solve_fn(jobs) -> DataFrame`` backed by simserver.

    Each call enqueues the job(s) into a fresh batch, drains the worker, and
    returns that batch's flattened dataset -- the exact shape the tracker wants.
    ``run_id`` namespaces the batch ids so a *resumed* run never collides with the
    batches a previous (interrupted) run already wrote into the same scout.db.
    """
    from simserver import queue as q
    from simserver.dataset import batch_dataset_csv

    state = {"n": 0}

    def solve(jobs, worker):
        state["n"] += 1
        batch = f"scout-{run_id}-{state['n']:05d}"
        for job in jobs:
            q.enqueue_job(conn, model_key, job["params"], batch_id=batch,
                          outputs=outputs, geometry_group=job["geometry_group"])
        pending = len(q.list_batch_jobs(conn, batch))
        done = 0
        while done < pending:
            if not worker.process_one():
                break  # queue drained (should not happen before batch is done)
            done += 1
        csv = batch_dataset_csv(conn, batch)
        if not csv or not csv.strip():
            # The batch produced no dataset rows (e.g. a degenerate geometry the
            # eigensolver found nothing in range for, or a failed solve). Return an
            # empty frame with the expected schema instead of letting read_csv raise
            # EmptyDataError and kill the shard; run_two_stage records NO_DATA.
            log(f"  warning: batch {batch} produced no dataset rows (empty export)")
            return pd.DataFrame(columns=["geometry_group", "na", "sweep_value",
                                         "mode_index", "neff_real", "neff_imag",
                                         "core_frac"])
        return pd.read_csv(io.StringIO(csv))

    return solve


def main(argv=None):
    ap = argparse.ArgumentParser(description="Two-stage adaptive sweep (scout->zoom).")
    ap.add_argument("--mph", required=True, help="path to the Tier-1 .mph")
    ap.add_argument("--out", default="data/scout", help="output directory")
    ap.add_argument("--cores", type=int, default=8)
    ap.add_argument("--n-geom", type=int, default=12)
    ap.add_argument("--geoms", default=None,
                    help="comma-separated geometry indices to run (default: all n-geom); "
                         "e.g. '3,5,9' to re-run only those Sobol points")
    ap.add_argument("--sampling",
                    choices=("pilot", "stratified", "stratified_interleaved"),
                    default="pilot",
                    help="pilot = uniform Sobol over the full box (pilot/shakedown "
                         "comparability); stratified = pitch-weighted toward the "
                         "productive sub-region, legacy contiguous order; "
                         "stratified_interleaved = same points, strata interleaved "
                         "so any prefix is representative (preferred for new runs; "
                         "see geometry_sampling.py)")
    ap.add_argument("--seed", type=int, default=42,
                    help="Sobol seed (must match across a resumed/sharded run)")
    ap.add_argument("--na", default="1.33,1.36,1.39")
    # Zoom = the dense UNIFORM training spectrum over each located window (label A).
    ap.add_argument("--n-zoom", type=int, default=51,
                    help="points in the uniform zoom/spectrum sweep (training grid)")
    ap.add_argument("--zoom-half-width", type=float, default=0.25,
                    help="half-width [um] of the uniform spectrum window around the resonance")
    args = ap.parse_args(argv)

    # simserver and the COMSOL backend are only imported here (COMSOL-only path).
    from simserver import db
    from simserver import queue as q
    from simserver.worker import Worker
    from simserver.backend.mph_backend import MphBackend

    os.makedirs(args.out, exist_ok=True)
    logf = open(os.path.join(args.out, "progress.log"), "a", buffering=1)

    def log(m):
        line = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), m)
        logf.write(line + "\n"); logf.flush(); print(line)

    try:
        conn = db.connect(os.path.join(args.out, "scout.db"))
        db.init_db(conn)
        manifest = tier1.build_manifest()
        q.register_model(conn, "tier1", args.mph, manifest)

        if args.sampling in ("stratified", "stratified_interleaved"):
            from pipelines.geometry_sampling import stratified_geometries
            # "stratified" = legacy contiguous order (frozen so in-flight runs
            # resume correctly); "stratified_interleaved" = strata interleaved so
            # any prefix is a representative subsample. The mode is recorded in the
            # manifest, so a run always reconstructs the order it started with.
            interleave = args.sampling == "stratified_interleaved"
            geoms = stratified_geometries(args.n_geom, seed=args.seed,
                                          interleave=interleave)
            log("geometry sampling: %s (pitch-weighted%s), seed %d"
                % (args.sampling, ", interleaved" if interleave else "", args.seed))
        else:
            geoms = pilot_geometries(args.n_geom, seed=args.seed)
        if args.geoms:
            idxs = {int(x) for x in args.geoms.split(",")}
            geoms = [g for i, g in enumerate(geoms) if i in idxs]
            log("geometry subset: indices %s -> %d geometries"
                % (sorted(idxs), len(geoms)))
        na_values = [float(x) for x in args.na.split(",")]
        cfg = ScoutConfig(n_zoom=args.n_zoom, zoom_half_width=args.zoom_half_width)
        log("scout config: %d geometries x %d na; scout %d pts [%g,%g] clamp [%g,%g], "
            "zoom %d pts +-%g; max_retries %d"
            % (len(geoms), len(na_values), cfg.n_scout, cfg.scout_lam_min,
               cfg.scout_lam_max, cfg.contract_min, cfg.contract_max,
               cfg.n_zoom, cfg.zoom_half_width, cfg.max_retries))

        run_id = time.strftime("%Y%m%d-%H%M%S")
        worker = Worker(conn, MphBackend(cores=args.cores), "scout-w1")
        solve = make_simserver_solver(conn, "tier1", manifest["outputs"],
                                      run_id=run_id, log=log)

        res_path = os.path.join(args.out, "scout_results.csv")
        spec_path = os.path.join(args.out, "spectra.csv")

        # RESUME: a geometry with a committed results shard was checkpointed whole by
        # an earlier run (one shard per on_geom_done call, after its family-CL gate)
        # -> skip it. A geometry interrupted mid-family left no results shard, so it
        # is simply redone. Crash loss is bounded by the one in-progress geometry, and
        # the atomic shard writes mean no shard is ever half-written (see above).
        done_geoms = done_geoms_from_checkpoints(args.out)
        if done_geoms:
            log("resume: %d geometr%s already checkpointed -> skipping"
                % (len(done_geoms), "y" if len(done_geoms) == 1 else "ies"))

        def checkpoint(gg, geom_results, geom_spectra):
            spectra_df = (pd.concat(geom_spectra, ignore_index=True)
                          if geom_spectra else pd.DataFrame())
            write_geom_checkpoint(args.out, gg, results_frame(geom_results), spectra_df)
            n_r = sum(r.status == "resolved" for r in geom_results)
            log("  checkpoint %s: %d/%d n_a resolved, %d spectra rows"
                % (gg, n_r, len(geom_results), len(spectra_df)))

        t0 = time.time()
        run_two_stage(geoms, na_values, lambda jobs: solve(jobs, worker), cfg,
                      done_geoms=done_geoms, on_geom_done=checkpoint)

        # Assemble the monolithic outputs from the (crash-safe) shards.
        n_rows, n_spec = assemble_outputs(args.out, res_path, spec_path)
        final = pd.read_csv(res_path)
        n_res = int((final.status == "resolved").sum())
        log("FINISHED: %d/%d (geom,na) resolved over %d geometries, %.0f min; "
            "assembled %d result rows + %d spectra rows -> %s/{scout_results,spectra}.csv"
            % (n_res, len(final), final["geometry_group"].nunique(),
               (time.time() - t0) / 60, n_rows, n_spec, args.out))
        log("DONE")
    except Exception:
        import traceback
        log("FATAL: " + traceback.format_exc()[-600:])
        log("DONE")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
