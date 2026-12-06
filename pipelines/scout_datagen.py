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


def make_simserver_solver(conn, model_key: str, outputs: dict, log=print):
    """Build a ``solve_fn(jobs) -> DataFrame`` backed by simserver.

    Each call enqueues the job(s) into a fresh batch, drains the worker, and
    returns that batch's flattened dataset -- the exact shape the tracker wants.
    """
    from simserver import queue as q
    from simserver.dataset import batch_dataset_csv

    state = {"n": 0}

    def solve(jobs, worker):
        state["n"] += 1
        batch = f"scout-{state['n']:05d}"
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

        geoms = pilot_geometries(args.n_geom)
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

        worker = Worker(conn, MphBackend(cores=args.cores), "scout-w1")
        solve = make_simserver_solver(conn, "tier1", manifest["outputs"], log=log)

        # run_two_stage expects solve_fn(jobs); bind the live worker in.
        # collect_spectra gathers each resolved (geom,na)'s dense uniform zoom grid
        # -> the surrogate training spectra (label A).
        t0 = time.time()
        spectra: list = []
        results = run_two_stage(geoms, na_values,
                                lambda jobs: solve(jobs, worker), cfg,
                                collect_spectra=spectra)

        df = results_frame(results)
        df.to_csv(os.path.join(args.out, "scout_results.csv"), index=False)
        n_res = int((df.status == "resolved").sum())

        # Training spectra: concat the uniform zoom grids (all eigenmodes per point).
        spec_path = os.path.join(args.out, "spectra.csv")
        if spectra:
            spec_df = pd.concat(spectra, ignore_index=True)
            spec_df.to_csv(spec_path, index=False)
            log("wrote %d training-spectra rows (%d resolved spectra) -> %s"
                % (len(spec_df), len(spectra), spec_path))
        else:
            log("no resolved spectra to write")

        log("FINISHED: %d/%d (geom,na) resolved, %.0f min -> %s/{scout_results,spectra}.csv"
            % (n_res, len(df), (time.time() - t0) / 60, args.out))
        log("DONE")
    except Exception:
        import traceback
        log("FATAL: " + traceback.format_exc()[-600:])
        log("DONE")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
