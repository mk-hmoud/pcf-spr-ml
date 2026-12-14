"""Parallel orchestrator for adaptive dataset generation on one machine.

The COMSOL license on the lab machine is node-locked but *uncounted* (no FlexNet
SERVER line, features marked ``uncounted``), so an arbitrary number of COMSOL
sessions may run concurrently here -- throughput is bounded by hardware, not
seats. ``mph.start()`` spawns a private ``comsolmphserver`` child per Python
process and pins one JVM per process, so the only safe way to parallelise is
*multiple processes*, never threads.

This module shards the geometry list across K independent, resumable
``scout_datagen`` runs (one per shard, disjoint geometry subsets via its
``--geoms`` flag), then merges the shards into one dataset. Because each
``geometry_group`` embeds its Sobol index, shard outputs never collide and the
merge is a plain concat.

    layout:  <root>/manifest.json
             <root>/shard00/{scout.db, checkpoints/, run.out, shard.lock}
             <root>/shard01/...
             <root>/merged/{scout_results.csv, spectra.csv}

Subcommands
-----------
* ``launch`` -- partition geometries, write the manifest, spawn K detached shard
  processes. Idempotent: a shard already running (live lock) is left alone, a
  shard that died (stale lock) is resumed, a finished shard is skipped. Safe to
  re-run after a reboot.
* ``status`` -- per-shard progress (geometries done / assigned, alive?, last log
  line, FINISHED/FATAL) and the aggregate.
* ``merge``  -- concatenate every shard's checkpoint shards (the crash-safe
  source of truth) into ``<root>/merged`` and, with ``--qc``, run the acceptance
  gate (``analysis.scout_qc``) on the result.

Safety
------
* **Double-launch guard.** Two processes writing one shard's ``scout.db`` /
  checkpoints would corrupt it. Each shard dir carries ``shard.lock`` (owner
  PID); a shard whose lock names a live process (with a matching cmdline) is
  never relaunched. ``--force`` only clears *stale* locks -- it never launches a
  second owner over a live one.
* **Oversubscription guard.** Refuses (unless ``--force``) if
  ``shards * cores_per_shard`` exceeds the physical cores, or if the estimated
  RAM exceeds what is available -- RAM is the real ceiling on this box.
* **Config drift guard.** The manifest pins the run's parameters; relaunching a
  root with a different ``n_geom`` / ``na`` / ``mph`` is refused.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shlex
import subprocess
import time

import pandas as pd

from pipelines.scout_datagen import (
    _atomic_write_csv,
    checkpoint_dir,
    done_geoms_from_checkpoints,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_COMSOL_BIN = os.path.expanduser("~/comsol64/multiphysics/bin")
MANIFEST = "manifest.json"
LOCK = "shard.lock"


# --------------------------------------------------------------------------- #
# Partitioning (pure)
# --------------------------------------------------------------------------- #
def partition_geometries(n_geom: int, k: int) -> list[list[int]]:
    """Split geometry indices 0..n_geom-1 across k shards, strided (round-robin)
    for load balance. Returns one index list per *non-empty* shard."""
    if n_geom < 1:
        raise ValueError("n_geom must be >= 1")
    if k < 1:
        raise ValueError("shards must be >= 1")
    shards = [[i for i in range(n_geom) if i % k == s] for s in range(k)]
    return [s for s in shards if s]          # drop empty shards (k > n_geom)


# --------------------------------------------------------------------------- #
# Resource planning (pure)
# --------------------------------------------------------------------------- #
def plan_resources(n_shards: int, cores_per_shard: int, nproc: int,
                   avail_ram_gb: float, per_shard_ram_gb: float) -> dict:
    """Core/RAM budget for a (shards x cores) plan. ``ok`` is False when the plan
    oversubscribes cores or RAM; ``warnings`` explains why."""
    total_cores = n_shards * cores_per_shard
    est_ram = n_shards * per_shard_ram_gb
    warnings = []
    if total_cores > nproc:
        warnings.append("cores oversubscribed: %d shards x %d = %d > %d physical"
                        % (n_shards, cores_per_shard, total_cores, nproc))
    if est_ram > avail_ram_gb:
        warnings.append("RAM over budget: est %.0f GB (%d x %.1f) > %.0f GB available"
                        % (est_ram, n_shards, per_shard_ram_gb, avail_ram_gb))
    return {"total_cores": total_cores, "est_ram_gb": est_ram,
            "ok": not warnings, "warnings": warnings}


# --------------------------------------------------------------------------- #
# Lock / liveness
# --------------------------------------------------------------------------- #
def _pid_alive(pid: int) -> bool:
    return os.path.exists("/proc/%d" % pid)


def _cmdline(pid: int) -> str:
    try:
        with open("/proc/%d/cmdline" % pid, "rb") as fh:
            return fh.read().replace(b"\0", b" ").decode("utf-8", "replace")
    except OSError:
        return ""


def read_lock(shard_dir: str) -> int | None:
    """The owner PID recorded in a shard's lock, or None if no (readable) lock."""
    path = os.path.join(shard_dir, LOCK)
    try:
        with open(path) as fh:
            return int(fh.read().strip())
    except (OSError, ValueError):
        return None


def shard_running(shard_dir: str) -> bool:
    """True iff this shard has a live owner process. A stale lock (dead PID, or a
    reused PID whose cmdline does not reference this shard) counts as not
    running -- so it is safe to resume."""
    pid = read_lock(shard_dir)
    if pid is None or not _pid_alive(pid):
        return False
    # Guard against PID reuse: the live process must actually be this shard's run.
    return os.path.abspath(shard_dir) in _cmdline(pid) or \
        os.path.basename(os.path.normpath(shard_dir)) in _cmdline(pid)


def clear_stale_lock(shard_dir: str) -> bool:
    """Remove a lock whose owner is dead. Returns True if one was cleared.
    Never removes a live owner's lock."""
    pid = read_lock(shard_dir)
    if pid is not None and not _pid_alive(pid):
        try:
            os.remove(os.path.join(shard_dir, LOCK))
            return True
        except OSError:
            return False
    return False


# --------------------------------------------------------------------------- #
# Shard command
# --------------------------------------------------------------------------- #
def build_shard_command(out: str, geom_idxs: list[int], *, mph: str, n_geom: int,
                        na: str, cores: int, n_zoom: int, zoom_half_width: float,
                        sampling: str = "stratified", seed: int = 42,
                        comsol_bin: str = DEFAULT_COMSOL_BIN,
                        py: str = None, script: str = None) -> str:
    """The bash wrapper for one detached shard. It records its own PID in
    ``shard.lock`` and removes it on exit (so a crash leaves a stale, not a live,
    lock), prepends the COMSOL bin to PATH, and appends to the shard's run.out.

    ``sampling``/``seed`` are passed to every shard so all shards reconstruct the
    SAME geometry list and each ``--geoms`` index means the same geometry."""
    py = py or os.path.join(REPO_ROOT, ".venv", "bin", "python")
    script = script or os.path.join(REPO_ROOT, "pipelines", "scout_datagen.py")
    lock = os.path.join(out, LOCK)
    run_out = os.path.join(out, "run.out")
    idxs = ",".join(str(i) for i in geom_idxs)
    inner = (
        "%s %s --mph %s --out %s --n-geom %d --geoms %s --na %s "
        "--cores %d --n-zoom %d --zoom-half-width %g --sampling %s --seed %d"
        % (shlex.quote(py), shlex.quote(script), shlex.quote(mph),
           shlex.quote(out), n_geom, idxs, na, cores, n_zoom, zoom_half_width,
           shlex.quote(sampling), seed)
    )
    return (
        "echo $$ > %s; trap 'rm -f %s' EXIT INT TERM; export PATH=%s:$PATH; %s >> %s 2>&1"
        % (shlex.quote(lock), shlex.quote(lock), shlex.quote(comsol_bin),
           inner, shlex.quote(run_out))
    )


# --------------------------------------------------------------------------- #
# Manifest
# --------------------------------------------------------------------------- #
def _manifest_path(root: str) -> str:
    return os.path.join(root, MANIFEST)


def load_manifest(root: str) -> dict | None:
    try:
        with open(_manifest_path(root)) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _core_params(m: dict) -> tuple:
    # sampling/seed are core: mixing them would remap every geometry index and
    # corrupt a resumed/merged dataset, so they gate manifest compatibility too.
    # (.get defaults keep pre-sampling manifests comparable to a matching rerun.)
    return (m.get("n_geom"), m.get("na"), os.path.abspath(m.get("mph", "")),
            m.get("n_shards"), m.get("cores_per_shard"),
            m.get("sampling", "pilot"), m.get("seed", 42))


def check_manifest_compatible(root: str, new: dict) -> str | None:
    """Return an error string if an existing manifest's core params differ from
    ``new`` (mixing configs would corrupt the dataset); None if compatible/new."""
    old = load_manifest(root)
    if old is None:
        return None
    if _core_params(old) != _core_params(new):
        return ("existing manifest in %s has different parameters:\n  old=%s\n  new=%s\n"
                "use a fresh --root or matching parameters"
                % (root, _core_params(old), _core_params(new)))
    return None


# --------------------------------------------------------------------------- #
# Merge (pure w.r.t. the filesystem; no COMSOL)
# --------------------------------------------------------------------------- #
def merge_shards(shard_dirs: list[str], out_results: str, out_spectra: str) -> tuple:
    """Concatenate every shard's checkpoint shards into merged CSVs (atomically).
    Checkpoints are the crash-safe source of truth, so this works on partial
    progress. Dedups results by geometry_group (defensive; disjoint shards should
    never overlap). Returns (n_result_rows, n_spectra_rows, n_geometries)."""
    rframes, sframes = [], []
    for d in shard_dirs:
        cp = checkpoint_dir(d)
        for f in sorted(glob.glob(os.path.join(cp, "*.results.csv"))):
            rframes.append(pd.read_csv(f))
        for f in sorted(glob.glob(os.path.join(cp, "*.spectra.csv"))):
            s = pd.read_csv(f)
            if not s.empty:
                sframes.append(s)
    rdf = (pd.concat(rframes, ignore_index=True)
           .drop_duplicates(subset=["geometry_group", "na"], keep="first")
           if rframes else pd.DataFrame())
    sdf = pd.concat(sframes, ignore_index=True) if sframes else pd.DataFrame()
    os.makedirs(os.path.dirname(os.path.abspath(out_results)), exist_ok=True)
    _atomic_write_csv(rdf, out_results)
    _atomic_write_csv(sdf, out_spectra)
    n_geom = int(rdf["geometry_group"].nunique()) if not rdf.empty else 0
    return len(rdf), len(sdf), n_geom


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def shard_dirs(root: str, n_shards: int) -> list[str]:
    return [os.path.join(root, "shard%02d" % i) for i in range(n_shards)]


def _shard_finished(shard_dir: str) -> bool:
    run_out = os.path.join(shard_dir, "run.out")
    try:
        with open(run_out) as fh:
            return "FINISHED" in fh.read()
    except OSError:
        return False


def launch(root, mph, n_geom, na, n_shards, cores_per_shard, n_zoom,
           zoom_half_width, sampling="stratified_interleaved", seed=42,
           comsol_bin=DEFAULT_COMSOL_BIN, force=False,
           nproc=None, avail_ram_gb=None, per_shard_ram_gb=3.0, dry_run=False,
           log=print):
    """Partition, write/verify the manifest, and (re)launch dead/unstarted shards.
    Returns the manifest dict. Never starts a second owner over a live shard.
    With ``dry_run`` nothing is spawned and no manifest is written: the plan,
    the resource budget and the per-shard commands are printed for review."""
    nproc = nproc if nproc is not None else os.cpu_count() or 1
    if avail_ram_gb is None:
        avail_ram_gb = _available_ram_gb()
    parts = partition_geometries(n_geom, n_shards)
    n_shards = len(parts)                                  # after dropping empties

    plan = plan_resources(n_shards, cores_per_shard, nproc, avail_ram_gb,
                           per_shard_ram_gb)
    log("plan: %d shards x %d cores = %d/%d cores; est RAM %.0f/%.0f GB%s"
        % (n_shards, cores_per_shard, plan["total_cores"], nproc,
           plan["est_ram_gb"], avail_ram_gb, "  [OK]" if plan["ok"] else "  [OVER]"))
    for w in plan["warnings"]:
        log("WARNING: " + w)
    if not plan["ok"] and not force and not dry_run:
        raise SystemExit("resource plan oversubscribed; pass --force to override "
                         "or lower --shards / --cores-per-shard")

    if dry_run:
        for i, d in enumerate(shard_dirs(root, n_shards)):
            log("shard%02d -> %s  geoms=%s" % (i, d, parts[i]))
            log("   cmd: " + build_shard_command(
                d, parts[i], mph=mph, n_geom=n_geom, na=na, cores=cores_per_shard,
                n_zoom=n_zoom, zoom_half_width=zoom_half_width,
                sampling=sampling, seed=seed, comsol_bin=comsol_bin))
        log("(dry run -- nothing spawned, no manifest written)")
        return {"dry_run": True, "n_shards": n_shards, "shards":
                [{"id": i, "geom_indices": parts[i]} for i in range(n_shards)]}

    os.makedirs(root, exist_ok=True)
    manifest = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "mph": os.path.abspath(mph), "n_geom": n_geom, "na": na,
        "n_shards": n_shards, "cores_per_shard": cores_per_shard,
        "sampling": sampling, "seed": seed,
        "n_zoom": n_zoom, "zoom_half_width": zoom_half_width,
        "shards": [{"id": i, "out": shard_dirs(root, n_shards)[i],
                    "geom_indices": parts[i]} for i in range(n_shards)],
    }
    err = check_manifest_compatible(root, manifest)
    if err:
        raise SystemExit(err)
    with open(_manifest_path(root), "w") as fh:
        json.dump(manifest, fh, indent=1)

    for i, d in enumerate(shard_dirs(root, n_shards)):
        os.makedirs(d, exist_ok=True)
        if shard_running(d):
            log("shard%02d: already running (pid %s) -> leaving it" % (i, read_lock(d)))
            continue
        if _shard_finished(d) and set(done_geoms_from_checkpoints(d)):
            # Finished and nothing left; skip (resume would be a no-op anyway).
            log("shard%02d: already FINISHED -> skipping" % i)
            continue
        if clear_stale_lock(d):
            log("shard%02d: cleared stale lock" % i)
        done = len(done_geoms_from_checkpoints(d))
        cmd = build_shard_command(d, parts[i], mph=mph, n_geom=n_geom, na=na,
                                  cores=cores_per_shard, n_zoom=n_zoom,
                                  zoom_half_width=zoom_half_width,
                                  sampling=sampling, seed=seed,
                                  comsol_bin=comsol_bin)
        proc = subprocess.Popen(
            ["bash", "-c", cmd], cwd=REPO_ROOT, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True)
        # Ensure a lock exists immediately (the wrapper also writes it); same PID.
        with open(os.path.join(d, LOCK), "w") as fh:
            fh.write(str(proc.pid))
        log("shard%02d: launched pid %d, %d geometries (%d already done)"
            % (i, proc.pid, len(parts[i]), done))
    return manifest


def _available_ram_gb() -> float:
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024 ** 2)
    except OSError:
        pass
    return 0.0


def status(root, log=print) -> dict:
    m = load_manifest(root)
    if m is None:
        raise SystemExit("no manifest in %s -- launch first" % root)
    total_assigned = total_done = 0
    for sh in m["shards"]:
        d = sh["out"]
        assigned = len(sh["geom_indices"])
        done = len(done_geoms_from_checkpoints(d))
        total_assigned += assigned
        total_done += done
        state = ("FINISHED" if _shard_finished(d)
                 else "running" if shard_running(d) else "stopped")
        last = ""
        try:
            with open(os.path.join(d, "progress.log")) as fh:
                lines = [ln for ln in fh if "checkpoint g" in ln]
                last = lines[-1].strip()[-70:] if lines else ""
        except OSError:
            pass
        log("shard%02d [%-8s] %2d/%2d geoms  %s" % (sh["id"], state, done, assigned, last))
    log("TOTAL: %d/%d geometries done" % (total_done, total_assigned))
    return {"total_done": total_done, "total_assigned": total_assigned}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description="Parallel sharded scout datagen.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    lp = sub.add_parser("launch", help="partition + spawn shard processes")
    lp.add_argument("--root", required=True)
    lp.add_argument("--mph", required=True)
    lp.add_argument("--n-geom", type=int, required=True)
    # Operating band only: the external-gold-ring SPR decouples above n_a~1.40
    # (corpus-median upper analyte RI; the resonance collapses in place rather
    # than red-shifting out -- see docs/lambda-window-scope.md), so sampling above
    # it just produces non-sensing/non-monotonic labels. Five evenly-spaced points
    # across [1.33, 1.40].
    lp.add_argument("--na", default="1.33,1.3475,1.365,1.3825,1.40")
    lp.add_argument("--shards", type=int, required=True)
    lp.add_argument("--cores-per-shard", type=int, required=True)
    lp.add_argument("--sampling",
                    choices=("pilot", "stratified", "stratified_interleaved"),
                    default="stratified_interleaved",
                    help="stratified_interleaved = pitch-weighted toward the productive "
                         "sub-region with strata interleaved so any prefix is "
                         "representative (scale-up default); stratified = same "
                         "weighting, legacy contiguous order (kept for in-flight runs "
                         "started under it); pilot = uniform full-box Sobol")
    lp.add_argument("--seed", type=int, default=42,
                    help="Sobol seed (recorded in the manifest; gates resume compat)")
    lp.add_argument("--n-zoom", type=int, default=51)
    lp.add_argument("--zoom-half-width", type=float, default=0.25)
    lp.add_argument("--comsol-bin", default=DEFAULT_COMSOL_BIN)
    lp.add_argument("--per-shard-ram-gb", type=float, default=3.0,
                    help="RAM estimate per session (refine after the benchmark)")
    lp.add_argument("--force", action="store_true",
                    help="override the resource guard (never overrides a live lock)")
    lp.add_argument("--dry-run", action="store_true",
                    help="print the plan + per-shard commands without spawning")

    sp = sub.add_parser("status", help="per-shard + aggregate progress")
    sp.add_argument("--root", required=True)

    mp = sub.add_parser("merge", help="concatenate shards into <root>/merged")
    mp.add_argument("--root", required=True)
    mp.add_argument("--qc", action="store_true", help="run the acceptance gate")

    args = ap.parse_args(argv)

    if args.cmd == "launch":
        launch(args.root, args.mph, args.n_geom, args.na, args.shards,
               args.cores_per_shard, args.n_zoom, args.zoom_half_width,
               sampling=args.sampling, seed=args.seed,
               comsol_bin=args.comsol_bin, force=args.force,
               per_shard_ram_gb=args.per_shard_ram_gb, dry_run=args.dry_run)
        if not args.dry_run:
            print("\nlaunched. poll with:  python -m pipelines.scout_parallel status --root %s"
                  % args.root)
        return 0

    if args.cmd == "status":
        status(args.root)
        return 0

    if args.cmd == "merge":
        m = load_manifest(args.root)
        if m is None:
            raise SystemExit("no manifest in %s" % args.root)
        merged = os.path.join(args.root, "merged")
        res = os.path.join(merged, "scout_results.csv")
        spec = os.path.join(merged, "spectra.csv")
        n_r, n_s, n_g = merge_shards([sh["out"] for sh in m["shards"]], res, spec)
        print("merged %d result rows + %d spectra rows over %d geometries -> %s"
              % (n_r, n_s, n_g, merged))
        if args.qc:
            from analysis import scout_qc
            df = pd.read_csv(res)
            report = scout_qc.build_report(df)
            gate = scout_qc.evaluate_gate(report)
            print()
            print(scout_qc.format_report(report, gate))
            return 0 if gate.passed else 1
        return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
