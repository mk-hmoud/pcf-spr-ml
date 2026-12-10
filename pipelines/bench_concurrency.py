"""Measure the real concurrency limits of parallel COMSOL datagen on this box.

scout_parallel is logic-tested but its live limits are unknown: per-session RAM,
how COMSOL scales with cores, and the actual parallel speedup. This driver runs
a small, fixed geometry set under three configurations and reports measured
numbers so the scale-up run can be sized safely:

    A  1 shard  x 8 cores   -- serial baseline at today's core count
    B  1 shard  x 4 cores   -- serial at 4 cores (core-scaling vs A)
    C  4 shards x 4 cores   -- 4-way parallel (speedup vs B + peak RAM)

All three process the SAME geometries (default 0..3) with a reduced n_a set (for
speed; the RAM footprint and per-solve core scaling do not depend on n_a count),
so B vs C is an apples-to-apples speedup and C's peak RAM gives per-session RAM.

RAM is measured at the system level (drop in MemAvailable while a config runs),
which captures the COMSOL servers + Python without fragile per-process matching.

Run it AFTER the main datagen frees the machine -- it needs the cores/RAM to
itself to measure anything meaningful. Writes a report to <out>/report.txt.
"""

from __future__ import annotations

import argparse
import os
import shutil
import time

from pipelines import scout_parallel as sp


def _avail_gb() -> float:
    return sp._available_ram_gb()


def _all_done(root: str, n_shards: int) -> tuple[bool, bool]:
    """(_all_finished, any_fatal) across a config's shards."""
    finished = fatal = 0
    for d in sp.shard_dirs(root, n_shards):
        try:
            with open(os.path.join(d, "run.out")) as fh:
                txt = fh.read()
            finished += "FINISHED" in txt
            fatal += "FATAL" in txt
        except OSError:
            pass
    return finished == n_shards, fatal > 0


def run_config(label, root, mph, geoms, na, n_shards, cores, n_zoom,
               zoom_half_width, timeout_s, log) -> dict:
    if os.path.exists(root):
        shutil.rmtree(root)
    os.makedirs(root)
    n_geom = max(geoms) + 1
    # Spread the chosen geometries across the shards ourselves (contiguous here is
    # fine -- the set is tiny and we want a fixed assignment, not strided).
    parts = [geoms[i::n_shards] for i in range(n_shards)]
    parts = [p for p in parts if p]
    n_shards = len(parts)

    log("[%s] %d shard(s) x %d cores, geoms=%s, na=%s" % (label, n_shards, cores, geoms, na))
    avail0 = _avail_gb()
    t0 = time.time()
    for i, idxs in enumerate(parts):
        d = sp.shard_dirs(root, n_shards)[i]
        os.makedirs(d, exist_ok=True)
        cmd = sp.build_shard_command(d, idxs, mph=mph, n_geom=n_geom, na=na,
                                     cores=cores, n_zoom=n_zoom,
                                     zoom_half_width=zoom_half_width)
        import subprocess
        p = subprocess.Popen(["bash", "-c", cmd], cwd=sp.REPO_ROOT,
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)
        with open(os.path.join(d, sp.LOCK), "w") as fh:
            fh.write(str(p.pid))

    min_avail = avail0
    while time.time() - t0 < timeout_s:
        min_avail = min(min_avail, _avail_gb())
        done, fatal = _all_done(root, n_shards)
        if done or fatal:
            break
        time.sleep(5)
    wall = time.time() - t0
    done, fatal = _all_done(root, n_shards)

    # Geometries actually completed (checkpointed) across the config.
    n_done = sum(len(sp.done_geoms_from_checkpoints(d))
                 for d in sp.shard_dirs(root, n_shards))
    ram_used = max(0.0, avail0 - min_avail)
    res = {"label": label, "n_shards": n_shards, "cores": cores,
           "wall_s": wall, "geoms_done": n_done, "finished": done,
           "fatal": fatal, "ram_used_gb": ram_used,
           "ram_per_shard_gb": ram_used / n_shards if n_shards else 0.0,
           "throughput_per_h": (n_done / wall * 3600) if wall else 0.0}
    log("[%s] done=%d finished=%s fatal=%s wall=%.0fs ram_used=%.1fGB (%.1f/shard) thru=%.1f geom/h"
        % (label, n_done, done, fatal, wall, ram_used, res["ram_per_shard_gb"],
           res["throughput_per_h"]))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="Concurrency benchmark for COMSOL datagen.")
    ap.add_argument("--mph", required=True)
    ap.add_argument("--out", default="data/bench")
    ap.add_argument("--geoms", default="0,1,2,3")
    ap.add_argument("--na", default="1.33,1.43", help="reduced n_a set for speed")
    ap.add_argument("--n-zoom", type=int, default=51)
    ap.add_argument("--zoom-half-width", type=float, default=0.25)
    ap.add_argument("--timeout-min", type=float, default=60.0)
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    logf = open(os.path.join(args.out, "bench.log"), "a", buffering=1)

    def log(m):
        line = "[%s] %s" % (time.strftime("%H:%M:%S"), m)
        logf.write(line + "\n"); print(line, flush=True)

    geoms = [int(x) for x in args.geoms.split(",")]
    to = args.timeout_min * 60
    configs = [("A_1x8", 1, 8), ("B_1x4", 1, 4), ("C_4x4", 4, 4)]
    results = []
    for label, k, c in configs:
        root = os.path.join(args.out, label)
        results.append(run_config(label, root, args.mph, geoms, args.na, k, c,
                                   args.n_zoom, args.zoom_half_width, to, log))

    # --- synthesis ---
    by = {r["label"]: r for r in results}
    lines = ["", "=" * 60, "CONCURRENCY BENCHMARK REPORT", "=" * 60]
    lines.append("geoms=%s  na=%s  (box: %d logical cpus, %.0f GB free now)"
                 % (geoms, args.na, os.cpu_count() or 0, _avail_gb()))
    for r in results:
        lines.append("  %-7s %d x %dc: %d geoms in %.0fs -> %.1f geom/h, "
                     "peak RAM %.1f GB (%.1f/shard)%s"
                     % (r["label"], r["n_shards"], r["cores"], r["geoms_done"],
                        r["wall_s"], r["throughput_per_h"], r["ram_used_gb"],
                        r["ram_per_shard_gb"], "" if r["finished"] else "  [INCOMPLETE]"))
    # Core scaling (A 8c vs B 4c, same serial 1 shard).
    if by.get("A_1x8") and by.get("B_1x4") and by["A_1x8"]["wall_s"] > 0:
        scaling = by["B_1x4"]["wall_s"] / by["A_1x8"]["wall_s"]
        lines.append("Core scaling 4c->8c: 8c is %.2fx the wall time of 4c "
                     "(1.0 = no gain from doubling cores)" % scaling)
    # Parallel speedup (B serial 4c vs C 4x4c, same geoms + cores/shard).
    if by.get("B_1x4") and by.get("C_4x4") and by["C_4x4"]["wall_s"] > 0:
        speedup = by["B_1x4"]["wall_s"] / by["C_4x4"]["wall_s"]
        lines.append("Parallel speedup (4x4 vs serial 4c): %.2fx  (ideal 4.0, "
                     "efficiency %.0f%%)" % (speedup, 100 * speedup / 4))
    # RAM ceiling on shards.
    if by.get("C_4x4") and by["C_4x4"]["ram_per_shard_gb"] > 0:
        per = by["C_4x4"]["ram_per_shard_gb"]
        avail_now = _avail_gb()
        lines.append("Per-session RAM ~%.1f GB -> at %.0f GB free, max ~%d concurrent shards"
                     % (per, avail_now, int(avail_now // per) if per else 0))
    report = "\n".join(lines)
    print(report)
    with open(os.path.join(args.out, "report.txt"), "w") as fh:
        fh.write(report + "\n")
    log("BENCH_DONE -> %s/report.txt" % args.out)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
