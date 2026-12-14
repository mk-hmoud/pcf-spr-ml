"""Recycle a scout shard whose COMSOL JVM has bloated.

COMSOL is driven through mph/jpype, which allows exactly one JVM per process and
cannot restart it (see server/.../mph_backend.py: "one JVM/process"). So a
shard's solver memory, which grows as it works through hundreds of sequential
geometries, can only be reclaimed by restarting the whole shard *process*.

This finds each running shard (via its ``shard.lock`` pid file), measures its
COMSOL java descendant's resident memory, and when that exceeds a threshold
kills the shard's whole process tree. The scout launcher -- which the watchdog
runs right after this every poll -- then relaunches the shard fresh from its
checkpoints. Cost: the one in-flight geometry is redone (crash-atomic
checkpoints protect every completed one); memory drops back to a fresh ~2 GB.

    python -m pipelines.scout_recycle --root data/scout_prod --max-jvm-gb 7.0
"""
from __future__ import annotations

import argparse
import glob
import os

import psutil

_GIB = 1024 ** 3


def read_lock(shard_dir: str) -> int | None:
    """The live pid of a shard from ``<shard_dir>/shard.lock``, or None if the
    file is missing/garbage or the pid is not running (stale lock)."""
    try:
        with open(os.path.join(shard_dir, "shard.lock")) as fh:
            pid = int(fh.read().strip())
    except (OSError, ValueError):
        return None
    return pid if psutil.pid_exists(pid) else None


def jvm_rss_bytes(top: psutil.Process) -> int:
    """Total RSS of the COMSOL ``java`` processes under a shard's top process."""
    total = 0
    try:
        for c in top.children(recursive=True):
            try:
                if c.name() == "java":
                    total += c.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    return total


def kill_tree(top: psutil.Process, log=print) -> None:
    """SIGKILL a shard's whole process tree (children first, then the top).
    Leaves a stale shard.lock, which the caller removes and the launcher ignores."""
    try:
        procs = top.children(recursive=True)
    except psutil.NoSuchProcess:
        procs = []
    procs.append(top)
    for p in procs:
        try:
            p.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    psutil.wait_procs(procs, timeout=5)


def recycle(root: str, max_jvm_gb: float = 7.0, dry_run: bool = False,
            log=print) -> list[str]:
    """Recycle every running shard whose JVM RSS exceeds ``max_jvm_gb``.
    Returns the names of the shards acted on."""
    max_bytes = int(max_jvm_gb * _GIB)
    recycled = []
    for d in sorted(glob.glob(os.path.join(root, "shard*"))):
        if not os.path.isdir(d):
            continue
        name = os.path.basename(d)
        pid = read_lock(d)
        if pid is None:
            continue  # not running (dead/stale lock is the launcher's job)
        try:
            top = psutil.Process(pid)
            rss = jvm_rss_bytes(top)
        except psutil.NoSuchProcess:
            continue
        if rss <= max_bytes:
            continue
        gb = rss / _GIB
        if dry_run:
            log(f"would recycle {name}: jvm {gb:.1f}G > {max_jvm_gb}G (pid {pid})")
            recycled.append(name)
            continue
        log(f"recycle {name}: jvm {gb:.1f}G > {max_jvm_gb}G -> kill tree pid {pid}")
        kill_tree(top, log=log)
        try:
            os.remove(os.path.join(d, "shard.lock"))
        except OSError:
            pass
        recycled.append(name)
    return recycled


def report(root: str) -> str:
    """One-line RSS/memory snapshot for the watchdog's time-series log: each
    running shard's COMSOL JVM RSS, their total, and system used/avail/swap. This
    is what lets us catch the *peak* footprint when swap fills -- otherwise all we
    have after the fact is inference (see the Dec-14 swap-thrash incident)."""
    parts, total = [], 0
    for d in sorted(glob.glob(os.path.join(root, "shard*"))):
        if not os.path.isdir(d):
            continue
        name = os.path.basename(d)
        pid = read_lock(d)
        if pid is None:
            parts.append(f"{name}=-")
            continue
        try:
            rss = jvm_rss_bytes(psutil.Process(pid))
        except psutil.NoSuchProcess:
            parts.append(f"{name}=-")
            continue
        total += rss
        parts.append(f"{name}={rss / _GIB:.1f}G")
    vm = psutil.virtual_memory()
    sw = psutil.swap_memory()
    return ("rss: %s | jvm_total=%.1fG | sys_used=%.1fG avail=%.1fG swap=%.0f%%"
            % (" ".join(parts) if parts else "(no shards)", total / _GIB,
               (vm.total - vm.available) / _GIB, vm.available / _GIB, sw.percent))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Recycle bloated scout shards.")
    ap.add_argument("--root", default="data/scout_prod")
    ap.add_argument("--max-jvm-gb", type=float, default=7.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", action="store_true",
                    help="print a one-line RSS/memory snapshot and exit (no recycle)")
    a = ap.parse_args(argv)
    if a.report:
        print(report(a.root))
        return 0
    done = recycle(a.root, a.max_jvm_gb, a.dry_run)
    if done:
        print("recycled: " + ",".join(done))
    return 0


if __name__ == "__main__":
    import sys
    raise SystemExit(main())
