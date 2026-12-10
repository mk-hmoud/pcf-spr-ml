"""Tests for the parallel sharded-datagen orchestrator (no COMSOL, no spawning)."""
from __future__ import annotations

import os

import pandas as pd
import pytest

from pipelines.scout_datagen import write_geom_checkpoint
from pipelines.scout_parallel import (
    LOCK,
    build_shard_command,
    check_manifest_compatible,
    clear_stale_lock,
    launch,
    load_manifest,
    merge_shards,
    partition_geometries,
    plan_resources,
    read_lock,
    shard_dirs,
    shard_running,
)

DEAD_PID = 2 ** 31 - 1          # a PID that cannot exist in /proc


# --------------------------------------------------------------------------- #
# Partitioning
# --------------------------------------------------------------------------- #
def test_partition_is_disjoint_and_covers_all():
    parts = partition_geometries(40, 4)
    flat = sorted(i for p in parts for i in p)
    assert flat == list(range(40))                 # covers all, no gaps
    seen = set()
    for p in parts:
        assert not (set(p) & seen)                 # disjoint
        seen |= set(p)


def test_partition_is_strided_for_balance():
    parts = partition_geometries(10, 3)
    assert parts[0] == [0, 3, 6, 9]
    assert parts[1] == [1, 4, 7]
    assert parts[2] == [2, 5, 8]


def test_partition_drops_empty_shards_when_more_shards_than_geoms():
    parts = partition_geometries(3, 8)
    assert len(parts) == 3                          # only 3 non-empty
    assert sorted(i for p in parts for i in p) == [0, 1, 2]


def test_partition_single_shard():
    assert partition_geometries(5, 1) == [[0, 1, 2, 3, 4]]


def test_partition_rejects_bad_args():
    with pytest.raises(ValueError):
        partition_geometries(0, 2)
    with pytest.raises(ValueError):
        partition_geometries(5, 0)


# --------------------------------------------------------------------------- #
# Resource planning
# --------------------------------------------------------------------------- #
def test_plan_resources_ok():
    p = plan_resources(4, 4, nproc=16, avail_ram_gb=17, per_shard_ram_gb=3)
    assert p["ok"] and p["total_cores"] == 16 and not p["warnings"]


def test_plan_resources_flags_core_oversubscription():
    p = plan_resources(8, 4, nproc=16, avail_ram_gb=100, per_shard_ram_gb=1)
    assert not p["ok"]
    assert any("cores oversubscribed" in w for w in p["warnings"])


def test_plan_resources_flags_ram_over_budget():
    p = plan_resources(6, 2, nproc=16, avail_ram_gb=10, per_shard_ram_gb=3)
    assert not p["ok"]
    assert any("RAM over budget" in w for w in p["warnings"])


# --------------------------------------------------------------------------- #
# Shard command
# --------------------------------------------------------------------------- #
def test_build_shard_command_has_expected_pieces(tmp_path):
    out = str(tmp_path / "shard00")
    cmd = build_shard_command(out, [0, 3, 6], mph="m.mph", n_geom=40,
                              na="1.33,1.36", cores=4, n_zoom=51,
                              zoom_half_width=0.25, comsol_bin="/opt/comsol/bin")
    assert "--geoms 0,3,6" in cmd
    assert ("--out %s" % out) in cmd
    assert "--n-geom 40" in cmd and "--cores 4" in cmd
    assert "--na 1.33,1.36" in cmd
    # self-locking wrapper: writes its PID and removes the lock on exit
    assert "echo $$ >" in cmd and "trap 'rm -f" in cmd
    assert "/opt/comsol/bin:$PATH" in cmd
    assert LOCK in cmd


# --------------------------------------------------------------------------- #
# Lock / liveness
# --------------------------------------------------------------------------- #
def test_read_lock_none_when_absent(tmp_path):
    assert read_lock(str(tmp_path)) is None


def test_read_lock_returns_pid(tmp_path):
    (tmp_path / LOCK).write_text("12345\n")
    assert read_lock(str(tmp_path)) == 12345


def test_shard_running_false_for_dead_pid(tmp_path):
    (tmp_path / LOCK).write_text(str(DEAD_PID))
    assert shard_running(str(tmp_path)) is False


def test_shard_running_false_when_no_lock(tmp_path):
    assert shard_running(str(tmp_path)) is False


def test_clear_stale_lock_removes_dead_owner(tmp_path):
    (tmp_path / LOCK).write_text(str(DEAD_PID))
    assert clear_stale_lock(str(tmp_path)) is True
    assert not (tmp_path / LOCK).exists()


def test_clear_stale_lock_keeps_live_owner(tmp_path):
    # Our own PID is alive -> the lock must NOT be cleared (no double-launch).
    (tmp_path / LOCK).write_text(str(os.getpid()))
    assert clear_stale_lock(str(tmp_path)) is False
    assert (tmp_path / LOCK).exists()


# --------------------------------------------------------------------------- #
# Manifest compatibility
# --------------------------------------------------------------------------- #
def _write_manifest(root, **kw):
    import json
    base = {"n_geom": 40, "na": "1.33,1.36", "mph": os.path.abspath("m.mph"),
            "n_shards": 4, "cores_per_shard": 4}
    base.update(kw)
    with open(os.path.join(root, "manifest.json"), "w") as fh:
        json.dump(base, fh)


def test_manifest_absent_is_compatible(tmp_path):
    assert load_manifest(str(tmp_path)) is None
    new = {"n_geom": 40, "na": "1.33,1.36", "mph": os.path.abspath("m.mph"),
           "n_shards": 4, "cores_per_shard": 4}
    assert check_manifest_compatible(str(tmp_path), new) is None


def test_manifest_matching_is_compatible(tmp_path):
    _write_manifest(str(tmp_path))
    new = {"n_geom": 40, "na": "1.33,1.36", "mph": os.path.abspath("m.mph"),
           "n_shards": 4, "cores_per_shard": 4}
    assert check_manifest_compatible(str(tmp_path), new) is None


def test_manifest_mismatch_is_refused(tmp_path):
    _write_manifest(str(tmp_path), n_geom=40)
    new = {"n_geom": 200, "na": "1.33,1.36", "mph": os.path.abspath("m.mph"),
           "n_shards": 4, "cores_per_shard": 4}
    err = check_manifest_compatible(str(tmp_path), new)
    assert err is not None and "different parameters" in err


# --------------------------------------------------------------------------- #
# Merge
# --------------------------------------------------------------------------- #
def _res(gg, nas):
    return pd.DataFrame({"geometry_group": gg, "na": nas,
                         "status": ["resolved"] * len(nas)})


def _spec(gg, nas, npts=3):
    return pd.DataFrame([{"geometry_group": gg, "na": na, "sweep_value": v}
                         for na in nas for v in range(npts)])


def test_merge_concatenates_disjoint_shards(tmp_path):
    a, b = str(tmp_path / "shard00"), str(tmp_path / "shard01")
    write_geom_checkpoint(a, "g00", _res("g00", [1.33, 1.36]), _spec("g00", [1.33, 1.36]))
    write_geom_checkpoint(b, "g01", _res("g01", [1.33]), _spec("g01", [1.33]))
    res = str(tmp_path / "merged" / "scout_results.csv")
    spec = str(tmp_path / "merged" / "spectra.csv")
    n_r, n_s, n_g = merge_shards([a, b], res, spec)
    assert n_r == 3 and n_s == (2 + 1) * 3 and n_g == 2
    assert set(pd.read_csv(res).geometry_group) == {"g00", "g01"}


def test_merge_dedups_overlapping_geometry_na(tmp_path):
    # Defensive: the same (geom, na) checkpointed in two shards is kept once.
    a, b = str(tmp_path / "shard00"), str(tmp_path / "shard01")
    write_geom_checkpoint(a, "g00", _res("g00", [1.33]), _spec("g00", [1.33]))
    write_geom_checkpoint(b, "g00", _res("g00", [1.33]), _spec("g00", [1.33]))
    res = str(tmp_path / "merged" / "scout_results.csv")
    spec = str(tmp_path / "merged" / "spectra.csv")
    n_r, _, n_g = merge_shards([a, b], res, spec)
    assert n_r == 1 and n_g == 1


def test_merge_handles_shard_with_no_spectra(tmp_path):
    a = str(tmp_path / "shard00")
    r = pd.DataFrame({"geometry_group": ["g04"], "na": [1.33],
                      "status": ["non_sensing"]})
    write_geom_checkpoint(a, "g04", r, pd.DataFrame())
    res = str(tmp_path / "merged" / "scout_results.csv")
    spec = str(tmp_path / "merged" / "spectra.csv")
    n_r, n_s, n_g = merge_shards([a], res, spec)
    assert n_r == 1 and n_s == 0 and n_g == 1


def test_launch_dry_run_spawns_nothing(tmp_path):
    # Dry run must not spawn, must not write a manifest, and must not refuse on an
    # oversubscribed plan (it is a preview). 8x4=32 cores > 16 would normally fail.
    logs = []
    m = launch(str(tmp_path), mph="m.mph", n_geom=40, na="1.33,1.36", n_shards=8,
               cores_per_shard=4, n_zoom=51, zoom_half_width=0.25,
               nproc=16, avail_ram_gb=17, per_shard_ram_gb=3,
               dry_run=True, log=logs.append)
    assert m["dry_run"] is True and m["n_shards"] == 8
    assert not (tmp_path / "manifest.json").exists()      # nothing written
    assert not any(d.name.startswith("shard") for d in tmp_path.iterdir()
                   if d.is_dir())                          # no shard dirs created
    assert any("dry run" in ln for ln in logs)


def test_shard_dirs_naming(tmp_path):
    ds = shard_dirs(str(tmp_path), 3)
    assert [os.path.basename(d) for d in ds] == ["shard00", "shard01", "shard02"]
