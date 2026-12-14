"""Tests for the shard JVM-recycler."""
from __future__ import annotations

import os

import pipelines.scout_recycle as sr

_GIB = 1024 ** 3


def test_read_lock_missing_stale_and_live(tmp_path):
    d = tmp_path / "shard00"
    d.mkdir()
    assert sr.read_lock(str(d)) is None                      # no lock file
    (d / "shard.lock").write_text("2147483640\n")            # pid that isn't running
    assert sr.read_lock(str(d)) is None                      # stale
    (d / "shard.lock").write_text(f"{os.getpid()}\n")        # a live pid
    assert sr.read_lock(str(d)) == os.getpid()
    (d / "shard.lock").write_text("not-a-pid")
    assert sr.read_lock(str(d)) is None                      # garbage


def _setup(tmp_path, rss_by_pid, lock_by_shard, monkeypatch):
    root = tmp_path / "run"
    for name in lock_by_shard:
        (root / name).mkdir(parents=True)
    monkeypatch.setattr(sr.psutil, "Process", lambda pid: pid)
    monkeypatch.setattr(sr, "jvm_rss_bytes", lambda top: rss_by_pid[top])
    monkeypatch.setattr(sr, "read_lock",
                        lambda d: lock_by_shard[os.path.basename(d)])
    return root


def test_recycle_selects_only_over_threshold(tmp_path, monkeypatch):
    root = _setup(tmp_path,
                  rss_by_pid={111: 8 * _GIB, 222: 5 * _GIB},
                  lock_by_shard={"shard00": 111, "shard01": 222},
                  monkeypatch=monkeypatch)
    picked = sr.recycle(str(root), max_jvm_gb=7.0, dry_run=True)
    assert picked == ["shard00"]                             # 8G over, 5G under


def test_recycle_skips_shards_that_are_not_running(tmp_path, monkeypatch):
    root = _setup(tmp_path,
                  rss_by_pid={111: 9 * _GIB},
                  lock_by_shard={"shard00": 111, "shard01": None},  # shard01 down
                  monkeypatch=monkeypatch)
    assert sr.recycle(str(root), max_jvm_gb=7.0, dry_run=True) == ["shard00"]


def test_recycle_kills_and_clears_the_lock(tmp_path, monkeypatch):
    root = _setup(tmp_path,
                  rss_by_pid={111: 9 * _GIB},
                  lock_by_shard={"shard00": 111},
                  monkeypatch=monkeypatch)
    (root / "shard00" / "shard.lock").write_text("111\n")
    killed = []
    monkeypatch.setattr(sr, "kill_tree", lambda top, log=print: killed.append(top))
    done = sr.recycle(str(root), max_jvm_gb=7.0, dry_run=False)
    assert done == ["shard00"]
    assert killed == [111]                                   # the tree was killed
    assert not (root / "shard00" / "shard.lock").exists()    # stale lock cleared


def test_report_shows_per_shard_rss_and_total(tmp_path, monkeypatch):
    root = _setup(tmp_path,
                  rss_by_pid={111: 6 * _GIB, 222: 4 * _GIB},
                  lock_by_shard={"shard00": 111, "shard01": 222, "shard02": None},
                  monkeypatch=monkeypatch)
    line = sr.report(str(root))
    assert "shard00=6.0G" in line and "shard01=4.0G" in line
    assert "shard02=-" in line                               # down shard shown, not summed
    assert "jvm_total=10.0G" in line                         # only running shards summed
    # system fields are present (values come from the live host, so just check keys)
    assert "avail=" in line and "swap=" in line
