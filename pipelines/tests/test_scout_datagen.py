"""Crash-atomic checkpoint helpers for the adaptive datagen runner (no COMSOL)."""
import os

import pandas as pd
import pytest

from pipelines.scout_datagen import (
    assemble_outputs,
    checkpoint_dir,
    done_geoms_from_checkpoints,
    write_geom_checkpoint,
)


def _res(gg, nas):
    return pd.DataFrame({"geometry_group": gg, "na": nas,
                         "status": ["resolved"] * len(nas)})


def _spec(gg, nas, npts=3):
    rows = [{"geometry_group": gg, "na": na, "sweep_value": v, "neff_imag": 0.1}
            for na in nas for v in range(npts)]
    return pd.DataFrame(rows)


def test_write_then_done_set_and_assemble_roundtrip(tmp_path):
    out = str(tmp_path)
    write_geom_checkpoint(out, "g00_p2.1", _res("g00_p2.1", [1.33, 1.36]),
                          _spec("g00_p2.1", [1.33, 1.36]))
    write_geom_checkpoint(out, "g01_p2.5", _res("g01_p2.5", [1.33]),
                          _spec("g01_p2.5", [1.33]))
    # resume set = both committed geometries
    assert done_geoms_from_checkpoints(out) == {"g00_p2.1", "g01_p2.5"}
    # assemble concatenates the shards
    res_path = os.path.join(out, "scout_results.csv")
    spec_path = os.path.join(out, "spectra.csv")
    n_rows, n_spec = assemble_outputs(out, res_path, spec_path)
    assert n_rows == 3 and n_spec == (2 + 1) * 3
    assert set(pd.read_csv(res_path).geometry_group) == {"g00_p2.1", "g01_p2.5"}


def test_geometry_with_no_spectra_is_still_done_and_skipped_in_assembly(tmp_path):
    # An all-non-resolved geometry writes a results shard but no spectra shard.
    out = str(tmp_path)
    r = pd.DataFrame({"geometry_group": ["g04"], "na": [1.33],
                      "status": ["non_sensing"]})
    write_geom_checkpoint(out, "g04", r, pd.DataFrame())
    assert done_geoms_from_checkpoints(out) == {"g04"}
    assert not os.path.exists(os.path.join(checkpoint_dir(out), "g04.spectra.csv"))
    n_rows, n_spec = assemble_outputs(out, os.path.join(out, "scout_results.csv"),
                                      os.path.join(out, "spectra.csv"))
    assert n_rows == 1 and n_spec == 0


def test_rewrite_is_atomic_replace_not_append(tmp_path):
    # Re-checkpointing a geometry (e.g. after an interrupted attempt) overwrites its
    # shard wholesale -> no duplicate rows.
    out = str(tmp_path)
    write_geom_checkpoint(out, "g07", _res("g07", [1.33, 1.36]),
                          _spec("g07", [1.33, 1.36]))
    write_geom_checkpoint(out, "g07", _res("g07", [1.33, 1.36]),
                          _spec("g07", [1.33, 1.36]))
    shard = pd.read_csv(os.path.join(checkpoint_dir(out), "g07.spectra.csv"))
    assert len(shard) == 2 * 3                      # not doubled
    # no leftover .tmp files
    assert not any(f.endswith(".tmp") for f in os.listdir(checkpoint_dir(out)))


def test_empty_checkpoint_dir_means_fresh_run(tmp_path):
    assert done_geoms_from_checkpoints(str(tmp_path)) == set()
