"""Tests for the pitch-stratified, yield-weighted geometry sampler."""
from __future__ import annotations

import pytest

from pipelines.geometry_sampling import (
    BOX_HI,
    BOX_LO,
    PITCH_STRATA,
    allocate,
    stratified_geometries,
)


# --------------------------------------------------------------------------- #
# allocate
# --------------------------------------------------------------------------- #
def test_allocate_sums_to_n():
    for n in (1, 7, 40, 256, 1000):
        a = allocate(n, [0.6, 0.25, 0.15])
        assert sum(a) == n and all(x >= 0 for x in a)


def test_allocate_respects_weight_order():
    a = allocate(100, [0.6, 0.25, 0.15])
    assert a[0] > a[1] > a[2]
    assert a == [60, 25, 15]


def test_allocate_rejects_nonpositive_weights():
    with pytest.raises(ValueError):
        allocate(10, [0.0, 0.0])


# --------------------------------------------------------------------------- #
# stratified_geometries
# --------------------------------------------------------------------------- #
def test_length_and_unique_stable_indices():
    g = stratified_geometries(64)
    assert len(g) == 64
    names = [d["geometry_group"] for d in g]
    assert len(set(names)) == 64
    # global index embedded in order 0..n-1
    assert names[0].startswith("g000_") and names[-1].startswith("g063_")


def test_determinism_same_seed():
    assert stratified_geometries(50, seed=7) == stratified_geometries(50, seed=7)


def test_different_seed_changes_points():
    assert stratified_geometries(50, seed=1) != stratified_geometries(50, seed=2)


def test_points_stay_inside_the_box_and_dr_cap():
    for d in stratified_geometries(128):
        assert BOX_LO[0] <= d["p"] <= BOX_HI[0]
        assert BOX_LO[1] <= d["dr"] <= BOX_HI[1] < 0.8   # holes inside r_clad
        assert BOX_LO[2] <= d["tau"] <= BOX_HI[2]


def test_pitch_respects_strata_bounds_and_weighting():
    n = 200
    g = stratified_geometries(n)
    core = [d for d in g if d["p"] >= 2.2]
    transition = [d for d in g if 2.0 <= d["p"] < 2.2]
    explore = [d for d in g if d["p"] < 2.0]
    # counts follow the default 60/25/15 allocation
    assert len(core) == allocate(n, [s[2] for s in PITCH_STRATA])[0]
    assert len(core) > len(transition) > len(explore)
    # the productive core gets the majority of the samples
    assert len(core) / n == pytest.approx(0.60, abs=0.01)
    # and the small-pitch corner still gets real coverage (not token)
    assert len(explore) >= 0.10 * n


def test_more_density_than_uniform_in_core():
    # Core pitch band [2.2, 2.6] is half the pitch range; uniform would give ~50%.
    # The weighting must put strictly more than that in the core.
    g = stratified_geometries(200)
    core_frac = sum(d["p"] >= 2.2 for d in g) / len(g)
    assert core_frac > 0.5


def test_prefix_is_representative():
    # The strata must be INTERLEAVED, not emitted in contiguous blocks: any prefix
    # of the list should hold all three pitch bands in ~their target proportions,
    # so a partially-finished run is an unbiased subsample (not all high-pitch).
    n = 200
    g = stratified_geometries(n)
    for k in (40, 100, 160):  # early, middle, late prefixes
        head = g[:k]
        core = sum(d["p"] >= 2.2 for d in head)
        transition = sum(2.0 <= d["p"] < 2.2 for d in head)
        explore = sum(d["p"] < 2.0 for d in head)
        # every band present well before the run ends
        assert core > 0 and transition > 0 and explore > 0
        # proportions track the 60/25/15 target within a tolerance that allows
        # the discreteness of a short prefix
        assert core / k == pytest.approx(0.60, abs=0.12)
        assert transition / k == pytest.approx(0.25, abs=0.10)
        assert explore / k == pytest.approx(0.15, abs=0.08)


def test_interleave_preserves_the_full_set():
    # Reordering must not change which points are drawn: the full set is identical
    # to the per-stratum draws, only the order (and embedded gi) differs.
    n = 128
    g = stratified_geometries(n)
    pts = sorted((d["p"], d["dr"], d["tau"]) for d in g)
    assert len(pts) == n and len(set(pts)) == n


def test_interleaved_and_legacy_have_the_same_point_set():
    # interleave only reorders -- the two modes must draw exactly the same points.
    n = 200
    il = sorted((d["p"], d["dr"], d["tau"])
                for d in stratified_geometries(n, interleave=True))
    legacy = sorted((d["p"], d["dr"], d["tau"])
                    for d in stratified_geometries(n, interleave=False))
    assert il == legacy


def test_legacy_order_is_contiguous_blocks():
    # interleave=False must keep the frozen core->transition->explore layout: an
    # in-flight run started under it resumes by geometry_group name and partitions
    # shards by index, so this order must never drift (would corrupt resume).
    g = stratified_geometries(200, interleave=False)
    pitches = [d["p"] for d in g]
    core_end = sum(p >= 2.2 for p in pitches)
    trans_end = core_end + sum(2.0 <= p < 2.2 for p in pitches)
    # all core first, then all transition, then all explore -- strictly blocked
    assert all(p >= 2.2 for p in pitches[:core_end])
    assert all(2.0 <= p < 2.2 for p in pitches[core_end:trans_end])
    assert all(p < 2.0 for p in pitches[trans_end:])


def test_legacy_prefix_is_biased_interleaved_prefix_is_not():
    # The regression this fix targets: a legacy prefix is all high-pitch, while an
    # interleaved prefix of the same length already covers the low-pitch corner.
    n = 200
    legacy = stratified_geometries(n, interleave=False)
    il = stratified_geometries(n, interleave=True)
    assert all(d["p"] >= 2.2 for d in legacy[:60])          # biased head
    assert any(d["p"] < 2.0 for d in il[:60])               # explore present early
