"""Tests for the Tier-1 parametric contract (src/factory/tier1.py).

Pure logic — no COMSOL/mph. Guards the factory->server boundary: parameter
ranges match the literature grounding (§4a), geometry is genuinely parametric,
and the emitted manifest satisfies the simulation-server Manifest schema.
"""

from __future__ import annotations

import math

import pytest

from model import tier1


# --- geometry: parametric hex lattice -------------------------------------

def test_hex_ring_counts_follow_6r():
    # ring r has 6*r holes; cumulative total is 3*n*(n+1)
    for n in range(1, 5):
        coeffs = tier1.hex_ring_coeffs(n)
        assert len(coeffs) == 3 * n * (n + 1)


def test_first_ring_holes_all_one_pitch_from_centre():
    ring1 = tier1.hex_ring_coeffs(1)
    assert len(ring1) == 6
    for cx, cy in ring1:
        assert math.isclose(math.hypot(cx, cy), 1.0, abs_tol=1e-9)


def test_no_hole_at_centre_solid_core():
    # a solid-core design must leave the centre as silica (no (0,0) hole)
    for cx, cy in tier1.hex_ring_coeffs(3):
        assert not (math.isclose(cx, 0.0, abs_tol=1e-9) and math.isclose(cy, 0.0, abs_tol=1e-9))


def test_hole_features_are_parametric_expressions():
    feats = tier1.hole_features(2)
    assert len(feats) == 18  # 6 + 12
    for f in feats:
        # radius and both coordinates must be expressions in the COMSOL params,
        # never baked numbers — this is what makes the .mph sweepable
        assert f["r"] == "dr*p/2"
        assert f["pos"][0].endswith("*p") and f["pos"][1].endswith("*p")
    tags = [f["tag"] for f in feats]
    assert len(set(tags)) == len(tags)  # unique tags


def test_hex_ring_coeffs_empty_for_zero_rings():
    assert tier1.hex_ring_coeffs(0) == []


# --- manifest: shape + server-schema compatibility ------------------------

def test_manifest_core_shape():
    m = tier1.build_manifest()
    assert m["model_id"] == "tier1_hex_solidcore"
    assert m["study"] == "std1"
    assert m["sweep_parameter"] == "l"
    assert set(m["outputs"]) == {"neff_real", "neff_imag", "core_frac"}


def test_sweep_parameter_is_a_declared_non_geometry_param():
    m = tier1.build_manifest()
    sp = m["sweep_parameter"]
    assert sp in m["parameters"]
    assert m["parameters"][sp]["geometry"] is False  # sweeping must not force a rebuild


def test_mode_selection_references_a_declared_output():
    m = tier1.build_manifest()
    ms = m["mode_selection"]
    assert ms["neff_output"] in m["outputs"]
    # nearest_neff_to_target (the server's implemented strategy) needs a target
    assert ms["strategy"] == "nearest_neff_to_target"
    assert ms["neff_target_expression"]


def test_geometry_vs_material_axis_classification():
    p = tier1.build_manifest()["parameters"]
    assert p["l"]["geometry"] is False and p["na"]["geometry"] is False
    assert p["p"]["geometry"] is True and p["dr"]["geometry"] is True and p["tau"]["geometry"] is True


@pytest.mark.parametrize(
    "name,lo,hi",
    [
        ("l", 0.5, 2.0),     # §4a wavelength window 500-2000 nm
        ("na", 1.30, 1.43),  # §4a analyte RI core band
        ("p", 2.0, 2.5),     # §4a canonical hex pitch
        ("dr", 0.4, 0.8),    # §4a canonical d/Lambda
        ("tau", 30, 60),     # §4a gold thickness, 40 nm centre
    ],
)
def test_ranges_cover_the_literature_grounding(name, lo, hi):
    spec = tier1.build_manifest()["parameters"][name]
    assert spec["min"] <= lo and spec["max"] >= hi, f"{name} range must cover §4a [{lo},{hi}]"


def test_all_param_ranges_well_formed():
    for name, spec in tier1.build_manifest()["parameters"].items():
        assert spec["min"] < spec["max"], name
        assert spec["unit"] in {"um", "nm", "1"}, name


def test_manifest_json_round_trips(tmp_path):
    import json

    path = tier1.write_manifest(tmp_path / "m.json")
    reloaded = json.loads(path.read_text())
    assert reloaded == tier1.build_manifest()
