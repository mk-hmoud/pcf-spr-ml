"""Unit tests for the Tier-1 COMSOL builder (no COMSOL needed).

Live build/solve is validated separately on the COMSOL host; these guard the
contract the builder must keep in sync with tier1.py.
"""
from __future__ import annotations

from model import tier1, tier1_builder


def test_core_frac_expr_matches_manifest_output():
    # the builder's integration-disk expression must equal what the manifest ships
    assert tier1_builder.core_frac_expr() == tier1.OUTPUTS["core_frac"]


def test_param_defaults_cover_the_server_params():
    pd = tier1_builder.param_defaults()
    for name in ("p", "dr", "tau", "l", "na"):
        assert name in pd, name
    assert "neff1" in pd  # study shift / mode_selection target
    # derived radii present
    assert pd["r_clad"].endswith("*p") and "r_clad" in pd["r_gold"]


def test_gold_is_close_enough_to_couple_but_not_degenerate():
    # tuned finding: >2.4 pitches = no coupling, <=1.3 = holes hit the cladding
    assert 1.3 < tier1_builder.R_CLAD_FACTOR <= 2.4


def test_dispersion_expressions_reference_their_constants():
    assert "einf" in tier1_builder.GOLD_EPS and "/l" in tier1_builder.GOLD_EPS
    assert "A1" in tier1_builder.SILICA_EPS and "l^2" in tier1_builder.SILICA_EPS
    assert tier1_builder.SILICA_INDEX.startswith("sqrt(")
