"""Unit tests for the single-core (Malakar et al. 2025) COMSOL builder.

No COMSOL needed; the live build/solve is validated on the COMSOL host. These
guard the pure-Python geometry layout + parameter contract.
"""
from __future__ import annotations

from model import singlecore_builder as b


def test_hole_coeffs_omit_only_the_channel_footprint():
    holes = b.hole_coeffs()
    # 6 inner + 12 outer, minus the few that fall under the top U-channel
    assert 0 < len(holes) < b.N_RING1 + b.N_RING2
    w_half = (b.CHANNEL_W_UM / b.PITCH_UM) / 2.0
    rh = b.HOLE_R_UM / b.PITCH_UM
    for cx, cy in holes:
        assert not (cy > 0.0 and abs(cx) < w_half + rh)   # none under the channel


def test_param_defaults_cover_sweep_and_geometry_params():
    pd = b.param_defaults()
    for name in ("p", "rh", "R", "tau", "tv", "wch", "tpml", "nv", "na", "l",
                 "y_bot", "y_top"):
        assert name in pd, name
    assert "neff1" in pd           # study shift / core-mode target
    assert "einf" in pd            # gold Drude-Lorentz constants carried over


def test_core_frac_expr_is_a_power_fraction():
    e = b.core_frac_expr()
    assert e.startswith("intop_all(")
    assert "Poavz" in e and "x^2+y^2" in e


def test_channel_shells_have_positive_width():
    # innermost (analyte) stadium must stay open after insetting V2O5 + gold
    inner_half_um = b.CHANNEL_W_UM / 2.0 - (b.V2O5_T_NM + b.GOLD_T_NM) / 1000.0
    assert inner_half_um > 0.0
