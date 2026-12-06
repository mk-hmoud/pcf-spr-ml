"""No-COMSOL unit tests for the Li et al. 2018 builder geometry helpers."""

import math

from model import li_builder as lb


def test_li_hole_coeffs_counts_and_rings():
    holes = lb.li_hole_coeffs()
    # 1 central + 6 first-ring + (12 - 2 omitted) second-ring = 17
    assert len(holes) == 17

    # central hole at the origin with r0
    cx, cy, r = holes[0]
    assert (cx, cy) == (0.0, 0.0)
    assert r == lb.R0_UM

    ring1 = [h for h in holes[1:] if abs(math.hypot(h[0], h[1]) - lb.D_RING1_UM) < 1e-9]
    ring2 = [h for h in holes[1:] if abs(math.hypot(h[0], h[1]) - lb.D_RING2_UM) < 1e-9]
    assert len(ring1) == 6
    assert len(ring2) == 10
    assert all(abs(r - lb.R1_UM) < 1e-12 for _, _, r in ring1)
    assert all(abs(r - lb.R2_UM) < 1e-12 for _, _, r in ring2)


def test_second_ring_omits_two_opposite_vertices():
    holes = lb.li_hole_coeffs()
    ring2_ang = sorted(
        round(math.degrees(math.atan2(cy, cx)) % 360.0)
        for cx, cy, r in holes
        if abs(math.hypot(cx, cy) - lb.D_RING2_UM) < 1e-9
    )
    for omit in lb.RING2_OMIT_DEG:
        assert round(omit) not in ring2_ang
    # the omitted pair is opposite (180 deg apart)
    a, b = lb.RING2_OMIT_DEG
    assert abs(((a - b) % 360.0) - 180.0) < 1e-6


def test_param_defaults_cover_sweep_geometry_and_materials():
    d = lb.param_defaults()
    for key in ("l", "na", "tg", "Rsil", "Rgold", "Rana", "neff1"):
        assert key in d
    # concentric radii build outward from the silica surface
    assert d["Rgold"] == "Rsil+tg"
    assert d["Rana"] == "Rsil+tg+tana"
    # shared dispersion constants are carried in (gold + silica)
    assert d["einf"] == "5.9673"
    assert d["De"] == "1.09"


def test_core_frac_expr_is_a_power_fraction():
    expr = lb.core_frac_expr()
    assert expr.count("intop_all(") == 2
    assert "Poavz" in expr
    assert expr.startswith("intop_all(")
    assert "/intop_all(" in expr
