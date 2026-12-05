"""COMSOL builder for the Malakar et al. 2025 single-core PCF-SPR device.

Device-level VALIDATION target (see ``analysis/validation/benchmark.py`` ->
``SINGLE_CORE_MALAKAR_2025``, arXiv:2510.17283): a solid-core silica rod in a
*circular* lattice of two air-hole rings, with a U-shaped analyte microchannel
cut from the top whose wall is lined by a thin gold film over a thinner V2O5
adhesion layer (silica | V2O5 | gold | analyte, from the wall inward).

This is a SEPARATE geometry from the tuned Tier-1 hex model, so it lives in its
own builder; it deliberately REUSES the hard-won material recipe and study setup
from :mod:`model.tier1_builder` (same complex-permittivity materials, same
``ewfd`` mode analysis with ``shift='neff1'``), because those are already
validated (gold = Johnson&Christy-matched Drude-Lorentz, silica = Malitson) and
this paper's gold/silica models are *identical* to ours.

APPROXIMATE REPRODUCTION (documented in the ReferenceDevice):
  * the U-channel topology is only schematic in the paper's Fig. 1(a); here it is
    a "stadium" (rectangle + semicircular bottom) open at the top, sized by the
    stated 6 um opening, with its bottom depth ``y_bot`` a tunable parameter;
  * the V2O5 index is a tunable constant ``nv`` (its Cauchy coefficients are not
    printed in the paper) -- a 15 nm secondary layer;
  * a cylindrical PML IS included here (unlike Tier-1): the rod has a thick bare
    outer-silica ring that would otherwise trap spurious cladding modes near the
    silica index and hide the core mode, so the PML is needed just to find the
    core mode. (It also makes the confinement-loss magnitude meaningful, though
    validation only relies on the resonance wavelength + sensitivity.)

Geometry is driven by COMSOL global parameters so the server can sweep ``na``
and ``l`` and rebuild parametrically, exactly like Tier-1. ``mph`` is imported
only inside :func:`build_and_save`, so this module is importable/testable without
COMSOL.
"""

from __future__ import annotations

import math

from .tier1_builder import (
    GOLD_EPS,
    SILICA_EPS,
    SILICA_INDEX,
    _MATERIAL_CONSTANTS,
)

PHYSICS_TAG = "ewfd"
STUDY_TAG = "std1"

# --- geometry factors (paper's optimized set; see ReferenceDevice) ----------
PITCH_UM = 6.0          # Lambda
HOLE_R_UM = 2.5         # air-hole radius r
# The paper's physical rod is R=33 um, but the core mode is defined by the two
# hole rings (outer holes reach ~14.5 um) and never reaches the far substrate.
# A 33 um rod leaves a 21 um bare-silica ring that traps hundreds of spurious
# leaky slab modes and hides the core mode, so we TRUNCATE the domain: PML just
# outside the guiding structure. This changes nothing about the resonance
# wavelength / sensitivity (phase-matching), only the paper's absolute loss.
CLAD_R_UM = 16.0        # truncated modeling radius (just outside the outer ring)
GOLD_T_NM = 40.0        # gold film thickness
V2O5_T_NM = 15.0        # V2O5 adhesion-layer thickness
CHANNEL_W_UM = 6.0      # U-channel opening width
V2O5_INDEX = 2.1        # constant approximation (Cauchy coeffs not in paper)

# tunable placement (multiples of pitch): channel-bottom depth from the core and
# the core-power disk used for core_frac. y_bot sets the gold-to-core distance
# (the SPR coupling knob, analogous to Tier-1's r_clad=1.4*p).
Y_BOT_FACTOR = 1.3      # channel-bottom centre at y = Y_BOT_FACTOR * p
CORE_DISK_FACTOR = 1.0  # core-power-fraction disk radius / pitch
N_RING1 = 6             # inner ring hole count (circular lattice, rho=p)
N_RING2 = 12            # outer ring hole count (rho=2p)


def _ring_holes(n: int, radius_factor: float) -> list[tuple[float, float]]:
    """``n`` hole centres (in units of pitch ``p``) evenly spaced on a ring of
    radius ``radius_factor*p``, starting on the +x axis."""
    return [(radius_factor * math.cos(2 * math.pi * k / n),
             radius_factor * math.sin(2 * math.pi * k / n)) for k in range(n)]


def hole_coeffs() -> list[tuple[float, float]]:
    """Air-hole centres (in units of ``p``) for the 2-ring circular lattice,
    with holes that fall under the top U-channel footprint omitted.

    The channel occupies the upper region |x| < w/2 (+ a hole radius of margin)
    with y > 0; holes there are removed so the analyte reaches the core without
    air holes in between (the paper's stated design)."""
    holes = _ring_holes(N_RING1, 1.0) + _ring_holes(N_RING2, 2.0)
    w_half = (CHANNEL_W_UM / PITCH_UM) / 2.0          # channel half-width in p-units
    rh = HOLE_R_UM / PITCH_UM                          # hole radius in p-units
    keep = []
    for cx, cy in holes:
        under_channel = (cy > 0.0) and (abs(cx) < w_half + rh)
        if not under_channel:
            keep.append((cx, cy))
    return keep


def param_defaults() -> dict[str, str]:
    """COMSOL global parameters + defaults. The server overrides ``na``/``l``
    per job; geometry rebuilds from ``p`` and the derived expressions."""
    d = {
        "p": "%g[um]" % PITCH_UM,
        "rh": "%g[um]" % HOLE_R_UM,
        "R": "%g[um]" % CLAD_R_UM,
        "tau": "%g[nm]" % GOLD_T_NM,
        "tv": "%g[nm]" % V2O5_T_NM,
        "wch": "%g[um]" % CHANNEL_W_UM,
        "tpml": "9[um]",            # PML thickness (paper's value)
        "nv": "%g" % V2O5_INDEX,
        "na": "1.36",
        "l": "2.0[um]",
        "y_bot": "%g*p" % Y_BOT_FACTOR,
        "y_top": "0.97*R",          # channel open near the silica top edge
    }
    d.update(_MATERIAL_CONSTANTS)
    d["neff1"] = SILICA_INDEX       # study shift + mode-selection target
    return d


def core_frac_expr() -> str:
    """``core_frac`` output expression (power fraction within the core disk)."""
    return ("intop_all(%s.Poavz*(x^2+y^2<(%g*p)^2))/intop_all(%s.Poavz)"
            % (PHYSICS_TAG, CORE_DISK_FACTOR, PHYSICS_TAG))


def build(model, *, neigs: int = 8):
    """Assemble the single-core model into an ``mph`` Model (needs ``.java`` and a
    live COMSOL). Returns the same model."""
    tag = PHYSICS_TAG
    j = model.java
    j.component().create("comp1")
    j.component("comp1").geom().create("geom1", 2)
    g = j.component("comp1").geom("geom1")
    g.lengthUnit("um")

    P = j.param()
    for k, v in param_defaults().items():
        P.set(k, v)

    # --- geometry ---------------------------------------------------------
    # PML annulus [R, R+tpml] outside the silica rod [0, R]. The bare outer
    # silica ring (holes stop at 2*p) otherwise traps spurious cladding modes
    # near the silica index and hides the core mode; the PML absorbs them.
    g.feature().create("c_pml", "Circle").set("r", "R+tpml")
    # silica rod
    g.feature().create("c_clad", "Circle").set("r", "R")

    # air holes (circular 2-ring lattice, channel footprint omitted)
    holes = hole_coeffs()
    for i, (cx, cy) in enumerate(holes):
        f = g.feature().create("h_%d" % i, "Circle")
        f.set("r", "rh")
        f.set("pos", ["%.6f*p" % cx, "%.6f*p" % cy])

    # U-channel as three nested stadia (rect + bottom semicircle), insetting by
    # the V2O5 then the gold thickness, so the partitioned domains are, from the
    # silica wall inward: V2O5 shell, gold shell, analyte fill.
    #   S0 (wall)    : width wch,            bottom circle r = wch/2
    #   S1 (=S0 - tv): width wch-2*tv,       bottom circle r = wch/2 - tv
    #   S2 (=S1 - tau): width wch-2*(tv+tau), bottom circle r = wch/2 - (tv+tau)
    def stadium(prefix, half_w, circ_r):
        rc = g.feature().create(prefix + "_r", "Rectangle")
        rc.set("base", "center")
        rc.set("size", ["2*(%s)" % half_w, "(y_top)-(y_bot)"])
        rc.set("pos", ["0", "(y_bot+(y_top))/2"])
        cc = g.feature().create(prefix + "_c", "Circle")
        cc.set("r", circ_r)
        cc.set("pos", ["0", "y_bot"])

    stadium("s0", "wch/2", "wch/2")
    stadium("s1", "wch/2-tv", "wch/2-tv")
    stadium("s2", "wch/2-tv-tau", "wch/2-tv-tau")
    g.run()

    comp = j.component("comp1")

    def ball(name, x, y, r):
        s = comp.selection().create(name, "Ball")
        s.set("posx", x)
        s.set("posy", y)
        s.set("r", r)

    def material(mtag, eps, select):
        m = comp.material().create(mtag, "Common")
        d = m.propertyGroup("def")
        d.set("relpermittivity", eps)       # complex eps carries metal loss
        d.set("relpermeability", "1")
        d.set("electricconductivity", "0")
        select(m)

    # PML: a cylindrical perfectly-matched layer on the outer annulus (silica
    # material, coordinate-scaled). Pick the annulus by a point inside it.
    ball("b_pml", "R+tpml/2", "0", "tpml/4")
    pml = comp.coordSystem().create("pml1", "PML")
    pml.selection().named("b_pml")
    pml.set("ScalingType", "Cylindrical")

    # physical (non-PML) domains, for the power-fraction integration
    comp.selection().create("sel_phys", "Complement")
    comp.selection("sel_phys").set("input", ["b_pml"])

    # silica fills everything, then air / V2O5 / gold / analyte override domains
    material("m_sil", SILICA_EPS, lambda m: m.selection().all())

    hole_tags = []
    for i, (cx, cy) in enumerate(holes):
        ball("bh_%d" % i, "%.6f*p" % cx, "%.6f*p" % cy, "rh/2")
        hole_tags.append("bh_%d" % i)
    comp.selection().create("sel_holes", "Union")
    comp.selection("sel_holes").set("input", hole_tags)
    material("m_air", "1", lambda m: m.selection().named("sel_holes"))

    # pick each channel shell by a point that lands inside it, on the -y side of
    # the bottom circle (distance from (0,y_bot) given below).
    ball("b_v2o5", "0", "y_bot-(wch/2-tv/2)", "tv/4")       # in V2O5 shell
    material("m_v2o5", "nv^2", lambda m: m.selection().named("b_v2o5"))
    ball("b_gold", "0", "y_bot-(wch/2-tv-tau/2)", "tau/4")  # in gold shell
    material("m_au", GOLD_EPS, lambda m: m.selection().named("b_gold"))
    ball("b_ana", "0", "y_bot", "wch/8")                    # channel interior (analyte)
    material("m_ana", "na^2", lambda m: m.selection().named("b_ana"))

    # integration over physical domains (not the PML) -> core power fraction
    comp.cpl().create("intop_all", "Integration").selection().named("sel_phys")

    phys = comp.physics().create(tag, "ElectromagneticWavesFrequencyDomain", "geom1")
    phys.selection().all()
    phys.feature("wee1").set("DisplacementFieldModel", "RelativePermittivity")

    msh = comp.mesh().create("mesh1", "geom1")
    msh.create("ft", "FreeTri")
    msh.run()

    st = j.study().create(STUDY_TAG)
    st.create("mode", "ModeAnalysis")
    mo = st.feature("mode")
    mo.set("modeFreq", "c_const/l")
    mo.set("neigs", str(neigs))
    mo.set("shift", "neff1")        # track silica index or the core mode is missed
    return model


def build_and_save(path, *, client=None, cores=None):
    """Build in a fresh COMSOL session and save the ``.mph`` to ``path``."""
    import mph

    client = client or mph.start(cores=cores)
    model = client.create("singlecore_malakar2025")
    build(model)
    model.save(str(path))
    return model


if __name__ == "__main__":
    import sys

    out = sys.argv[1] if len(sys.argv) > 1 else "singlecore_malakar2025.mph"
    build_and_save(out)
    print("saved", out)
