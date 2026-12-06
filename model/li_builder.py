"""COMSOL builder for the Li et al. 2018 device-validation target.

Reproduces X. Li et al., *Micromachines* 9(12), 640 (2018) -- a hexagonal
solid-core PCF with an **external** gold ring and the analyte outside it. This is
the same concentric topology as :mod:`model.tier1_builder` (silica rod -> gold
ring -> analyte shell + air holes), so it reuses that module's *exact* material
recipe (``SILICA_EPS``, ``GOLD_EPS`` and the Drude-Lorentz/Sellmeier constants in
``_MATERIAL_CONSTANTS`` -- whose ``einf=5.9673, De=1.09`` are the paper's gold
``einf=5.967, De=1.09``). Only the *lattice* differs from Tier-1:

  * a central air hole (``r0 = 0.2 um``) -- Tier-1 is solid-core;
  * TWO rings of UNEQUAL radii (``r1 = 0.4``, ``r2 = 0.6 um``) at fixed radii
    ``d = 2.0 um`` and ``d + Lambda = 3.2 um`` -- Tier-1 is one pitch-scaled ring;
  * the second ring omits TWO opposite "vertex" holes (Fig. 1) -- the asymmetry
    that pushes the core field toward the external gold.

Everything is in micrometres (not pitch units), because the paper's rings are not
a single-pitch hex lattice. The one number the paper does not print -- the silica
outer radius where the gold sits -- is ``R_SIL_UM`` (read from Fig. 1 as a thin
margin beyond the second ring); it is the obvious knob if the smoke-test resonance
lands off the paper's 0.674 um at ``na=1.36``.

A cylindrical PML (outermost ring, filled with the analyte so it matches its
adjacent medium) makes ``imag(neff)`` of the core mode a TRUE confinement loss --
the paper's own method -- so each analyte RI gives a clean single SPR loss peak.
(An earlier absorption-only run without a PML put the na=1.36 resonance in the
right place, ~0.69 um vs the paper's 0.674, but smeared the single peak into a
core-SPP anti-crossing and let spurious boundary modes dominate the high-na
points; the PML fixes both.) The core is a near-solid silica rod (small central
hole), so ``shift=neff1`` still finds it directly, as in Tier-1.

``mph`` is imported only inside :func:`build_and_save`, so this module (and the
geometry helpers) import and unit-test without COMSOL.
"""

from __future__ import annotations

import math

from .tier1_builder import GOLD_EPS, SILICA_EPS, SILICA_INDEX, _MATERIAL_CONSTANTS

# --- Li et al. 2018 geometry (micrometres / nm) ----------------------------
R0_UM = 0.2            # central air-hole radius
R1_UM = 0.4           # first-ring hole radius
R2_UM = 0.6           # second-ring hole radius
D_RING1_UM = 2.0      # first-ring centre distance from fibre centre
LAMBDA_UM = 1.2       # ring1 -> ring2 spacing (the paper's Lambda)
D_RING2_UM = D_RING1_UM + LAMBDA_UM   # = 3.2 um
GOLD_T_NM = 35.0      # external gold-film thickness
SILICA_MARGIN_UM = 0.2   # silica beyond the second-ring holes' outer edge
# silica outer radius (where the gold ring sits) -- NOT printed; read from Fig. 1.
R_SIL_UM = D_RING2_UM + R2_UM + SILICA_MARGIN_UM   # = 4.0 um
T_ANA_UM = 1.5        # analyte-shell thickness (hosts the SPP field)
PML_T_UM = 2.0        # cylindrical-PML thickness (a few visible wavelengths)
CORE_DISK_UM = 1.2    # radius of the core-power-fraction disk (core_frac)

# second-ring azimuths: 12 hex positions (30 deg apart), two OPPOSITE vertices
# omitted -> the upper-left / lower-right gap seen in Fig. 1.
RING2_OMIT_DEG = (150.0, 330.0)

PHYSICS_TAG = "ewfd"
STUDY_TAG = "std1"


def ring_angles_deg(n: int, offset_deg: float = 90.0) -> list[float]:
    """``n`` equally spaced azimuths (degrees), starting at ``offset_deg`` so a
    hole sits at the top (matching the Lambda arrow in Fig. 1)."""
    step = 360.0 / n
    return [(offset_deg + step * k) % 360.0 for k in range(n)]


def li_hole_coeffs() -> list[tuple[float, float, float]]:
    """Air-hole centres and radii in micrometres: ``(cx, cy, r)``.

    Central hole, then the 6-hole first ring, then the second ring (12 hex
    positions minus the two omitted opposite vertices -> 10 holes)."""
    holes: list[tuple[float, float, float]] = [(0.0, 0.0, R0_UM)]  # central hole
    for a in ring_angles_deg(6, offset_deg=90.0):                  # first ring
        rad = math.radians(a)
        holes.append((D_RING1_UM * math.cos(rad), D_RING1_UM * math.sin(rad), R1_UM))
    for a in ring_angles_deg(12, offset_deg=90.0):                 # second ring
        if any(abs(((a - o + 180.0) % 360.0) - 180.0) < 1e-6 for o in RING2_OMIT_DEG):
            continue
        rad = math.radians(a)
        holes.append((D_RING2_UM * math.cos(rad), D_RING2_UM * math.sin(rad), R2_UM))
    return holes


def param_defaults() -> dict[str, str]:
    """COMSOL global parameters: wavelength ``l``, analyte ``na``, gold ``tg`` and
    the derived concentric radii, plus the shared dispersion constants and the
    silica-index study shift ``neff1``."""
    d = {
        "l": "0.674[um]", "na": "1.36", "tg": "%g[nm]" % GOLD_T_NM,
        "Rsil": "%g[um]" % R_SIL_UM,
        "Rgold": "Rsil+tg",
        "tana": "%g[um]" % T_ANA_UM,
        "Rana": "Rsil+tg+tana",
        "tpml": "%g[um]" % PML_T_UM,
        "Rpml": "Rana+tpml",
    }
    d.update(_MATERIAL_CONSTANTS)
    d["neff1"] = SILICA_INDEX
    return d


def core_frac_expr() -> str:
    """Core power fraction within the central silica rod (picks the core mode)."""
    tag = PHYSICS_TAG
    return "intop_all(%s.Poavz*(x^2+y^2<(%g[um])^2))/intop_all(%s.Poavz)" % (
        tag, CORE_DISK_UM, tag)


def build(model, *, neigs: int = 8):
    """Assemble the Li et al. model into an ``mph`` Model (needs ``.java`` + a live
    COMSOL). Returns the same model."""
    tag = PHYSICS_TAG
    j = model.java
    j.component().create("comp1")
    j.component("comp1").geom().create("geom1", 2)
    g = j.component("comp1").geom("geom1")
    g.lengthUnit("um")

    P = j.param()
    for k, v in param_defaults().items():
        P.set(k, v)

    # concentric circles (PML, analyte, gold, silica) outermost-first, then holes
    for ctag, r in [("c_pml", "Rpml"), ("c_ana", "Rana"),
                    ("c_gold", "Rgold"), ("c_sil", "Rsil")]:
        g.feature().create(ctag, "Circle").set("r", r)
    holes = li_hole_coeffs()
    for i, (cx, cy, rh) in enumerate(holes):
        f = g.feature().create("h_%d" % i, "Circle")
        f.set("r", "%g[um]" % rh)
        f.set("pos", ["%g[um]" % cx, "%g[um]" % cy])
    g.run()

    comp = j.component("comp1")

    def ball(name, x, y, r):
        s = comp.selection().create(name, "Ball")
        s.set("posx", x); s.set("posy", y); s.set("r", r)

    def material(mtag, eps, select):
        m = comp.material().create(mtag, "Common")
        dg = m.propertyGroup("def")
        dg.set("relpermittivity", eps)      # complex eps carries metal loss
        dg.set("relpermeability", "1")
        dg.set("electricconductivity", "0")
        select(m)

    # Cylindrical PML on the outer annulus [Rana, Rpml], coordinate-scaled. It is
    # filled with the ANALYTE (its adjacent medium) so it absorbs the radiating
    # field without an index mismatch -- this makes imag(neff) of the core mode a
    # true confinement loss (the paper's method), giving a clean single SPR peak.
    ball("b_pml", "Rana+tpml/2", "0", "tpml/4")
    pml = comp.coordSystem().create("pml1", "PML")
    pml.selection().named("b_pml")
    pml.set("ScalingType", "Cylindrical")
    # physical (non-PML) domains -> the power-fraction integration region
    comp.selection().create("sel_phys", "Complement")
    comp.selection("sel_phys").set("input", ["b_pml"])

    # silica fills everything; air/gold/analyte then override their domains.
    material("m_sil", SILICA_EPS, lambda m: m.selection().all())
    hole_tags = []
    for i, (cx, cy, rh) in enumerate(holes):
        ball("bh_%d" % i, "%g[um]" % cx, "%g[um]" % cy, "%g[um]" % (rh / 2.0))
        hole_tags.append("bh_%d" % i)
    comp.selection().create("sel_holes", "Union")
    comp.selection("sel_holes").set("input", hole_tags)
    material("m_air", "1", lambda m: m.selection().named("sel_holes"))
    ball("b_gold", "Rsil+tg/2", "0", "tg/4")
    material("m_au", GOLD_EPS, lambda m: m.selection().named("b_gold"))
    # analyte fills BOTH the analyte shell and the PML annulus (so the PML matches)
    ball("b_ana", "Rgold+tana/2", "0", "tana/4")
    comp.selection().create("sel_ana", "Union")
    comp.selection("sel_ana").set("input", ["b_ana", "b_pml"])
    material("m_ana", "na^2", lambda m: m.selection().named("sel_ana"))

    # integration over physical (non-PML) domains -> core power fraction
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
    mo.set("shift", "neff1")  # track the silica index or the core mode is missed
    return model


def build_and_save(path, *, client=None, cores=None):
    """Build in a fresh COMSOL session and save the ``.mph`` to ``path``."""
    import mph

    client = client or mph.start(cores=cores)
    model = client.create("li2018_hex_externalgold")
    build(model)
    model.save(str(path))
    return model


if __name__ == "__main__":
    import sys

    out = sys.argv[1] if len(sys.argv) > 1 else "li2018_hex_externalgold.mph"
    build_and_save(out)
    print("saved", out)
