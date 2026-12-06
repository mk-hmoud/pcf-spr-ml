"""Parametric Tier-1 PCF-SPR COMSOL model builder.

Assembles the ONE validated parametric .mph that the simulation-server
mass-produces (see photonics-designer docs/dataset-design.md §9.3): a solid-core
hexagonal PCF with an external gold ring, driven entirely by the COMSOL global
parameters ``p`` (pitch), ``dr`` (d/Lambda), ``tau`` (gold thickness),
``na`` (analyte RI) and ``l`` (wavelength). The server sweeps ``l`` and sets
``p``/``dr``/``tau``/``na`` per job; the geometry rebuilds parametrically because
every hole position/size is a COMSOL expression in ``p``/``dr``.

Physics recipe (hard-won — see the ``comsol-ewfd-material-recipe`` memory):
  * ``ewfd`` ``wee1`` ``DisplacementFieldModel = RelativePermittivity``;
  * every material defines ``relpermittivity`` (complex, so metal loss rides in
    it), ``relpermeability = 1`` and ``electricconductivity = 0``;
  * gold via a Drude-Lorentz complex permittivity, silica via Sellmeier;
  * a mode-analysis study whose ``shift`` tracks the silica index ``neff1``
    (otherwise the eigensolver misses the fundamental core mode);
  * ``intop_all`` integrates power so the manifest's ``core_frac`` output
    (fraction of power within a central disk) can identify the core mode offline.

Tuned geometry: ``N_RINGS = 1`` with the gold ring at ``r_clad = 1.4*p`` puts the
gold close enough to the core for a strong SPR resonance (~45k dB/m) that
red-shifts with ``na`` (~1.7k nm/RIU). Gold beyond ~2.4 pitches gives no coupling;
``r_clad <= 1.3*p`` is degenerate (holes reach the cladding edge).

A cylindrical PML (outermost ring ``[r_ana, r_pml]``, filled with the analyte so
it matches its adjacent medium) makes ``imag(neff)`` a TRUE confinement loss
(radiation + SPR), not the SPR absorption alone that the no-PML model gave. The
recipe is the one validated on the Li et al. 2018 device (``model/li_builder.py``):
a ``PML`` coordinate system with ``ScalingType='Cylindrical'`` on the annulus, and
``intop_all`` (hence ``core_frac``) integrated over the physical (non-PML) domains.

``mph`` is imported only inside :func:`build_and_save`, so this module (and
:func:`param_defaults`) is importable and unit-testable without COMSOL.
"""

from __future__ import annotations

from . import tier1

# --- tuned geometry factors (multiples of the pitch p) ---------------------
R_CLAD_FACTOR = 1.4     # gold-ring radius / pitch  (tuned for strong SPR coupling)
T_ANA_FACTOR = 0.6      # analyte-shell thickness / pitch
T_PML_FACTOR = 0.8      # cylindrical-PML thickness / pitch (full confinement loss)
CORE_DISK_FACTOR = 0.6  # radius of the core-power-fraction disk / pitch

# --- material dispersion constants (COMSOL global-parameter values) --------
# fused-silica Sellmeier + gold Drude-Lorentz
_MATERIAL_CONSTANTS = {
    "A1": "0.6961663", "A2": "0.4079426", "A3": "0.8974794",
    "B1": "0.004679[um^2]", "B2": "0.01351[um^2]", "B3": "97.934[um^2]",
    "einf": "5.9673", "omgD": "2*pi*2113.6[THz]", "ID": "2*pi*15.92[THz]",
    "De": "1.09", "gl": "2*pi*104.86[THz]", "rl": "2*pi*650.7[THz]",
}

# COMSOL expressions (reference the constants above + the wavelength l)
SILICA_INDEX = "sqrt(1 + A1*l^2/(l^2-B1) + A2*l^2/(l^2-B2) + A3*l^2/(l^2-B3))"
SILICA_EPS = "1 + A1*l^2/(l^2-B1) + A2*l^2/(l^2-B2) + A3*l^2/(l^2-B3)"
GOLD_EPS = (
    "einf - omgD^2/((2*pi*c_const/l)*((2*pi*c_const/l)+i*ID)) "
    "- De*rl^2/(((2*pi*c_const/l)^2-rl^2)+i*gl*(2*pi*c_const/l))"
)


def param_defaults() -> dict[str, str]:
    """The COMSOL global parameters and default values — a representative
    in-range geometry. The server overrides ``p``/``dr``/``tau``/``na``/``l``
    per job; the rest (derived radii, dispersion constants, ``neff1``) stay."""
    d = {
        "p": "2.3[um]", "dr": "0.6", "tau": "40[nm]", "l": "0.6[um]", "na": "1.33",
        "r_clad": "%g*p" % R_CLAD_FACTOR, "t_ana": "%g*p" % T_ANA_FACTOR,
        "r_gold": "r_clad+tau", "r_ana": "r_clad+tau+t_ana",
        "t_pml": "%g*p" % T_PML_FACTOR, "r_pml": "r_ana+t_pml",
        # Bulk mesh cap. Convergence study (2026-12-06, scratch mesh_conv.py; two
        # geometries at resonance): CL changes <0.1% from p/6 to p/32 -- the
        # geometry-conforming mesh resolves the thin gold regardless of bulk hmax,
        # so the solution is mesh-independent. p/10 chosen: converged with margin,
        # ~35% fewer elements than p/15.
        "hmax": "p/10",
    }
    d.update(_MATERIAL_CONSTANTS)
    d["neff1"] = SILICA_INDEX  # study shift + mode_selection target
    return d


def core_frac_expr() -> str:
    """The ``core_frac`` output expression (must match ``tier1.OUTPUTS``)."""
    tag = tier1.PHYSICS_TAG
    return "intop_all(%s.Poavz*(x^2+y^2<(%g*p)^2))/intop_all(%s.Poavz)" % (
        tag, CORE_DISK_FACTOR, tag,
    )


def build(model, *, neigs: int = 8):
    """Assemble the full parametric Tier-1 model into an ``mph`` Model (which
    must expose ``.java``). Returns the same model. Requires a live COMSOL."""
    tag = tier1.PHYSICS_TAG
    j = model.java
    j.component().create("comp1")
    j.component("comp1").geom().create("geom1", 2)
    g = j.component("comp1").geom("geom1")
    g.lengthUnit("um")

    P = j.param()
    for k, v in param_defaults().items():
        P.set(k, v)

    # geometry: concentric circles (PML, analyte, gold, cladding) + hex air holes
    for ctag, r in [("c_pml", "r_pml"), ("c_ana", "r_ana"),
                    ("c_gold", "r_gold"), ("c_clad", "r_clad")]:
        g.feature().create(ctag, "Circle").set("r", r)
    holes = tier1.hex_ring_coeffs()  # solid-core hex, N_RINGS rings, no centre hole
    for i, (cx, cy) in enumerate(holes):
        f = g.feature().create("h_%d" % i, "Circle")
        f.set("r", "dr*p/2")
        f.set("pos", ["%.6f*p" % cx, "%.6f*p" % cy])
    g.run()

    comp = j.component("comp1")

    def ball(name, x, y, r):
        s = comp.selection().create(name, "Ball")
        s.set("posx", x); s.set("posy", y); s.set("r", r)

    def material(mtag, eps, select):
        m = comp.material().create(mtag, "Common")
        d = m.propertyGroup("def")
        d.set("relpermittivity", eps)      # complex eps carries metal loss
        d.set("relpermeability", "1")
        d.set("electricconductivity", "0")
        select(m)

    # Cylindrical PML on the outer annulus [r_ana, r_pml], coordinate-scaled and
    # filled with the ANALYTE (its adjacent medium) so it absorbs the radiating
    # field without an index mismatch. This makes imag(neff) a TRUE confinement
    # loss (radiation + SPR), not SPR absorption alone. Pick it by an interior pt.
    ball("b_pml", "r_ana+t_pml/2", "0", "t_pml/4")
    pml = comp.coordSystem().create("pml1", "PML")
    pml.selection().named("b_pml")
    pml.set("ScalingType", "Cylindrical")
    # physical (non-PML) domains -> the power-fraction integration region
    comp.selection().create("sel_phys", "Complement")
    comp.selection("sel_phys").set("input", ["b_pml"])

    # silica fills everything, then air/gold/analyte override their domains
    material("m_sil", SILICA_EPS, lambda m: m.selection().all())
    hole_tags = []
    for i, (cx, cy) in enumerate(holes):
        ball("bh_%d" % i, "%.6f*p" % cx, "%.6f*p" % cy, "dr*p/4")
        hole_tags.append("bh_%d" % i)
    comp.selection().create("sel_holes", "Union")
    comp.selection("sel_holes").set("input", hole_tags)
    material("m_air", "1", lambda m: m.selection().named("sel_holes"))
    ball("b_gold", "r_clad+tau/2", "0", "tau/4")
    material("m_au", GOLD_EPS, lambda m: m.selection().named("b_gold"))
    # analyte fills BOTH the analyte shell and the PML annulus (so the PML matches)
    ball("b_ana", "r_gold+t_ana/2", "0", "t_ana/4")
    comp.selection().create("sel_ana", "Union")
    comp.selection("sel_ana").set("input", ["b_ana", "b_pml"])
    material("m_ana", "na^2", lambda m: m.selection().named("sel_ana"))

    # integration over physical (non-PML) domains -> core power fraction (core_frac)
    comp.cpl().create("intop_all", "Integration").selection().named("sel_phys")

    phys = comp.physics().create(tag, "ElectromagneticWavesFrequencyDomain", "geom1")
    phys.selection().all()
    phys.feature("wee1").set("DisplacementFieldModel", "RelativePermittivity")

    msh = comp.mesh().create("mesh1", "geom1")
    msh.create("ft", "FreeTri")
    msh.feature("size").set("custom", "on")   # bulk element-size cap -> `hmax`
    msh.feature("size").set("hmax", "hmax")
    msh.run()

    st = j.study().create(tier1.STUDY_TAG)
    st.create("mode", "ModeAnalysis")
    mo = st.feature("mode")
    mo.set("modeFreq", "c_const/l")
    mo.set("neigs", str(neigs))
    mo.set("shift", "neff1")  # track the silica index or the core mode is missed
    return model


def build_and_save(path, *, client=None, cores=None):
    """Build the model in a fresh COMSOL session and save the ``.mph`` to ``path``."""
    import mph

    client = client or mph.start(cores=cores)
    model = client.create("tier1_hex_solidcore")
    build(model)
    model.save(str(path))
    return model


if __name__ == "__main__":
    import sys

    out = sys.argv[1] if len(sys.argv) > 1 else "tier1_hex_solidcore.mph"
    build_and_save(out)
    print("saved", out)
