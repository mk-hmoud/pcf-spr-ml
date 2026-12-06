"""Tier-1 parametric PCF-SPR model contract (the factory->server boundary).

This is the single source of truth for the Tier-1 model's *parameters*, its
*geometry layout*, and the *simulation-server manifest* that pairs with the
.mph the builder emits. It imports nothing from COMSOL/mph, so it is fully
unit-testable off the VM.

Design (photonics-designer docs/dataset-design.md §2, §4a, §9.3):
  - Topology: solid-core hexagonal lattice (no central hole — the core is the
    central silica rod), N rings of equal-diameter air holes, with an external
    gold ring (the SPR layer) and an analyte shell + PML outside it.
  - Continuous axes the server sweeps/sets, with ranges grounded in the E1
    device literature (§4a):
        l   wavelength  [um]  0.5 .. 2.2   (the in-COMSOL sweep axis)
        na  analyte RI  [1]   1.30 .. 1.45
        p   pitch       [um]  1.8 .. 2.6   (build envelope >= canonical 2.0-2.5)
        dr  d/Lambda    [1]   0.35 .. 0.85 (build envelope >= canonical 0.4-0.8)
        tau gold thick. [nm]  30 .. 60
  - Geometry is PARAMETRIC: every hole's position and radius is a COMSOL
    expression in `p` and `dr`, so changing `p`/`dr` in the server rebuilds the
    whole lattice. This is what makes it ONE validated parametric model the
    server mass-produces, not a per-sample rebuild.

`l` and `na` are non-geometry (material/solver) params → changing them never
triggers a geometry rebuild in the worker; `p`, `dr`, `tau` are geometry params.
"""

from __future__ import annotations

import json
import math
import pathlib

MODEL_ID = "tier1_hex_solidcore"
N_RINGS = 1
STUDY_TAG = "std1"
PHYSICS_TAG = "ewfd"  # COMSOL "Electromagnetic Waves, Frequency Domain" default tag

# Server-manifest parameter specs: {name: {unit, min, max, geometry}}. The names
# are the exact COMSOL Global Parameter names the builder defines, because the
# server sets them via model.parameter(name, value).
PARAMETERS: dict[str, dict] = {
    "l":   {"unit": "um", "min": 0.5,  "max": 2.2,  "geometry": False},  # wavelength (sweep axis; extended 2.0->2.2 um so large-pitch/thick-gold resonances fit, see docs/lambda-window-scope.md)
    "na":  {"unit": "1",  "min": 1.30, "max": 1.45, "geometry": False},  # analyte refractive index
    "p":   {"unit": "um", "min": 1.8,  "max": 2.6,  "geometry": True},   # lattice pitch Lambda
    "dr":  {"unit": "1",  "min": 0.35, "max": 0.85, "geometry": True},   # hole ratio d/Lambda
    "tau": {"unit": "nm", "min": 30,   "max": 60,   "geometry": True},   # gold film thickness
}

SWEEP_PARAMETER = "l"

# Outputs the server evaluates per eigenmode. core_frac is the per-mode core
# power fraction used to identify the fundamental core mode OFFLINE from the
# stored all-modes data (dataset-design §9.2.1); it relies on integration
# operators intop_core / intop_all the builder defines over the core selection.
OUTPUTS: dict[str, str] = {
    "neff_real": f"real({PHYSICS_TAG}.neff)",
    "neff_imag": f"imag({PHYSICS_TAG}.neff)",
    "core_frac": f"intop_all({PHYSICS_TAG}.Poavz*(x^2+y^2<(0.6*p)^2))/intop_all({PHYSICS_TAG}.Poavz)",
}

# Advisory mode selection: nearest_neff_to_target is the strategy the server
# actually implements today; neff1 (the silica Sellmeier index) is a cheap guess
# for the core-mode effective index. Real core-mode ID is done offline from
# core_frac — so this is only a hint, not a destructive collapse.
MODE_SELECTION = {
    "strategy": "nearest_neff_to_target",
    "neff_output": "neff_real",
    "neff_target_expression": "neff1",
}

# Canonical hole size used to anchor the core-selection radius etc. (the real
# value comes from the swept `dr`); kept here for geometry helpers that need a
# concrete default.
_HEX_MOVE_DIRS = [
    (-0.5,  math.sqrt(3) / 2),
    (-1.0,  0.0),
    (-0.5, -math.sqrt(3) / 2),
    ( 0.5, -math.sqrt(3) / 2),
    ( 1.0,  0.0),
    ( 0.5,  math.sqrt(3) / 2),
]


def hex_ring_coeffs(n_rings: int = N_RINGS) -> list[tuple[float, float]]:
    """Hole centre positions for a solid-core hex lattice, in UNITS OF PITCH
    (i.e. multiply by `p` to get micrometres). Rings 1..n_rings only — no centre
    hole, so the central silica rod is the guiding core. Ring r has 6*r holes;
    the total is 3*n*(n+1)."""
    if n_rings < 1:
        return []
    coeffs: list[tuple[float, float]] = []
    for r in range(1, n_rings + 1):
        cx, cy = float(r), 0.0
        for dx, dy in _HEX_MOVE_DIRS:
            for _ in range(r):
                coeffs.append((cx, cy))
                cx += dx
                cy += dy
    return coeffs


def hole_features(n_rings: int = N_RINGS) -> list[dict]:
    """Each air hole as a PARAMETRIC COMSOL circle feature: position and radius
    are expressions in `p` (pitch) and `dr` (d/Lambda), so a sweep of p or dr
    moves/resizes every hole. This is the heart of the parametric model."""
    feats = []
    for i, (cx, cy) in enumerate(hex_ring_coeffs(n_rings)):
        feats.append(
            {
                "tag": f"h_{i}",
                "pos": (f"{cx:.6f}*p", f"{cy:.6f}*p"),
                "r": "dr*p/2",
            }
        )
    return feats


def build_manifest(model_id: str = MODEL_ID) -> dict:
    """The simulation-server manifest for this model (matches simserver's
    Manifest schema). The server validates every submitted job against it."""
    return {
        "model_id": model_id,
        "description": (
            "Tier-1 validated parametric solid-core hexagonal PCF-SPR (external gold ring). "
            "Continuous axes: pitch p, hole ratio dr=d/Lambda, gold thickness tau, analyte na; "
            "wavelength l swept in-COMSOL. Ranges grounded in photonics-designer "
            "docs/dataset-design.md §4a. All eigenmodes stored; core mode identified offline "
            "via core_frac."
        ),
        "study": STUDY_TAG,
        "parameters": {name: dict(spec) for name, spec in PARAMETERS.items()},
        "sweep_parameter": SWEEP_PARAMETER,
        "outputs": dict(OUTPUTS),
        "mode_selection": dict(MODE_SELECTION),
        "exports": [],
        "timeout_seconds": 900.0,
    }


def manifest_json(model_id: str = MODEL_ID) -> str:
    return json.dumps(build_manifest(model_id), indent=2) + "\n"


def write_manifest(path: str | pathlib.Path) -> pathlib.Path:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(manifest_json())
    return path


if __name__ == "__main__":  # emit the manifest next to the model artifacts
    out = pathlib.Path(__file__).resolve().parent / "manifest" / f"{MODEL_ID}.manifest.json"
    print(f"wrote {write_manifest(out)}")
