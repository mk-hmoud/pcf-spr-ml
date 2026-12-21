# Scientific Ground-Truth Register

**Purpose.** Every scientific decision baked into this pipeline, in the form a
committee can audit: *the decision, the reasoning, the supporting
paper/equation/reference, the assumptions and limitations, and how you can
independently verify it.* A citation is not proof — where a claim rests on a
specific paper, the paper, the relevant part, and the equation/figure are named
so the source can be retrieved and checked.

**How to read the verification status of each reference**

| Tag | Meaning |
|---|---|
| ✅ **verified-in-repo** | Reproduced or checked in our own code/data; you can re-run it. The strongest evidence we have. |
| 📄 **literature, full-text read** | We read the source; numbers/claims transcribed from it. Still: go read it. |
| ◻ **literature, not independently verified** | Taken from an abstract, index record, or `references.bib` entry with a `TODO` flag. Named so you can retrieve it, but treat the detail as *claimed*. |
| 🔧 **our engineering choice — NO paper backing** | A modelling decision *we* made for tractability. Not mandated by any source. These are the ones to scrutinise. Collected in §D. |

**The honest summary up front:** the *physics* (Maxwell/FEM, confinement loss,
materials, sensitivity definition) is textbook-standard and additionally
validated in our own code against published data. The *device topology and
parameter ranges* are grounded in a matched published device (Li et al. 2018)
and the closest ML baseline (PLOS One 2025). But several *geometry construction
choices* — single hole-ring, gold-ring radius, shell/PML/mesh factors — are our
own simplifications with no paper behind them. §D lists every one of those so
none is hidden inside confident prose.

---

## A. Physics & electromagnetic model

### A1 — What physical equations govern the sensor?

**Decision.** The sensor is modelled as a source-free, z-invariant waveguide.
We solve the vector Helmholtz / Maxwell eigenvalue problem for guided modes in
the 2-D fibre cross-section (finite-element **mode analysis**), obtaining a
complex effective index `n_eff = n' + i·n''` per mode. SPR is *not* added as a
separate equation — it emerges from the full-vectorial solve because the gold
layer's complex permittivity is in the material model, so the core mode and the
surface-plasmon polariton (SPP) mode couple by phase-matching automatically.

**Scientific reasoning.** A straight fibre is invariant along z, so fields
factor as `E(x,y)·exp(iβz)` with `β = (2π/λ)·n_eff`. Maxwell's equations then
reduce to a 2-D eigenproblem for `(E(x,y), n_eff)`. Resonance occurs where the
real part of the core-mode index matches that of the SPP mode (phase-matching);
at that wavelength power transfers to the lossy plasmon and the core mode's
confinement loss peaks. This is the founding PCF-SPR framework.

**Reference.**
- Phase-matched core↔SPP coupling framework: **Hassani & Skorobogatiy, *Optics
  Express* 14(24), 11616 (2006)** and ***JOSA B* 24(6) (2007)** — the canonical
  "why pitch / hole-diameter / metal-thickness matter" design-criteria papers.
  (◻ literature, not independently verified — listed in `docs/literature-review.md §1`.)
- The reduction of Maxwell's equations to a waveguide mode eigenproblem is
  standard computational photonics; it is what COMSOL's Electromagnetic Waves,
  Frequency Domain (`ewfd`) *mode analysis* study solves. (✅ the solve itself is
  verified-in-repo; see A3.)

**Assumptions & limitations.** Straight (unbent) fibre; z-invariant geometry;
single frequency per solve (dispersion handled by sweeping λ, not time-domain);
linear, isotropic, non-magnetic materials (§A4). No thermal/mechanical coupling.

**How to verify independently.** Retrieve the two Hassani–Skorobogatiy papers
and confirm the phase-matching/coupled-mode picture. For the numerics, open the
builder (`model/tier1_builder.py`) and confirm the study is `ewfd` mode analysis
with an eigenvalue solver, not a driven/scattering study.

---

### A2 — How is confinement loss calculated?

**Decision.** Confinement loss is derived from the imaginary part of the core
mode's effective index:

```
CL = 8.686 · (2π/λ) · Im(n_eff)      [dB/m]
```

It is **derived post-hoc, never stored as a training label** — the dataset
stores `neff_imag`; CL is computed from it.

**Scientific reasoning.** Modal power decays as `exp(-2·Im(β)·z)` with
`Im(β) = (2π/λ)·Im(n_eff)`. Converting the field attenuation to a power loss in
decibels per metre gives the prefactor `20·log10(e)·(2π/λ) = 8.686·(2π/λ)`. This
is the universal confinement-loss definition in the PCF-SPR literature.

**Reference / equation.**
- Standard form; **identical to the advisor's own working formula**
  `CL = 40π/(ln10·λ)·Im(n_eff)·10⁴ [dB/cm]` — the two are algebraically the same
  (`40π/ln10 = 8.686·2π`, with the ×10⁴ and /100 being the cm↔m and dB/m↔dB/cm
  unit conversions). (✅ equivalence checked; formula recorded in `CLAUDE.md` →
  "The physics", and used throughout `analysis/`.)
- Same definition appears in the ML baseline **PLOS One 2025**
  (DOI `10.1371/journal.pone.0330944`), which reports loss in dB/cm. (📄 full-text
  read; see `docs/literature-review.md §2.1`.)

**Assumptions & limitations.** CL is meaningful *only for the correctly
identified core mode* (see A5) — the raw eigensolver returns 8 modes per solve,
most of them not the core mode. With the cylindrical PML in place (§A4),
`Im(n_eff)` captures radiation **and** SPR loss together; before the PML it
captured SPR absorption only.

**How to verify independently.** Derive the 8.686 prefactor from
`20·log10(e)·2π` yourself. Then take any row of the dataset, read `neff_imag`
and `sweep_value` (λ), and confirm the stored/plotted CL equals
`8.686·(2π/λ)·neff_imag`.

---

### A3 — How are effective refractive indices calculated?

**Decision.** By FEM eigenmode solve of the 2-D cross-section: COMSOL `ewfd`
mode analysis (study tag `std1`), eigenvalue search **shifted at `neff1`** (the
silica index) so the solver locks onto the fundamental core branch rather than
cladding/radiation modes. All 8 returned eigenmodes are stored per
(geometry, n_a, λ); the core mode is selected offline (§A5).

**Scientific reasoning.** The fundamental core mode sits just below the silica
index; without a shift near `neff1` the eigensolver preferentially returns
spurious low-index modes and can miss the core mode entirely. The shift is a
numerical necessity, confirmed empirically in our build.

**Reference.** Standard FEM mode-solver practice (shift-and-invert eigenvalue
search around a target index); COMSOL Wave Optics Module documentation. (✅ the
specific `shift='neff1'` requirement is verified-in-repo — recorded in
`CLAUDE.md` and enforced by `model/tier1_builder.py`; without it the solve
misses the fundamental mode. 🔧 the *choice to store all 8 modes* and select
offline is our pipeline decision, see §A5/D.)

**Assumptions & limitations.** 8 modes retained — enough to capture core + the
coupling SPP branches in this topology, but a device with many SPP branches
could in principle need more (observed in the Li multi-SPP validation, §C1).

**How to verify independently.** Inspect `model/tier1_builder.py` for the `ewfd`
study, eigenvalue solver, and `shift`. Confirm the dataset has `mode_index`
0–7 per (geometry, n_a, λ) with `neff_real`/`neff_imag`/`core_frac` per mode.

---

### A4 — What assumptions are in the electromagnetic / material model?

**Decision & reference per material** (all set as complex *relative
permittivity* on the FEM physics — setting `n`/`k` alone does **not** solve
correctly in this build):

| Material | Model | Reference | Status |
|---|---|---|---|
| Gold | Drude–Lorentz complex ε, `ε∞ = 5.9673`, `Δε = 1.09` | **Vial et al. 2005** (the coefficient set) | ✅ validated vs **Johnson & Christy** gold, **< 1 % error in k** (`analysis/validation/`) |
| Silica | Sellmeier (= Malitson) | **Malitson, *JOSA* 55(10), 1205 (1965)** | ✅ validated vs Malitson in `analysis/validation/` |
| Analyte | non-dispersive, `ε = n_a²` | — | 🔧 modelling choice (RI assumed flat over the swept band) |
| Air holes | `ε = 1` | — | standard |

**Further EM assumptions.** Linear, isotropic, non-magnetic (`μ_r = 1`,
`σ = 0`). Domain truncated by a **cylindrical, analyte-filled PML** as the
outermost ring, so `Im(n_eff)` is a true confinement loss with clean single
peaks (the PML medium matches its neighbour to avoid spurious reflection). Gold
is an idealised uniform ring (perfect thickness `τ`, no roughness/grain/oxide).

**Scientific reasoning.** Drude–Lorentz for gold and Sellmeier for silica are
the standard dispersive models for this band; both are validated here against
the reference experimental/empirical data, so the material *inputs* are
certified before any device result is trusted. A non-dispersive analyte is the
near-universal simplification in this literature over the narrow sensing band.

**Assumptions & limitations.** Non-dispersive analyte ignores real RI
dispersion of aqueous analytes (small over our band, but a known idealisation).
Perfect-gold assumption ignores fabrication imperfections that broaden/shift
real resonances. PML is a truncation, not a physical boundary — its thickness is
an engineering choice (§D).

**How to verify independently.** Re-run `analysis/validation/` and confirm gold
k vs Johnson & Christy (< 1 %) and silica vs Malitson. Read the gold coefficients
in `model/tier1_builder.py` (`GOLD_EPS`, `ε∞ = 5.9673`, `Δε = 1.09`) and compare
to Vial 2005.

---

### A5 — What constitutes a physically meaningful sensor / valid data point?

**Decision.** A (geometry, n_a) point is kept only if (1) a **core mode exists
and carries real core power** — `core_frac = ∫Poavz·[x²+y²<(0.6p)²] / ∫Poavz`,
tracked through the SPR anti-crossing by n_eff-continuity (not core_frac alone);
(2) the core mode shows a **clean single confinement-loss peak** that **red-shifts
monotonically with n_a**; (3) the resonance lies inside the swept λ-window (not
edge-pinned). Points failing these are flagged (`sensitivity_trustworthy`,
edge-flag) and excluded from sensitivity labels.

**Scientific reasoning.** Near resonance the core and SPP modes anti-cross, so
"which eigenmode is the core mode" changes across a sweep; selecting by
`core_frac` alone jumps branches. Tracking the continuous n_eff branch *through*
the anti-crossing is the physically correct identification — this is a known,
real pipeline hazard in the field, not a quirk of our setup.

**Reference.** The mode-identification problem is documented across the
literature (an entire paper, "AI Algorithm for Mode Classification of PCF-SPR
Sensor Design", exists for it — `docs/literature-review.md §6`). (◻ literature;
🔧 **our specific tracker** `analysis/mode_tracker.py` is our method — ✅ verified
by 12 unit tests and by the pilot, where 3/12 geoms are cleanly trustworthy and
the rest correctly flagged edge-pinned.)

**Assumptions & limitations.** The continuity tracker fails on multi-SPP devices
(the core mode anti-crosses several SPP branches) — see the Li validation (§C1),
which used a core-branch loss-peak extractor instead. Folding that extractor
into the main harness is a tracked follow-up. The `0.6p` core-power radius is our
choice (§D).

**How to verify independently.** Run `analysis/mode_tracker.py` on the pilot and
inspect the per-geometry diagnostic plots; confirm the selected branch is
continuous in n_eff through resonance. Check that flagged (edge-pinned) geoms are
excluded from the sensitivity labels in the surrogate's resonance head.

---

## B. Sensor figure of merit

### B1 — How is sensitivity defined, and is it a suitable ML target?

**Decision.** Primary FoM is **wavelength sensitivity**
`S = dλ_res/dn_a` [nm/RIU], computed **per geometry** as the slope of resonance
wavelength vs analyte index (`np.polyfit(n_a, λ_res_nm, 1)`, requiring ≥ 3 n_a
points). It is derived from predicted/extracted resonances — never a stored
label.

**Scientific reasoning.** Wavelength-interrogation sensitivity is the standard
headline FoM for RI sensors: how far the resonance dip moves per unit analyte RI.
A derivative of a resonance position, it is intrinsically harder to predict than
n_eff — error compounds from the resonance extraction.

**Reference.**
- Definition is standard across the field; the ML baseline **PLOS One 2025**
  reports exactly this `S_λ` (nm/RIU) alongside amplitude sensitivity, and its
  accuracy hierarchy — n_eff (R²≈0.998) ≫ loss (≈0.96) ≫ sensitivity (≈0.87) —
  **independently predicts the difficulty we observe**. (📄 full-text read,
  `docs/literature-review.md §2.1`.)
- Our own device validation measures `S` the same way (§C1). (✅ verified-in-repo.)

**Assumptions & limitations.** A linear slope assumes `λ_res(n_a)` is locally
linear over the fitted n_a range — reasonable in the red-shift regime, but the
low-pitch "explore" band shows **negative** S (blue-shift) and strong
non-linearity, so a single slope is a lossy summary there (documented in memory
`spr-smallpitch-blueshift`). Labels can be censored if a resonance drifts out of
the λ-window at some n_a (`docs/sensitivity-label-lambda-window.md`).

**How to verify independently.** Take any geometry's resolved rows, plot
`λ_res` vs `n_a`, and confirm the stored sensitivity equals the linear slope in
nm/RIU. Compare the n_eff ≫ loss ≫ sensitivity difficulty ordering against PLOS
One 2025's Table of R² values.

---

## C. Device-level ground truth (the end-to-end certificate)

### C1 — Is the whole pipeline (geometry build → solve → extraction) correct?

**Decision / result.** The engine is certified end-to-end against a **published
device with our exact topology**: **X. Li et al., *Micromachines* 9(12), 640
(2018), DOI `10.3390/mi9120640`** — hex solid-core PCF, externally gold-coated,
analyte outside. Rebuilt as `model/li_builder.py`; reference `LI_2018` in
`analysis/validation/benchmark.py`. Result: **wavelength sensitivity ≈ 5670
nm/RIU vs the paper's 5500 (~3 %)**, clean PML loss peaks, monotonic red-shift;
absolute λ_res sits +20…+80 nm red of the paper, traced to the one geometry
number the paper does not print (silica outer radius, read from Fig. 1).

**Scientific reasoning.** Li 2018 matches us on every axis that matters —
topology, materials (same Sellmeier silica, same Drude-Lorentz gold with
`ε∞≈5.967, Δε=1.09`), and regime (visible/NIR) — so the check isolates the
*geometry build + PML solve + core-mode ID + resonance/sensitivity extraction*,
with material inputs already certified (§A4). Matching the **sensitivity** (the
FoM, a slope) to ~3 % is the meaningful certificate; the absolute-λ offset is a
known under-specification of the paper's geometry, not an engine error.

**Reference / status.** ✅ **verified-in-repo**: `docs/device-validation-li.md`,
data `data/validation/li_pml_10ri.csv` (10 RI × 36 λ × 12 modes). Paper DOI
retrievable and listed in `references.bib` (◻ author-list field flagged `TODO`
there — verify before citing in the thesis). Yaşlı's own 2021 device was
*unobtainable*, which is why Li 2018 is the primary benchmark — stated plainly so
the substitution is auditable.

**Assumptions & limitations.** Quantitative on **sensitivity**, only
**semi-quantitative on absolute λ_res** (+20…+80 nm). Validation is at one
topology; it certifies the Tier-1 family, not arbitrary geometries.

**How to verify independently.** Retrieve Li 2018 via its DOI; compare its Fig./
table λ_res(n_a) and headline sensitivity to the table in
`docs/device-validation-li.md`. Re-run `analysis/validation/benchmark.py`.

---

## D. Open assumptions needing external validation (our choices, NO paper backing)

These are 🔧 **engineering choices made for tractability**, not literature-mandated.
Listed explicitly so none is mistaken for established physics. None invalidates
the results above, but each is a fair question for a committee and a candidate
for a sensitivity study.

| # | Choice | Value | Why we chose it | Risk if wrong | How to test |
|---|---|---|---|---|---|
| D1 | **Single hole-ring** | `N_RINGS = 1` (6 holes) | Tractability; still a working sensor with a clean single peak | Under-confines vs real 2–4-ring fibres; may shift absolute λ | Build N_RINGS=2 variant; compare resonance & loss |
| D2 | **Gold-ring radius** | `r_clad = 1.4·p` | Empirically tuned: gold beyond ~2.4 pitches → no SPR coupling; `≤1.3·p` degenerate (holes hit cladding edge) | Couples the SPR strength to pitch in a way we imposed | Sweep `r_clad/p`; check coupling strength vs resonance depth |
| D3 | **Analyte shell thickness** | `t_ana = 0.6·p` | Enough analyte for the evanescent SPP tail | Too thin truncates the plasmon field | Sweep; confirm resonance converges as t_ana grows |
| D4 | **PML thickness** | `t_pml = 0.8·p` | Absorb radiation without reflection | Too thin → spurious reflection inflates loss | Sweep t_pml; confirm `Im(n_eff)` converges |
| D5 | **Core-power radius** | `0.6·p` in `core_frac` | Pick the core mode offline | Mis-sizing mislabels core vs SPP near anti-crossing | Vary radius; check core-mode selection stability |
| D6 | **Mesh cap** | `hmax = p/10` | Resolve the gold film & holes | Too coarse → unconverged n_eff/loss | Mesh-refinement study: halve hmax, check Δn_eff |
| D7 | **Non-dispersive analyte** | `ε = n_a²` | Standard simplification | Ignores analyte RI dispersion over the band | Add a dispersive analyte; compare resonance |
| D8 | **Parameter ranges** | p 1.8–2.6 µm, dr 0.35–0.85, τ 30–60 nm, n_a 1.30–1.45 | Envelope around PLOS One 2025 (pitch 2–3, t_g 30–60, n_a 1.31–1.42) ◻ and Li 2018 | Edges may leave the physically well-behaved regime (low-pitch blue-shift seen) | Already partly characterised by the stratified datagen |

---

## Reference index (retrieve and verify these)

| Key | Citation | Used for | Status |
|---|---|---|---|
| Li 2018 | X. Li et al., *Micromachines* 9(12) 640, DOI `10.3390/mi9120640` | §C1 device validation (primary) | ✅ reproduced in-repo; DOI retrievable |
| PLOS One 2025 | "Design optimization of high-sensitivity PCF-SPR biosensor using ML and XAI", DOI `10.1371/journal.pone.0330944` | §A1/A2/B1 — parameter influence, FoM definitions, difficulty ordering, surrogate bar (CL R²≈0.961) | 📄 full-text read |
| Hassani & Skorobogatiy 2006/2007 | *Opt. Express* 14(24) 11616; *JOSA B* 24(6) | §A1 PCF-SPR founding framework | ◻ to retrieve |
| Malitson 1965 | *JOSA* 55(10) 1205 | §A4 silica Sellmeier | ✅ validated in-repo |
| Johnson & Christy 1972 | gold optical constants | §A4 gold validation target | ✅ validated in-repo (<1% k) |
| Vial 2005 | Drude-Lorentz gold coefficients (ε∞=5.9673, Δε=1.09) | §A4 gold model | ◻ coefficient source to retrieve; ε output ✅ validated |
| Malakar 2025 | arXiv:2510.17283 | long-λ consistency check | ◻ |

**Note on `references.bib`.** Several entries there carry explicit `TODO` flags
(exact titles, author lists, volumes) that must be resolved against the source
before the thesis is submitted. This register inherits that honesty: a `TODO` or
◻ means *we have not yet independently confirmed that field* — do not cite it as
settled.
