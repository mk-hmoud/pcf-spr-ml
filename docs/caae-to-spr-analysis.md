# Can the CAAE generative approach be made SPR-capable?

**Question:** JLT 2024 (`10.1109/jlt.2024.3364071`) generates novel PCF structures by
encoding the 2D refractive-index cross-section into a 36-D Gaussian latent space and
scoring decoder samples with a forward CNN. Nobody has done this for PCF-**SPR**.
What would it take?

**Basis:** the paper's abstract plus physics. **I have not read its full text** — it is
paywalled. Everything below marked (?) needs confirming against the paper, above all
the image resolution they used, which drives the central objection.

---

## What the method assumes

1. The design space is a **2D image** of real refractive index over the cross-section.
2. A convolutional autoencoder can compress that image to ~36 latent dimensions with
   a Gaussian prior, and the decoder reconstructs valid structures from latent samples.
3. A forward CNN maps image → optical properties accurately enough to rank candidates.
4. Transfer learning adapts the autoencoder to new lattice arrangements from little data.

Every one of those assumptions is stressed by adding plasmonics. In rough order of
severity:

---

## Obstacle 1 — length-scale mismatch (the hard one)

The fibre cross-section is ~10–20 µm across. The gold film is **30–60 nm**. That is a
ratio of roughly **300:1 to 600:1**.

The comparable CNN-on-PCF-images work used 1440×1440 pixel inputs, giving ~10 nm/pixel
at 15 µm span — so the gold layer is **3–6 pixels wide**, and only if the resolution is
that high (?). Confinement loss depends near-exponentially on metal thickness through
the SPP coupling strength. A generative decoder that is off by a single pixel changes
the predicted loss by a large factor, and pixel-wise reconstruction losses (L2 on the
image) give essentially no gradient pressure to get those 3–6 pixels exactly right —
they are a vanishing fraction of total image energy.

**This is the core incompatibility.** A pixel-based generative prior and SPR physics
disagree about what "close enough" means by two orders of magnitude.

## Obstacle 2 — metal is not a refractive index

The CAAE latent space is over real, positive, piecewise-constant *n*. Gold at optical
frequencies has complex permittivity with a large negative real part (ε ≈ −10 to −30
across visible/NIR, strongly dispersive — Drude–Lorentz or tabulated Johnson & Christy).

So the representation needs to carry complex, wavelength-dependent ε, and the generative
prior must learn a hard structural rule: **metal appears only as a thin contiguous film
on a boundary, never as blobs or interior patches.** Convolutional generators are bad at
that kind of topological constraint — they will happily emit speckled gold.

## Obstacle 3 — the target is resonant, not smooth

The CAAE's forward CNN predicts dispersion, mode area, n_eff — all smooth functions of
geometry. SPR confinement loss is a **sharp resonance**: you need its peak wavelength,
height, and width.

We already have direct evidence of how much harder this is. In the PLOS One 2025 study
on the same class of device, one model family on one dataset gave:

| Target | Test R² |
|---|---|
| n_eff (smooth) | 0.998 |
| Confinement loss (resonant) | 0.961 |
| Amplitude sensitivity (derivative of loss) | 0.868 |

Accuracy degrades monotonically with how resonant/derivative the quantity is. A
generative loop is only as good as the scorer inside it, and at R²≈0.87 the ranking
signal for sensitivity is weak.

## Obstacle 4 — mode ambiguity

SPR operation lives at the anticrossing between the core mode and the SPP mode. Which
eigenmode is "the" core mode swaps identity across that crossing. Plain PCF has an
unambiguous fundamental mode; PCF-SPR does not. Any automated data-generation pipeline
needs mode classification or the labels are silently wrong near resonance — precisely
the region that matters. (The existence of "AI Algorithm for Mode Classification of
PCF-SPR Sensor Design" as a standalone paper confirms this is a real problem, not a
hypothetical.)

## Obstacle 5 — the objective is a finite difference

You do not want low loss. You want the loss peak to **move** as much as possible per unit
analyte RI change. So evaluating one candidate means running the forward model at several
n_a and differencing — Sλ = Δλ_peak / Δn_a.

Differencing amplifies noise. The forward model must be accurate *and* its errors must
be correlated across n_a, or the sensitivity estimate is dominated by surrogate noise.
No paper in the corpus addresses this. It is a genuine, unglamorous, publishable problem.

---

## Three routes, with a recommendation

### Option A — hybrid representation *(recommended)*

Split the design space by length scale, because that is where the difficulty splits:

- **Lattice topology** → image or graph, generative. This is where the interesting,
  unexplored design freedom actually lives (hole positions, sizes, count, symmetry
  breaking, channel shape).
- **Plasmonic stack** → *parametric*. Metal choice, thickness, which boundary it coats,
  overlayer material/thickness. A short real-valued vector, not pixels.

This sidesteps Obstacles 1 and 2 entirely while keeping the genuinely novel part. The
generator proposes a lattice; the parametric head proposes a coating; the forward model
scores the pair.

It is also the version that **degrades gracefully**: if generation disappoints, you still
have a strong surrogate + optimiser paper, which is a publishable result on its own.

### Option B — full multi-channel image

Separate channels for dielectric RI map and for a boundary-attached metal-thickness
field, at high resolution. Physically faithful, maximum design freedom. But it inherits
Obstacle 1 fully, needs far more training data, and risks a year of work on a
representation that may not train. High variance.

### Option C — skip generation, do Tier 2 properly

A tandem/inverse network for RI biosensing with real non-uniqueness handling and
spectrum-level output. The *IEEE Sensors* 2023 bidirectional paper already did this for
magnetic-field sensing, so the novelty is thinner — but it is the safe completion.

---

## What is load-bearing regardless of route

**All three need the same forward surrogate**, and it must be better than what exists:
spectrum-level rather than scalar, evaluated on geometries never seen in training, and
ideally reporting uncertainty so the optimiser can distrust it where it is weak.

So the surrogate work is not wasted whichever way this goes. Build that first, decide the
generative route once you can see how accurate the scorer actually is — because if the
sensitivity R² lands near 0.87, Option A is the only one of the three that can work.

---

## Before committing

Read these two full texts. They determine whether Option A is novel as stated:

| Paper | DOI | Why |
|---|---|---|
| CAAE inverse design of PCF (JLT 2024) | `10.1109/jlt.2024.3364071` | Confirm image resolution, whether metal was ever considered, and whether the transfer-learning claim extends to plasmonic structures |
| Bidirectional SPR-PCF magnetic field sensor (IEEE Sensors 2023) | `10.1109/jsen.2023.3344121` | The most competent inverse design in the SPR niche; shows how they handled non-uniqueness with a tandem net |

Also worth having, as the current state of the art in your exact application:
Physica Scripta 2026 dual-channel jaundice sensor, `10.1088/1402-4896/ae73fb` —
GP surrogate + SHAP + NSGA-II, FEM-validated.
