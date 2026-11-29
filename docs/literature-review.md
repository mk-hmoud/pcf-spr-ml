# Literature Map: ML Surrogate Models for PCF-SPR Sensor Design

**Compiled:** 2026-08-01
**Project goal:** replace COMSOL Multiphysics FEM simulation with a learned surrogate that predicts confinement loss (and related figures of merit) from PCF-SPR geometry, so that a design-generation model can be trained/searched at scale.

**Verification note:** items marked ✅ were read in full text or near-full text. Items marked ◻ are recorded from abstracts, indexing records, or search snippets only — numbers quoted from those are *claimed* values, not independently checked. Several key papers (Elsevier/Taylor & Francis/Wiley) are paywalled and returned 402/403; those are flagged as ⛔ and need library access.

> **⚠️ Superseded in part — read this first.**
> This document was assembled from ad-hoc web search. A systematic OpenAlex harvest
> (`review/harvest.py`, run 2026-08-06) retrieved **2,212 unique records, 191 in the
> core PCF-SPR+ML corpus**, and found significant papers missing from the list below.
> Treat this file as an annotated orientation to the field, not as the corpus.
> The corpus is `review/out/screening.csv`; the method is `review/PROTOCOL.md`.
>
> **Corrections and additions from the systematic run:**
> - **Missing, and the 2nd most-cited paper in the core corpus:** "PCF-SPR Sensor for
>   Carbonated Drinks Detection Using Random Forest" (2024, 142 citations,
>   `10.1109/sti64222.2024.10951154`).
> - **Missing, and the actual origin of GAN augmentation in this niche:** "Generative
>   Adversarial Neural Networks Model of Photonic Crystal Fiber Based Surface Plasmon
>   Resonance…", *J. Lightwave Technology* 2020, 54 citations, `10.1109/jlt.2020.3035580`.
>   §5 below traced this idea only second-hand through downstream citations.
> - **The PLOS One 2025 "first to integrate XAI with ML for PCF-SPR" claim in §2.1
>   appears to be false.** "A Deep Learning Regression Model for Photonic Crystal Fiber
>   Sensor With XAI Feature Selection" predates it by three years (2022, 25 citations).
>   Worth confirming from full text — a novelty claim you can correct is a cheap,
>   citable contribution.
> - Also missing: "ML Approach to Data Processing of TFBG-Assisted SPR Sensors" (2022,
>   49 cites), "ML Approach for SPR based PCF Sensor for Breast Cancer Cells Detection"
>   (2022, 28), "Deep Learning Based Data Augmentation and Behavior Prediction of PCF
>   Temperature…" (2022, 27), "SPR Sensor based on Ag Layer Coated PCF for Dry Sandy
>   Soil Detection" (2023, 79).
> - **IEEE is badly under-represented in web search** — 22 core records, several
>   heavily cited, essentially invisible to the searches that produced this document.

---

## 0. How this field is structured

Your project sits at the intersection of four literatures that mostly do not cite each other:

| Layer | Field | What it gives you |
|---|---|---|
| **L1** | PCF-SPR sensor physics | The device, the physics, the design variables, what "good" means |
| **L2** | ML surrogates for PCF/PCF-SPR | Your direct precedent — ~25 papers, mostly 2019–2026, mostly small and shallow |
| **L3** | Nanophotonic inverse design (metasurfaces, Si photonics) | The methodological state of the art — 5–8 years ahead of L2 |
| **L4** | Surrogate modelling / SciML generally | Sampling, active learning, multi-fidelity, operator learning |

**The single most important observation for your research positioning:** L2 (PCF-SPR + ML) is methodologically *far* behind L3. The PCF-SPR ML papers are overwhelmingly (a) tabular regression on 6–8 scalar geometry parameters, (b) datasets of 30–5,000 rows, (c) tree ensembles or small MLPs, (d) predicting a *scalar* at a fixed wavelength rather than the full loss spectrum, and (e) evaluated with random train/test splits that leak heavily because rows from the same geometry (different wavelengths) land in both splits. Meanwhile L3 routinely does neural operators, generative inverse design, and physics-informed training. That gap is your opportunity — and also the reviewer objection you must pre-empt.

---

## 1. Layer 1 — PCF-SPR device fundamentals (the seed literature)

You need these for the physics section and for justifying your parameterisation.

### Founding papers
- ◻ **Hassani & Skorobogatiy (2006)**, "Design of the microstructured optical fiber-based surface plasmon resonance sensors with enhanced microfluidics," *Optics Express* **14**(24), 11616–11621. — The origin of PCF-SPR. Established the coupled core-mode/SPP phase-matching framework and the 10⁻⁴ RIU resolution baseline.
- ◻ **Hassani & Skorobogatiy (2007)**, "Design criteria for microstructured-optical-fiber-based surface-plasmon-resonance sensors," *JOSA B* **24**(6). — The design-criteria paper; still the canonical citation for *why* pitch/hole-diameter/metal-thickness matter.
- ◻ **Hassani & Skorobogatiy (2009)**, "Photonic crystal fiber-based plasmonic sensors for the detection of biolayer thickness," *JOSA B* **26**(8), 1550.

### Representative modern designs (for parameter ranges + performance baselines)
- ◻ **Gold–TiO₂ D-shaped PCF-SPR for multi-cancer detection**, *Scientific Reports* 15 (2025). Claimed Sλ = 42,000 nm/RIU, S_A = −1862.72 RIU⁻¹, FOM = 1393 RIU⁻¹. https://www.nature.com/articles/s41598-025-24697-y
- ◻ **Graphene–gold dual-core PCF-SPR**, *Scientific Reports* (2025). https://www.nature.com/articles/s41598-025-33950-3
- ◻ **Dual-polarised gold-coated four-channel PCF-SPR**, arXiv:2510.16480 (2025). Useful because it is open-access and gives full geometry. https://arxiv.org/pdf/2510.16480
- ◻ **Optimized single-core PCF-SPR for early multi-cancer detection**, arXiv:2510.17283 (2025). https://arxiv.org/pdf/2510.17283
- ◻ **Ultra-sensitive visible-IR fibre plasmonic RI sensor**, arXiv:2401.10968. https://arxiv.org/pdf/2401.10968
- ◻ **D-shaped PCF plasmonic RI sensor based on gold grating**, arXiv:1710.07921. https://arxiv.org/pdf/1710.07921
- ◻ **Au–ZrO₂ nanostructure PCF-SPR, triple-parameter synchronous sensing**, *Plasmonics* (2025). https://link.springer.com/article/10.1007/s11468-025-03126-w
- ◻ **PCF-SPR RI sensor with Au and TiO₂ coatings**, *Optics Communications* (2025). https://www.sciencedirect.com/science/article/abs/pii/S0030401825000409

### Fabrication feasibility (your credibility constraint)
This matters because an ML design generator will happily propose unfabricable geometries.
- ◻ Consensus in the literature: **internally metal-coated air holes are the fabrication bottleneck** — "in interior metal coating-based sensors, metal is coated on air holes, and it has a selectively filled analyte channel that reduces their manufacturing feasibility." External coating (D-shape, side-polished, externally gold-plated) is the practical route.
- ◻ Available deposition methods cited across the field: stack-and-draw for the hole lattice; thermal evaporation, ALD, CVD, high-pressure microfluidic chemical deposition, wheel polishing for the metal.
- ◻ Elliptical holes and many small precisely-placed holes are repeatedly flagged as hard to fabricate.
- **Implication for you:** build fabrication constraints into the design space *before* generating (min feature size, hole-diameter quantisation, no interior coating unless justified). This is a defensible contribution on its own — most ML-PCF-SPR papers ignore it entirely.

---

## 2. Layer 2 — ML surrogates for PCF-SPR sensors (your direct precedent)

This is the core set. I've extracted the methodological details where I could reach full text, because *these numbers define the bar you have to clear*.

### 2.1 The papers with verified methodology

#### ✅ Design optimization of high-sensitivity PCF-SPR biosensor using ML and explainable AI
*PLOS One* (2025). https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0330944 · PMC12435684
**This is the closest existing paper to your plan and your most important baseline.**

| Aspect | Detail |
|---|---|
| Inputs (6) | d₁ small hole dia. 0.6–1.6 µm; d₂ large hole dia. 0.6–1.0 µm; pitch Λ 2–3 µm; gold thickness t_g 30–60 nm; analyte RI n_a 1.31–1.42; wavelength λ 0.4–1.35 µm |
| Outputs | n_eff, confinement loss (dB/cm), amplitude sensitivity (RIU⁻¹), wavelength sensitivity (nm/RIU), resolution, FOM |
| Dataset | **5,252 samples**, COMSOL FEM, 242,881 DOF mesh, ~2 min per single-mode solve, i3 @ 2.3 GHz / 12 GB RAM |
| Split | 75/25 random |
| Models | Decision Tree, Random Forest, Gradient Boosting, XGBoost, Bagging, KNN |
| Results | n_eff: GBR best, **test R² = 0.9979** (MAE 0.00271). Confinement loss: RFR best, **R² = 0.9614**. Amplitude sensitivity: RFR best, **R² = 0.8681** |
| XAI | SHAP: λ dominates everywhere; then n_a, then t_g; pitch moderate (mainly on n_eff); **d₁, d₂ have minimal influence** |
| Claimed device | Sλ = 125,000 nm/RIU, S_A = −1422.34 RIU⁻¹, resolution 8×10⁻⁷ RIU, FOM = 2112 RIU⁻¹ |

**Critical reading:** note the accuracy hierarchy — n_eff (smooth, R²≈0.998) ≫ confinement loss (R²≈0.96) ≫ amplitude sensitivity (R²≈0.87). Loss is a *resonant, peaked* quantity and sensitivity is a *derivative* of it, so error compounds. This is the central technical difficulty of your project and nobody has solved it well yet. Also: with wavelength as an input feature and a random split, near-identical rows (same geometry, adjacent λ) appear in both train and test — the reported R² is optimistic. **Use geometry-grouped splits.**

#### ✅ Optimizing PCF-SPR sensor design through Taguchi approach, ML, and genetic algorithms
*Scientific Reports* 14 (2024). https://www.nature.com/articles/s41598-024-55817-9 · PMC10991260

| Aspect | Detail |
|---|---|
| Device | Dual-core square-lattice PCF, Ag + TiO₂ coating (65 nm / 10 nm), microchannel 1.75 µm |
| Inputs (5) | d₁, d₂, d₃ (1.55–1.90 µm), pitch Λ (3.2–3.4 µm), t_Ag (55–75 nm) |
| Output | Confinement loss α_loss (dB/cm) |
| Dataset | **Taguchi L8(2⁵) = 8 runs**, then **full factorial L32(2⁵) = 32 samples** for ML |
| Models | MLP-ANN (5:11:1, sigmoid/linear) vs PSO-ANN (150 particles, w=0.9) |
| Results | MLP: R²=0.95, RMSE 1.95, MAPE 0.31%. **PSO-ANN: R²=0.99, RMSE 0.8, MAPE 0.05%** |
| Optimisation | PSO-ANN used as GA fitness function (pop 100, crossover 0.8); converged at gen. 60 to α_loss = 32.27 dB/cm |

**Critical reading:** 32 training samples. The "R²=0.99" is on a 2-level factorial design — the model has essentially interpolated a hyper-rectangle's corners. This is a *design-of-experiments* paper wearing an ML costume. It is nonetheless the template most cited for "surrogate + GA" in this niche, and it shows the whole loop works.

#### ✅ Machine learning methods for estimating bent PCF-SPR sensor properties
*Heliyon* 8 (2022). https://www.sciencedirect.com/science/article/pii/S2405844022028705 · PMC9667262

| Aspect | Detail |
|---|---|
| Dataset | **1,180 samples**, full-vectorial FEM, 11,298 triangular elements; non-bent + bent-x + bent-y; analytes n = 1.33–1.38 |
| Inputs | PCF structural parameters incl. bend radius |
| Output | Confinement loss |
| Models | k-NN regression (proposed) vs linear least squares vs ANN (2 hidden layers, 200 neurons, ReLU) |
| Results (10-fold CV, MAPE) | **k-NN 2.7–2.9%** (k=2, σ=4) < ANN 3.6–4.0% < LLSR 7.0–10.0% |

**Critical reading:** k-NN beating an ANN is a *dataset-size signal*, not a modelling insight — at 1,180 samples in a low-dimensional smooth space, nearest-neighbour interpolation is hard to beat. Cite this as evidence that the field is data-starved, which is exactly what your large-scale dataset generation addresses.

### 2.2 The rest of the PCF-SPR + ML corpus

⛔ = paywalled, needs institutional access.

- ⛔ **A comparative analysis of ten ML models for performance prediction in a numerically simulated PCF-SPR sensor**, *J. Electromagnetic Waves & Applications* (2026). Targets: confinement loss + amplitude sensitivity. Reported winners: Extra Trees, Random Forest, Gradient Boosting, XGBoost. https://www.tandfonline.com/doi/full/10.1080/09205071.2026.2656347 — **direct competitor paper; get it first.**
- ⛔ **Smart SPR Biosensors: Machine Learning-Augmented Dual-Channel PCF Technology**, *Advanced Photonics Research* (2026). Claimed Sλ = 32,000 nm/RIU over n = 1.33–1.45, food-safety application. https://advanced.onlinelibrary.wiley.com/doi/full/10.1002/adpr.202500240
- ◻ **ML-based optimization for D-shaped PCF-SPR RI sensor**, *Optics Communications* 575 (2025). XGBoost vs Random Forest vs PyTorch NN; **XGBoost R² = 99.64%**; NSGA-II raised sensitivity 4529.75 → 4814.14 nm/RIU (+6.28%). https://www.sciencedirect.com/science/article/abs/pii/S0030401824010411 — **the clearest existing "surrogate + multi-objective search" instance.**
- ◻ **ML-Enhanced SPR Sensor with D-Shaped Dual-Core PCF Design**, *J. Fluorescence* (2025). XGBoost/RF/PyTorch NN on FEM data; n_a 1.31–1.40, λ 0.40–0.90 µm; Sλ up to 9,000 nm/RIU, resolution 1.11×10⁻⁵ RIU. https://link.springer.com/article/10.1007/s10895-025-04384-x
- ◻ **ML-enhanced surface plasmon resonance based PCF sensor** (2024). ANN predicting confinement loss and sensitivity, gold nanowires. https://www.researchgate.net/publication/378836144
- ◻ **Advanced PCF-SPR Biosensor Design and Performance Optimization Using ML Techniques** (2025). https://www.researchgate.net/publication/391458618
- ◻ **A highly sensitive multi-channel SPR-PCF biosensor with deep learning prediction approach** (2023). https://www.researchgate.net/publication/372220301
- ◻ **AI Algorithm for Mode Classification of PCF-SPR Sensor Design** (2021). Notable as the only *classification* framing — useful if you need to auto-label core vs SPP vs hybrid modes during dataset generation, which is a real pipeline problem. https://www.researchgate.net/publication/353233807
- ◻ **Convex Analyte Channel PCF Plasmonic Sensor + RI prediction with ML**, *Plasmonics* (2025). MLR / SVR / Random Forest. https://link.springer.com/article/10.1007/s11468-025-02781-3
- ◻ **Shaping photonic crystal fibers: geometric optimization for SPR sensor performance**, *Optical & Quantum Electronics* (2025). https://link.springer.com/article/10.1007/s11082-025-08665-4
- ◻ **ML-driven optimization of monolithic gold plasmonic sensors: ultrahigh sensitivity with interpretable linear models**, *PLOS One* (2025). Elastic Net, train MSE ≈ 2.94×10⁻⁴, R² = 0.9929. Useful counterpoint: sometimes a linear model on good features suffices. https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0343113
- ◻ **ANN-Assisted Confinement Loss Prediction of D-Shaped PCF-SPR Biosensor**, IEEE (2025). https://ieeexplore.ieee.org/document/10855040/
- ◻ **ML approach to SPR sensor based on MXene-coated PCF for malaria detection in RBCs**, *Optics Communications* (2023). https://www.sciencedirect.com/science/article/abs/pii/S0030402623000451
- ◻ **Enhanced SPR response in a D-shaped PCF biosensor for acetylcholine detection with DNN-driven RI prediction**, *Optics & Laser Technology* (2025). https://www.sciencedirect.com/science/article/abs/pii/S0735193325008528
- ◻ **ANN-based optimization for Ag-grated D-shaped optical fibre SPR RI sensor**, *Optics Communications* (2023). https://www.sciencedirect.com/science/article/abs/pii/S0030401823000780
- ◻ **ML approach in multi-channel fiber-optic SPR sensors**, *Optics & Laser Technology* (2024). https://www.sciencedirect.com/science/article/abs/pii/S0030399224010764
- ◻ **ML unveils surface RI dynamics in comb-like plasmonic optical fibre biosensors**, *Communications Engineering* 3 (2024) — **experimental**, not simulated; regression on gold-coated TFBG spectra, predictions within 95% CI over 0.01 RIU. Important as the rare experimental-validation anchor. https://www.nature.com/articles/s44172-024-00181-9
- ◻ **Bidirectional DNN + augmented grey wolf optimizer for SPR-PCF magnetic field sensor** — forward model + inverse design in one framework; closest published analogue to a full design-generation system in this niche.

### 2.3 Adjacent: THz PCF sensors + ML (same methodology, different band)
Worth skimming because they experiment with data augmentation more aggressively.
- ◻ **THz PCF sensor for explosive detection: ML approach** (2025). Uses **Autoencoder Augmentation Network (AEAN)** for data augmentation + Bayesian Ridge multi-output regression. https://www.researchgate.net/publication/395425983
- ◻ **Smart PCF optical sensor for tuberculosis detection with ML integration**, *Scientific Reports* (2025). https://www.nature.com/articles/s41598-025-27290-5
- ◻ **THz PCF biosensor for brain tissue detection with ML**, *Optical & Quantum Electronics* (2023). https://link.springer.com/article/10.1007/s11082-023-06110-y
- ◻ **THz PCF sensor for cancer cell detection**, PMC12230636.
- ◻ **ML-Enhanced THz Biosensor with MXene-Graphene Conjugate for malaria**, *Plasmonics* (2025). 1D-CNN, R² = 1.00 across 0°–40° incidence (an R² of exactly 1.00 is itself a red flag worth examining). https://link.springer.com/article/10.1007/s11468-025-03152-8

---

## 3. Layer 2b — ML for PCF optical properties (non-SPR)

These are more methodologically careful than the SPR papers and give you the modelling backbone.

- ✅/◻ **Chugh et al., "Machine learning approach for computing optical properties of a photonic crystal fiber,"** *Optics Express* **27**(25), 36414 (2019). The foundational PCF-ML paper. MLP predicting **n_eff, effective mode area, dispersion, confinement loss** for solid-core PCF; λ 0.5–1.8 µm, pitch 0.8–2.0 µm. **Open code + data: https://github.com/sunnychugh/ML_PCF** (PyTorch MLP, `pcf_modeSoln_data_1.xlsx` train / `pcf_modeSoln_data_manual_1.xlsx` test, `checkpoint_5000.pth`). — *Start here for a reproducible baseline.*
- ◻ **FiberGNN: A graph neural network framework for efficient photonic crystal fiber parameters prediction**, *Expert Systems with Applications* (2026). Represents the fibre cross-section as a **graph** rather than a fixed parameter vector, so it generalises to **irregular and disordered** hole lattices. https://www.sciencedirect.com/science/article/abs/pii/S0957417426001375 — **the most important recent methodological paper for you.** A fixed 6-parameter vector cannot express the design freedom you want a generative model to explore; a graph or image representation can.
- ◻ **Predicting optical properties of different PCFs from 2D structural images using CNN + transfer learning**, *Optics Communications* (2024). CNN feature extractor on 1440×1440 RI-distribution images + FC regression head. Input is the 2D RI map, not fixed parameters — "more flexible." https://www.sciencedirect.com/science/article/abs/pii/S0030401824001007
- ◻ **Prediction of 12 PCF optical properties using MLP in deep learning** (2022). Multi-output regression. https://www.researchgate.net/publication/359038287
- ◻ **Prediction of optical properties in PCF using SVM with radial basis functions**, *Optics Communications* (2023). https://www.sciencedirect.com/science/article/abs/pii/S0030402623000992
- ◻ **Optical properties estimation of PCF using Gaussian process regression** (2024). GPR matters to you specifically because it gives **calibrated uncertainty**, which is what active learning needs. https://www.researchgate.net/publication/382045919
- ◻ **ANNs for the chromatic dispersion prediction of PCFs** (2014) — early precedent.
- ◻ **Design of porous-core PCF based on ML**, *Optical Engineering* 63(1) 015102 (2024). https://www.spiedigitallibrary.org/journals/optical-engineering/volume-63/issue-1/015102/
- ◻ **Accurate loss prediction of realistic hollow-core anti-resonant fibers using ML**, arXiv:2401.06971. Directly about **loss** prediction with realistic (imperfect) geometry. https://arxiv.org/html/2401.06971v1
- ◻ **Inverse design of PCFs for dispersion engineering using neural networks**, *Optics Communications* (2025). Direct inverse model + multi-task optimisation, real-time inference. https://www.sciencedirect.com/science/article/abs/pii/S0030401825004195
- ◻ **Predicting behaviour of PCF lasers using ANNs**, *Optics Communications* 542 (2023). https://www.sciencedirect.com/science/article/abs/pii/S0030401823003292
- ◻ **Inverse design of photonic crystal waveguides using NNs and dispersion optimization**, arXiv:2410.06374. https://arxiv.org/pdf/2410.06374
- ◻ **Deep learning-based modeling of photonic crystal nanocavities** (2021).
- ◻ **CAAE + PCNN for automatic iterative optimization and inverse design of PCF** — convolutional adversarial autoencoder compresses the 2D structural matrix to a **36-D Gaussian latent space**; decoder reconstructs the geometry; a forward CNN scores it. **This is essentially the architecture your project is proposing, already applied to PCFs (non-SPR).** Find and read this one carefully — it is either your strongest prior-art threat or your best foundation.

---

## 4. Layer 3 — Nanophotonic inverse design (the methodological state of the art)

### Reviews to anchor your related-work section
- ◻ **"A newcomer's guide to deep learning for inverse design in nano-photonics,"** *Nanophotonics* (2024), arXiv:2307.08618. https://arxiv.org/abs/2307.08618 — best single tutorial entry point.
- ◻ **"Deep learning in nano-photonics: inverse design and beyond,"** *Photonics Research* 9(5), B182 (2021), arXiv:2011.12603. https://arxiv.org/abs/2011.12603
- ◻ **"Inverse design of nanophotonic devices enabled by optimization algorithms and deep learning: recent achievements and future prospects,"** *Nanophotonics* (2025). PMC11806510. https://pmc.ncbi.nlm.nih.gov/articles/PMC11806510/
- ◻ **"Advancing statistical learning and AI in nanophotonics inverse design,"** PMC11502023.
- ◻ **"Deep learning: a new tool for photonic nanostructure design,"** PMC9417537.
- ◻ **"Tackling Photonic Inverse Design with Machine Learning,"** PMC7927633.
- ◻ **"Machine-learning-assisted photonic device development: a multiscale approach from theory to characterization,"** PMC12617836 (2025).
- ◻ **"Advances in machine learning optimization for classical and quantum photonics,"** *JOSA B* 41(2), A177 (2024).
- ◻ **"Recent advances in the inverse design of silicon photonic devices using deep generative models,"** *PeerJ CS* (2025). PMC12192857.
- ◻ **"Inverse Design in Nanophotonics via Representation Learning,"** arXiv:2507.00546.

### Founding forward-surrogate papers (cite these for "NNs learn the physics")
- ◻ **Peurifoy et al. (2018)**, "Nanophotonic particle simulation and inverse design using ANNs," *Science Advances*; arXiv:1712.03222. 4-layer FC net predicts scattering spectra of multilayer core-shell nanospheres from 8 geometric parameters, orders of magnitude faster than the solver. https://arxiv.org/pdf/1712.03222
- ◻ **Malkiel et al. (2018)**, bidirectional DNN — geometry-predicting network (GPN) + spectrum-predicting network (SPN) chained together for plasmonic "H"-shaped gold metasurfaces. **The architectural ancestor of every tandem network.**
- ◻ **Liu et al. (2018)**, training deep NNs for the inverse design of nanophotonic structures — the tandem-network paper that formalised the non-uniqueness fix.

### The non-uniqueness / one-to-many problem — *you will hit this*
Distinct geometries produce near-identical loss spectra, so a naive inverse network averages them into garbage.
- ◻ **"Deep learning methods for solving non-uniqueness of inverse design in photonics,"** *Optics Communications* (2023). Compares **tandem NN vs mixture density network vs conditional GAN**; **MDN best** for generating multiple valid solutions. https://www.sciencedirect.com/science/article/abs/pii/S0030401823008702
- ◻ **"Multi-headed tandem neural network approach for non-uniqueness in inverse design of layered photonic structures,"** *Optics & Laser Technology* (2024). Multiple output heads + self-attention constraint. https://www.sciencedirect.com/science/article/abs/pii/S0030399224004559
- ◻ **"An improved tandem neural network for the inverse design of nanophotonics devices"** (2020).
- ◻ **"On-Demand Inverse Design for Narrowband Nanophotonic Structures Based on Generative Model and Tandem Network"** (2025).
- ◻ **Bidirectional Adversarial Autoencoders for the design of Plasmonic Metasurfaces**, arXiv:2405.04056.
- ◻ **Diffusion model-based inverse design of photonic crystals for customized refraction**, PMC12717900 — diffusion models are the current generative frontier here.
- ◻ **"Correlating metasurface spectra with a generation-elimination framework,"** *Nature Communications* 14 (2023).
- ◻ **Efficient inverse design and spectrum prediction for nanophotonic devices based on deep recurrent NNs**, arXiv:2009.12510 — RNN treats the *spectrum as a sequence*, relevant if you predict full loss curves.

### Reinforcement learning route (no pre-collected dataset needed)
- ◻ **"Sample-efficient inverse design of freeform nanophotonic devices with physics-informed reinforcement learning,"** *Nanophotonics* (2024). PIRL = adjoint gradients + RL; ~10× sample efficiency over plain RL, escapes local minima. **"RL requires no pre-collected training data, is free of the non-uniqueness issue."** https://pmc.ncbi.nlm.nih.gov/articles/PMC11636486/
- ◻ **Deep RL for automated inverse design of photonic crystals for nanoscale laser cavities**, PMC11501320.
- ◻ **Multi-Agent RL for Inverse Design in Photonic Integrated Circuits**, arXiv:2506.18627.

### Neural operators — the "real" surrogate frontier
Relevant if you ever want to predict *fields* rather than scalars.
- ◻ **Neural Operator-Based Surrogate Solver for Free-Form Electromagnetic Inverse Design**, *ACS Photonics* (2023); arXiv:2302.01934. https://arxiv.org/pdf/2302.01934
- ◻ **Adjoint-method-based FNO surrogate solver for wavefront shaping in tunable metasurfaces** — **887.5× faster** than full-wave adjoint.
- ◻ **PIC2O-Sim: physics-inspired causality-aware dynamic convolutional neural operator for ultra-fast photonic FDTD**, arXiv:2406.17810.
- ◻ **Accelerated time-domain simulation of complex photonic structures with a data-aware FNO**, arXiv:2508.17238.
- ◻ **Generalizing deep surrogate solvers for broadband EM field prediction at unseen wavelengths**, arXiv:2408.02971 — directly addresses wavelength generalisation, which is your core dimension.
- ◻ **Physics-informed neural operators for predicting 3D EM fields transformed by metasurfaces**, arXiv:2512.15694.

### Physics-informed / physics-aware networks
- ◻ **"A physics-aware neural network for effective refractive index prediction of photonic waveguides" (EIMNet)**, *Optical & Quantum Electronics* (2025). Learned physical transformation layer cuts n_eff error **>50% vs a black-box network**. https://link.springer.com/article/10.1007/s11082-024-08009-8 — cheap, high-value idea to adopt.
- ◻ **PINN-based waveguide eigenanalysis** (2024) — embeds the Helmholtz eigenvalue problem + guided-mode existence constraint; effective-index relative errors 10⁻⁵–10⁻⁶, **no training data required**.
- ◻ **PINNs for solving Maxwell's equations in EM wave propagation** (2025).
- ◻ **Beyond Data-Driven: How PINNs are Reshaping Multi-Physics Design and Discovery**, arXiv:2606.21945.

---

## 5. Layer 4 — Making a surrogate work with limited simulation budget

This is the layer that will actually determine whether your project succeeds, and it is almost entirely absent from the PCF-SPR literature. **Strongest novelty opportunity.**

### Sampling / design of experiments
- ◻ **Latin Hypercube Sampling** is the default for surrogate training data; scales with dimension unlike grid sweeps; sample size set by a convergence study on R²/RMSE. One reference study swept **50 → 12,800 samples, doubling each time.**
- ◻ **"LHS in LHS": a new expansion strategy for Latin hypercube sampling in simulation design**, arXiv:2509.00159 — lets you *grow* an LHS design incrementally, which is exactly what you want when COMSOL runs trickle in. https://arxiv.org/html/2509.00159v1
- ◻ **A Surrogate-Based Adaptive Sampling Approach for Electromagnetic Problems**, *Int. J. Numerical Modelling* (2025). https://onlinelibrary.wiley.com/doi/10.1002/jnm.70121
- ◻ **Efficient Surrogate Model Development: Impact of Sample Size**, OSTI 1642420.
- ◻ **Taguchi orthogonal arrays** — used by the *Sci. Reports* PCF-SPR paper above; cheap screening, but too coarse for a generative model's training set.

### Active learning (cut simulation count by >50%)
- ◻ **"Active learning for photonics"** (IAIFI, 2026): *"Active learning with analytic Bayesian uncertainty cuts the simulation burden for photonic crystal design by more than half."* https://research.iaifi.org/posts/active-learning-for-photonics-2601-16287/
- ◻ **Bayesian Active Learning for Accelerated Design of Broadband Polarization-Insensitive Metasurfaces**, *Intelligent Computing* (2025). **36 initial data points, 5 iterations, best design out of 11 million candidates.** https://spj.science.org/doi/10.34133/icomputing.0135
- ◻ **Bayesian active learning for electromagnetic structure design** (2020).
- ◻ **Gradient-Informed Bayesian and Interior Point Optimization for Efficient Inverse Design in Nanophotonics**, arXiv:2602.18148.
- ◻ **Combining Bayesian Optimization, SVD and ML for Advanced Optical Design**, arXiv:2411.05496.

### Data augmentation when simulations are scarce
- ◻ **GAN data augmentation for photonic-based microwave frequency measurement**, *Optics Letters* 47(20), 5276 (2022). **75 experimental sets → 5,000 synthetic sets; 98.75% reduction in required data; 10× lower estimation error.** https://opg.optica.org/ol/abstract.cfm?uri=ol-47-20-5276 — the cleanest demonstration of GAN augmentation in photonics; the PCF-SPR GAN claims trace back to this idea.
- ◻ **Autoencoder Augmentation Network (AEAN)** for THz PCF biosensing parameters (see §2.3).
- **Caution to state in your paper:** a GAN trained on N simulations cannot create information that wasn't in those N simulations. Augmentation helps regularisation, not physics coverage. Several PCF papers overclaim here — being explicit about this is a differentiator.

### Multi-fidelity & transfer learning
- ◻ **Efficient nanophotonic device optimization using DNN trained with physics-based transfer learning (PBTL)**, arXiv:2506.10418. Claims **>80,000× speedup** vs direct simulation. https://arxiv.org/abs/2506.10418
- ◻ **Transfer learning on multi-dimensional data: NN-based surrogate modeling**, arXiv:2410.12241.
- ◻ **Multi-fidelity surrogates: from co-kriging to multi-fidelity neural networks**, arXiv:2605.02871.
- ◻ **Differentiable Multi-Fidelity Fusion**, arXiv:2306.06904.
- ◻ **Transfer-learning-enhanced POD-FNN surrogate** (arXiv:2604.21220) — includes an explicit COMSOL+MATLAB LHS data-generation recipe.
- ◻ **Inverse design of photonic surfaces via multi-fidelity ML ensemble + high-throughput femtosecond laser processing**, arXiv:2406.01471 — rare example with real fabrication in the loop.
- **Direct application for you:** coarse mesh / reduced wavelength grid = low fidelity (cheap, thousands of runs); converged mesh = high fidelity (expensive, hundreds). This is *the* obvious way to make a big PCF-SPR dataset affordable and no one in L2 has done it.

### Surrogate-assisted optimisation loops
- ◻ **Díaz-Manríquez et al., "A Review of Surrogate Assisted Multiobjective Evolutionary Algorithms,"** *Computational Intelligence and Neuroscience* (2016) — the canonical review.
- ◻ **Surrogate-Assisted NSGA-II for Expensive Multiobjective Optimization**, GECCO Companion (2023). https://dl.acm.org/doi/10.1145/3583133.3590746
- ◻ **Multi-objective robust optimization using adaptive surrogate**, arXiv:2203.01996.
- **Note:** sensitivity ↔ FOM ↔ resolution ↔ fabricability are genuinely conflicting objectives. A Pareto front over them, produced by surrogate-assisted NSGA-II, is a much stronger result than "we found one design with a big number," which is what most PCF-SPR papers report.

### Interpretability
- ◻ **SHAP on PCF-SPR** — see the PLOS One paper in §2.1 (claims to be *first* to combine XAI with ML for PCF-SPR; a follow-up must therefore go further than SHAP bar charts).
- ◻ **Tunable plasmonic absorption in metal-dielectric multilayers via FDTD + explainable ML**, arXiv:2508.04014.
- ◻ **Enhancing adjoint-optimization-based photonics inverse design with explainable ML**, arXiv:2109.14886.

---

## 6. Layer 5 — Dataset generation infrastructure (COMSOL side)

- ◻ **COMSOL LiveLink™ for MATLAB** — official product page and User's Guide (v6.3 PDF: https://doc.comsol.com/6.3/doc/com.comsol.help.llmatlab/LiveLinkForMATLABUsersGuide.pdf). Full API control of geometry, mesh, physics, solver, and postprocessing; `outersolnum` is the handle for parametric-sweep results.
- ◻ **iOptics @ Illinois**, "Using COMSOL for Simulations: Guide to Parameter Sweeps with MATLAB Scripting" (Feb 2025) — practical walkthrough. https://iopticsuiuc.web.illinois.edu/2025/02/05/using-comsol-for-simulations-an-overview-and-guide-to-parameter-sweeps-with-matlab-scripting/
- ◻ Published recipe seen repeatedly: *"datasets generated using Latin hypercube sampling with a fixed random seed and repeatedly calling the COMSOL forward solver through MATLAB scripts."*
- **Alternative worth evaluating:** COMSOL also has a Java API and `mph` (Python) bindings; and for pure mode-solving, open FEM/FD mode solvers exist. If licence-seat contention becomes the bottleneck for generating 10⁴–10⁵ samples, an open solver for the low-fidelity tier of a multi-fidelity scheme is the escape hatch. RP Photonics maintains a survey of mode solvers: https://www.rp-photonics.com/mode_solvers.html

### Practical pipeline problems the literature confirms are real
1. **Mode identification/tracking.** Which eigenmode is "the" core mode changes across a sweep, especially near resonance where core and SPP modes anticross. The "AI Algorithm for Mode Classification of PCF-SPR" paper exists precisely because of this. Automate it or your labels will be silently corrupted.
2. **Cost.** ~2 min/solve × wavelength points × geometries. 5,252 samples is roughly a week of continuous compute on modest hardware. Budget accordingly and design the sampling before you start burning cycles.
3. **Failed/non-converged solves.** Need automatic detection + exclusion, and they should be logged (they're informative about the design-space boundary).

---

## 7. Open code and data you can actually use

| Resource | Contents | Link |
|---|---|---|
| **ML_PCF** (Chugh et al., *Opt. Express* 2019) | PyTorch MLP, train/test .xlsx PCF mode-solution datasets, 5000-iter checkpoint | https://github.com/sunnychugh/ML_PCF |
| **ML-based-PCF-SPR-sensor** (Ehyaee) | `Collected_Data.csv` from COMSOL; 3 Jupyter notebooks (Scenario 1–3); ANN predicting **confinement loss + amplitude sensitivity**; claims to avoid needing Im(n_eff) | https://github.com/Arefe-Ehyaee/ML-based-PCF-SPR-sensor |
| Deep-learning PC nanocavity database | Announced as open-sourcing; verify availability | see §3 |

Beyond these, **there is no standard public PCF-SPR dataset or benchmark.** Every paper generates its own few-thousand rows and never releases them. Releasing a large, well-documented, geometry-grouped PCF-SPR dataset with a fixed benchmark split would be a genuinely citable contribution independent of your modelling results.

---

## 8. Gap analysis — where your contribution lives

What the existing PCF-SPR + ML literature has *not* done:

1. **Spectrum-level surrogates.** Everyone predicts a scalar (loss at one λ, or peak sensitivity). Nobody predicts the **full loss-vs-wavelength curve** and then derives Sλ, FOM, resolution, and FWHM from it. Deriving figures of merit from a predicted spectrum is both more useful and more physically honest — and it's why amplitude-sensitivity R² collapses to 0.87 in the current best paper.
2. **Honest evaluation.** Random splits with λ as a feature leak badly. **Geometry-grouped splits, and extrapolation splits (unseen n_a, unseen λ range, unseen topology)** would be a methodological correction the field needs.
3. **Flexible geometry representation.** Fixed 5–6 parameter vectors cap the design space at "hexagonal lattice, two hole sizes." FiberGNN (graph) and the CNN-on-RI-image approaches show the way to arbitrary topologies — necessary if a generative model is to *invent* designs rather than tune four knobs.
4. **Uncertainty + active learning.** No PCF-SPR paper reports predictive uncertainty or uses it to choose the next COMSOL run. Metasurface work shows >50% simulation savings. This is low-hanging and high-impact.
5. **Multi-fidelity data.** Nobody exploits cheap coarse-mesh solves. Direct route to a 10× larger effective dataset.
6. **Fabrication constraints in the loop.** Generative models will produce beautiful unmanufacturable fibres. Encoding stack-and-draw and coating constraints as hard constraints (or a differentiable penalty) is both novel here and necessary for credibility.
7. **Multi-objective Pareto reporting** instead of single-number sensitivity records.
8. **Experimental validation.** Almost the entire field is simulation-only; the *Communications Engineering* comb-like TFBG paper is a rare exception. Even a modest experimental tie-in dramatically raises the ceiling of where this can publish.

The safest strong framing: **"a spectrum-level, uncertainty-aware, multi-fidelity surrogate for PCF-SPR sensors, released with an open benchmark dataset, driving a fabrication-constrained generative design loop."** Each clause is a defensible novelty against the corpus above.

---

## 9. Immediate next actions

1. **Get the paywalled competitor papers** — priority order: the *J. Electromagnetic Waves & Applications* 10-model comparison (2026), the *Adv. Photonics Research* dual-channel ML paper (2026), the CAAE+PCNN PCF inverse-design paper, and FiberGNN. These four determine whether your plan is novel as stated.
2. **Clone and run `sunnychugh/ML_PCF`** — a working baseline in an afternoon, and its data format is a reasonable schema to adopt.
3. **Reproduce the PLOS One PCF-SPR setup** (6 inputs, 5,252 samples, tree ensembles) as your control, then show that a geometry-grouped split degrades it. That single experiment justifies the whole project.
4. **Decide the representation now** — parameter vector vs graph vs RI image — because it determines the COMSOL parameterisation, and regenerating the dataset later is expensive.
5. **Design the sampling before generating**: LHS (expandable per arXiv:2509.00159) over a fabricability-filtered design space, two fidelity tiers, mode-classification and convergence checks automated in the LiveLink script.

---

## 10. Coverage caveats

- This sweep is broad but **not exhaustive**. It is built from ~20 targeted searches plus full-text extraction of 5 papers. A systematic review would need Scopus/Web of Science queries with explicit strings and PRISMA-style screening — recommended before writing your own related-work section.
- Publisher paywalls blocked full-text verification for most Elsevier, Wiley, Springer, Taylor & Francis, and IEEE items; these are marked ◻/⛔ and their reported metrics are unverified claims.
- Sensitivity figures quoted from abstracts across this field vary by orders of magnitude (9,000 → 125,000 nm/RIU) under similar conditions. Treat them as non-comparable across papers unless you check the definition and RI range used.
