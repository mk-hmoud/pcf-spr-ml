# Systematic search protocol — ML surrogates & inverse design for PCF-SPR sensors

**Reviewer:** M. Khalil · **Protocol written:** 2026-11-14 · **Status:** identification run complete (2026-11-14): 8,605 records → 5,498 unique works; screening pending

PRISMA-2020-shaped. Write the method down *before* screening and do not change
the inclusion criteria after seeing results — that is what makes the review
defensible. This supersedes `../review/PROTOCOL.md`, which was OpenAlex-only and
never screened; the eligibility, extraction and appraisal sections below are
carried over from it (they were sound) and the *information-sources*, *search*,
*supplementary-retrieval* and *deduplication* sections are rebuilt for the
multi-source pipeline in this directory.

---

## 1. Review questions

- **RQ1.** How has ML been used as a surrogate for full-wave simulation of PCF-SPR sensors — with what inputs, targets, dataset sizes, model families, and reported accuracy?
- **RQ2.** How is the training data generated and how is generalisation evaluated? Specifically: what sampling designs are used, and are train/test splits grouped by geometry or split at random?
- **RQ3.** Which methods from the wider nanophotonic-inverse-design literature (uncertainty, active learning, multi-fidelity, operator learning, generative design) have *not* yet been transferred to PCF-SPR?
- **RQ4.** How many studies validate against fabrication or experiment rather than simulation alone?

RQ2 and RQ4 are where the field is weakest, so they are the most likely source
of a publishable methodological contribution. RQ3 is why the search deliberately
includes the `transfer`-tier blocks (C1/C2/D1).

## 2. Eligibility criteria

**Include** if all of:
- Concerns an optical-fibre-based plasmonic/SPR refractive-index sensor, or a PCF whose optical properties are the modelling target
- Applies a data-driven model (any: linear regression through to deep generative models) to predict optical properties, sensor figures of merit, or to generate designs
- Reports enough method detail to extract at least: dataset size, inputs, targets, model family
- Peer-reviewed article, conference paper, or preprint; English

**Exclude** (tag with the code, do not silently drop):
- `E-signal` — ML only on *downstream signal processing* of measured spectra, no design-space modelling (legitimate adjacent set; keep tagged)
- `E-bulk` — bulk/prism (Kretschmann) SPR only, no fibre
- `E-review` — review/editorial/comment with no primary data — but harvest its reference list (§5)
- `E-reverse` — photonic *neural networks* (optics used to compute ML — the reverse topic; a large, persistent false-positive class, mostly from the `transfer` blocks)
- `E-dup` — duplicate of an included study
- `E-notext` — full text unobtainable after library request + author contact (record it; it belongs in the PRISMA diagram)

**No date limit.** The field starts at Hassani & Skorobogatiy 2006; ML work
starts ~2019. A limit buys nothing and costs defensibility. `harvest.py`
defaults `--from-year 2006`.

## 3. Information sources

| Source | Role | Access | In pipeline |
|---|---|---|---|
| **OpenAlex** | Primary recall; ~250M works, abstracts, OA locations, citation edges | free API (offset paging; cursor now needs a key) | `sources.openalex` |
| **Semantic Scholar** | Second recall base; citation graph for §5 | free API (keyless, rate-limited) | `sources.semanticscholar` |
| **arXiv** | Preprints (this field's newest work appears here first) | free API | `sources.arxiv` |
| **Europe PMC** | Biomedical-leaning subset (cancer/malaria/biosensing); largest single contributor | free API | `sources.europepmc` |
| **Crossref** | DOI/metadata reconciliation only — **not** keyword recall (no boolean/phrase search; ~1/600 on-topic, almost no abstracts) | free API | `sources.crossref` (not in default run) |
| **Scopus / Web of Science / IEEE Xplore** | **Expected by optics referees**; curated, reproducible-by-export | institutional (not currently held) | `import_ris.py` + `scopus_wos_ieee_strings.md` |
| **Google Scholar** | Forward-citation spot checks only — not reproducible, never primary | manual | — |

**Why keep Scopus/WoS/IEEE in the protocol despite no access yet:** the methods
section needs the sentence *"records were retrieved from Scopus, Web of Science,
IEEE Xplore and the open sources above."* The strings are pre-generated
(`gen_db_strings.py`) so the moment access exists the export is a copy-paste.

## 4. Search strategy

Defined once, structurally, in `search_terms.py` as eight blocks; each block is
AND-across concept-groups, OR-within a group. Every database query is *derived*
from the same blocks (translators in `search_terms.py`), so the strategy has a
single source of truth and the per-database strings cannot drift.

| Block | Tier | Intent |
|---|---|---|
| A1 | core | PCF + SPR + ML — the core intersection |
| A2 | core | PCF + target quantities (confinement loss, sensitivities) + prediction |
| B1 | core | PCF + ML + general optical properties (method backbone) |
| B2 | core | Fibre-optic SPR + ML without requiring "PCF" |
| C1 | transfer | Nanophotonic inverse design / surrogate solvers (method transfer) |
| C2 | transfer | Active learning / multi-fidelity / transfer learning / augmentation for EM sim |
| D1 | transfer | Non-uniqueness / one-to-many in inverse design |
| E1 | core | PCF-SPR device literature, for design-space ranges and baselines |

Deliberately recall-biased and overlapping: at identification a duplicate costs
nothing, a missed paper costs a referee comment. Precision is recovered at
screening, not in the query. Searched over **title + abstract** (full-text search
returns ~20× the volume, almost all passing mentions).

## 5. Supplementary retrieval — citation chasing (`expand.py`)

Database search alone typically finds 70–80% of the eligible set. Close the gap:

1. **Backward chasing** — the reference list of every core/included work (OpenAlex `referenced_works`).
2. **Forward chasing** — everything citing each core/included work (OpenAlex `cites:` filter).
3. **Author chasing** — the productive groups publish in clusters; once identified, sweep their output (manual, from `master.csv`).
4. **Preprint sweep** — arXiv `physics.optics`, covered by the `arxiv` source on each re-run.

`expand.py` automates (1) and (2) from the core set and writes candidates that
`merge.py` folds in and dedups. Start narrow (`--max-seeds`) and widen.

## 6. Selection process

1. **De-duplicate** — `merge.py`: DOI match (case-folded, prefix-stripped) **and** normalized-title match, unifying DOI-less preprints with their published versions. Cross-source: the `found_in` column records every database that returned the work.
2. **Title/abstract screen** in `out/master.csv` → `include` / `exclude` / `maybe`, with an exclusion code from §2.
3. **Full-text screen** for everything not clearly excluded.
4. **Calibration** — a second person independently screens a 20% random sample; report Cohen's κ. If κ < 0.6, rewrite the criteria and re-screen. Working alone: screen that 20% twice, ≥1 week apart, report intra-rater agreement.
5. Record counts at each stage for the PRISMA flow diagram (`prisma_counts.json` gives identification/dedup; fill screening/eligibility by hand).

## 7. Data extraction schema

Columns pre-created in `master.csv`. For each included study record:

**Bibliographic** — authors, year, venue, DOI, citations, `found_in`
**Device** — fibre type (solid-core / D-shaped / dual-core / multi-channel), metal + thickness, extra layers (TiO₂, MXene, graphene), analyte RI range, wavelength range
**Data** — n samples, generator (COMSOL / Lumerical / other FEM), sampling design (grid / factorial / Taguchi / LHS / random), mesh + convergence reporting, whether data is public
**Model** — family, architecture, hyperparameter search, software
**Targets** — scalar at fixed λ vs full spectrum; which quantities
**Evaluation** — split protocol (**flag random-vs-grouped explicitly — this is RQ2**), CV folds, metrics, whether error is reported per-target
**Optimisation** — search method coupled to the surrogate (GA / PSO / NSGA-II / BO / none)
**Rigour flags** — uncertainty quantified? fabrication constraints? experimental validation? code/data released?

## 8. Risk-of-bias / quality appraisal

No standard instrument exists for simulation-ML studies, so use this explicit
custom checklist and publish it. Score each study 0/1 on:

1. Dataset size and generation fully specified and reproducible
2. Sampling design justified (not just a uniform grid)
3. Train/test split protocol stated **and** grouped appropriately
4. Baseline compared against (not only "our model got R²=0.99")
5. Hyperparameter selection described, tuned on validation not test
6. Error reported per target quantity, not pooled
7. Any uncertainty quantification
8. Fabrication feasibility addressed
9. Experimental validation
10. Code or data released

Report the distribution. Working prediction: the median study scores 3–4/10 and
criterion 3 fails almost universally — that failure *is* the thesis's motivation.

## 9. Synthesis

Narrative + structured tables; **no meta-analysis** — effect sizes (R², nm/RIU)
are not commensurable across studies (different design spaces, RI ranges, split
protocols), so pooling would be meaningless. Say so in the methods; it pre-empts
the obvious referee question. Plan on: an evidence map (method × target × year),
a dataset-size-over-time plot, a rigour-flag frequency table, and a gap matrix
(methods from C1/C2/D1 × whether applied to PCF-SPR yet).

## 10. Reproducibility

`search_terms.py` + the scripts regenerate the corpus from the query list alone.
Record the run date (stored in `harvest_log.json`); OpenAlex/S2 are living
databases and counts drift. Archive `out/raw_records.jsonl` with the manuscript.
