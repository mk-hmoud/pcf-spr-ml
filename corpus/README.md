# `corpus/` — federated literature search for ML-designed PCF-SPR sensors

A fresh, multi-source, deduplicated, provenance-tracked harvest of the
literature for the thesis *"Machine learning in designing PCF-SPR sensors."*
Built to replace the single-source (OpenAlex-only), never-screened pile in
`../review/`.

## Why this exists / what's different from `../review/`

| | `../review/` | `corpus/` (this) |
|---|---|---|
| Databases | OpenAlex only | OpenAlex + Semantic Scholar + arXiv + Europe PMC (+ RIS import for Scopus/WoS/IEEE) |
| Citation chasing | described, never run | automated, `expand.py` |
| Dedup | OpenAlex-ID only (admits leftover dups) | DOI **and** normalized-title, across sources |
| Provenance | n/a | `found_in` column: every database that returned each work |
| Screening | 0 of 2,212 rows done | screening columns ready; recall-first by design |

No single database is complete. Different ones index different venues (the old
protocol's own note: IEEE is under-indexed outside IEEE Xplore). Querying many
and merging — with a column that shows which databases agreed on each paper — is
what lets you claim completeness and have it hold up to a referee.

**Sources that run (all keyless, all with real phrase search + abstracts):**
OpenAlex, Semantic Scholar, arXiv, Europe PMC. **Crossref was tried and
dropped** from the keyword harvest: it has no boolean/phrase search and ships
almost no abstracts, so a 3-concept query returns word-soup (measured 1/600
on-topic). Its `crossref()` fetcher is kept in `sources.py` for metadata/DOI
reconciliation only. **OpenAlex uses offset paging**, not cursor paging, because
OpenAlex now gates cursor paging past page 1 behind a free API key; offset
paging is keyless up to 10k results per block (no block is near that). Getting a
free OpenAlex key would lift that ceiling — set `OPENALEX_KEY` and switch back
to cursor paging if a block ever needs it.

### Last run (2026-11-14)

| | |
|---|---|
| Raw records (4 sources × 8 blocks) | 8,605 |
| — OpenAlex / Semantic Scholar / Europe PMC / arXiv | 2,468 / 1,988 / 3,948 / 201 |
| **Unique works after cross-source dedup** | **5,498** |
| Core (tight topic) / transfer (method literature) | 1,222 / 4,276 |
| Found by ≥2 databases | 1,731 |
| With DOI / abstract / OA-PDF link | 5,289 / 4,929 / 4,071 |

Numbers drift (OpenAlex/S2 are living databases); re-run before submission.

## Pipeline

```
search_terms.py ──► harvest.py ──► out/raw_records.jsonl ─┐
   (one strategy,     (4 sources ×                        │
    all sources)       8 blocks)                          │
                                                          ├─► merge.py ──► out/master.csv
expand.py ──► out/expanded_records.jsonl ─────────────────┤        (dedup + provenance)
   (citation chasing from the core set)                   │
                                                          │
import_ris.py ──► out/imports_records.jsonl ──────────────┘
   (manual Scopus/WoS/IEEE exports, when you have access)
```

## Run it

```bash
cd corpus

python3 harvest.py              # all 4 sources × 8 blocks (needs network; ~5 min)
python3 merge.py                # dedup → out/master.csv  (the thing you screen)

python3 expand.py               # citation chasing from the core set (optional, wider)
python3 merge.py                # re-run to fold the expansion in

# when you get institutional access:
python3 gen_db_strings.py       # (re)generate scopus_wos_ieee_strings.md
#   …run those strings, export RIS into imports/<db>/, then:
python3 import_ris.py
python3 merge.py
```

Useful flags: `harvest.py --tier core` (tight topic only),
`--sources openalex,arxiv`, `--from-year 2015`, `--dry-run`.

## Outputs (`out/`)

- **`master.csv`** — one row per unique work, sorted core-first / multi-source /
  cited. Columns include `found_in`, `n_sources`, `blocks`, `is_core`, plus
  blank screening columns (`screen_title_abstract`, `exclusion_reason`, …) you
  fill in per `PROTOCOL.md`.
- `master.jsonl` — same, abstracts intact, machine-readable.
- `raw_records.jsonl` — lossless audit trail, every record from every source.
- `prisma_counts.json` — identification/dedup numbers for the PRISMA diagram.
- `harvest_log.json` — per-(source, block) tallies and any source failures.

## Reproducibility

Everything regenerates from `search_terms.py` alone. OpenAlex/S2 are living
databases — record the run date (`harvest_log.json` stores it) and archive
`raw_records.jsonl` with the thesis. See `PROTOCOL.md` for the full PRISMA-shaped
method, eligibility criteria, extraction schema, and quality-appraisal checklist.
