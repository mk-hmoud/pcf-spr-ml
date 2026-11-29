#!/usr/bin/env python3
"""
Merge + deduplicate the federated harvest into one master corpus.

Reads out/raw_records.jsonl (lossless, multi-source, with duplicates) and emits:

  out/master.csv        one row per UNIQUE work, with full provenance, ready to
                        screen (blank screening columns, as in the PROTOCOL)
  out/master.jsonl      same, machine-readable, abstracts intact
  out/prisma_counts.json  identification/dedup counts for the PRISMA diagram

Deduplication (the part a referee will scrutinise):
  1. DOI match (case-folded, prefix-stripped)   -- the strong signal
  2. normalised-title match                      -- catches the arXiv-vs-journal
     and conference-vs-journal copies that have different DOIs or none at all
A DOI-less record (e.g. an arXiv preprint) is folded into a DOI group when some
other source reported the same normalised title *with* a DOI.

Merging a group keeps the richest field across sources: longest title, longest
abstract, max citation count, first available OA PDF. `found_in` records every
database that returned the work -- that cross-source agreement is the evidence
the corpus is complete, not the output of one tool you have to take on faith.
"""

from __future__ import annotations

import collections
import json
import pathlib
import re

import pandas as pd

import search_terms as st

OUT = pathlib.Path(__file__).parent / "out"
TIER_OF = {b.id: b.tier for b in st.BLOCKS}

_WS = re.compile(r"\s+")
_NONALNUM = re.compile(r"[^a-z0-9 ]+")


def norm_title(title: str) -> str:
    t = (title or "").lower()
    t = _NONALNUM.sub(" ", t)
    t = _WS.sub(" ", t).strip()
    return t


def norm_doi(doi: str | None) -> str:
    """Case-fold and strip a DOI so two spellings of the same DOI dedup.
    Defensive: do not assume the harvest already cleaned it."""
    if not doi:
        return ""
    doi = doi.strip().lower()
    for pre in ("https://doi.org/", "http://doi.org/", "doi:"):
        if doi.startswith(pre):
            doi = doi[len(pre):]
    return doi


def load() -> list[dict]:
    # the keyword harvest, plus citation-expansion candidates (expand.py) and
    # manual RIS imports from paywalled databases (import_ris.py), if present
    paths = [OUT / "raw_records.jsonl", OUT / "expanded_records.jsonl",
             OUT / "imports_records.jsonl"]
    if not paths[0].exists():
        raise SystemExit(f"{paths[0]} not found — run harvest.py first")
    recs = []
    for path in paths:
        if not path.exists():
            continue
        with path.open() as fh:
            for line in fh:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    r["doi"] = norm_doi(r.get("doi"))
                    recs.append(r)
    return recs


MIN_TITLE_TOKENS = 5  # below this a shared title is too generic to merge on


def dedup_key_map(recs: list[dict]) -> dict[int, str]:
    """Return record-index -> group key.

    Two records are the SAME work if they share a DOI *or* a specific
    normalized title. This must be transitive: an arXiv preprint and its
    journal version have DIFFERENT DOIs but the same title, so a pure
    group-by-DOI misses them (the bug that left 61 duplicate titles). We take
    the transitive closure with union-find over both signals.

    A shared title only merges when it is specific (>= MIN_TITLE_TOKENS words),
    so generic titles ("Editorial", "Introduction") don't collapse unrelated
    papers; those fall back to DOI (or, lacking one, stay separate)."""
    parent = list(range(len(recs)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    first_by_doi: dict[str, int] = {}
    first_by_title: dict[str, int] = {}
    for i, r in enumerate(recs):
        doi = norm_doi(r["doi"])
        if doi:
            if doi in first_by_doi:
                union(i, first_by_doi[doi])
            else:
                first_by_doi[doi] = i
        nt = norm_title(r["title"])
        if nt and len(nt.split()) >= MIN_TITLE_TOKENS:
            if nt in first_by_title:
                union(i, first_by_title[nt])
            else:
                first_by_title[nt] = i

    return {i: f"grp:{find(i)}" for i in range(len(recs))}


def _longest(values) -> str:
    vals = [v for v in values if v]
    return max(vals, key=len) if vals else ""


def _max(values):
    vals = [v for v in values if isinstance(v, (int, float))]
    return max(vals) if vals else None


def _mode_year(values):
    vals = [v for v in values if v]
    if not vals:
        return None
    return collections.Counter(vals).most_common(1)[0][0]


def merge_group(group: list[dict]) -> dict:
    sources = sorted({r["source"] for r in group})
    blocks = sorted({r["block"] for r in group})
    tiers = sorted({TIER_OF.get(b, "?") for b in blocks})
    source_ids = "|".join(sorted({f"{r['source']}:{r['source_id']}" for r in group}))
    dois = sorted({norm_doi(r["doi"]) for r in group if norm_doi(r["doi"])})
    pdfs = [r["oa_pdf_url"] for r in group if r["oa_pdf_url"]]
    landings = [r["landing_url"] for r in group if r["landing_url"]]
    # authors: take the longest author list seen
    authors = max((r["authors"] for r in group), key=len, default=[])
    return {
        "doi": dois[0] if dois else "",
        "title": _longest(r["title"] for r in group),
        "year": _mode_year(r["year"] for r in group),
        "venue": _longest(r["venue"] for r in group),
        "type": _longest(r["type"] for r in group),
        "first_author": authors[0] if authors else "",
        "n_authors": len(authors),
        "cited_by": _max(r["cited_by"] for r in group),
        "is_core": "yes" if "core" in tiers else "no",
        "tiers": "|".join(tiers),
        "blocks": "|".join(blocks),
        "found_in": "|".join(sources),
        "n_sources": len(sources),
        "all_dois": "|".join(dois),
        "source_ids": source_ids,
        "oa_pdf_url": pdfs[0] if pdfs else "",
        "landing_url": landings[0] if landings else "",
        "abstract": _longest(r["abstract"] for r in group),
        # screening columns — filled in by hand, per PROTOCOL.md
        "screen_title_abstract": "",
        "exclusion_reason": "",
        "screen_fulltext": "",
        "n_samples": "",
        "inputs": "",
        "targets": "",
        "models": "",
        "best_metric": "",
        "split_protocol": "",
        "notes": "",
    }


def main() -> int:
    recs = load()
    keys = dedup_key_map(recs)
    groups: dict[str, list[dict]] = collections.defaultdict(list)
    for i, r in enumerate(recs):
        groups[keys[i]].append(r)

    merged = [merge_group(g) for g in groups.values()]
    df = pd.DataFrame(merged)
    # surface the highest-confidence records first: core, multi-source, cited
    df = df.sort_values(
        ["is_core", "n_sources", "cited_by"],
        ascending=[False, False, False],
        na_position="last",
    ).reset_index(drop=True)

    df.to_csv(OUT / "master.csv", index=False)
    with (OUT / "master.jsonl").open("w") as fh:
        for row in df.to_dict(orient="records"):
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    per_source = collections.Counter(r["source"] for r in recs)
    counts = {
        "raw_records": len(recs),
        "raw_per_source": dict(per_source),
        "unique_works": len(df),
        "duplicates_removed": len(recs) - len(df),
        "unique_core": int((df["is_core"] == "yes").sum()),
        "unique_transfer": int((df["is_core"] == "no").sum()),
        "found_by_multiple_sources": int((df["n_sources"] > 1).sum()),
        "with_doi": int((df["doi"] != "").sum()),
        "with_oa_pdf": int((df["oa_pdf_url"] != "").sum()),
        "with_abstract": int((df["abstract"] != "").sum()),
        "source_overlap_histogram": dict(
            collections.Counter(df["n_sources"].tolist())
        ),
    }
    (OUT / "prisma_counts.json").write_text(json.dumps(counts, indent=2))
    print(json.dumps(counts, indent=2))
    print(f"\nWrote {len(df)} unique works to {OUT/'master.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
