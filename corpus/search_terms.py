#!/usr/bin/env python3
"""
Search strategy for the PCF-SPR + machine-learning systematic search.

This is the SINGLE SOURCE OF TRUTH for what we look for. Every database
(OpenAlex, Semantic Scholar, Crossref, arXiv, Europe PMC) is queried from the
same structured blocks below; each source module translates them into its own
query syntax. That is what makes the search reproducible and defensible: there
is exactly one place where the concepts live, and the per-source strings are
derived, never hand-maintained.

A block is a list of CONCEPT GROUPS. The query is:

    (group1 term OR ...) AND (group2 term OR ...) AND ...

i.e. AND across groups, OR within a group. This is the standard
building-block search structure used in systematic reviews.

`tier`:
    "core"      -> the tight topic: fibre/PCF SPR sensors modelled with ML
    "transfer"  -> the wider method literature we want to pull FROM
                   (nanophotonic inverse design, surrogates, data-efficiency).
                   This is where the thesis's novelty gaps live, so we cast wide.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Block:
    id: str
    tier: str  # "core" | "transfer"
    rationale: str
    groups: list[list[str]]


BLOCKS: list[Block] = [
    Block(
        "A1", "core",
        "Core intersection: PCF-SPR devices modelled with ML",
        [
            ["photonic crystal fiber", "photonic crystal fibre",
             "microstructured optical fiber", "microstructured optical fibre"],
            ["surface plasmon resonance", "plasmonic", "SPR"],
            ["machine learning", "deep learning", "neural network", "surrogate"],
        ],
    ),
    Block(
        "A2", "core",
        "Same core, reached via the target quantities rather than the method name",
        [
            ["photonic crystal fiber", "photonic crystal fibre"],
            ["confinement loss", "amplitude sensitivity", "wavelength sensitivity"],
            ["machine learning", "deep learning", "neural network",
             "regression", "prediction"],
        ],
    ),
    Block(
        "B1", "core",
        "ML for PCF optical properties generally (non-SPR backbone methods)",
        [
            ["photonic crystal fiber", "photonic crystal fibre"],
            ["machine learning", "deep learning", "neural network",
             "artificial neural network"],
            ["effective index", "dispersion", "mode area", "optical properties"],
        ],
    ),
    Block(
        "B2", "core",
        "Fibre-optic SPR sensors + ML, without requiring the PCF phrasing",
        [
            ["optical fiber sensor", "fiber optic sensor", "fibre optic sensor",
             "D-shaped fiber", "D-shaped fibre", "tilted fiber Bragg grating"],
            ["surface plasmon resonance", "plasmonic"],
            ["machine learning", "deep learning", "neural network"],
        ],
    ),
    Block(
        "C1", "transfer",
        "Surrogate modelling / inverse design in nanophotonics (method transfer)",
        [
            ["nanophotonic", "metasurface", "photonic device", "plasmonic"],
            ["inverse design", "surrogate model", "surrogate solver"],
            ["deep learning", "neural network", "neural operator"],
        ],
    ),
    Block(
        "C2", "transfer",
        "Data-efficiency methods for expensive EM simulation",
        [
            ["active learning", "multi-fidelity", "multifidelity",
             "transfer learning", "data augmentation"],
            ["photonic", "nanophotonic", "electromagnetic", "metasurface"],
            ["surrogate", "simulation", "neural network"],
        ],
    ),
    Block(
        "D1", "transfer",
        "Non-uniqueness / one-to-many, the failure mode of inverse design",
        [
            ["inverse design", "tandem neural network", "mixture density network"],
            ["photonic", "nanophotonic", "metasurface"],
            ["non-uniqueness", "one-to-many", "degenerate", "ill-posed"],
        ],
    ),
    Block(
        "E1", "core",
        "The PCF-SPR device literature itself, to establish design-space ranges",
        [
            ["photonic crystal fiber", "photonic crystal fibre"],
            ["surface plasmon resonance"],
            ["biosensor", "refractive index sensor", "refractive-index sensor"],
        ],
    ),
]


# --------------------------------------------------------------------------
# Per-source query translators. Same blocks in, native syntax out.
# --------------------------------------------------------------------------

def _q(term: str, quote_char: str = '"') -> str:
    """Quote a phrase (has whitespace); leave a single token bare."""
    return f"{quote_char}{term}{quote_char}" if " " in term or "-" in term else term


def to_openalex(groups: list[list[str]]) -> str:
    """OpenAlex title_and_abstract.search: boolean (a OR b) AND (c OR d)."""
    return " AND ".join(
        "(" + " OR ".join(_q(t) for t in g) + ")" for g in groups
    )


def to_semanticscholar(groups: list[list[str]]) -> str:
    """S2 bulk search: '+' = AND, '|' = OR, '"' phrase, '()' grouping."""
    return " + ".join(
        "(" + " | ".join(_q(t) for t in g) + ")" for g in groups
    )


def to_arxiv(groups: list[list[str]]) -> str:
    """arXiv Atom API: abstract-field search, boolean AND/OR with grouping."""
    parts = []
    for g in groups:
        ors = " OR ".join(f'abs:"{t}"' for t in g)
        parts.append("(" + ors + ")")
    return " AND ".join(parts)


def to_europepmc(groups: list[list[str]]) -> str:
    """Europe PMC: default free-text over title+abstract; phrases quoted."""
    parts = []
    for g in groups:
        ors = " OR ".join(_q(t) for t in g)
        parts.append("(" + ors + ")")
    return " AND ".join(parts)


def to_scopus(groups: list[list[str]]) -> str:
    """Scopus Advanced Search: TITLE-ABS-KEY(...) with AND/OR and " phrases."""
    inner = " AND ".join(
        "(" + " OR ".join(f'"{t}"' for t in g) + ")" for g in groups
    )
    return f"TITLE-ABS-KEY({inner})"


def to_wos(groups: list[list[str]]) -> str:
    """Web of Science Advanced Search: TS=(topic) with AND/OR and " phrases."""
    inner = " AND ".join(
        "(" + " OR ".join(f'"{t}"' for t in g) + ")" for g in groups
    )
    return f"TS=({inner})"


def to_ieee(groups: list[list[str]]) -> str:
    """IEEE Xplore command/advanced search: boolean over all metadata."""
    return " AND ".join(
        "(" + " OR ".join(f'"{t}"' for t in g) + ")" for g in groups
    )


def to_crossref_bibliographic(groups: list[list[str]]) -> str:
    """Crossref has no real boolean search; it is bag-of-words relevance.
    Use the most specific (first) synonym of each group as the bibliographic
    query, then filter client-side (see sources.crossref) by requiring at least
    one synonym from every group to appear in the title."""
    return " ".join(g[0] for g in groups)


# Quick visual check when run directly: python3 search_terms.py
if __name__ == "__main__":
    for b in BLOCKS:
        print(f"\n### {b.id} [{b.tier}] — {b.rationale}")
        print("  OpenAlex :", to_openalex(b.groups))
        print("  S2       :", to_semanticscholar(b.groups))
        print("  arXiv    :", to_arxiv(b.groups))
        print("  EuropePMC:", to_europepmc(b.groups))
        print("  Crossref :", to_crossref_bibliographic(b.groups))
