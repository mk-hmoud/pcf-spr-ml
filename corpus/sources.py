#!/usr/bin/env python3
"""
Per-database fetchers for the federated literature search.

Every fetcher takes a `Block` and yields NORMALIZED records with the same shape
(see `normalized()` for the schema), so the orchestrator and the merge/dedup
step never need to know which database a record came from. The original payload
is preserved under `raw` for audit.

All sources here are free and keyless. Scopus / Web of Science / IEEE Xplore
need institutional login and are handled by exporting RIS manually — see
scopus_wos_ieee_strings.md.

Network etiquette:
  * OpenAlex & Crossref: pass `mailto` for the faster "polite pool".
  * Semantic Scholar: keyless is rate-limited (~1 req/s, bursty 429s) -> backoff.
  * arXiv: the API docs ask for >=3 s between calls -> we sleep 3 s.
  * Europe PMC: generous, but we stay polite.
"""

from __future__ import annotations

import time
import urllib.parse
import xml.etree.ElementTree as ET
from typing import Iterator

import requests

import search_terms as st

MAILTO = "mhmdkhalil.h@gmail.com"
UA = f"photonics-designer-litsearch/1.0 (mailto:{MAILTO})"
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": UA})


# --------------------------------------------------------------------------
# normalized record schema
# --------------------------------------------------------------------------
def _s(v) -> str:
    """Coerce any API field to a string. Some sources hand back a dict or list
    where a string is expected (e.g. Europe PMC bookOrReportDetails); never let
    that crash the whole harvest."""
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, (list, tuple)):
        return " ".join(_s(x) for x in v)
    if isinstance(v, dict):
        return " ".join(_s(x) for x in v.values())
    return str(v)


def normalized(
    *,
    source: str,
    source_id: str,
    doi: str,
    title: str,
    year,
    venue: str,
    rec_type: str,
    authors: list[str],
    abstract: str,
    cited_by,
    oa_pdf_url: str,
    landing_url: str,
    block: str,
    raw: dict,
) -> dict:
    return {
        "source": source,
        "source_id": _s(source_id),
        "doi": _clean_doi(doi),
        "title": _s(title).strip(),
        "year": year,
        "venue": _s(venue).strip(),
        "type": _s(rec_type).strip(),
        "authors": [_s(a) for a in (authors or [])],
        "abstract": _s(abstract).strip(),
        "cited_by": cited_by,
        "oa_pdf_url": _s(oa_pdf_url),
        "landing_url": _s(landing_url),
        "block": block,
        "raw": raw,
    }


def _clean_doi(doi: str | None) -> str:
    if not doi:
        return ""
    doi = doi.strip().lower()
    for pre in ("https://doi.org/", "http://doi.org/", "doi:"):
        if doi.startswith(pre):
            doi = doi[len(pre):]
    return doi


def _get(url: str, params: dict | None = None, max_tries: int = 8, timeout: int = 60):
    """GET with exponential backoff. Retries 429/5xx, and also 401/403 — OpenAlex
    intermittently 401s mid-cursor on the polite pool, which is transient; if it
    is really permanent the retries exhaust and we raise, same as before."""
    for attempt in range(max_tries):
        resp = SESSION.get(url, params=params, timeout=timeout)
        if resp.status_code in (401, 403, 429, 500, 502, 503, 504):
            time.sleep(min(2 ** attempt, 60))
            continue
        resp.raise_for_status()
        return resp
    resp.raise_for_status()
    return resp


# --------------------------------------------------------------------------
# OpenAlex  — https://api.openalex.org/works
# --------------------------------------------------------------------------
_OA_FIELDS = ",".join([
    "id", "doi", "title", "publication_year", "type", "cited_by_count",
    "authorships", "primary_location", "open_access", "best_oa_location",
    "abstract_inverted_index", "referenced_works_count",
])


def _deinvert(idx: dict | None) -> str:
    if not idx:
        return ""
    positions: list[tuple[int, str]] = []
    for word, spots in idx.items():
        positions.extend((p, word) for p in spots)
    return " ".join(w for _, w in sorted(positions))


def openalex(block: st.Block, from_year: int) -> Iterator[dict]:
    q = st.to_openalex(block.groups)
    # Offset ("page") paging, NOT cursor: OpenAlex now gates cursor paging past
    # page 1 behind a free API key, but offset paging stays key-free up to the
    # 10k-result ceiling (page * per-page <= 10000). No block here is near that.
    per_page, page = 200, 1
    while page * per_page <= 10_000:
        params = {
            "filter": f"title_and_abstract.search:{q},from_publication_date:{from_year}-01-01",
            "per-page": per_page,
            "page": page,
            "select": _OA_FIELDS,
            "mailto": MAILTO,
        }
        payload = _get("https://api.openalex.org/works", params).json()
        results = payload["results"]
        if not results:
            break
        for rec in results:
            loc = rec.get("primary_location") or {}
            src = loc.get("source") or {}
            best = rec.get("best_oa_location") or {}
            authors = [(a.get("author") or {}).get("display_name", "")
                       for a in (rec.get("authorships") or [])]
            yield normalized(
                source="openalex",
                source_id=rec["id"].rsplit("/", 1)[-1],
                doi=rec.get("doi") or "",
                title=rec.get("title") or "",
                year=rec.get("publication_year"),
                venue=src.get("display_name") or "",
                rec_type=rec.get("type") or "",
                authors=authors,
                abstract=_deinvert(rec.get("abstract_inverted_index")),
                cited_by=rec.get("cited_by_count", 0),
                oa_pdf_url=best.get("pdf_url") or "",
                landing_url=(best.get("landing_page_url")
                             or loc.get("landing_page_url") or ""),
                block=block.id,
                raw=rec,
            )
        if len(results) < per_page:   # last page
            break
        page += 1
        time.sleep(0.15)


# --------------------------------------------------------------------------
# Semantic Scholar  — Graph API bulk search
# https://api.semanticscholar.org/graph/v1/paper/search/bulk
# --------------------------------------------------------------------------
_S2_FIELDS = ("title,abstract,year,venue,publicationTypes,externalIds,"
              "citationCount,openAccessPdf,authors")


def semanticscholar(block: st.Block, from_year: int) -> Iterator[dict]:
    q = st.to_semanticscholar(block.groups)
    url = "https://api.semanticscholar.org/graph/v1/paper/search/bulk"
    token = None
    while True:
        params = {"query": q, "fields": _S2_FIELDS, "year": f"{from_year}-"}
        if token:
            params["token"] = token
        payload = _get(url, params).json()
        for rec in payload.get("data", []) or []:
            ext = rec.get("externalIds") or {}
            oa = rec.get("openAccessPdf") or {}
            authors = [a.get("name", "") for a in (rec.get("authors") or [])]
            ptypes = rec.get("publicationTypes") or []
            yield normalized(
                source="semanticscholar",
                source_id=rec.get("paperId", ""),
                doi=ext.get("DOI") or "",
                title=rec.get("title") or "",
                year=rec.get("year"),
                venue=rec.get("venue") or "",
                rec_type=";".join(ptypes),
                authors=authors,
                abstract=rec.get("abstract") or "",
                cited_by=rec.get("citationCount"),
                oa_pdf_url=oa.get("url") or "",
                landing_url="",
                block=block.id,
                raw=rec,
            )
        token = payload.get("token")
        if not token:
            break
        time.sleep(2.5)  # keyless S2 is strict; pace pages to avoid hard 429s


# --------------------------------------------------------------------------
# Crossref  — https://api.crossref.org/works
# Bag-of-words relevance search; we filter client-side to AND semantics.
# --------------------------------------------------------------------------
def _crossref_matches(title: str, abstract: str, groups) -> bool:
    """Crossref is bag-of-words relevance-ranked and usually ships NO abstract,
    so requiring every concept group to appear (as the other sources can) filters
    out everything. Gate on the ANCHOR group (groups[0], the domain term) only;
    dedup + title/abstract screening remove the rest. Crossref's role here is
    DOI/metadata reconciliation and a little extra recall, not primary recall."""
    hay = (title + " " + abstract).lower()
    def hits(g):
        return any(term.lower() in hay for term in g)
    if not hits(groups[0]):          # anchor (domain term) must be present
        return False
    others = groups[1:]
    return (not others) or any(hits(g) for g in others)  # + >=1 other concept


def crossref(block: st.Block, from_year: int, max_rows: int = 2000) -> Iterator[dict]:
    q = st.to_crossref_bibliographic(block.groups)
    url = "https://api.crossref.org/works"
    cursor = "*"
    fetched = 0
    while fetched < max_rows:
        params = {
            "query.bibliographic": q,
            "filter": f"from-pub-date:{from_year}-01-01",
            "rows": 100,
            "cursor": cursor,
            "mailto": MAILTO,
            "select": "DOI,title,issued,container-title,type,author,abstract,is-referenced-by-count,URL",
        }
        payload = _get(url, params).json()["message"]
        items = payload.get("items", [])
        if not items:
            break
        for rec in items:
            fetched += 1
            title = " ".join(rec.get("title") or [])
            # Crossref abstracts are JATS XML when present; strip tags crudely.
            abstract = rec.get("abstract") or ""
            if abstract:
                import re
                abstract = re.sub(r"<[^>]+>", " ", abstract)
            if not _crossref_matches(title, abstract, block.groups):
                continue
            issued = (rec.get("issued") or {}).get("date-parts") or [[None]]
            year = issued[0][0] if issued and issued[0] else None
            authors = [
                " ".join(filter(None, [a.get("given"), a.get("family")]))
                for a in (rec.get("author") or [])
            ]
            yield normalized(
                source="crossref",
                source_id=rec.get("DOI", ""),
                doi=rec.get("DOI") or "",
                title=title,
                year=year,
                venue=" ".join(rec.get("container-title") or []),
                rec_type=rec.get("type") or "",
                authors=authors,
                abstract=abstract.strip(),
                cited_by=rec.get("is-referenced-by-count"),
                oa_pdf_url="",
                landing_url=rec.get("URL") or "",
                block=block.id,
                raw=rec,
            )
        cursor = payload.get("next-cursor")
        if not cursor:
            break
        time.sleep(0.2)


# --------------------------------------------------------------------------
# arXiv  — Atom API (http://export.arxiv.org/api/query)
# --------------------------------------------------------------------------
_ATOM = "{http://www.w3.org/2005/Atom}"


def arxiv(block: st.Block, from_year: int) -> Iterator[dict]:
    q = st.to_arxiv(block.groups)
    url = "http://export.arxiv.org/api/query"
    start, page = 0, 100
    while True:
        params = {
            "search_query": q, "start": start, "max_results": page,
            "sortBy": "submittedDate", "sortOrder": "descending",
        }
        resp = _get(url, params)
        root = ET.fromstring(resp.text)
        entries = root.findall(f"{_ATOM}entry")
        if not entries:
            break
        stop = False
        for e in entries:
            published = (e.findtext(f"{_ATOM}published") or "")
            year = int(published[:4]) if published[:4].isdigit() else None
            if year is not None and year < from_year:
                stop = True
                continue
            doi = e.findtext("{http://arxiv.org/schemas/atom}doi") or ""
            aid = (e.findtext(f"{_ATOM}id") or "").rsplit("/", 1)[-1]
            pdf = ""
            for link in e.findall(f"{_ATOM}link"):
                if link.get("title") == "pdf":
                    pdf = link.get("href", "")
            authors = [a.findtext(f"{_ATOM}name") or ""
                       for a in e.findall(f"{_ATOM}author")]
            yield normalized(
                source="arxiv",
                source_id=aid,
                doi=doi,
                title=(e.findtext(f"{_ATOM}title") or "").strip(),
                year=year,
                venue="arXiv",
                rec_type="preprint",
                authors=authors,
                abstract=(e.findtext(f"{_ATOM}summary") or "").strip(),
                cited_by=None,
                oa_pdf_url=pdf,
                landing_url=e.findtext(f"{_ATOM}id") or "",
                block=block.id,
                raw={"id": aid},
            )
        if stop or len(entries) < page:
            break
        start += page
        time.sleep(3.0)  # arXiv asks for >=3 s between calls


# --------------------------------------------------------------------------
# Europe PMC  — https://www.ebi.ac.uk/europepmc/webservices/rest/search
# --------------------------------------------------------------------------
def europepmc(block: st.Block, from_year: int) -> Iterator[dict]:
    q = st.to_europepmc(block.groups) + f" AND (FIRST_PDATE:[{from_year}-01-01 TO 3000-01-01])"
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    cursor = "*"
    while True:
        params = {
            "query": q, "format": "json", "pageSize": 100,
            "cursorMark": cursor, "resultType": "core",
        }
        payload = _get(url, params).json()
        results = (payload.get("resultList") or {}).get("result", [])
        if not results:
            break
        for rec in results:
            doi = rec.get("doi") or ""
            ft = rec.get("fullTextUrlList") or {}
            pdf = ""
            for u in (ft.get("fullTextUrl") or []):
                if u.get("documentStyle") == "pdf":
                    pdf = u.get("url", "")
                    break
            yield normalized(
                source="europepmc",
                source_id=f"{rec.get('source','')}:{rec.get('id','')}",
                doi=doi,
                title=rec.get("title") or "",
                year=int(rec["pubYear"]) if str(rec.get("pubYear", "")).isdigit() else None,
                venue=rec.get("journalTitle") or rec.get("bookOrReportDetails", "") or "",
                rec_type=rec.get("pubType") or "",
                authors=[rec.get("authorString", "")] if rec.get("authorString") else [],
                abstract=rec.get("abstractText") or "",
                cited_by=rec.get("citedByCount"),
                oa_pdf_url=pdf,
                landing_url=(f"https://doi.org/{doi}" if doi else ""),
                block=block.id,
                raw={"id": rec.get("id"), "source": rec.get("source")},
            )
        nxt = payload.get("nextCursorMark")
        if not nxt or nxt == cursor:
            break
        cursor = nxt
        time.sleep(0.2)


# Registry the orchestrator iterates over.
#
# Crossref is deliberately NOT here. It has no boolean/phrase search API — its
# free `query.bibliographic` is loose relevance over scattered words and ships
# almost no abstracts, so a 3-concept phrase query returns word-soup: measured
# 1/600 results on-topic for block A1. It would add noise, not recall. Its real
# value (metadata/DOI reconciliation for works we already have) is covered by
# OpenAlex. The `crossref()` fetcher is kept above for that reconciliation use.
FETCHERS = {
    "openalex": openalex,
    "semanticscholar": semanticscholar,
    "arxiv": arxiv,
    "europepmc": europepmc,
}
