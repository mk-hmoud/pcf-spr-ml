#!/usr/bin/env python3
"""
Ingest RIS exports from the paywalled databases (Scopus / Web of Science / IEEE
Xplore) into the same normalized shape as the automated harvest, so merge.py
dedups them against everything else.

Workflow (for when you have institutional access):
  1. Run the block strings from scopus_wos_ieee_strings.md in each database.
  2. Export results as RIS.
  3. Save under corpus/imports/<database>/<anything>.ris
  4. python3 import_ris.py       # writes out/imports_records.jsonl
  5. python3 merge.py            # folds them in, deduped by DOI + title

RIS is a simple tagged format: "TY  - JOUR", "TI  - ...", one tag per line,
record terminated by "ER  -". We map the tags we need and keep the rest in raw.
"""

from __future__ import annotations

import json
import pathlib

import sources as src  # normalized()

HERE = pathlib.Path(__file__).parent
IMPORTS = HERE / "imports"
OUT = HERE / "out"

# RIS tag -> our field (lists accumulate)
AUTHOR_TAGS = {"AU", "A1", "A2"}
TITLE_TAGS = {"TI", "T1"}
ABSTRACT_TAGS = {"AB", "N2"}
YEAR_TAGS = {"PY", "Y1"}
VENUE_TAGS = {"JO", "JF", "T2", "J2"}
DOI_TAGS = {"DO", "DI"}
URL_TAGS = {"UR", "L1"}


def parse_ris(text: str):
    rec: dict = {}
    authors: list[str] = []
    for raw_line in text.splitlines():
        if len(raw_line) < 6 or raw_line[2:6] != "  - ":
            # continuation of a multiline field — append to abstract if open
            if raw_line.strip() and "abstract" in rec:
                rec["abstract"] += " " + raw_line.strip()
            continue
        tag, val = raw_line[:2], raw_line[6:].strip()
        if tag == "TY":
            rec, authors = {"type": val}, []
        elif tag in AUTHOR_TAGS:
            authors.append(val)
        elif tag in TITLE_TAGS:
            rec["title"] = val
        elif tag in ABSTRACT_TAGS:
            rec["abstract"] = val
        elif tag in YEAR_TAGS:
            rec["year"] = val[:4]
        elif tag in VENUE_TAGS:
            rec.setdefault("venue", val)
        elif tag in DOI_TAGS:
            rec["doi"] = val
        elif tag in URL_TAGS:
            rec.setdefault("url", val)
        elif tag == "ER":
            rec["authors"] = authors
            yield rec
            rec, authors = {}, []


def main() -> int:
    if not IMPORTS.exists():
        print(f"no {IMPORTS}/ directory — nothing to import yet.")
        print("Create imports/<database>/ and drop RIS exports there.")
        return 0
    OUT.mkdir(exist_ok=True)
    n = 0
    with (OUT / "imports_records.jsonl").open("w") as out:
        for ris in sorted(IMPORTS.rglob("*.ris")):
            db = ris.parent.name  # e.g. "scopus", "wos", "ieee"
            text = ris.read_text(encoding="utf-8", errors="replace")
            for i, rec in enumerate(parse_ris(text)):
                year = rec.get("year")
                out.write(json.dumps(src.normalized(
                    source=db,
                    source_id=f"{ris.stem}:{i}",
                    doi=rec.get("doi", ""),
                    title=rec.get("title", ""),
                    year=int(year) if (year and year.isdigit()) else None,
                    venue=rec.get("venue", ""),
                    rec_type=rec.get("type", ""),
                    authors=rec.get("authors", []),
                    abstract=rec.get("abstract", ""),
                    cited_by=None,
                    oa_pdf_url="",
                    landing_url=rec.get("url", ""),
                    block=f"IMPORT-{db}",
                    raw={"file": str(ris.relative_to(HERE))},
                ), ensure_ascii=False) + "\n")
                n += 1
            print(f"  {ris.relative_to(HERE)}: parsed")
    print(f"wrote {n} imported records to {OUT/'imports_records.jsonl'}")
    print("Next: python3 merge.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
