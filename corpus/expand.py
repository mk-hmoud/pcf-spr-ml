#!/usr/bin/env python3
"""
Citation-graph expansion — the step that closes the recall gap keyword search
leaves open. Database queries typically find only 70-80% of the eligible set;
the rest you reach by following citations out of the papers you already trust.

Seeds: by default, every CORE work in out/master.csv that carries an OpenAlex id
(optionally restrict to screen_title_abstract == "include" once you have
screened). For each seed we pull, via OpenAlex:

  * backward — the works it CITES          (its reference list)
  * forward  — the works that CITE it       (filter cites:<id>)

New candidates are written to out/expanded_records.jsonl in the SAME normalized
shape as the harvest, tagged with block "EXP-back:<seed>" / "EXP-fwd:<seed>", so
merge.py folds them straight into the corpus and dedups them against everything
already found. Re-running merge.py after this picks them up automatically.

Usage:
    python3 expand.py                 # seeds = core works in master.csv
    python3 expand.py --max-seeds 40  # cap breadth (start small, widen later)
    python3 expand.py --include-only   # seed only from screened-in rows
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
import time

import sources as src  # reuse _get, normalized, _deinvert, polite session

OUT = pathlib.Path(__file__).parent / "out"
BASE = "https://api.openalex.org/works"


def seeds_from_master(include_only: bool) -> list[str]:
    path = OUT / "master.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found — run harvest.py then merge.py first")
    ids: list[str] = []
    with path.open() as fh:
        for row in csv.DictReader(fh):
            if row.get("is_core") != "yes":
                continue
            if include_only and row.get("screen_title_abstract", "").strip().lower() != "include":
                continue
            for sid in (row.get("source_ids") or "").split("|"):
                if sid.startswith("openalex:"):
                    ids.append(sid.split(":", 1)[1])
                    break
    return ids


def _oa_record(rec: dict, block: str) -> dict:
    loc = rec.get("primary_location") or {}
    s = loc.get("source") or {}
    best = rec.get("best_oa_location") or {}
    authors = [(a.get("author") or {}).get("display_name", "")
               for a in (rec.get("authorships") or [])]
    return src.normalized(
        source="openalex",
        source_id=rec["id"].rsplit("/", 1)[-1],
        doi=rec.get("doi") or "",
        title=rec.get("title") or "",
        year=rec.get("publication_year"),
        venue=s.get("display_name") or "",
        rec_type=rec.get("type") or "",
        authors=authors,
        abstract=src._deinvert(rec.get("abstract_inverted_index")),
        cited_by=rec.get("cited_by_count", 0),
        oa_pdf_url=best.get("pdf_url") or "",
        landing_url=(best.get("landing_page_url") or loc.get("landing_page_url") or ""),
        block=block,
        raw={"id": rec["id"]},
    )


def fetch_many(ids: list[str]):
    """Fetch OpenAlex works by id in batches via the pipe-OR filter."""
    for i in range(0, len(ids), 50):
        batch = ids[i:i + 50]
        params = {
            "filter": "openalex_id:" + "|".join(batch),
            "per-page": 50,
            "select": src._OA_FIELDS,
            "mailto": src.MAILTO,
        }
        yield from src._get(BASE, params).json()["results"]
        time.sleep(0.15)


def forward_citers(seed_id: str):
    # Offset paging, not cursor: OpenAlex gates cursor paging behind an API key
    # (same change the harvester works around). 10k ceiling is irrelevant here —
    # no single PCF-SPR paper is cited that many times.
    per_page, page = 200, 1
    while page * per_page <= 10_000:
        params = {
            "filter": f"cites:{seed_id}",
            "per-page": per_page, "page": page,
            "select": src._OA_FIELDS, "mailto": src.MAILTO,
        }
        results = src._get(BASE, params).json()["results"]
        if not results:
            break
        yield from results
        if len(results) < per_page:
            break
        page += 1
        time.sleep(0.15)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-seeds", type=int, default=0, help="0 = all core seeds")
    ap.add_argument("--include-only", action="store_true")
    args = ap.parse_args()

    seeds = seeds_from_master(args.include_only)
    if args.max_seeds:
        seeds = seeds[:args.max_seeds]
    print(f"{len(seeds)} seed works", file=sys.stderr)

    n_back = n_fwd = 0
    with (OUT / "expanded_records.jsonl").open("w") as out:
        for i, seed in enumerate(seeds, 1):
            print(f"[{i}/{len(seeds)}] {seed}", file=sys.stderr)
            # --- backward: the seed's reference list ---
            try:
                srec = src._get(BASE, {"filter": f"openalex_id:{seed}",
                                       "select": "referenced_works",
                                       "mailto": src.MAILTO}).json()["results"]
                refs = srec[0].get("referenced_works", []) if srec else []
                ref_ids = [r.rsplit("/", 1)[-1] for r in refs]
                for rec in fetch_many(ref_ids):
                    out.write(json.dumps(_oa_record(rec, f"EXP-back:{seed}"),
                                         ensure_ascii=False) + "\n")
                    n_back += 1
            except Exception as exc:
                print(f"    backward failed: {exc}", file=sys.stderr)
            # --- forward: works citing the seed ---
            try:
                for rec in forward_citers(seed):
                    out.write(json.dumps(_oa_record(rec, f"EXP-fwd:{seed}"),
                                         ensure_ascii=False) + "\n")
                    n_fwd += 1
            except Exception as exc:
                print(f"    forward failed: {exc}", file=sys.stderr)

    print(f"backward: {n_back}  forward: {n_fwd}  -> {OUT/'expanded_records.jsonl'}")
    print("Next: re-run  python3 merge.py  (it folds these in and dedups)",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
