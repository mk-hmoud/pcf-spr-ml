#!/usr/bin/env python3
"""
Federated harvester: every source in `sources.FETCHERS` x every block in
`search_terms.BLOCKS`. Writes one line per retrieved record (with full source
payload) to out/raw_records.jsonl, plus a per-(source,block) tally to
out/harvest_log.json.

This step is RECALL-ONLY and lossless: no dedup, no screening, no filtering
beyond each source's own query. merge.py does dedup + provenance afterwards.
Re-running overwrites the outputs, so the corpus is always reproducible from
the query list alone.

Usage:
    python3 harvest.py                          # all sources, all blocks, from 2006
    python3 harvest.py --sources openalex,arxiv # subset of sources
    python3 harvest.py --tier core              # only the tight-topic blocks
    python3 harvest.py --from-year 2015
    python3 harvest.py --dry-run                # print the plan, hit nothing
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import traceback

import search_terms as st
import sources as src

OUT = pathlib.Path(__file__).parent / "out"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-year", type=int, default=2006,
                    help="Hassani & Skorobogatiy 2006 is the field's origin")
    ap.add_argument("--sources", default=",".join(src.FETCHERS),
                    help="comma list from: " + ",".join(src.FETCHERS))
    ap.add_argument("--tier", choices=["core", "transfer", "all"], default="all")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    for s in sources:
        if s not in src.FETCHERS:
            print(f"unknown source: {s}", file=sys.stderr)
            return 2
    blocks = [b for b in st.BLOCKS if args.tier in ("all", b.tier)]

    plan = [(s, b.id) for s in sources for b in blocks]
    print(f"Plan: {len(sources)} sources x {len(blocks)} blocks "
          f"= {len(plan)} queries, from {args.from_year}", file=sys.stderr)
    for s in sources:
        print(f"  {s:<16} x [{', '.join(b.id for b in blocks)}]", file=sys.stderr)
    if args.dry_run:
        return 0

    OUT.mkdir(exist_ok=True)
    log: dict[str, dict[str, int | str]] = {}
    t0 = time.time()
    total = 0

    with (OUT / "raw_records.jsonl").open("w") as raw:
        for s in sources:
            fetcher = src.FETCHERS[s]
            for b in blocks:
                key = f"{s}/{b.id}"
                n = 0
                print(f"[{key}] {b.rationale}", file=sys.stderr)
                try:
                    for rec in fetcher(b, args.from_year):
                        raw.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        n += 1
                        total += 1
                    log[key] = n
                    print(f"     -> {n}", file=sys.stderr)
                except Exception as exc:  # one source dying must not sink the run
                    log[key] = f"ERROR: {exc.__class__.__name__}: {exc}"
                    print(f"     !! FAILED: {exc}", file=sys.stderr)
                    traceback.print_exc()

    log["_meta"] = {
        "from_year": args.from_year,
        "sources": sources,
        "blocks": [b.id for b in blocks],
        "total_records_written": total,
        "elapsed_seconds": round(time.time() - t0, 1),
        "run_finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (OUT / "harvest_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))
    print(f"\nWrote {total} raw records to {OUT/'raw_records.jsonl'}", file=sys.stderr)
    print("Next: python3 merge.py", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
