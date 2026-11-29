#!/usr/bin/env python3
"""
Abstract screener — turns the raw corpus into a screened, structured evidence
table using an LLM to read each abstract and apply the PROTOCOL.md eligibility
criteria. Uses Google's Gemini API (free tier) over plain HTTPS.

For each work it decides include / exclude / maybe (+ an exclusion code) and, for
includes, extracts the fields the review needs: ML model family, target
quantity, dataset size, fibre type, FEM tool, train/test split, uncertainty,
experimental validation, and a one-line summary. Decisions are made ONLY from
the title + abstract; anything not stated is left null rather than guessed.

Design for the free tier:
  * Batches B records per request (fewer requests, same recall) with explicit
    per-record ids echoed back, so a batch can't silently shift rows.
  * Structured JSON output (responseSchema) — no brittle text parsing.
  * Resumable: every screened record is appended to out/screened.jsonl keyed by a
    stable work id; a re-run skips ids already done, so a rate-limit/quota stop
    loses nothing. Safe to run, stop, and run again.
  * Backoff on 429/5xx.

Key handling: read from env GEMINI_API_KEY. Never hardcoded, never written to
disk. Run with:  GEMINI_API_KEY=... python3 -I screen_gemini.py --limit 24

Usage:
    python3 -I screen_gemini.py --limit 24      # small test (3 batches)
    python3 -I screen_gemini.py                 # all core abstracts, resumable
    python3 -I screen_gemini.py --scope all     # every work with an abstract
    python3 -I screen_gemini.py --report-only   # just rebuild CSV + synthesis
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request

import pandas as pd

import merge  # reuse norm_title / norm_doi for stable work ids

OUT = pathlib.Path(__file__).parent / "out"
SCREENED = OUT / "screened.jsonl"
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
# Free-tier lite models 503 ("high demand") intermittently; fall back across the
# ones that tested good so one model's capacity blip doesn't stall the run. The
# model that actually answered each record is recorded on the record (_model).
MODELS = [MODEL, "gemini-flash-lite-latest", "gemini-2.5-flash-lite"]
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

# --------------------------------------------------------------------------
# Controlled vocabularies (keep extraction tidy and tallyable)
# --------------------------------------------------------------------------
# Gemini rejects an empty string inside an enum, so "not excluded" is null, not "".
EXCLUSION_CODES = ["E-noml", "E-signal", "E-bulk", "E-review", "E-reverse",
                   "E-dup", "E-notext"]
MODEL_FAMILIES = ["ANN/MLP", "CNN", "RNN/LSTM", "transformer", "GAN/generative",
                  "random forest/boosting", "SVM/SVR", "gaussian process/BO",
                  "linear/polynomial regression", "kNN", "other", "none"]

INSTRUCTIONS = """\
You are screening abstracts for a systematic review titled "Machine learning in \
designing PCF-SPR (photonic crystal fibre surface plasmon resonance) sensors".

Decide, using ONLY the title and abstract, whether each record is eligible.

INCLUDE if ALL hold:
 - it concerns an optical-FIBRE-based plasmonic/SPR refractive-index sensor, OR a
   PCF whose optical properties are the modelling target, AND
 - it applies a DATA-DRIVEN / machine-learning model (anything from linear
   regression to deep generative models) to predict optical properties / sensor
   figures of merit, or to generate/optimise designs.

EXCLUDE with a code. Pick the FIRST that applies, in this order:
 - E-noml   : it IS an optical-fibre / PCF SPR (or refractive-index) sensor paper,
              but it applies NO machine-learning / data-driven model — e.g. it
              only proposes a design and studies it with FEM / analytical / purely
              numerical simulation, or reports an experiment. THIS IS THE MOST
              COMMON EXCLUSION in this corpus — if there is no ML/regression/
              data-driven model of any kind, use E-noml (NOT E-bulk, NOT E-signal).
 - E-reverse: photonic/optical NEURAL NETWORKS (optics used to COMPUTE ML) — the
              reverse topic. Common false positive; exclude it.
 - E-signal : there IS ML, but only on downstream signal processing of already-
              measured spectra, with no modelling of the design space.
 - E-bulk   : bulk/prism (Kretschmann) SPR only, genuinely NO optical fibre
              involved. Do not use this for a fibre/PCF paper that merely lacks ML.
 - E-review : review/editorial/survey with no primary study.
 - E-dup    : obviously a duplicate.
 - E-notext : abstract too thin to judge the method at all.
Use "maybe" (decision) only when genuinely on the fence.

For INCLUDES, extract fields from the abstract. If a field is not stated, use
null — do NOT guess. dataset_size is the number of samples/designs if stated.
split_protocol: "random", "grouped/geometry-held-out", "k-fold", "none stated".
one_line: <=20 words on what they actually did.

Return a JSON array, one object per input record, echoing each id exactly."""

RESPONSE_SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "id": {"type": "STRING"},
            "decision": {"type": "STRING", "enum": ["include", "exclude", "maybe"]},
            "exclusion_code": {"type": "STRING", "enum": EXCLUSION_CODES, "nullable": True},
            "model_family": {"type": "STRING", "enum": MODEL_FAMILIES, "nullable": True},
            "target_quantity": {"type": "STRING", "nullable": True},
            "dataset_size": {"type": "INTEGER", "nullable": True},
            "fibre_type": {"type": "STRING", "nullable": True},
            "fem_tool": {"type": "STRING", "nullable": True},
            "split_protocol": {"type": "STRING", "nullable": True},
            "uncertainty": {"type": "BOOLEAN"},
            "experimental_validation": {"type": "BOOLEAN"},
            "one_line": {"type": "STRING"},
        },
        "required": ["id", "decision", "uncertainty",
                     "experimental_validation", "one_line"],
    },
}


def work_id(doi: str, title: str) -> str:
    d = merge.norm_doi(doi)
    if d:
        return "doi:" + d
    nt = merge.norm_title(title)
    return "title:" + nt[:100] if nt else ""


def load_rows(scope: str) -> pd.DataFrame:
    df = pd.read_csv(OUT / "master.csv")
    df = df[df.abstract.fillna("").str.len() > 0]
    if scope == "core":
        df = df[df.is_core == "yes"]
    df = df.copy()
    df["wid"] = [work_id(r.doi if pd.notna(r.doi) else "", str(r.title))
                 for r in df.itertuples()]
    df = df[df.wid != ""].drop_duplicates("wid")
    return df


def build_prompt(batch: pd.DataFrame) -> str:
    recs = []
    for r in batch.itertuples():
        ab = str(r.abstract)[:1800]  # keep requests lean; abstracts rarely longer
        recs.append({"id": r.wid, "title": str(r.title), "abstract": ab})
    return (INSTRUCTIONS + "\n\nRECORDS (JSON):\n"
            + json.dumps(recs, ensure_ascii=False))


def call_gemini(prompt: str, api_key: str, tries_per_model: int = 4
                ) -> tuple[list[dict], str]:
    """Returns (records, model_used). Tries each model in MODELS with backoff;
    moves to the next model when one keeps 503/429-ing or is unavailable. Raises
    only if every model fails, so the caller can skip the batch and resume."""
    body = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": RESPONSE_SCHEMA,
            "temperature": 0,
            "maxOutputTokens": 8192,
        },
    }).encode("utf-8")
    last_exc: Exception | None = None
    for model in MODELS:
        url = ENDPOINT.format(model=model) + f"?key={api_key}"
        for attempt in range(tries_per_model):
            req = urllib.request.Request(
                url, data=body, headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                text = payload["candidates"][0]["content"]["parts"][0]["text"]
                return json.loads(text), model
            except urllib.error.HTTPError as e:
                last_exc = e
                if e.code in (400, 404):
                    break  # bad model/request for this model — try the next model
                if e.code in (429, 500, 502, 503, 504) and attempt < tries_per_model - 1:
                    time.sleep(min(2 ** attempt * 2, 45))
                    continue
                break  # exhausted this model; fall through to next
            except (urllib.error.URLError, TimeoutError) as e:
                last_exc = e
                if attempt < tries_per_model - 1:
                    time.sleep(min(2 ** attempt * 2, 45))
                    continue
                break
    raise last_exc if last_exc else RuntimeError("all models failed")


def done_ids() -> set[str]:
    if not SCREENED.exists():
        return set()
    ids = set()
    with SCREENED.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    ids.add(json.loads(line)["id"])
                except Exception:
                    pass
    return ids


def screen(scope: str, batch_size: int, limit: int, sleep_s: float) -> None:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        sys.exit("GEMINI_API_KEY not set. Run: GEMINI_API_KEY=... python3 -I screen_gemini.py")
    df = load_rows(scope)
    already = done_ids()
    todo = df[~df.wid.isin(already)]
    if limit:
        todo = todo.head(limit)
    print(f"scope={scope}: {len(df)} rows, {len(already)} already done, "
          f"{len(todo)} to screen in batches of {batch_size}", file=sys.stderr)

    OUT.mkdir(exist_ok=True)
    n_ok = n_skipped = 0
    with SCREENED.open("a") as out:
        for start in range(0, len(todo), batch_size):
            batch = todo.iloc[start:start + batch_size]
            try:
                results, model_used = call_gemini(build_prompt(batch), api_key)
            except Exception as exc:
                # One bad batch must not stop the run; leave its ids un-done so a
                # resume retries them, and move on (resumable by design).
                print(f"  batch @{start} skipped (all models failed: {exc})",
                      file=sys.stderr)
                n_skipped += 1
                time.sleep(sleep_s)
                continue
            by_id = {r.get("id"): r for r in results if isinstance(r, dict)}
            for r in batch.itertuples():
                rec = by_id.get(r.wid)
                if rec is None:  # model dropped this row — don't write it; resume retries
                    continue
                rec["id"] = r.wid
                rec["_model"] = model_used
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                n_ok += 1
            print(f"  [{start+len(batch)}/{len(todo)}] screened ({model_used})",
                  file=sys.stderr)
            time.sleep(sleep_s)
    print(f"wrote {n_ok} records to {SCREENED}", file=sys.stderr)


def report() -> None:
    if not SCREENED.exists() or SCREENED.stat().st_size == 0:
        print("no screened records yet — nothing to report", file=sys.stderr)
        return
    sc = pd.read_json(SCREENED, lines=True)
    if sc.empty or "id" not in sc.columns:
        print("no screened records yet — nothing to report", file=sys.stderr)
        return
    sc = sc.drop_duplicates("id", keep="last")
    master = pd.read_csv(OUT / "master.csv")
    master["wid"] = [work_id(r.doi if pd.notna(r.doi) else "", str(r.title))
                     for r in master.itertuples()]
    m = master.merge(sc, left_on="wid", right_on="id", how="left",
                     suffixes=("", "_scr"))
    m.to_csv(OUT / "master_screened.csv", index=False)

    inc = sc[sc.decision == "include"]
    print(f"\n=== SCREENING SUMMARY ({len(sc)} abstracts read) ===")
    print(sc.decision.value_counts().to_string())
    print(f"\nexclusion reasons:\n{sc[sc.decision=='exclude'].exclusion_code.value_counts().to_string()}")
    print(f"\n=== INCLUDED: {len(inc)} studies — WHAT HAS BEEN DONE ===")
    if len(inc):
        print("\nmodel families:")
        print(inc.model_family.value_counts(dropna=True).to_string())
        print("\n--- RIGOUR / GAP TABLE (your thesis motivation) ---")
        n = len(inc)
        print(f"  reported dataset size .......... {inc.dataset_size.notna().sum()}/{n}")
        print(f"  stated a split protocol ........ {inc.split_protocol.notna().sum()}/{n}")
        grouped = inc.split_protocol.fillna('').str.contains('group|held', case=False).sum()
        print(f"    of which grouped/held-out .... {grouped}/{n}")
        print(f"  any uncertainty quantification . {int(inc.uncertainty.sum())}/{n}")
        print(f"  experimental validation ........ {int(inc.experimental_validation.sum())}/{n}")
    print(f"\nFull table: {OUT/'master_screened.csv'}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=["core", "all"], default="core")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="0 = all remaining")
    ap.add_argument("--sleep", type=float, default=4.0, help="seconds between requests")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    if args.report_only:
        report()
        return 0
    screen(args.scope, args.batch_size, args.limit, args.sleep)
    report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
