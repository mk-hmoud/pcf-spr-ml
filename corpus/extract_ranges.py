#!/usr/bin/env python3
"""
Pressure-test the Tier-1 design-space ranges (docs/dataset-design.md) against the
device literature. Extracts the real sensor/operating parameters stated in the
abstracts of the PCF-SPR DEVICE papers (corpus block E1 + the no-ML device papers
E-noml + the ML includes) using the same Gemini free-tier path as screen_gemini.

Abstracts reliably state analyte RI range, wavelength range, metal, and reported
sensitivity; geometry (pitch, d/Λ, metal thickness) is often body-only, so those
come back null more often — that sparsity is itself a finding. null = not stated,
never guessed.

Resumable (out/ranges.jsonl). Usage:
    GEMINI_API_KEY=... python3 extract_ranges.py            # all device papers
    GEMINI_API_KEY=... python3 extract_ranges.py --limit 24 # test
    python3 extract_ranges.py --report-only
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import pandas as pd

import screen_gemini as sg  # reuse call_gemini / MODELS / work_id

OUT = pathlib.Path(__file__).parent / "out"
RANGES = OUT / "ranges.jsonl"

METALS = ["Au", "Ag", "Al", "Cu", "TiN", "bimetallic", "ITO", "graphene", "other"]

INSTRUCTIONS = """\
Extract the PCF-SPR (photonic crystal fibre surface plasmon resonance) SENSOR
design and operating parameters stated in each abstract. Use ONLY the abstract.
If a value is not stated, return null — never guess or infer a typical value.

Conventions:
 - Convert any wavelength given in µm to nm (e.g. 1.5 µm -> 1500).
 - metal_thickness_nm: plasmonic metal film thickness in nm.
 - analyte_ri_min / analyte_ri_max: the refractive-index SENSING RANGE the sensor
   is designed/tested for (e.g. "1.33 to 1.43" -> 1.33 / 1.43). A single analyte
   value -> put it in both.
 - wavelength_min_nm / wavelength_max_nm: the operating / interrogation wavelength
   span (resonance scan range), in nm.
 - pitch_um: PCF lattice pitch Λ in µm, if stated.
 - max_sensitivity_nm_per_riu: the best wavelength sensitivity reported, in nm/RIU
   (ignore amplitude sensitivity in RIU^-1).
Return a JSON array, one object per record, echoing each id exactly."""

SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "id": {"type": "STRING"},
            "metal": {"type": "STRING", "enum": METALS, "nullable": True},
            "metal_thickness_nm": {"type": "NUMBER", "nullable": True},
            "analyte_ri_min": {"type": "NUMBER", "nullable": True},
            "analyte_ri_max": {"type": "NUMBER", "nullable": True},
            "wavelength_min_nm": {"type": "NUMBER", "nullable": True},
            "wavelength_max_nm": {"type": "NUMBER", "nullable": True},
            "pitch_um": {"type": "NUMBER", "nullable": True},
            "max_sensitivity_nm_per_riu": {"type": "NUMBER", "nullable": True},
        },
        "required": ["id"],
    },
}


def load_device_rows() -> pd.DataFrame:
    j = pd.read_csv(OUT / "master_screened.csv")
    j = j[j.abstract.fillna("").str.len() > 0].copy()
    mask = (j.blocks.fillna("").str.contains("E1")
            | (j.exclusion_code == "E-noml")
            | (j.decision == "include"))
    j = j[mask].copy()
    j["wid"] = [sg.work_id(r.doi if pd.notna(r.doi) else "", str(r.title))
                for r in j.itertuples()]
    return j[j.wid != ""].drop_duplicates("wid")


def build_prompt(batch: pd.DataFrame) -> str:
    recs = [{"id": r.wid, "title": str(r.title), "abstract": str(r.abstract)[:1800]}
            for r in batch.itertuples()]
    return INSTRUCTIONS + "\n\nRECORDS (JSON):\n" + json.dumps(recs, ensure_ascii=False)


def done_ids() -> set[str]:
    if not RANGES.exists():
        return set()
    out = set()
    for line in RANGES.open():
        line = line.strip()
        if line:
            try:
                out.add(json.loads(line)["id"])
            except Exception:
                pass
    return out


def extract(limit: int, batch_size: int, sleep_s: float) -> None:
    import os
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        sys.exit("GEMINI_API_KEY not set")
    df = load_device_rows()
    todo = df[~df.wid.isin(done_ids())]
    if limit:
        todo = todo.head(limit)
    print(f"{len(df)} device papers, {len(todo)} to extract", file=sys.stderr)
    OUT.mkdir(exist_ok=True)
    n = 0
    with RANGES.open("a") as out:
        for start in range(0, len(todo), batch_size):
            batch = todo.iloc[start:start + batch_size]
            # patch screen_gemini's schema expectation: call Gemini with OUR schema
            try:
                recs, model = _call(build_prompt(batch), key)
            except Exception as exc:
                print(f"  batch @{start} skipped ({exc})", file=sys.stderr)
                time.sleep(sleep_s)
                continue
            by = {r.get("id"): r for r in recs if isinstance(r, dict)}
            for r in batch.itertuples():
                rec = by.get(r.wid)
                if rec is None:
                    continue
                rec["id"] = r.wid
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                n += 1
            print(f"  [{start+len(batch)}/{len(todo)}] ({model})", file=sys.stderr)
            time.sleep(sleep_s)
    print(f"wrote {n} records", file=sys.stderr)


def _call(prompt, key):
    """Same transport as screen_gemini.call_gemini but with this module's SCHEMA."""
    import urllib.request, urllib.error
    body = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json",
                             "responseSchema": SCHEMA, "temperature": 0,
                             "maxOutputTokens": 8192},
    }).encode()
    last = None
    for model in sg.MODELS:
        url = sg.ENDPOINT.format(model=model) + f"?key={key}"
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, data=body,
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=120) as resp:
                    p = json.loads(resp.read().decode())
                return json.loads(p["candidates"][0]["content"]["parts"][0]["text"]), model
            except urllib.error.HTTPError as e:
                last = e
                if e.code in (400, 404):
                    break
                if e.code in (429, 500, 502, 503, 504) and attempt < 3:
                    time.sleep(min(2 ** attempt * 2, 45)); continue
                break
            except Exception as e:
                last = e
                if attempt < 3:
                    time.sleep(min(2 ** attempt * 2, 45)); continue
                break
    raise last or RuntimeError("all models failed")


def _stats(s: pd.Series):
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        return "       (none reported)"
    return (f"n={len(s):>4}  min={s.min():>8.3g}  p25={s.quantile(.25):>8.3g}  "
            f"median={s.median():>8.3g}  p75={s.quantile(.75):>8.3g}  max={s.max():>8.3g}")


def report() -> None:
    if not RANGES.exists():
        sys.exit("no ranges.jsonl")
    r = pd.read_json(RANGES, lines=True).drop_duplicates("id", keep="last")
    print(f"\n=== DESIGN-SPACE PRESSURE TEST  (n={len(r)} device papers mined) ===\n")
    print("metal (plasmonic film):")
    print(r.metal.value_counts(dropna=True).to_string())
    print(f"  (reported in {r.metal.notna().sum()}/{len(r)})\n")
    for col, label in [
        ("metal_thickness_nm", "metal thickness [nm]"),
        ("analyte_ri_min", "analyte RI min"),
        ("analyte_ri_max", "analyte RI max"),
        ("wavelength_min_nm", "wavelength min [nm]"),
        ("wavelength_max_nm", "wavelength max [nm]"),
        ("pitch_um", "pitch Λ [µm]"),
        ("max_sensitivity_nm_per_riu", "max sensitivity [nm/RIU]"),
    ]:
        print(f"{label:<26} {_stats(r[col]) if col in r else '(missing)'}")
    print()
    # the two headline axes: effective analyte-RI span and wavelength span actually used
    amin = pd.to_numeric(r.get('analyte_ri_min'), errors='coerce')
    amax = pd.to_numeric(r.get('analyte_ri_max'), errors='coerce')
    print(f"analyte RI floor (p05 of min): {amin.quantile(.05):.3f}   ceiling (p95 of max): {amax.quantile(.95):.3f}")
    wmin = pd.to_numeric(r.get('wavelength_min_nm'), errors='coerce')
    wmax = pd.to_numeric(r.get('wavelength_max_nm'), errors='coerce')
    print(f"wavelength floor (p05 of min): {wmin.quantile(.05):.0f} nm  ceiling (p95 of max): {wmax.quantile(.95):.0f} nm")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--sleep", type=float, default=2.0)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    if a.report_only:
        report(); return 0
    extract(a.limit, a.batch_size, a.sleep)
    report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
