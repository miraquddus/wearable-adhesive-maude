"""Download structured counts and a narrative sample from openFDA into data/processed/.

Structured counts use openFDA's count endpoint, so they cover every matching report.
Narratives are a reproducible random sample of adhesion/skin candidate reports.

Usage: python -m wearables.collect [--out data/processed]
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from .config import (
    ADHESION_PROBLEM_CODES,
    CANDIDATE_TERMS,
    DATE_FILTER,
    END_DATE,
    GROUPS,
    SAMPLE_PER_QUARTER,
    SAMPLE_SEED,
    SKIN_PROBLEM_PATTERN,
    START_DATE,
    YEARS,
)
from .openfda import AND, OpenFDAClient

MAX_SKIP = 25000          # openFDA's limit on skip
NARRATIVE_CHARS = 2000


def quoted_or(field: str, values: list[str]) -> str:
    return f"{field}:(" + "+".join(f'"{v}"' for v in values) + ")"


def by_year(rows: list[dict[str, Any]]) -> dict[int, int]:
    out: dict[int, int] = defaultdict(int)
    for r in rows:
        out[int(r["time"][:4])] += int(r["count"])
    return out


def quarters() -> list[tuple[str, str]]:
    end = dt.datetime.strptime(END_DATE, "%Y%m%d").date()
    out = []
    for year in YEARS:
        for q in range(4):
            start = dt.date(year, 3 * q + 1, 1)
            stop = (dt.date(year + (q == 3), (3 * q + 4) % 12 or 12, 1) - dt.timedelta(days=1))
            if start > end:
                break
            out.append((start.strftime("%Y%m%d"), min(stop, end).strftime("%Y%m%d")))
    return out


def extract(record: dict[str, Any], group: str) -> dict[str, Any]:
    device = (record.get("device") or [{}])[0] or {}
    texts = record.get("mdr_text") or []

    def text_of(kind: str) -> str:
        return " ".join((t.get("text") or "") for t in texts if t and kind in (t.get("text_type_code") or ""))

    patients = [p for p in (record.get("patient") or []) if p]
    patient_problems = sorted({p for pt in patients for p in (pt.get("patient_problems") or []) if p})
    return {
        "mdr_report_key": record.get("mdr_report_key"),
        "group": group,
        "date_received": record.get("date_received"),
        "date_of_event": record.get("date_of_event"),
        "event_type": record.get("event_type"),
        "report_source": record.get("report_source_code"),
        "product_code": device.get("device_report_product_code"),
        "brand_name": (device.get("brand_name") or "").strip(),
        "product_problems": "; ".join(p for p in (record.get("product_problems") or []) if p),
        "patient_problems": "; ".join(patient_problems),
        "narrative": text_of("Description of Event")[:NARRATIVE_CHARS],
        "mfr_narrative": text_of("Manufacturer Narrative")[:NARRATIVE_CHARS],
    }


def collect(client: OpenFDAClient, out_dir: Path, sample_per_quarter: int = SAMPLE_PER_QUARTER) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SAMPLE_SEED)
    skin_re = re.compile(SKIN_PROBLEM_PATTERN, re.I)
    adhesion = quoted_or("product_problems", ADHESION_PROBLEM_CODES)
    text_filter = "mdr_text.text:(" + "+".join(CANDIDATE_TERMS) + ")"

    yearly, problems, patient_rows, events, samples = [], [], [], [], []
    log: dict[str, Any] = {"start": START_DATE, "end": END_DATE, "groups": {}}

    for gid, g in GROUPS.items():
        base = AND(g["search"], DATE_FILTER)
        print(f"[{gid}] structured counts")

        for r in client.count(base, "product_problems.exact"):
            problems.append({"group": gid, "problem": r["term"], "count": r["count"]})
        for r in client.count(base, "event_type.exact"):
            events.append({"group": gid, "event_type": r["term"] or "(blank)", "count": r["count"]})

        pp = client.count(base, "patient.patient_problems.exact")
        skin_terms = [r["term"] for r in pp if skin_re.search(r["term"])]
        for r in pp:
            patient_rows.append({"group": gid, "problem": r["term"], "count": r["count"],
                                 "is_skin": bool(skin_re.search(r["term"]))})

        all_y = by_year(client.count(base, "date_received"))
        adh_y = by_year(client.count(AND(base, adhesion), "date_received"))
        skin_y = (by_year(client.count(AND(base, quoted_or("patient.patient_problems.exact", skin_terms)),
                                       "date_received")) if skin_terms else {})
        cand_y = by_year(client.count(AND(base, text_filter), "date_received"))
        for y in YEARS:
            yearly.append({"group": gid, "year": y, "all_reports": all_y.get(y, 0),
                           "adhesion_coded": adh_y.get(y, 0), "skin_coded": skin_y.get(y, 0),
                           "text_candidates": cand_y.get(y, 0)})

        print(f"[{gid}] narrative sample")
        windows = []
        for q_start, q_end in quarters():
            q_search = AND(g["search"], f"date_received:[{q_start}+TO+{q_end}]", text_filter)
            total = client.total(q_search)
            take = min(sample_per_quarter, total)
            skip = rng.randint(0, max(0, min(total, MAX_SKIP) - take)) if take else 0
            got = client.search(q_search, limit=take, skip=skip) if take else []
            samples.extend(extract(rec, gid) for rec in got)
            windows.append({"start": q_start, "end": q_end, "candidates": total, "sampled": len(got), "skip": skip})
        log["groups"][gid] = {"label": g["label"], "skin_terms": skin_terms, "windows": windows}

    _write_csv(out_dir / "yearly_counts.csv", yearly)
    _write_csv(out_dir / "problem_codes.csv", problems)
    _write_csv(out_dir / "patient_problems.csv", patient_rows)
    _write_csv(out_dir / "event_types.csv", events)
    _write_csv(out_dir / "reports_sample.csv", _dedupe(samples))
    log["n_requests"] = client.n_requests
    log["collected_at"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    (out_dir / "collection_log.json").write_text(json.dumps(log, indent=1))
    return log


def _dedupe(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen, out = set(), []
    for r in rows:
        if r["mdr_report_key"] not in seen:
            seen.add(r["mdr_report_key"])
            out.append(r)
    return out


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    parser.add_argument("--per-quarter", type=int, default=SAMPLE_PER_QUARTER)
    args = parser.parse_args()
    log = collect(OpenFDAClient(), args.out, args.per_quarter)
    print(f"Done: {log['n_requests']} openFDA requests.")


if __name__ == "__main__":
    main()
