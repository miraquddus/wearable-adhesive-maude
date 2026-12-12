"""The two tools the assistant can call: aggregate SQL and narrative search."""

from __future__ import annotations

import datetime as dt
import math
import re
from typing import Any

import duckdb

from .guard import MAX_ROWS, UnsafeSQLError, validate_sql

MAUDE_URL = "https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfmaude/detail.cfm?mdrfoi__id={key}"

RUN_SQL = {
    "name": "run_sql",
    "description": (
        "Run one read-only DuckDB SELECT over the study tables (yearly_counts, problem_codes, "
        "patient_problems, event_types, reports, groups) and get rows back "
        f"(max {MAX_ROWS}). Use it for every number you report."
    ),
    "input_schema": {
        "type": "object",
        "properties": {"sql": {"type": "string"}, "purpose": {"type": "string"}},
        "required": ["sql"],
    },
}

SEARCH_REPORTS = {
    "name": "search_reports",
    "description": (
        "Find example narratives in the sampled reports. All words in `query` must appear. "
        "Returns up to 5 short excerpts with report keys and FDA links, to quote as evidence."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Words to look for, e.g. 'sweat fell off'."},
            "group": {"type": "string", "description": "Optional group_id filter."},
            "label": {"type": "string", "description": "Optional label filter (column label in reports)."},
            "limit": {"type": "integer", "minimum": 1, "maximum": 5},
        },
        "required": ["query"],
    },
}

TOOLS = [RUN_SQL, SEARCH_REPORTS]


def run_sql(con: duckdb.DuckDBPyConnection, sql: str) -> dict[str, Any]:
    try:
        safe = validate_sql(sql)
    except UnsafeSQLError as err:
        return {"error": f"Query rejected: {err}", "sql": sql}
    try:
        cur = con.execute(safe)
        cols = [d[0] for d in cur.description]
        rows = cur.fetchmany(MAX_ROWS + 1)
    except duckdb.Error as err:
        return {"error": f"Query failed: {err}", "sql": safe}
    return {"sql": safe, "columns": cols, "rows": [[_json(v) for v in r] for r in rows[:MAX_ROWS]],
            "truncated": len(rows) > MAX_ROWS}


def search_reports(con: duckdb.DuckDBPyConnection, query: str, group: str | None = None,
                   label: str | None = None, limit: int = 5, label_column: str = "label") -> dict[str, Any]:
    words = [w for w in re.findall(r"[a-zA-Z0-9']+", query or "") if len(w) > 1][:6]
    if not words:
        return {"error": "Give at least one search word."}
    where = ["narrative IS NOT NULL"] + ["narrative ILIKE ?" for _ in words]
    params: list[Any] = [f"%{w}%" for w in words]
    if group:
        where.append('"group" = ?')
        params.append(group)
    if label:
        where.append(f"{label_column} = ?")
        params.append(label)
    limit = max(1, min(int(limit or 5), 5))
    rows = con.execute(
        f'SELECT mdr_report_key, "group", date_received, {label_column}, narrative FROM reports '
        f"WHERE {' AND '.join(where)} ORDER BY date_received DESC LIMIT {limit}",
        params,
    ).fetchall()
    total = con.execute(f"SELECT count(*) FROM reports WHERE {' AND '.join(where)}", params).fetchone()[0]
    return {
        "matches_in_sample": total,
        "results": [
            {"report_key": str(k), "group": g, "date_received": str(d), "label": lab,
             "excerpt": _excerpt(text, words[0]), "fda_link": MAUDE_URL.format(key=k)}
            for k, g, d, lab, text in rows
        ],
    }


def _excerpt(text: str, word: str, width: int = 320) -> str:
    i = text.lower().find(word.lower())
    start = max(0, i - width // 3) if i >= 0 else 0
    snippet = text[start:start + width].strip()
    return ("..." if start else "") + snippet + ("..." if start + width < len(text) else "")


def _json(v: Any) -> Any:
    if isinstance(v, (dt.date, dt.datetime)):
        return v.isoformat()
    if isinstance(v, float):
        return None if math.isnan(v) else round(v, 4)
    return v
