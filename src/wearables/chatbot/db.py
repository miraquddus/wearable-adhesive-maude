"""Load the study outputs into an in-memory, read-only-by-convention DuckDB connection."""

from __future__ import annotations

from pathlib import Path

import duckdb

from ..config import GROUPS

TABLE_FILES = {
    "yearly_counts": "yearly_counts.csv",
    "problem_codes": "problem_codes.csv",
    "patient_problems": "patient_problems.csv",
    "event_types": "event_types.csv",
    "reports": "reports_labeled.csv",
}


def load(processed: Path = Path("data/processed")) -> duckdb.DuckDBPyConnection:
    missing = [f for f in TABLE_FILES.values() if not (processed / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing {missing} in {processed}. Run collect and analyze first.")
    con = duckdb.connect()
    for table, name in TABLE_FILES.items():
        con.execute(f"CREATE TABLE {table} AS SELECT * FROM read_csv_auto(?, all_varchar=false, header=true)",
                    [str(processed / name)])
    cols = {r[0] for r in con.execute("DESCRIBE reports").fetchall()}
    source = "llm_label" if "llm_label" in cols else "kw_label"
    con.execute("ALTER TABLE reports ADD COLUMN label VARCHAR")
    con.execute(f"UPDATE reports SET label = coalesce({source}, kw_label)")
    con.execute("CREATE TABLE groups (group_id VARCHAR, label VARCHAR, wear_days VARCHAR, note VARCHAR)")
    con.executemany("INSERT INTO groups VALUES (?, ?, ?, ?)",
                    [(g, v["label"], v["wear_days"], v["note"]) for g, v in GROUPS.items()])
    # Lock the connection down once the tables exist: no file access from model-written SQL.
    con.execute("SET enable_external_access = false")
    con.execute("SET lock_configuration = true")
    return con
