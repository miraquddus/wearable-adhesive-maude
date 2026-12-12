"""Check model-written SQL before it runs.

Defense in depth: the database is also opened read-only with external file access
disabled (see db.connect_readonly), so the guard is a second layer, not the only one.
"""

from __future__ import annotations

import sqlglot
from sqlglot import exp

MAX_ROWS = 200

ALLOWED_TABLES = {"yearly_counts", "problem_codes", "patient_problems", "event_types", "reports", "groups"}

# Table functions and statements that could touch files, settings or extensions.
BLOCKED_FUNCTIONS = {
    "read_csv", "read_csv_auto", "read_parquet", "read_json", "read_json_auto",
    "read_text", "read_blob", "glob", "sniff_csv", "query", "query_table",
    "install", "load", "pragma",
}


class UnsafeSQLError(ValueError):
    """Raised when a query is not a single, read-only SELECT over allowed tables."""


def validate_sql(sql: str, max_rows: int = MAX_ROWS) -> str:
    """Return a safe version of `sql` (with a LIMIT added if missing) or raise UnsafeSQLError."""
    if not sql or not sql.strip():
        raise UnsafeSQLError("Empty query.")

    try:
        statements = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    except sqlglot.errors.ParseError as err:
        raise UnsafeSQLError(f"Could not parse SQL: {err}") from err

    if len(statements) != 1:
        raise UnsafeSQLError("Only one statement per query is allowed.")
    tree = statements[0]

    if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        raise UnsafeSQLError(f"Only SELECT queries are allowed (got {tree.key.upper()}).")

    for node in tree.walk():
        if isinstance(node, (exp.Insert, exp.Update, exp.Delete, exp.Create, exp.Drop,
                             exp.Alter, exp.Command, exp.Copy)):
            raise UnsafeSQLError(f"{node.key.upper()} is not allowed.")
        if isinstance(node, (exp.Anonymous, exp.Func)):
            name = (node.name if isinstance(node, exp.Anonymous) else node.sql_name()).lower()
            if name in BLOCKED_FUNCTIONS:
                raise UnsafeSQLError(f"Function {name}() is not allowed.")

    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    for table in tree.find_all(exp.Table):
        name = table.name.lower()
        if not name:
            raise UnsafeSQLError("Table functions and file paths are not allowed.")
        if name not in ALLOWED_TABLES and name not in cte_names:
            raise UnsafeSQLError(
                f"Unknown table '{table.name}'. Allowed: {', '.join(sorted(ALLOWED_TABLES))}."
            )

    if isinstance(tree, exp.Select) and tree.args.get("limit") is None:
        tree = tree.limit(max_rows)
    elif not isinstance(tree, exp.Select):
        tree = exp.select("*").from_(tree.subquery("q")).limit(max_rows)

    return tree.sql(dialect="duckdb")
