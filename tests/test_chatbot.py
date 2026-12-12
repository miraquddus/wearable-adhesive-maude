import json

import duckdb
import pytest
from conftest import FakeClient, response, text, tool_use

from wearables.analyze import analyze
from wearables.chatbot.agent import EvidenceAssistant, history
from wearables.chatbot.db import load
from wearables.chatbot.guard import UnsafeSQLError, validate_sql
from wearables.chatbot.tools import run_sql, search_reports


@pytest.fixture(scope="module")
def con(processed, tmp_path_factory):
    analyze(processed, tmp_path_factory.mktemp("reports"))
    c = load(processed)
    yield c
    c.close()


def test_tables_load_with_label_column(con):
    cols = {r[0] for r in con.execute("DESCRIBE reports").fetchall()}
    assert {"label", "kw_label", "narrative", "group"} <= cols
    assert con.execute("SELECT count(*) FROM groups").fetchone()[0] == 5


def test_file_access_blocked_after_load(con):
    with pytest.raises(duckdb.Error):
        con.execute("SELECT * FROM read_csv('/etc/hosts')")
    with pytest.raises(duckdb.Error):
        con.execute("SET enable_external_access = true")


@pytest.mark.parametrize("sql", ["DROP TABLE reports", "SELECT * FROM read_csv('x')", "SELECT * FROM secrets"])
def test_guard_blocks(sql):
    with pytest.raises(UnsafeSQLError):
        validate_sql(sql)


def test_run_sql_aggregates(con):
    out = run_sql(con, 'SELECT "group", sum(adhesion_coded) AS n FROM yearly_counts GROUP BY 1 ORDER BY 1')
    assert out["columns"] == ["group", "n"] and len(out["rows"]) == 5


def test_search_reports_returns_excerpts_and_links(con):
    out = search_reports(con, "fell off running")
    assert out["matches_in_sample"] > 0
    r = out["results"][0]
    assert "fell off" in r["excerpt"].lower()
    assert r["fda_link"].endswith(r["report_key"])
    assert search_reports(con, "")["error"]
    assert len(search_reports(con, "the", limit=50)["results"]) <= 5


def test_search_filters_by_group_and_label(con):
    out = search_reports(con, "redness", group="ecg_patch", label="skin_irritation")
    assert all(r["group"] == "ecg_patch" and r["label"] == "skin_irritation" for r in out["results"])


def test_assistant_uses_both_tools_and_answers(con):
    client = FakeClient([
        response(tool_use("run_sql", {"sql": "SELECT count(*) FROM reports"}, "a"),
                 tool_use("search_reports", {"query": "blisters"}, "b")),
        response(text("There are N sampled reports; one describes blisters [key].")),
    ])
    bot = EvidenceAssistant(client, con, model="m")
    r = bot.ask("How many reports mention blisters?")
    assert r.answer.startswith("There are")
    assert [c["tool"] for c in r.calls] == ["run_sql", "search_reports"]
    results = client.requests[1]["messages"][-1]["content"]
    assert [x["tool_use_id"] for x in results] == ["a", "b"]
    assert json.loads(results[1]["content"])["results"]
    system = client.requests[0]["system"][0]
    assert "Never rank" in system["text"] and system["cache_control"]["type"] == "ephemeral"
    assert {t["name"] for t in client.requests[0]["tools"]} == {"run_sql", "search_reports"}


def test_assistant_step_limit_and_history(con):
    loop = [response(tool_use("run_sql", {"sql": "SELECT 1 FROM groups LIMIT 1"}, f"t{i}")) for i in range(2)]
    r = EvidenceAssistant(FakeClient(loop), con, model="m", max_steps=2).ask("loop")
    assert r.stopped_early
    client = FakeClient([response(text("ok"))])
    EvidenceAssistant(client, con, model="m").ask("and patches?", history([("q", "a")]))
    assert [m["role"] for m in client.requests[0]["messages"]] == ["user", "assistant", "user"]


def test_empty_text_blocks_are_not_sent_back(con):
    client = FakeClient([
        response(text(""), tool_use("run_sql", {"sql": "SELECT count(*) FROM reports"})),
        response(text("done")),
    ])
    EvidenceAssistant(client, con, model="m").ask("count?")
    assistant_turn = client.requests[1]["messages"][-2]
    assert [b["type"] for b in assistant_turn["content"]] == ["tool_use"]
