import csv
import json

import pandas as pd
import pytest
from conftest import FakeClient, response, tool_use

from wearables import keywords, llm
from wearables.evaluate import evaluate, score
from wearables.label import pick_sample


@pytest.mark.parametrize("text, label", [
    ("The sensor fell off after two days", "early_detachment"),
    ("Adhesive did not stick, patch came off in the shower", "early_detachment"),
    ("Redness and itching at the site", "skin_irritation"),
    ("Developed blisters under the patch", "blister_or_wound"),
    ("Allergic reaction to adhesive, hives", "allergic_reaction"),
    ("Removing the adhesive tore skin and caused pain", "removal_injury"),
    ("Sensor gave inaccurate readings", "not_adhesive_related"),
    ("Pod fell off and left a rash", "skin_irritation"),   # skin outcome outranks detachment
    ("Pus at the site, prescribed antibiotics", "site_infection"),
    ("Customer reported a skin reaction at the site", "skin_irritation"),
    ("I was scared the sensor was broken", "not_adhesive_related"),
    ("burning sensation and redness", "skin_irritation"),
])
def test_keyword_labels(text, label):
    assert keywords.classify(text) == label


def test_keyword_factors_and_day():
    t = "Fell off on day 4 while swimming in the pool after a workout"
    assert set(keywords.factors(t)) == {"water", "sweat_or_exercise"}
    assert keywords.failure_day(t) == 4
    assert keywords.failure_day("came off after 3 days") == 3
    assert keywords.failure_day("no day given") is None
    assert keywords.failure_day("day 99") is None


def _payload(label="early_detachment"):
    return {"label": label, "factors": ["water", "made_up"], "failure_day": 2,
            "confidence": "high", "evidence": "came off in the shower"}


def test_llm_classify_forces_tool_and_cleans_output():
    client = FakeClient([response(tool_use("record_classification", _payload()))])
    out = llm.classify_one(client, "The pod came off in the shower", model="m")
    req = client.requests[0]
    assert req["tool_choice"] == {"type": "tool", "name": "record_classification"}
    assert req["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "<narrative>" in req["messages"][0]["content"]
    assert out["label"] == "early_detachment"
    assert out["factors"] == ["water"]           # unknown factor dropped
    assert out["tokens"] == 60


def test_llm_invalid_label_falls_back():
    client = FakeClient([response(tool_use("record_classification", _payload(label="nonsense")))])
    assert llm.classify_one(client, "x", model="m")["label"] == "not_adhesive_related"


def test_llm_run_caches_and_resumes(processed, tmp_path):
    calls = {"n": 0}

    def factory(kwargs):
        calls["n"] += 1
        return response(tool_use("record_classification", _payload()))

    out_dir = tmp_path
    llm.run(FakeClient(factory=factory), processed / "reports_sample.csv", out_dir, model="m", limit=5, workers=1)
    assert calls["n"] == 5
    llm.run(FakeClient(factory=factory), processed / "reports_sample.csv", out_dir, model="m", limit=5, workers=1)
    assert calls["n"] == 5                       # second run fully served from cache
    rows = list(csv.DictReader((out_dir / "labels_llm.csv").open()))
    assert len(rows) == 5 and rows[0]["llm_label"] == "early_detachment"


def test_llm_errors_are_recorded_not_fatal(processed, tmp_path):
    def factory(kwargs):
        raise RuntimeError("rate limited")

    llm.run(FakeClient(factory=factory), processed / "reports_sample.csv", tmp_path, model="m", limit=2, workers=1)
    recs = [json.loads(line) for line in (tmp_path / "labels_llm.jsonl").read_text().splitlines()]
    assert all(r["error"] for r in recs)


def test_score_perfect_and_chance():
    gold = pd.Series(["early_detachment", "skin_irritation", "blister_or_wound", "early_detachment"])
    assert score(gold, gold)["cohen_kappa"] == 1.0
    assert score(gold, gold)["accuracy"] == 1.0
    wrong = pd.Series(["skin_irritation"] * 4)
    assert score(gold, wrong)["cohen_kappa"] <= 0


def test_evaluate_merges_gold_with_both_classifiers(tmp_path):
    (tmp_path / "labels_keyword.csv").write_text("mdr_report_key,kw_label\n1,early_detachment\n2,skin_irritation\n")
    (tmp_path / "labels_llm.csv").write_text("mdr_report_key,llm_label\n1,early_detachment\n2,blister_or_wound\n")
    gold = tmp_path / "gold.csv"
    gold.write_text("mdr_report_key,group,label,factors\n1,cgm_rx,early_detachment,\n2,cgm_rx,blister_or_wound,\n")
    r = evaluate(tmp_path, gold)
    assert r["keyword"]["accuracy"] == 0.5
    assert r["llm"]["accuracy"] == 1.0
    assert r["keyword_vs_llm_agreement"] == 0.5


def test_gold_sample_is_stratified_and_reproducible():
    rows = [{"mdr_report_key": str(i), "group": g, "narrative": "x"} for i, g in
            enumerate(["a"] * 10 + ["b"] * 10 + ["c"] * 2)]
    s1, s2 = pick_sample(rows, 9), pick_sample(rows, 9)
    assert [r["mdr_report_key"] for r in s1] == [r["mdr_report_key"] for r in s2]
    groups = [r["group"] for r in s1]
    assert groups.count("c") == 2 and groups.count("a") == groups.count("b") or abs(groups.count("a") - groups.count("b")) <= 1
