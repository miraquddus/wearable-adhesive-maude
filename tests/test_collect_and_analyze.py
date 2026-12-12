import json

import pandas as pd
from conftest import FakeFDA

from wearables.analyze import analyze
from wearables.collect import quarters
from wearables.config import GROUPS, YEARS
from wearables.openfda import AND, OpenFDAClient


def test_quarters_cover_window_without_gaps():
    qs = quarters()
    assert qs[0] == ("20190101", "20190331")
    assert qs[-1][1] == "20261130"
    assert len(qs) == 32  # 2019-2026, last quarter cut at 30 Nov


def test_and_joins_clauses():
    assert AND("a:1", "", "b:2") == "a:1+AND+b:2"


def test_client_adds_api_key_and_retries_404_as_empty():
    import urllib.error

    def fetch(url):
        raise urllib.error.HTTPError(url, 404, "nf", {}, None)

    c = OpenFDAClient(api_key="KEY", pause=0, fetch=fetch)
    assert "api_key=KEY" in c.url(search="x")
    assert c.total("x") == 0


def test_collect_writes_all_tables(processed):
    for name in ("yearly_counts", "problem_codes", "patient_problems", "event_types", "reports_sample"):
        assert (processed / f"{name}.csv").stat().st_size > 0
    yearly = pd.read_csv(processed / "yearly_counts.csv")
    assert set(yearly.group) == set(GROUPS)
    assert sorted(yearly.year.unique()) == YEARS
    log = json.loads((processed / "collection_log.json").read_text())
    assert log["groups"]["cgm_rx"]["skin_terms"] == ["Skin Irritation", "Rash"]


def test_sample_has_narratives_and_no_duplicates(processed):
    s = pd.read_csv(processed / "reports_sample.csv", dtype=str)
    assert s.mdr_report_key.is_unique
    assert s.narrative.str.len().gt(0).all()


def test_collect_uses_date_window_and_text_filter():
    fake = FakeFDA()
    import tempfile
    from pathlib import Path

    from wearables.collect import collect

    with tempfile.TemporaryDirectory() as d:
        collect(OpenFDAClient(api_key="", pause=0, fetch=fake), Path(d), sample_per_quarter=1)
    sample_urls = [u for u in fake.urls if "mdr_text" in u and "count=" not in u]
    assert sample_urls and all("date_received:[" in u for u in sample_urls)


def test_analyze_produces_metrics_and_figures(processed, tmp_path):
    m = analyze(processed, tmp_path)
    assert m["label_source"] == "keyword"
    g = m["groups"]["cgm_rx"]
    assert g["adhesion_coded_pct"] == 10.0          # 10 of 100 per year in the fake data
    assert g["skin_coded_pct"] == 10.0
    assert sum(g["text_sample"]["label_pct"].values()) > 99
    assert "n_detachment" in g["text_sample"]
    for f in ("01_coded_shares", "02_adhesion_by_year", "03_narrative_labels"):  # 04 needs >=20 reports/group
        assert (tmp_path / "figures" / f"{f}.png").exists()
    assert (processed / "labels_keyword.csv").exists()


def test_extract_tolerates_missing_and_null_fields():
    from wearables.collect import extract

    rec = {"mdr_report_key": "1", "product_problems": ["Break", None], "device": [None],
           "patient": [None, {"patient_problems": [None, "Rash"]}],
           "mdr_text": [None, {"text_type_code": None, "text": None},
                        {"text_type_code": "Description of Event or Problem", "text": "fell off"}]}
    row = extract(rec, "cgm_rx")
    assert row["product_problems"] == "Break"
    assert row["patient_problems"] == "Rash"
    assert row["narrative"] == "fell off"
    assert row["brand_name"] == ""
