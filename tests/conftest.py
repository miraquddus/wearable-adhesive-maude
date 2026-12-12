"""Offline fixtures: a fake openFDA server and a fake Anthropic client."""

from __future__ import annotations

import urllib.parse
from types import SimpleNamespace

import pytest

from wearables.collect import collect
from wearables.openfda import OpenFDAClient

NARRATIVES = [
    "The sensor fell off on day 3 after I went running and was sweating heavily.",
    "Patient reported redness and itching at the sensor site.",
    "Customer reported blisters under the adhesive patch after removal.",
    "User reported an allergic reaction to the adhesive with hives.",
    "Sensor readings were inaccurate; the skin site was fine.",
    "The pod came off in the shower on day 2.",
]


class FakeFDA:
    """Answers openFDA-style URLs with small deterministic payloads."""

    def __init__(self):
        self.urls = []

    def __call__(self, url: str):
        self.urls.append(url)
        q = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        count = q.get("count", [None])[0]
        limit = int(q.get("limit", ["1"])[0])
        if count == "date_received":
            return {"results": [{"time": f"{y}0615", "count": 10 if "problems" in url else 100}
                                for y in range(2019, 2027)]}
        if count == "product_problems.exact":
            return {"results": [{"term": "Detachment of Device or Device Component", "count": 300},
                                {"term": "Wireless Communication Problem", "count": 500}]}
        if count == "patient.patient_problems.exact":
            return {"results": [{"term": "Skin Irritation", "count": 40}, {"term": "Rash", "count": 20},
                                {"term": "Hypoglycemia", "count": 70}]}
        if count == "event_type.exact":
            return {"results": [{"term": "Malfunction", "count": 700}, {"term": "Injury", "count": 100}]}
        if limit == 1 and "mdr_text" in url and "skip" not in q:
            return {"meta": {"results": {"total": 4}}, "results": [{}]}
        skip = int(q.get("skip", ["0"])[0])
        return {"meta": {"results": {"total": 4}}, "results": [self.record(skip + i, url) for i in range(limit)]}

    @staticmethod
    def record(i: int, url: str):
        key = str(abs(hash((url, i))) % 10**9)
        return {
            "mdr_report_key": key,
            "date_received": "20240115",
            "date_of_event": "20240110",
            "event_type": "Injury",
            "report_source_code": "Manufacturer report",
            "product_problems": ["Detachment of Device or Device Component"],
            "device": [{"device_report_product_code": "QBJ", "brand_name": "TEST CGM"}],
            "patient": [{"patient_problems": ["Skin Irritation"]}],
            "mdr_text": [{"text_type_code": "Description of Event or Problem", "text": NARRATIVES[i % len(NARRATIVES)]},
                         {"text_type_code": "Additional Manufacturer Narrative", "text": "Investigation pending."}],
        }


@pytest.fixture(scope="session")
def processed(tmp_path_factory):
    out = tmp_path_factory.mktemp("processed")
    client = OpenFDAClient(api_key="", pause=0, fetch=FakeFDA())
    collect(client, out, sample_per_quarter=3)
    return out


# ---- fake Anthropic client --------------------------------------------------------------

def tool_use(name, payload, id_="tu_1"):
    return SimpleNamespace(type="tool_use", id=id_, name=name, input=payload)


def text(t):
    return SimpleNamespace(type="text", text=t)


def response(*blocks, stop_reason=None):
    if stop_reason is None:
        stop_reason = "tool_use" if any(b.type == "tool_use" for b in blocks) else "end_turn"
    return SimpleNamespace(content=list(blocks), stop_reason=stop_reason,
                           usage=SimpleNamespace(input_tokens=50, output_tokens=10))


class FakeClient:
    def __init__(self, responses=None, factory=None):
        self._responses = list(responses or [])
        self._factory = factory
        self.requests = []
        self.messages = self

    def create(self, **kwargs):
        self.requests.append({**kwargs, "messages": [dict(m) for m in kwargs["messages"]]})
        if self._factory:
            return self._factory(kwargs)
        return self._responses.pop(0)
