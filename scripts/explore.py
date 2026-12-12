"""One-off exploration of openFDA device adverse-event data for skin-worn devices.

Writes small JSON summaries to data/explore/ so the project design is based on real counts.
"""
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://api.fda.gov/device"
OUT = Path("data/explore")
OUT.mkdir(parents=True, exist_ok=True)


def get(endpoint, **params):
    url = f"{BASE}/{endpoint}.json?" + urllib.parse.urlencode(params, safe=':"+[]')
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return {"results": []}
            time.sleep(2 * (attempt + 1))
    return {"error": url}


summary = {}
brands = {
    "dexcom": 'device.manufacturer_d_name:"dexcom"',
    "libre": 'device.brand_name:"libre"',
    "omnipod": 'device.brand_name:"omnipod"',
    "zio": 'device.brand_name:"zio"',
    "medtronic_guardian": 'device.brand_name:"guardian"',
    "eversense": 'device.brand_name:"eversense"',
    "tandem_mobi": 'device.brand_name:"mobi"',
    "biotel_patch": 'device.brand_name:"epatch"',
    "bardy_cam": 'device.brand_name:"carnation"',
}
summary["product_codes_by_brand"] = {
    k: get("event", search=v, count="device.device_report_product_code.exact").get("results", [])[:6]
    for k, v in brands.items()
}

codes = sorted({r["term"] for v in summary["product_codes_by_brand"].values() for r in v})
summary["code_names"] = {}
for c in codes:
    res = get("classification", search=f"product_code:{c}", limit=1).get("results", [])
    summary["code_names"][c] = (res[0].get("device_name"), res[0].get("medical_specialty_description")) if res else None

summary["by_code"] = {}
for c in codes:
    q = f"device.device_report_product_code:{c}"
    summary["by_code"][c] = {
        "total": get("event", search=q, limit=1).get("meta", {}).get("results", {}).get("total"),
        "years": get("event", search=q, count="date_received")["results"][-1:] if get("event", search=q, limit=1).get("results") else None,
        "top_problems": get("event", search=q, count="product_problems.exact").get("results", [])[:25],
        "event_types": get("event", search=q, count="event_type.exact").get("results", []),
        "brands": get("event", search=q, count="device.brand_name.exact").get("results", [])[:10],
    }

# Narrative mentions of adhesive / skin terms for the biggest codes
terms = ["adhesive", "fell off", "rash", "blister", "itch", "allerg", "irritat", "redness", "peel"]
summary["text_term_counts"] = {}
for c in codes:
    summary["text_term_counts"][c] = {
        t: get("event", search=f'device.device_report_product_code:{c}+AND+mdr_text.text:"{t}"', limit=1)
        .get("meta", {}).get("results", {}).get("total", 0)
        for t in terms
    }

# Two full example records (fields only), to see the schema
ex = get("event", search='device.device_report_product_code:QBJ+AND+mdr_text.text:"adhesive"', limit=2)
summary["example_records"] = ex.get("results", [])

(OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
print("done")
