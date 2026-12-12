"""Minimal openFDA device-event client: counts and record searches with retries."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

BASE = "https://api.fda.gov/device/event.json"
SAFE = ':"+[]'  # parentheses are percent-encoded; some firewalls reject them raw


class OpenFDAClient:
    """Wraps the public API. An OPENFDA_API_KEY env var raises the daily request limit."""

    def __init__(self, api_key: str | None = None, pause: float = 0.3, fetch=None) -> None:
        self.api_key = api_key if api_key is not None else os.environ.get("OPENFDA_API_KEY")
        self.pause = pause
        self._fetch = fetch or self._http_get
        self.n_requests = 0

    def url(self, **params: Any) -> str:
        if self.api_key:
            params["api_key"] = self.api_key
        return BASE + "?" + urllib.parse.urlencode(params, safe=SAFE)

    def get(self, **params: Any) -> dict[str, Any]:
        url = self.url(**params)
        for attempt in range(5):
            self.n_requests += 1
            try:
                data = self._fetch(url)
                time.sleep(self.pause)
                return data
            except urllib.error.HTTPError as err:
                if err.code == 404:  # openFDA returns 404 when nothing matches
                    return {"meta": {"results": {"total": 0}}, "results": []}
                if err.code in (400, 403):
                    body = err.read()[:300].decode("utf-8", "replace") if err.fp else ""
                    raise RuntimeError(f"openFDA {err.code} for {url}: {body}") from err
                if err.code in (429, 500, 502, 503) and attempt < 4:
                    time.sleep(2 ** attempt)
                    continue
                raise
            except urllib.error.URLError:
                if attempt < 4:
                    time.sleep(2 ** attempt)
                    continue
                raise
        raise RuntimeError(f"openFDA request failed: {url}")

    @staticmethod
    def _http_get(url: str) -> dict[str, Any]:
        req = urllib.request.Request(url, headers={"User-Agent": "wearable-adhesive-maude/0.1 (research)"})
        with urllib.request.urlopen(req, timeout=90) as resp:
            return json.load(resp)

    # -- helpers ------------------------------------------------------------------------------

    def total(self, search: str) -> int:
        return int(self.get(search=search, limit=1).get("meta", {}).get("results", {}).get("total", 0))

    def count(self, search: str, field: str, limit: int = 1000) -> list[dict[str, Any]]:
        return self.get(search=search, count=field, limit=limit).get("results", [])

    def search(self, search: str, limit: int, skip: int = 0) -> list[dict[str, Any]]:
        return self.get(search=search, limit=limit, skip=skip).get("results", [])


def AND(*parts: str) -> str:
    """Join conjunctive openFDA search clauses (each part may already use +AND+ / +NOT+)."""
    return "+AND+".join(p for p in parts if p)
