"""Minimal, polite, resumable Europe PMC client for literature counts per target and year.

One request per (target, year): ``search?query=...&format=json&pageSize=1`` and read ``hitCount``.
The query ORs the HGNC symbol and its unambiguous aliases (``vocab.TARGETS``) in title/abstract,
ANDs a set of cancer terms, and filters ``PUB_YEAR``. Every response is cached on disk under
``cfg.paths.cache / "europepmc"`` keyed by a hash of the query, so an interrupted run resumes
where it stopped and reruns make no requests.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path

import pandas as pd

from oncopatent.vocab import AMBIGUOUS_ALIASES, TARGETS

log = logging.getLogger(__name__)

DEFAULT_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
DEFAULT_CANCER_TERMS = ["cancer", "tumor", "tumour", "carcinoma", "neoplasm", "oncology", "malignancy"]
# symbols/aliases that are ordinary English words or generic in titles/abstracts
EXCLUDE_TERMS = {"MET", "KIT", "AR", "B4", "neu", "CEA", "CD3", "PARP", "VEGF", "BITE"}
_SAFE = re.compile(r"^[A-Za-z0-9 .\-/'+]+$")


def target_terms(symbol: str) -> list[str]:
    """Symbol + aliases usable as literature query phrases (ASCII, unambiguous, de-duplicated)."""
    terms = []
    for t in [symbol, *TARGETS.get(symbol, [])]:
        if t in AMBIGUOUS_ALIASES or t in EXCLUDE_TERMS or t.upper() in EXCLUDE_TERMS:
            continue
        if not _SAFE.match(t) or len(t) < 3:
            continue
        terms.append(t)
    seen, out = set(), []
    for t in terms:
        if t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    if not out:  # e.g. AR: keep the protein name only
        out = [a for a in TARGETS.get(symbol, []) if len(a) > 5 and _SAFE.match(a)][:3] or [symbol]
    return out


def build_query(symbol: str, year: int, cancer_terms: list[str] | None = None, field: str = "TITLE_ABS") -> str:
    terms = target_terms(symbol)
    tq = " OR ".join(f'{field}:"{t}"' for t in terms)
    cq = " OR ".join(f"{field}:{c}" for c in (cancer_terms or DEFAULT_CANCER_TERMS))
    return f"({tq}) AND ({cq}) AND PUB_YEAR:{int(year)}"


class EuropePMCClient:
    def __init__(self, cache_dir: Path, base_url: str = DEFAULT_URL, session=None, min_interval_s: float = 0.35,
                 max_retries: int = 4, cancer_terms: list[str] | None = None, field: str = "TITLE_ABS",
                 timeout: float = 30.0, user_agent: str | None = None, offline: bool = False):
        self.cache_dir = Path(cache_dir)
        self.base_url = base_url
        self.min_interval_s = float(min_interval_s)
        self.max_retries = int(max_retries)
        self.cancer_terms = list(cancer_terms or DEFAULT_CANCER_TERMS)
        self.field = field
        self.timeout = timeout
        self.offline = offline
        self._session = session
        self._last = 0.0
        self.n_requests = 0
        self.n_cache_hits = 0
        contact = os.environ.get("ONCO_CONTACT_EMAIL", "")
        self.user_agent = user_agent or f"OncoPatentSignal/0.1 (research; {contact or 'no contact set'})"

    @property
    def session(self):
        if self._session is None:
            import requests

            self._session = requests.Session()
        return self._session

    def _cache_path(self, query: str) -> Path:
        h = hashlib.sha256(query.encode()).hexdigest()[:20]
        return self.cache_dir / h[:2] / f"{h}.json"

    def _throttle(self) -> None:
        wait = self.min_interval_s - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()

    def hit_count(self, query: str) -> int:
        p = self._cache_path(query)
        if p.exists():
            self.n_cache_hits += 1
            return int(json.loads(p.read_text(encoding="utf-8"))["hitCount"])
        if self.offline:
            raise RuntimeError(f"offline and not cached: {query}")
        params = {"query": query, "format": "json", "pageSize": 1, "resultType": "lite"}
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._throttle()
            try:
                r = self.session.get(self.base_url, params=params, timeout=self.timeout,
                                     headers={"User-Agent": self.user_agent, "Accept": "application/json"})
                self.n_requests += 1
                status = getattr(r, "status_code", 200)
                if status == 429 or status >= 500:
                    raise RuntimeError(f"HTTP {status}")
                if status >= 400:
                    raise ValueError(f"HTTP {status} for query {query!r}")
                data = r.json()
                n = int(data["hitCount"])
                break
            except ValueError:
                raise
            except Exception as e:  # network / 429 / 5xx -> exponential backoff
                last_err = e
                if attempt == self.max_retries:
                    raise RuntimeError(f"Europe PMC request failed after {attempt + 1} attempts: {e}") from e
                time.sleep(min(30.0, 1.5 * 2 ** attempt))
        else:  # pragma: no cover
            raise RuntimeError(str(last_err))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"query": query, "hitCount": n, "fetched": dt.datetime.now().isoformat(timespec="seconds")}),
                     encoding="utf-8")
        return n

    def counts(self, targets: list[str], years: list[int], as_of: dt.date | None = None) -> pd.DataFrame:
        """target, year, n_publications, query, year_complete."""
        as_of = as_of or dt.date.today()
        rows = []
        total = len(targets) * len(years)
        for i, t in enumerate(targets):
            for y in years:
                q = build_query(t, y, self.cancer_terms, self.field)
                rows.append({"target": t, "year": int(y), "n_publications": self.hit_count(q), "query": q,
                             "year_complete": int(y) < as_of.year})
            log.info("europepmc %d/%d (%s) requests=%d cache_hits=%d", (i + 1) * len(years), total, t,
                     self.n_requests, self.n_cache_hits)
        return pd.DataFrame(rows)


def client_from_config(cfg, offline: bool = False, session=None) -> EuropePMCClient:
    e = cfg.get("landscape.whitespace.europepmc", {}) or {}
    return EuropePMCClient(
        cache_dir=cfg.paths.cache / "europepmc",
        base_url=e.get("base_url", DEFAULT_URL),
        session=session,
        min_interval_s=e.get("min_interval_s", 0.35),
        max_retries=e.get("max_retries", 4),
        timeout=float(e.get("timeout_s", 30.0)),
        cancer_terms=e.get("cancer_terms") or DEFAULT_CANCER_TERMS,
        offline=offline,
    )
