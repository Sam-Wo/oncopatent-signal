"""Record sources behind one interface, and normalisation into the trials / sec_filings contracts.

    LocalTrialSource(path)      synthetic ClinicalTrials.gov-v2-shaped jsonl
    LocalSECSource(path)        synthetic EDGAR-like filing hits with snippets
    CTGovSource(cache_dir)      live https://clinicaltrials.gov/api/v2/studies (cached, rate-limited)
    EdgarFTSSource(cache_dir)   live https://efts.sec.gov/LATEST/search-index (cached, <=10 req/s)

Trial sources expose ``search(spons=, intr=, term=, max_pages=)`` and ``all()`` returning raw
v2 study dicts; SEC sources expose ``search(q, forms=, startdt=, enddt=)`` and ``all()`` returning
raw hits. ``normalize_ctgov_study`` / ``normalize_sec_hit`` turn raw records into contract rows,
extracting targets / modality / drug codes with ``oncopatent.textmatch``.

Live responses are cached as JSON under ``cfg.paths.cache / "ctgov"`` and ``/ "sec"`` keyed by the
request parameters (and page number, not the opaque page token), so evaluations rerun offline.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import os
import re
import threading
import time
from collections.abc import Iterable, Iterator
from pathlib import Path

import pandas as pd

from oncopatent.textmatch import find_drug_codes, find_modality, find_payload, find_targets, normalize_code

log = logging.getLogger(__name__)

TRIAL_COLUMNS = ["nct_id", "title", "sponsor", "collaborators", "interventions", "intervention_text", "conditions",
                 "start_date", "first_post_date", "study_type", "phases", "targets", "modality", "drug_codes",
                 "source_url"]
SEC_COLUMNS = ["accession_no", "cik", "company_name", "form", "filed_date", "snippet", "targets", "modality",
               "drug_codes", "source_url"]

# INN naming conventions (WHO stems) -> modality; used when the intervention text has no modality phrase
_INN_STEMS = [
    (re.compile(r"(vedotin|deruxtecan|govitecan|emtansine|mertansine|ravtansine|soravtansine|tesirine|ozogamicin|"
                r"mafodotin|duocarmazine|tirumotecan|pelidotin)\b", re.I), "adc"),
    (re.compile(r"\b(lutetium|actinium|yttrium|radium|iodine)\b|\bLu[- ]?177\b|\b177Lu\b", re.I), "radioligand"),
    (re.compile(r"(leucel|autoleucel|maraleucel|ciloleucel|cabtagene)\b", re.I), "car_t"),
    (re.compile(r"\w{2,}(tamab|tamig|bart)\b", re.I), "bispecific"),
    (re.compile(r"\w{3,}(mab)\b", re.I), "mab"),
    (re.compile(r"\w{3,}(tinib|anib|rafenib|ciclib|parib|lisib|rasib|degib|tinib|sib|clax|metinib|zomib)\b", re.I),
     "small_molecule"),
    (re.compile(r"\w{3,}(rsen|siran|ersen)\b", re.I), "rna"),
    (re.compile(r"\w{3,}(cel)\b", re.I), "cell_therapy"),
    (re.compile(r"\w{3,}(vec|repvec)\b", re.I), "other"),
]
_LOWER_SUFFIX_CODE = re.compile(r"(?<![A-Za-z0-9-])([A-Z]{2,5})-?(\d{3,8})[a-z](?![A-Za-z0-9])")
_COUNTERPARTY = re.compile(r"(?:agreement|collaboration|partnership)\s+with\s+(.+?)\s+(?:for|to|under|regarding|covering)\b",
                           re.I)


# ----------------------------------------------------------------------------- text features
def code_key(code: str) -> str:
    """Comparison key for a development code: normalize_code, minus a trailing salt/form letter
    ("DS-8201a" / "DS8201A" -> "DS8201")."""
    k = normalize_code(code)
    m = re.fullmatch(r"([A-Z]+\d+)[A-Z]", k)
    return m.group(1) if m else k


def record_drug_codes(*texts: str | None) -> list[str]:
    out: list[str] = []
    for t in texts:
        if not t:
            continue
        out += find_drug_codes(t)
        out += [f"{m.group(1)}-{m.group(2)}" for m in _LOWER_SUFFIX_CODE.finditer(t)]
    return list(dict.fromkeys(code_key(c) for c in out if code_key(c)))


def inn_modality(text: str | None) -> str | None:
    if not text:
        return None
    for pat, mod in _INN_STEMS:
        if pat.search(text):
            return mod
    return None


# record-side phrases the shared vocabulary does not carry (SEC prose, trial descriptions)
_EXTRA_MODALITY = [("rna therapeutic", "rna"), ("rna therapy", "rna"), ("antisense", "rna"),
                   ("tcr-t", "cell_therapy"), ("t-cell therapy", "cell_therapy"), ("cell therapy", "cell_therapy"),
                   ("t cell therapy", "cell_therapy"), ("oncolytic", "other")]


def record_modality(primary_text: str, extra_text: str = "") -> str | None:
    """Modality from intervention/title text, falling back to ADC payload names, INN stems and a few
    record-side phrases."""
    mod, _ = find_modality(primary_text)
    if mod is None:
        low = (primary_text or "").lower()
        mod = next((m for ph, m in _EXTRA_MODALITY if ph in low), None)
    if mod is None and find_payload(primary_text):
        mod = "adc"
    if mod is None:
        mod = inn_modality(primary_text)
    if mod is None and extra_text:
        mod, _ = find_modality(extra_text)
    return mod


def counterparties(snippet: str | None) -> list[str]:
    if not snippet:
        return []
    return [m.group(1).strip(" ,.") for m in _COUNTERPARTY.finditer(snippet)]


def parse_date(s: str | None) -> pd.Timestamp | None:
    """CT.gov dates are 'YYYY-MM-DD' or 'YYYY-MM' (month precision -> 1st of month)."""
    if not s:
        return None
    s = str(s).strip()
    try:
        if re.fullmatch(r"\d{4}-\d{2}", s):
            return pd.Timestamp(s + "-01")
        if re.fullmatch(r"\d{4}", s):
            return pd.Timestamp(s + "-01-01")
        return pd.Timestamp(s[:10])
    except (ValueError, TypeError):
        return None


# ----------------------------------------------------------------------------- normalisers
def normalize_ctgov_study(study: dict) -> dict:
    """ClinicalTrials.gov API v2 study JSON -> one ``trials.parquet`` row (+ helper columns)."""
    ps = study.get("protocolSection", {}) or {}
    idm = ps.get("identificationModule", {}) or {}
    sm = ps.get("statusModule", {}) or {}
    spm = ps.get("sponsorCollaboratorsModule", {}) or {}
    cm = ps.get("conditionsModule", {}) or {}
    dm = ps.get("designModule", {}) or {}
    aim = ps.get("armsInterventionsModule", {}) or {}
    desc = ps.get("descriptionModule", {}) or {}
    nct = idm.get("nctId")
    ivs = aim.get("interventions", []) or []
    names = [iv.get("name", "") for iv in ivs if iv.get("name")]
    others = [o for iv in ivs for o in (iv.get("otherNames") or [])]
    iv_text = "; ".join(
        f"{iv.get('name', '')}" + (f" ({', '.join(iv.get('otherNames') or [])})" if iv.get("otherNames") else "")
        + (f": {iv['description']}" if iv.get("description") else "") for iv in ivs)
    brief, official = idm.get("briefTitle") or "", idm.get("officialTitle") or ""
    keywords = cm.get("keywords", []) or []
    org_id = (idm.get("orgStudyIdInfo") or {}).get("id", "")
    first_iv = iv_text.split("; ")[0] if iv_text else ""
    primary = " . ".join([iv_text, brief, official, " ; ".join(keywords)])
    lead_text = " . ".join([first_iv, brief, official])  # the investigational product is usually listed first
    summary = desc.get("briefSummary") or ""
    start = parse_date((sm.get("startDateStruct") or {}).get("date"))
    post = parse_date((sm.get("studyFirstPostDateStruct") or {}).get("date"))
    return {
        "nct_id": nct,
        "title": brief or official,
        "sponsor": ((spm.get("leadSponsor") or {}).get("name") or "").strip() or None,
        "collaborators": [c.get("name") for c in spm.get("collaborators", []) or [] if c.get("name")],
        "interventions": names,
        "intervention_text": iv_text,
        "conditions": cm.get("conditions", []) or [],
        "start_date": start,
        "first_post_date": post,
        "study_type": dm.get("studyType"),
        "phases": dm.get("phases", []) or [],
        "targets": find_targets(primary + " . " + summary),
        "modality": record_modality(lead_text, primary + " . " + summary),
        # codes only from interventions / titles / sponsor study id: summaries name comparators
        "drug_codes": record_drug_codes(" ; ".join(names + others), brief, official, org_id),
        "source_url": f"https://clinicaltrials.gov/study/{nct}" if not study.get("synthetic") else f"synthetic://ctgov/{nct}",
        # helpers (not in the contract): intervention names for the name bridge; the lead intervention's
        # aliases (name + otherNames + sponsor study-id code) for program grouping
        "intervention_names": list(dict.fromkeys(names + others)),
        "lead_names": [ivs[0].get("name", "")] + list(ivs[0].get("otherNames") or []) if ivs else [],
        "lead_codes": record_drug_codes(" ; ".join([ivs[0].get("name", "")] + list(ivs[0].get("otherNames") or [])),
                                        org_id) if ivs else record_drug_codes(org_id),
    }


_DISPLAY = re.compile(r"\s*\((?:[A-Z0-9.\-, ]+)\)\s*")


def normalize_sec_hit(hit: dict, query: str | None = None) -> dict:
    """EDGAR hit -> one ``sec_filings.parquet`` row. Handles the synthetic shape (with snippet) and
    the live full-text-search shape (``_id`` + ``_source``; no snippet, so the matched query phrase
    stands in for it and the features are extracted from that)."""
    if "_source" in hit:
        src = hit["_source"]
        adsh, _, fname = hit.get("_id", "").partition(":")
        cik = (src.get("ciks") or [""])[0].lstrip("0")
        name = (src.get("display_names") or [""])[0]
        name = re.sub(r"\(CIK \d+\)", "", name)
        name = _DISPLAY.sub(" ", name).strip()
        snippet = f'full-text match for {query}' if query else ""
        acc = src.get("adsh") or adsh
        url = (f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{fname}" if fname else None)
        row = dict(accession_no=acc, cik=cik, company_name=name, form=src.get("form"),
                   filed_date=parse_date(src.get("file_date")), snippet=snippet, source_url=url)
        text = (query or "").replace('"', "")
    else:
        row = dict(accession_no=hit.get("accession_no"), cik=hit.get("cik"), company_name=hit.get("company_name"),
                   form=hit.get("form"), filed_date=parse_date(hit.get("filed_date")), snippet=hit.get("snippet", ""),
                   source_url=hit.get("source_url") or f"synthetic://sec/{hit.get('accession_no')}")
        text = row["snippet"] or ""
    row.update(targets=find_targets(text), modality=record_modality(text), drug_codes=record_drug_codes(text),
               counterparties=counterparties(text))
    return row


def trials_frame(studies: Iterable[dict]) -> pd.DataFrame:
    rows = [normalize_ctgov_study(s) for s in studies]
    df = pd.DataFrame(rows, columns=TRIAL_COLUMNS + ["intervention_names", "lead_names", "lead_codes"])
    df = df.drop_duplicates("nct_id").reset_index(drop=True)
    for c in ("start_date", "first_post_date"):
        df[c] = pd.to_datetime(df[c])
    return df


def sec_frame(hits: Iterable[tuple[dict, str | None]] | Iterable[dict]) -> pd.DataFrame:
    rows = []
    for h in hits:
        hit, q = h if isinstance(h, tuple) else (h, None)
        rows.append(normalize_sec_hit(hit, q))
    df = pd.DataFrame(rows, columns=SEC_COLUMNS + ["counterparties"])
    if len(df):
        # live FTS: the same filing can match several queries -> merge their extracted features
        agg = {c: "first" for c in SEC_COLUMNS if c != "accession_no"}
        for c in ("targets", "drug_codes", "counterparties"):
            agg[c] = lambda s: list(dict.fromkeys(x for lst in s for x in (lst or [])))
        agg["modality"] = lambda s: next((x for x in s if x), None)
        agg["snippet"] = lambda s: " | ".join(dict.fromkeys(x for x in s if x))
        df = df.groupby("accession_no", as_index=False, sort=False).agg(agg)
    df["filed_date"] = pd.to_datetime(df["filed_date"])
    return df[SEC_COLUMNS + ["counterparties"]].reset_index(drop=True)


# ----------------------------------------------------------------------------- local sources
def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


class LocalTrialSource:
    """Synthetic trials (same raw shape as CT.gov v2). ``search`` mimics query.spons/intr/term."""

    name = "ctgov"

    def __init__(self, path: Path):
        self.path = Path(path)
        self._studies = _read_jsonl(self.path)

    def all(self) -> list[dict]:
        return self._studies

    def search(self, spons: str | None = None, intr: str | None = None, term: str | None = None,
               max_pages: int | None = None) -> list[dict]:
        out = []
        for s in self._studies:
            blob = json.dumps(s).lower()
            sp = json.dumps(s["protocolSection"].get("sponsorCollaboratorsModule", {})).lower()
            iv = json.dumps(s["protocolSection"].get("armsInterventionsModule", {})).lower()
            if spons and spons.lower() not in sp:
                continue
            if intr and intr.lower() not in iv:
                continue
            if term and term.lower() not in blob:
                continue
            out.append(s)
        return out


class LocalSECSource:
    name = "sec"

    def __init__(self, path: Path):
        self.path = Path(path)
        self._hits = _read_jsonl(self.path)

    def all(self) -> list[dict]:
        return self._hits

    def search(self, q: str, forms: str | None = None, startdt: str | None = None, enddt: str | None = None) -> list[dict]:
        qq = q.strip('"').lower()
        out = []
        for h in self._hits:
            if qq not in (h.get("snippet", "") + " " + h.get("company_name", "")).lower():
                continue
            if forms and h.get("form") not in forms.split(","):
                continue
            if startdt and h.get("filed_date", "") < startdt:
                continue
            if enddt and h.get("filed_date", "") > enddt:
                continue
            out.append(h)
        return out


# ----------------------------------------------------------------------------- live sources
class _HTTP:
    """requests wrapper: on-disk JSON cache, minimum interval between calls, retries with backoff."""

    def __init__(self, cache_dir: Path, min_interval_s: float, headers: dict | None = None, timeout: float = 60,
                 retries: int = 5, offline: bool = False):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval = float(min_interval_s)
        self.headers = headers or {}
        self.timeout = timeout
        self.retries = retries
        self.offline = offline or os.environ.get("ONCO_OFFLINE") == "1"
        self._last = 0.0
        self._lock = threading.Lock()
        self.n_requests = 0
        self.n_cache_hits = 0

    def _key(self, url: str, params: dict) -> Path:
        blob = url + "?" + json.dumps(params, sort_keys=True)
        return self.cache_dir / (hashlib.sha1(blob.encode()).hexdigest()[:20] + ".json")

    def get_json(self, url: str, params: dict, cache_params: dict | None = None) -> dict | None:
        p = self._key(url, cache_params if cache_params is not None else params)
        if p.exists():
            self.n_cache_hits += 1
            return json.loads(p.read_text(encoding="utf-8"))["response"]
        if self.offline:
            log.warning("offline and not cached: %s %s", url, params)
            return None
        import requests

        delay = 1.0
        for attempt in range(self.retries):
            with self._lock:  # threads share one rate limit: request *starts* are min_interval apart
                wait = self.min_interval - (time.monotonic() - self._last)
                if wait > 0:
                    time.sleep(wait)
                self._last = time.monotonic()
            try:
                r = requests.get(url, params=params, headers=self.headers, timeout=self.timeout)
                self.n_requests += 1
            except requests.RequestException as e:  # connection reset, timeout
                log.warning("request error %s (attempt %d): %s", url, attempt + 1, e)
                time.sleep(delay)
                delay *= 2
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                log.warning("HTTP %s from %s (attempt %d), backing off %.0fs", r.status_code, url, attempt + 1, delay)
                time.sleep(delay)
                delay *= 2
                continue
            if r.status_code == 404:
                return None
            r.raise_for_status()
            data = r.json()
            p.write_text(json.dumps({"url": url, "params": params, "fetched": dt.datetime.now().isoformat(),
                                     "response": data}), encoding="utf-8")
            return data
        log.error("giving up on %s %s", url, params)
        return None


class CTGovSource:
    """Live ClinicalTrials.gov API v2 (``/studies`` with query.spons / query.intr / query.term)."""

    name = "ctgov"
    FIELDS = "protocolSection"  # results sections are large and unused

    def __init__(self, cache_dir: Path, base_url: str = "https://clinicaltrials.gov/api/v2", page_size: int = 100,
                 min_interval_s: float = 0.25, offline: bool = False):
        self.base = base_url.rstrip("/")
        self.page_size = int(page_size)
        self.http = _HTTP(cache_dir, min_interval_s, offline=offline)

    def search(self, spons: str | None = None, intr: str | None = None, term: str | None = None,
               cond: str | None = None, max_pages: int = 5, sort: str | None = None,
               start_range: tuple[str, str] | None = None, fields: str | None = None,
               page_size: int | None = None) -> list[dict]:
        params = {"pageSize": int(page_size or self.page_size), "fields": fields or self.FIELDS, "countTotal": "true"}
        if start_range:  # only studies starting inside the link time window (ISO dates)
            params["filter.advanced"] = f"AREA[StartDate]RANGE[{start_range[0]},{start_range[1]}]"
        if sort:  # e.g. "StartDate:asc" - earliest trials first when the page budget is limited
            params["sort"] = sort
        for k, v in (("query.spons", spons), ("query.intr", intr), ("query.term", term), ("query.cond", cond)):
            if v:
                params[k] = v
        out, token = [], None
        for page in range(max_pages):
            q = dict(params)
            if token:
                q["pageToken"] = token
            data = self.http.get_json(f"{self.base}/studies", q, cache_params={**params, "_page": page})
            if not data:
                break
            out += data.get("studies", [])
            token = data.get("nextPageToken")
            if not token:
                break
        return out

    def get(self, nct_id: str) -> dict | None:
        return self.http.get_json(f"{self.base}/studies/{nct_id}", {"fields": self.FIELDS})

    def all(self) -> list[dict]:  # pragma: no cover - not meaningful for the live registry
        raise NotImplementedError("CTGovSource has no 'all'; use search()")


class EdgarFTSSource:
    """Live SEC EDGAR full-text search. User-Agent from env ONCO_SEC_USER_AGENT (SEC requires a contact)."""

    name = "sec"

    def __init__(self, cache_dir: Path, efts_url: str = "https://efts.sec.gov/LATEST/search-index",
                 user_agent: str | None = None, min_interval_s: float = 0.15, offline: bool = False):
        ua = os.environ.get("ONCO_SEC_USER_AGENT") or user_agent or "OncoPatentSignal research"
        self.url = efts_url
        self.http = _HTTP(cache_dir, max(min_interval_s, 0.1), headers={"User-Agent": ua}, offline=offline)

    def search(self, q: str, forms: str | None = "10-K,10-Q,8-K,S-1,20-F", startdt: str | None = None,
               enddt: str | None = None, max_pages: int = 2, ciks: str | None = None) -> list[dict]:
        params = {"q": q}
        if forms:
            params["forms"] = forms
        if ciks:  # restrict to filers (comma-separated, zero-padded to 10 digits)
            params["ciks"] = ",".join(c.strip().zfill(10) for c in str(ciks).split(",") if c.strip())
        if startdt or enddt:
            params.update(dateRange="custom", startdt=startdt or "2001-01-01", enddt=enddt or dt.date.today().isoformat())
        out = []
        for page in range(max_pages):
            p = dict(params, **({"from": page * 100} if page else {}))
            data = self.http.get_json(self.url, p)
            hits = ((data or {}).get("hits") or {}).get("hits") or []
            out += hits
            total = (((data or {}).get("hits") or {}).get("total") or {}).get("value", 0)
            if len(hits) < 100 or len(out) >= total:
                break
        return out

    def all(self) -> list[dict]:  # pragma: no cover
        raise NotImplementedError("EdgarFTSSource has no 'all'; use search()")


def iter_queries(*lists: Iterable[str | None]) -> Iterator[str]:
    seen = set()
    for lst in lists:
        for q in lst:
            if q and q not in seen:
                seen.add(q)
                yield q
