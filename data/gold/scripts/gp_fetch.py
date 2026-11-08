"""Fetch and parse Google Patents pages for the gold set.

Usage:
    python data/gold/scripts/gp_fetch.py show US9808537B2 US8637642B2 ...
        -> fetch (cached) and print a short verification summary per patent
    python data/gold/scripts/gp_fetch.py build
        -> parse every publication_number in data/gold/gold_links.csv and write
           data/gold/gold_patents.jsonl

Raw HTML is cached gzip-compressed in data/gold/raw/patents/<NUMBER>.html.gz.
"""

from __future__ import annotations

import csv
import datetime as dt
import gzip
import json
import re
import sys
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

GOLD = Path(__file__).resolve().parents[1]
RAW = GOLD / "raw" / "patents"
UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)


def url_for(num: str) -> str:
    return f"https://patents.google.com/patent/{num}/en"


def fetch(num: str) -> str:
    RAW.mkdir(parents=True, exist_ok=True)
    p = RAW / f"{num}.html.gz"
    if p.exists():
        return gzip.decompress(p.read_bytes()).decode("utf-8")
    for attempt in range(5):
        r = requests.get(url_for(num), headers={"User-Agent": UA}, timeout=60)
        if r.status_code in (429, 503):  # Google rate limiting: back off
            time.sleep(20 * (attempt + 1))
            continue
        break
    r.raise_for_status()
    p.write_bytes(gzip.compress(r.content))
    meta = RAW / f"{num}.meta.json"
    meta.write_text(json.dumps({"url": url_for(num), "retrieved": dt.date.today().isoformat(),
                                "status": r.status_code}))
    time.sleep(1.5)
    return r.content.decode("utf-8")


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def parse(num: str, html: str) -> dict:
    soup = BeautifulSoup(html, "lxml")
    art = soup.find("article")

    def first(sel_prop, tag=None):
        el = art.find(tag, attrs={"itemprop": sel_prop}) if tag else art.find(attrs={"itemprop": sel_prop})
        return el

    title_el = art.find("span", attrs={"itemprop": "title"})
    title = _clean(title_el.get_text()) if title_el else None

    def dd_list(prop):
        out = []
        for el in art.find_all("dd", attrs={"itemprop": prop}):
            t = _clean(el.get_text())
            if t and t not in out:
                out.append(t)
        return out

    def date_of(prop):
        # only the top-level <dl> times (first occurrence inside the article header)
        el = art.find("time", attrs={"itemprop": prop})
        return el["datetime"] if el and el.has_attr("datetime") else None

    abs_sec = soup.find("section", attrs={"itemprop": "abstract"})
    abstract = None
    if abs_sec:
        div = abs_sec.find(attrs={"itemprop": "content"})
        abstract = _clean((div or abs_sec).get_text(" "))
        abstract = re.sub(r"^Abstract\s+", "", abstract)

    claims = None
    independent = []
    cl_sec = soup.find("section", attrs={"itemprop": "claims"})
    if cl_sec:
        claim_divs = cl_sec.find_all("div", attrs={"class": "claim", "num": True})
        parts = []
        for c in claim_divs:
            t = _clean(c.get_text(" "))
            parts.append(t)
            if not c.find("claim-ref"):
                independent.append(t)
        if not parts:
            # some (e.g. non-US) pages use <claim> elements or plain text
            content = cl_sec.find(attrs={"itemprop": "content"})
            if content:
                parts = [_clean(content.get_text(" "))]
        claims = "\n".join(parts) if parts else None

    family_id = None
    fam = soup.find("section", attrs={"itemprop": "family"})
    if fam:
        h2 = fam.find("h2", string=re.compile(r"ID=\d+"))
        if h2:
            family_id = re.search(r"ID=(\d+)", h2.get_text()).group(1)

    cpc = []
    for li in soup.find_all("li", attrs={"itemprop": "classifications"}):
        if li.find("meta", attrs={"itemprop": "Leaf"}, recursive=False) is None:
            continue
        code = li.find("span", attrs={"itemprop": "Code"}, recursive=False)
        if code:
            c = _clean(code.get_text())
            if c not in cpc:
                cpc.append(c)

    # Patent-term-extension legal events name the regulated product (USPTO PTE),
    # e.g. "PRODUCT NAME: KEYTRUDA (PEMBROLIZUMAB)" -- primary evidence of patent->drug.
    pte = []
    for ev in soup.find_all(attrs={"itemprop": "legalEvents"}):
        t = _clean(ev.get_text(" "))
        m = re.search(r"PRODUCT NAME\s*:\s*(.+?)(?:;| Filing date| Expiry date|$)", t)
        if m and re.search(r"PTE|patent term extension", t, re.I):
            code = ev.find(attrs={"itemprop": "code"})
            date = ev.find("time")
            pte.append({"date": date.get("datetime") if date else None,
                        "code": _clean(code.get_text()) if code else None,
                        "product": m.group(1).strip()})

    return {
        "publication_number": num,
        "family_id": family_id,
        "title": title,
        "abstract": abstract,
        "claims": claims,
        "n_claims": len(claims.split("\n")) if claims else 0,
        "independent_claims": independent,
        "assignees": dd_list("assigneeOriginal"),
        "assignees_current": dd_list("assigneeCurrent"),
        "inventors": dd_list("inventor"),
        "priority_date": date_of("priorityDate"),
        "filing_date": date_of("filingDate"),
        "publication_date": date_of("publicationDate"),
        "cpc_codes": cpc,
        "pte_events": pte,
        "source_url": url_for(num),
    }


def retrieved_date(num: str) -> str:
    meta = RAW / f"{num}.meta.json"
    if meta.exists():
        return json.loads(meta.read_text())["retrieved"]
    return dt.date.today().isoformat()


def show(nums):
    for n in nums:
        try:
            d = parse(n, fetch(n))
        except Exception as e:  # noqa: BLE001
            print(f"== {n}: ERROR {e}")
            continue
        print(f"== {n} fam={d['family_id']} prio={d['priority_date']} filed={d['filing_date']} pub={d['publication_date']}")
        print(f"   title: {d['title']}")
        print(f"   assignee(orig): {d['assignees']} | current: {d['assignees_current']}")
        print(f"   n_claims={d['n_claims']} cpc[:6]={d['cpc_codes'][:6]}")
        for e in d["pte_events"]:
            print(f"   PTE {e['date']} {e['code']}: {e['product']}")
        c1 = (d["independent_claims"] or [d["claims"] or ""])[0]
        print(f"   claim1: {c1[:400]}")


def family_members(num: str) -> list[tuple[str, str]]:
    """US granted publications listed in the 'Family Applications' table."""
    soup = BeautifulSoup(fetch(num), "lxml")
    out = []
    for tr in soup.find_all("tr", attrs={"itemprop": "applications"}):
        rp = tr.find(attrs={"itemprop": "representativePublication"})
        ti = tr.find(attrs={"itemprop": "title"})
        if rp:
            pn = _clean(rp.get_text())
            if re.match(r"US(\d{7,8}|RE\d+)[BE]\d?$", pn) and pn not in [o[0] for o in out]:
                out.append((pn, _clean(ti.get_text()) if ti else ""))
    return out


def pte_scan(nums):
    """For each patent, fetch its US granted family members and print PTE events."""
    for n in nums:
        print(f"## family of {n}")
        for pn, title in family_members(n):
            try:
                d = parse(pn, fetch(pn))
            except Exception as e:  # noqa: BLE001
                print(f"   {pn}: ERROR {e}")
                continue
            ptes = "; ".join(e["product"] for e in d["pte_events"])
            print(f"   {pn} prio={d['priority_date']} {title[:70]!r} PTE=[{ptes}]")


def build():
    links = GOLD / "gold_links.csv"
    nums = []
    with links.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["publication_number"] not in nums:
                nums.append(row["publication_number"])
    out = GOLD / "gold_patents.jsonl"
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for n in nums:
            d = parse(n, fetch(n))
            d["retrieved"] = retrieved_date(n)
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"wrote {len(nums)} patents -> {out}")


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "show":
        show(args)
    elif cmd == "pte":
        pte_scan(args)
    elif cmd == "build":
        build()
    else:
        raise SystemExit(__doc__)
