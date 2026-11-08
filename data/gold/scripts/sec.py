"""SEC EDGAR full-text search helper for the gold set.

    python data/gold/scripts/sec.py search '"IMMU-132"' [--forms 10-K] [--ciks 0000722830]
        -> earliest hits (file_date, form, company, cik, accession, doc url)
    python data/gold/scripts/sec.py verify <doc_url> <regex>
        -> download the filing document (cached in data/gold/raw/sec/) and print matches in context

SEC fair access: descriptive User-Agent, <= 10 requests/s.
"""

from __future__ import annotations

import gzip
import hashlib
import re
import sys
import time
from pathlib import Path

import requests

GOLD = Path(__file__).resolve().parents[1]
RAW = GOLD / "raw" / "sec"
UA = {"User-Agent": "OncoPatentSignal research admin@example.org"}
EFTS = "https://efts.sec.gov/LATEST/search-index"


def search(q: str, forms: str | None = "10-K", ciks: str | None = None, n: int = 10) -> list[dict]:
    params = {"q": q}
    if forms:
        params["forms"] = forms
    if ciks:
        params["ciks"] = ciks
    r = requests.get(EFTS, params=params, headers=UA, timeout=60)
    r.raise_for_status()
    time.sleep(0.2)
    out = []
    for h in r.json()["hits"]["hits"]:
        s = h["_source"]
        adsh, fname = h["_id"].split(":", 1)
        cik = s["ciks"][0].lstrip("0")
        out.append({
            "file_date": s["file_date"], "form": s["form"], "company": s["display_names"][0],
            "cik": cik, "accession": adsh,
            "url": f"https://www.sec.gov/Archives/edgar/data/{cik}/{adsh.replace('-', '')}/{fname}",
        })
    return sorted(out, key=lambda d: d["file_date"])[:n] if n else out


def fetch(url: str) -> str:
    RAW.mkdir(parents=True, exist_ok=True)
    p = RAW / (hashlib.sha1(url.encode()).hexdigest()[:16] + ".txt.gz")
    if p.exists():
        return gzip.decompress(p.read_bytes()).decode("utf-8")
    r = requests.get(url, headers=UA, timeout=120)
    r.raise_for_status()
    time.sleep(0.2)
    from bs4 import BeautifulSoup
    txt = re.sub(r"\s+", " ", BeautifulSoup(r.content, "lxml").get_text(" "))
    txt = f"URL: {url}\n" + txt
    p.write_bytes(gzip.compress(txt.encode("utf-8")))
    return txt


def verify(url: str, pat: str, k: int = 2) -> int:
    txt = fetch(url)
    hits = list(re.finditer(pat, txt, flags=re.I))
    print(f"{len(hits)} hits for /{pat}/ in {url}")
    for m in hits[:k]:
        print("   ...", txt[max(0, m.start() - 150): m.end() + 150])
    return len(hits)


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "search":
        q = args[0]
        forms = args[args.index("--forms") + 1] if "--forms" in args else "10-K"
        ciks = args[args.index("--ciks") + 1] if "--ciks" in args else None
        print(f"# {q} forms={forms}")
        for d in search(q, forms=forms, ciks=ciks):
            print(f"  {d['file_date']} {d['form']:6} {d['company'][:55]:55} {d['url']}")
    elif cmd == "verify":
        verify(args[0], args[1])
