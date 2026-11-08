"""Tiny Google Patents search helper (candidate discovery only; every hit is then
verified with gp_fetch.py show).

    python data/gold/scripts/gp_search.py "q=(DLL3) (CD3)&assignee=Amgen&country=US&type=PATENT"
"""

from __future__ import annotations

import re
import sys
import urllib.parse

import requests

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)


def search(query: str, n: int = 15):
    url = "https://patents.google.com/xhr/query?url=" + urllib.parse.quote(query, safe="") + "&exp="
    r = requests.get(url, headers={"User-Agent": UA}, timeout=60)
    r.raise_for_status()
    js = r.json()
    out = []
    for cl in js["results"].get("cluster", []):
        for res in cl.get("result", []):
            p = res["patent"]
            out.append(p)
    print(f"total={js['results'].get('total_num_results')}")
    for p in out[:n]:
        strip = lambda s: re.sub(r"<[^>]+>", "", s or "").replace("&hellip;", "...").strip()
        print(f"{p['publication_number']:16} prio={p.get('priority_date')} | {strip(p.get('assignee'))} | {strip(p.get('title'))}")


if __name__ == "__main__":
    for q in sys.argv[1:]:
        print("#", q)
        search(q)
