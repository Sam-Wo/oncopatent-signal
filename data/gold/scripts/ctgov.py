"""ClinicalTrials.gov API v2 helper for the gold set.

    python data/gold/scripts/ctgov.py search "DS-8201" [more terms...]
        -> compact list (nct, start, type, phase, lead sponsor, interventions, title), oldest first
    python data/gold/scripts/ctgov.py get NCT02564900 [...]
        -> fetch + cache full study JSON in data/gold/raw/ctgov/, print summary

Use `summary(nct)` from other scripts to get normalised fields.
"""

from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

import requests

GOLD = Path(__file__).resolve().parents[1]
RAW = GOLD / "raw" / "ctgov"
BASE = "https://clinicaltrials.gov/api/v2"


def get(nct: str) -> dict:
    RAW.mkdir(parents=True, exist_ok=True)
    p = RAW / f"{nct}.json.gz"
    if p.exists():
        return json.loads(gzip.decompress(p.read_bytes()).decode("utf-8"))
    r = requests.get(f"{BASE}/studies/{nct}", timeout=60)
    r.raise_for_status()
    p.write_bytes(gzip.compress(r.content))
    time.sleep(0.3)
    return r.json()


def summary(st: dict) -> dict:
    ps = st["protocolSection"]
    idm, sm, dm = ps["identificationModule"], ps.get("statusModule", {}), ps.get("designModule", {})
    sp = ps.get("sponsorCollaboratorsModule", {})
    arms = ps.get("armsInterventionsModule", {})
    ivs = [
        f"{iv.get('name')}" + (f" [{'|'.join(iv.get('otherNames', []))}]" if iv.get("otherNames") else "")
        for iv in arms.get("interventions", [])
    ]
    return {
        "nct_id": idm["nctId"],
        "title": idm.get("briefTitle"),
        "sponsor": sp.get("leadSponsor", {}).get("name"),
        "collaborators": [c.get("name") for c in sp.get("collaborators", [])],
        "start_date": sm.get("startDateStruct", {}).get("date"),
        "first_post_date": sm.get("studyFirstPostDateStruct", {}).get("date"),
        "study_type": dm.get("studyType"),
        "phases": dm.get("phases", []),
        "interventions": ivs,
        "conditions": ps.get("conditionsModule", {}).get("conditions", []),
        "source_url": f"https://clinicaltrials.gov/study/{idm['nctId']}",
    }


def search(term: str, n: int = 100) -> list[dict]:
    params = {"query.intr": term, "pageSize": n, "sort": "StartDate:asc"}
    r = requests.get(f"{BASE}/studies", params=params, timeout=60)
    r.raise_for_status()
    time.sleep(0.3)
    return [summary(s) for s in r.json().get("studies", [])]


def _line(s: dict) -> str:
    return (f"{s['nct_id']} start={s['start_date']} {s['study_type']} {','.join(s['phases'])} "
            f"| {s['sponsor']} (+{';'.join(s['collaborators'])}) | {'; '.join(s['interventions'])[:160]} "
            f"| {s['title'][:110]}")


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "search":
        lim = 12
        for t in args:
            print(f"# {t}")
            res = sorted(search(t), key=lambda s: s["start_date"] or "9999")
            for s in res[:lim]:
                print("  " + _line(s))
    elif cmd == "get":
        for nct in args:
            print(_line(summary(get(nct))))
