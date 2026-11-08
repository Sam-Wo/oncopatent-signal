"""Build data/gold/gold_links.csv (and then gold_patents.jsonl) from pairs_spec.py.

Every factual column is read from cached primary records (fetched on demand):
  patent_assignee, priority_date        <- Google Patents page (gp_fetch.parse)
  record_sponsor, record_date           <- ClinicalTrials.gov v2 study JSON / EDGAR full-text search hit
and every pair is checked:
  * record contains the program's drug-code regex (trial interventions/title/other names, or SEC text)
  * positives: patent->program evidence present (PTE event / Orange Book listing / patent text / SEC text)
  * positives: record_date > priority_date; 'before_priority' negatives: record_date < priority_date
verified = 'y' only if all checks for that pair pass.

    python data/gold/scripts/build_links.py
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ctgov  # noqa: E402
import gp_fetch  # noqa: E402
import sec  # noqa: E402
from pairs_spec import PAIRS, PATENTS, PROGRAMS, SEC  # noqa: E402

GOLD = Path(__file__).resolve().parents[1]
OB_PATENT = GOLD / "raw" / "fda" / "ob" / "patent.txt.gz"  # FDA Orange Book data files (fda.gov/media/76860/download)
COLUMNS = ["pair_id", "label", "publication_number", "patent_assignee", "priority_date", "program_name",
           "drug_codes", "modality", "targets", "record_source", "record_id", "record_sponsor", "record_date",
           "rationale", "evidence_url_patent", "evidence_url_record", "verified"]

_patent_cache: dict[str, dict] = {}


def patent(num: str) -> dict:
    if num not in _patent_cache:
        _patent_cache[num] = gp_fetch.parse(num, gp_fetch.fetch(num))
    return _patent_cache[num]


def norm_date(s: str | None) -> str | None:
    if not s:
        return None
    return s + "-01" if re.fullmatch(r"\d{4}-\d{2}", s) else s


def ob_patents(nda: str) -> set[str]:
    out = set()
    import gzip
    for line in gzip.decompress(OB_PATENT.read_bytes()).decode("utf-8", errors="replace").splitlines()[1:]:
        f = line.split("~")
        if len(f) > 3 and f[1] == nda:
            out.add(f[3].split("*")[0])
    return out


def check_evidence(num: str, ev: str) -> tuple[bool, str]:
    d = patent(num)
    kind, _, arg = ev.partition(":")
    if kind == "pte":
        hits = [e["product"] for e in d["pte_events"] if arg.lower() in e["product"].lower()]
        return bool(hits), f"USPTO patent-term-extension event on this patent names {hits[0]}" if hits else "no PTE"
    if kind == "ob":
        bare = re.sub(r"^US|[AB]\d$", "", num)
        ok = bare in ob_patents(arg)
        return ok, f"FDA Orange Book lists {num} for NDA {arg}"
    if kind in ("text", "claims"):
        html = gp_fetch.fetch(num)
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "lxml")
        secs = ["claims"] if kind == "claims" else ["description", "claims"]
        txt = " ".join(re.sub(r"\s+", " ", (soup.find("section", attrs={"itemprop": s}) or soup.new_tag("x")).get_text(" "))
                       for s in secs)
        m = re.search(arg, txt, flags=re.I)
        return bool(m), (f"patent {kind} contain '{m.group(0)[:60]}'" if m else f"/{arg}/ not found")
    if kind == "sec":
        url, _, pat = arg.partition("|")
        m = re.search(pat, sec.fetch(url), flags=re.I)
        return bool(m), (f"SEC filing states '{m.group(0)[:90]}'" if m else "sec text not found")
    raise ValueError(ev)


def record(src: str, ref: str, match_re: str) -> dict:
    if src == "ctgov":
        st = ctgov.get(ref)
        s = ctgov.summary(st)
        arms = st["protocolSection"].get("armsInterventionsModule", {})
        blob = " ".join([s["title"] or "", st["protocolSection"]["identificationModule"].get("officialTitle", ""),
                         json.dumps(arms.get("interventions", []))])
        ok = re.search(match_re, blob, flags=re.I) is not None
        return {"record_id": ref, "sponsor": s["sponsor"], "date": norm_date(s["start_date"]),
                "url": s["source_url"], "ok": ok, "interventional": s["study_type"] == "INTERVENTIONAL"}
    url, q, forms = SEC[ref]
    hits = sec.search(q, forms=forms, n=0)
    meta = next((h for h in hits if h["url"] == url), None)
    ok = meta is not None and re.search(match_re, sec.fetch(url), flags=re.I) is not None
    return {"record_id": meta["accession"] if meta else ref,
            "sponsor": re.sub(r"\s*\(.*$", "", meta["company"]).strip() if meta else None,
            "date": meta["file_date"] if meta else None, "url": url, "ok": ok, "interventional": True}


def main():
    rows, problems = [], []
    for i, (label, pkey, rkey, src, ref, rel, note) in enumerate(PAIRS, 1):
        num, evidence = PATENTS[pkey]
        if os.environ.get("GOLD_SKIP_UNCACHED") and not (gp_fetch.RAW / f"{num}.html.gz").exists():
            print(f"SKIP pair {i}: {num} not cached")
            continue
        d = patent(num)
        prog_name, codes, modality, targets, match_re = PROGRAMS[rkey]
        rec = record(src, ref, match_re)
        checks = {"record_has_code": rec["ok"], "interventional": rec["interventional"]}
        ev_txt = ""
        if label == 1:
            evs = [check_evidence(num, e) for e in evidence]
            checks["patent_evidence"] = all(ok for ok, _ in evs)
            ev_txt = "; ".join(t for _, t in evs)
            checks["after_priority"] = bool(rec["date"] and rec["date"] > d["priority_date"])
        elif rel == "before_priority":
            checks["before_priority"] = bool(rec["date"] and rec["date"] < d["priority_date"])
        failed = [k for k, v in checks.items() if not v]
        if failed:
            problems.append((i, num, ref, failed))
        tag = f"[{'pos' if label else 'neg'}:{rel}]"
        rationale = f"{tag} {note}" + (f" Patent->program evidence: {ev_txt}." if ev_txt else "")
        rows.append({
            "pair_id": f"G{i:03d}", "label": label, "publication_number": num,
            "patent_assignee": "; ".join(d["assignees"]), "priority_date": d["priority_date"],
            "program_name": prog_name, "drug_codes": codes, "modality": modality, "targets": targets,
            "record_source": src, "record_id": rec["record_id"], "record_sponsor": rec["sponsor"],
            "record_date": rec["date"], "rationale": rationale,
            "evidence_url_patent": d["source_url"], "evidence_url_record": rec["url"],
            "verified": "n" if failed else "y",
        })
        print(f"G{i:03d} L{label} {num} {src}:{rec['record_id']} {rec['date']} {rec['sponsor']} -> {'OK' if not failed else failed}")
    out = GOLD / "gold_links.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {len(rows)} pairs -> {out}; problems: {problems}")


if __name__ == "__main__":
    main()
