"""Schema / consistency checks for the hand-curated real-data gold set (data/gold, data/aliases)."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "data" / "gold"
LINKS = GOLD / "gold_links.csv"
PATENTS = GOLD / "gold_patents.jsonl"
ALIASES = ROOT / "data" / "aliases" / "company_aliases.csv"

LINK_COLUMNS = [
    "pair_id", "label", "publication_number", "patent_assignee", "priority_date", "program_name",
    "drug_codes", "modality", "targets", "record_source", "record_id", "record_sponsor", "record_date",
    "rationale", "evidence_url_patent", "evidence_url_record", "verified",
]
PATENT_FIELDS = [
    "publication_number", "family_id", "title", "abstract", "claims", "assignees", "inventors",
    "priority_date", "filing_date", "publication_date", "cpc_codes", "source_url", "retrieved",
]
ALIAS_COLUMNS = ["alias", "entity_id", "entity_name", "relation", "since_year", "note"]
MODALITIES = {"small_molecule", "mab", "adc", "bispecific", "car_t", "cell_therapy", "vaccine", "rna",
              "radioligand", "other"}
RELATIONS = {"self", "subsidiary", "acquired", "licensee", "former_name"}
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
PUBNUM = re.compile(r"^[A-Z]{2}(RE)?\d+[A-Z]\d?$")  # Google Patents format, e.g. US10195288B2
HGNC = re.compile(r"^[A-Z0-9][A-Z0-9-]*$")


def _read_csv(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        return list(r.fieldnames or []), list(r)


@pytest.fixture(scope="module")
def links():
    cols, rows = _read_csv(LINKS)
    assert cols == LINK_COLUMNS
    return rows


@pytest.fixture(scope="module")
def patents():
    out = {}
    with PATENTS.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                assert d["publication_number"] not in out, "duplicate patent record"
                out[d["publication_number"]] = d
    return out


def test_links_nonempty_and_balanced(links):
    labels = [r["label"] for r in links]
    n_pos, n_neg = labels.count("1"), labels.count("0")
    assert n_pos >= 20 and n_neg >= 20
    assert 0.5 <= n_neg / n_pos <= 2.0


def test_link_fields(links):
    ids = set()
    for r in links:
        assert r["pair_id"] not in ids
        ids.add(r["pair_id"])
        assert r["label"] in {"0", "1"}
        assert PUBNUM.match(r["publication_number"]), r["publication_number"]
        assert r["modality"] in MODALITIES, r["modality"]
        assert r["record_source"] in {"ctgov", "sec"}
        assert r["verified"] in {"y", "n"}
        assert DATE.match(r["priority_date"]) and DATE.match(r["record_date"]), r["pair_id"]
        assert r["targets"] and all(HGNC.match(t) for t in r["targets"].split(";")), r["targets"]
        assert r["drug_codes"].strip()
        assert r["rationale"].strip() and r["patent_assignee"].strip() and r["record_sponsor"].strip()
        assert r["evidence_url_patent"].startswith("https://patents.google.com/patent/")
        if r["record_source"] == "ctgov":
            assert re.fullmatch(r"NCT\d{8}", r["record_id"])
            assert r["evidence_url_record"] == f"https://clinicaltrials.gov/study/{r['record_id']}"
        else:
            assert re.fullmatch(r"\d{10}-\d{2}-\d{6}", r["record_id"]), r["record_id"]
            assert r["evidence_url_record"].startswith("https://www.sec.gov/Archives/edgar/data/")


def test_positive_records_after_priority(links):
    for r in links:
        if r["label"] == "1":
            assert r["record_date"] > r["priority_date"], r["pair_id"]


def test_no_contradictory_pairs(links):
    seen = {}
    for r in links:
        key = (r["publication_number"], r["record_source"], r["record_id"])
        assert seen.setdefault(key, r["label"]) == r["label"], f"conflicting labels for {key}"


def test_every_link_patent_has_record(links, patents):
    missing = {r["publication_number"] for r in links} - set(patents)
    assert not missing, f"gold_links patents missing from gold_patents.jsonl: {missing}"


def test_patent_records(links, patents):
    by_pub = {r["publication_number"]: r for r in links}
    for pub, d in patents.items():
        for k in PATENT_FIELDS:
            assert k in d, f"{pub} missing {k}"
        assert d["title"] and d["abstract"] and d["claims"], pub
        assert isinstance(d["assignees"], list) and d["assignees"]
        assert isinstance(d["inventors"], list) and isinstance(d["cpc_codes"], list) and d["cpc_codes"]
        for k in ("priority_date", "filing_date", "publication_date", "retrieved"):
            assert DATE.match(d[k]), (pub, k)
        assert d["priority_date"] <= d["filing_date"] <= d["publication_date"]
        assert d["source_url"] == f"https://patents.google.com/patent/{pub}/en"
        if pub in by_pub:  # CSV copies must agree with the parsed patent
            assert by_pub[pub]["priority_date"] == d["priority_date"]
            assert by_pub[pub]["patent_assignee"] == "; ".join(d["assignees"])


def test_aliases():
    cols, rows = _read_csv(ALIASES)
    assert cols == ALIAS_COLUMNS
    assert rows
    seen = set()
    for r in rows:
        assert r["alias"].strip() and r["entity_id"].strip() and r["entity_name"].strip()
        assert re.fullmatch(r"[a-z0-9_]+", r["entity_id"]), r["entity_id"]
        assert r["relation"] in RELATIONS, r["relation"]
        assert r["since_year"] == "" or re.fullmatch(r"(19|20)\d\d", r["since_year"])
        key = (r["alias"], r["entity_id"])
        assert key not in seen, f"duplicate alias row {key}"
        seen.add(key)


def test_aliases_cover_gold_names(links):
    _, rows = _read_csv(ALIASES)
    known = {r["alias"].casefold() for r in rows}
    names = set()
    for r in links:
        names.update(a.strip() for a in r["patent_assignee"].split(";"))
        names.add(r["record_sponsor"].strip())
    missing = sorted(n for n in names if n.casefold() not in known)
    assert not missing, f"assignees/sponsors without an alias row: {missing}"
