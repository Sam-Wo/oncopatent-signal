"""Linking engine: entity resolution, sources/normalisers, candidates, scoring (no network)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from oncopatent.link import engine
from oncopatent.link.entities import EntityResolver, core_name, normalize_name
from oncopatent.link.sources import (
    SEC_COLUMNS,
    TRIAL_COLUMNS,
    LocalTrialSource,
    code_key,
    normalize_ctgov_study,
    normalize_sec_hit,
    record_drug_codes,
    sec_frame,
    trials_frame,
)

FIX = Path(__file__).parent / "fixtures"
LINK_CFG = {
    "weights": {"assignee": 2.5, "target": 2.0, "modality": 1.2, "drug_code": 3.5, "time": 1.0, "bias": -4.0},
    "max_trial_lag_years": 12, "min_confidence": 0.5,
    "relation_weights": {"collaborator": 0.8},
    "time_prior": {"median_years": 2.5, "sigma": 0.7, "followon_weight": 0.6, "followon_scale_years": 3.0},
}


def aliases(rows) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["alias", "entity_id", "entity_name", "relation", "since_year", "note"])
    df["since_year"] = pd.to_numeric(df["since_year"]).astype("Int64")
    return df


# ----------------------------------------------------------------------------- name normalisation
@pytest.mark.parametrize("a,b", [
    ("DAIICHI SANKYO CO LTD", "Daiichi Sankyo Co., Ltd."),
    ("Daiichi Sankyo Company, Limited", "Daiichi Sankyo"),
    ("UNIV CORVANTIS", "University of Corvantis"),
    ("The Trustees of the University of Pennsylvania", "University of Pennsylvania"),
    ("Staova S.A.", "STAOVA SA"),
    ("Merck & Co., Inc.", "MERCK AND CO INC"),
    ("SEATTLE GENETICS INC /WA", "Seattle Genetics, Inc."),
    ("Kite, A Gilead Company", "Kite"),
    ("POINT Biopharma, a wholly owned subsidiary of Eli Lilly and Company", "POINT Biopharma"),
    ("Pelumen Pharmaceuticals, Inc.", "PELUMEN PHARMACEUTICAL"),
])
def test_normalize_name_equivalences(a, b):
    assert normalize_name(a) == normalize_name(b)


def test_core_name_strips_descriptors_consistently():
    assert core_name("GALOLIS THERAPEUTICS LTD") == core_name("Galolis Therapeutic") == "GALOLIS"
    assert core_name("Orvanta Biologics GmbH") == core_name("Orvanta Pharma AG") == "ORVANTA"
    assert core_name("Janssen Research & Development, LLC") == "JANSSEN"
    # institutional names keep their words: X University != X Hospital
    assert core_name("Ast Medical Center") != core_name("Ast University")
    # "Washington University" and "University of Washington" stay distinct
    assert normalize_name("Washington University") != normalize_name("University of Washington")


def test_ambiguous_normalised_key_is_not_merged():
    r = EntityResolver(aliases([("Merck & Co., Inc.", "msd", "Merck & Co", "self", None, ""),
                                ("Merck KGaA", "mkgaa", "Merck KGaA", "self", None, "")]))
    assert r.resolve("Merck & Co., Inc.").entity_id == "msd"
    assert r.resolve("MERCK KGAA").entity_id == "mkgaa"
    assert r.resolve("Merck").entity_id not in {"msd", "mkgaa"}


# ----------------------------------------------------------------------------- alias relations
def test_alias_relation_respects_since_year():
    r = EntityResolver(aliases([
        ("Corvantis Therapeutics, Inc.", "C033", "Corvantis Therapeutics, Inc.", "self", None, ""),
        ("Novolis Inc.", "C001", "Novolis Inc.", "self", None, ""),
        ("Corvantis Therapeutics, Inc.", "C001", "Novolis Inc.", "acquired", 2015, ""),
    ]))
    a = r.resolve("CORVANTIS THERAPEUTICS INC").entity_id
    s = r.resolve("Novolis").entity_id
    assert a == "C033" and s == "C001"
    assert r.affiliation(a, s, 2014) == ("none", 0.0)  # trial before the acquisition: no affiliation
    rel, w = r.affiliation(a, s, 2016)
    assert rel == "acquired" and 0 < w < 1
    # walked in both directions (acquirer's patent, acquiree-sponsored record)
    assert r.affiliation(s, a, 2016)[0] == "acquired"


def test_subsidiary_and_licensee_direction():
    r = EntityResolver(aliases([
        ("Pelumen Biologics GmbH", "C001", "Novolis Inc.", "subsidiary", None, ""),
        ("Novolis Inc.", "C001", "Novolis Inc.", "self", None, ""),
        ("University of Corvantis", "UC", "University of Corvantis", "self", None, ""),
        ("University of Corvantis", "C001", "Novolis Inc.", "licensee", 2012, "licence ABC-123"),
    ]))
    sub = r.resolve("PELUMEN BIOLOGICS GMBH").entity_id
    assert r.affiliation(sub, "C001", 2010)[0] == "subsidiary"
    assert r.affiliation("UC", "C001", 2013)[0] == "licensee"
    assert r.affiliation("UC", "C001", 2011)[0] == "none"  # licence not yet signed
    assert r.affiliation("C001", "UC", 2013)[0] == "none"  # licences flow licensor -> licensee only


def test_fuzzy_threshold():
    al = aliases([("Novolis Inc.", "C001", "Novolis Inc.", "self", None, ""),
                  ("Briion Pharma AG", "C012", "Briion Pharma AG", "self", None, "")])
    r = EntityResolver(al, fuzzy_threshold=85)
    hit = r.resolve("NOVOLISS INC")  # typo-level variant
    assert hit.entity_id == "C001" and hit.match_type == "fuzzy" and 0.85 <= hit.match_score < 1
    assert r.resolve("Briolis Biopharma Inc.").entity_id != "C012"  # similar stem, different company
    strict = EntityResolver(al, fuzzy_threshold=100)
    assert strict.resolve("NOVOLISS INC").entity_id != "C001"


def test_entity_table_contract():
    r = EntityResolver(aliases([("Novolis Inc.", "C001", "Novolis Inc.", "self", None, ""),
                                ("Zenara Bio Inc.", "C001", "Novolis Inc.", "acquired", 2011, "")]))
    r.resolve_all(["NOVOLIS INC", "ZENARA BIO INC", "Unknown Oncology Ltd"])
    t = r.entity_table()
    for c in ["raw_name", "entity_id", "entity_name", "relation", "match_score", "since_year"]:
        assert c in t.columns
    assert set(t["relation"]) <= {"self", "subsidiary", "acquired", "licensee", "fuzzy"}
    assert ((t["relation"] == "acquired") & (t["since_year"] == 2011)).any()


# ----------------------------------------------------------------------------- sources / normalisers
def test_ctgov_normaliser_on_real_response():
    data = json.loads((FIX / "ctgov_studies_ds8201.json").read_text(encoding="utf-8"))
    row = normalize_ctgov_study(data["studies"][0])
    assert row["nct_id"] == "NCT02564900"
    assert row["sponsor"] == "Daiichi Sankyo Co., Ltd."
    assert "AstraZeneca" in row["collaborators"]
    assert row["start_date"] == pd.Timestamp("2015-09-01")
    assert row["study_type"] == "INTERVENTIONAL" and row["phases"] == ["PHASE1"]
    assert "DS8201" in row["drug_codes"]  # "DS-8201a" -> code key without the salt letter
    assert "ERBB2" in row["targets"] and row["modality"] == "adc"
    assert row["source_url"] == "https://clinicaltrials.gov/study/NCT02564900"
    df = trials_frame(data["studies"])
    assert set(TRIAL_COLUMNS) <= set(df.columns) and df["start_date"].dtype.kind == "M"


def test_edgar_fts_normaliser_on_real_response():
    data = json.loads((FIX / "edgar_fts_ds8201.json").read_text(encoding="utf-8"))
    row = normalize_sec_hit(data["hits"]["hits"][0], '"DS-8201"')
    assert row["accession_no"] == "0001564590-18-007268"
    assert row["company_name"] == "Molecular Templates, Inc." and row["form"] == "10-K"
    assert row["drug_codes"] == ["DS8201"]
    assert row["source_url"].startswith("https://www.sec.gov/Archives/edgar/data/1183765/")
    df = sec_frame([(h, '"DS-8201"') for h in data["hits"]["hits"]])
    assert set(SEC_COLUMNS) <= set(df.columns)


def test_partial_dates_and_code_keys():
    s = {"protocolSection": {"identificationModule": {"nctId": "NCT1"}, "statusModule": {"startDateStruct": {"date": "2004-09"}}}}
    assert normalize_ctgov_study(s)["start_date"] == pd.Timestamp("2004-09-01")
    assert code_key("DS-8201a") == code_key("DS8201A") == code_key("DS 8201") == "DS8201"
    assert record_drug_codes("PEL-622-291") == ["PEL622"]


def test_local_trial_source_search(tmp_path):
    p = tmp_path / "t.jsonl"
    studies = [_study("NCT91", "Novolis Inc.", "NOV-101", "2015-01-01"), _study("NCT92", "Zalara plc", "ZAL-202", "2016-01-01")]
    p.write_text("\n".join(json.dumps(s) for s in studies), encoding="utf-8")
    src = LocalTrialSource(p)
    assert len(src.all()) == 2
    assert [s["protocolSection"]["identificationModule"]["nctId"] for s in src.search(spons="novolis")] == ["NCT91"]
    assert [s["protocolSection"]["identificationModule"]["nctId"] for s in src.search(intr="ZAL-202")] == ["NCT92"]


# ----------------------------------------------------------------------------- candidates + scoring
def _study(nct, sponsor, name, start, desc="anti-HER2 antibody-drug conjugate", other=(), phases=("PHASE1",),
           collaborators=()):
    return {"protocolSection": {
        "identificationModule": {"nctId": nct, "briefTitle": f"Study of {name}"},
        "statusModule": {"startDateStruct": {"date": start}},
        "sponsorCollaboratorsModule": {"leadSponsor": {"name": sponsor}, "collaborators": [{"name": c} for c in collaborators]},
        "conditionsModule": {"conditions": ["breast cancer"]},
        "designModule": {"studyType": "INTERVENTIONAL", "phases": list(phases)},
        "armsInterventionsModule": {"interventions": [{"name": name, "description": f"{name} is an {desc}.",
                                                       "otherNames": list(other)}]}}, "synthetic": True}


def _family(fid, assignee, prio, text):
    return {"family_id": fid, "priority_date": pd.Timestamp(prio), "assignees": [assignee], "title": text,
            "abstract": text, "claims": "1. An antibody-drug conjugate comprising an anti-HER2 antibody."}


@pytest.fixture()
def world():
    al = aliases([("Novolis Inc.", "C001", "Novolis Inc.", "self", None, ""),
                  ("Zalara plc", "C003", "Zalara plc", "self", None, "")])
    resolver = EntityResolver(al)
    fams = pd.DataFrame([
        _family("F1", "NOVOLIS INC", "2012-01-01", "Anti-HER2 antibody-drug conjugates"),
        _family("F2", "ORVEX THERAPEUTICS INC", "2012-01-01", "HER2 ADC; an exemplary conjugate is designated NOV-101."),
        _family("F3", "NOVOLIS INC", "2016-06-01", "Anti-HER2 antibody-drug conjugates"),
    ])
    trials = trials_frame([
        _study("NCT91", "Novolis Inc.", "NOV-101", "2015-01-01"),
        _study("NCT92", "Novolis Inc.", "novatuzumab deruxtecan", "2018-01-01", other=["NOV-101"], phases=["PHASE3"]),
        _study("NCT93", "Novolis Inc.", "NOV-101", "2030-01-01"),
    ])
    sec = sec_frame([{"accession_no": "A1", "cik": "1", "company_name": "ZALARA PLC", "form": "10-K",
                      "filed_date": "2014-03-01", "snippet": "NOV-101, our HER2-targeting antibody-drug conjugate, is in a Phase 1 trial."}])
    return fams, trials, sec, resolver


def test_candidates_contract_and_time_window(world):
    fams, trials, sec, resolver = world
    cands, fam, rec = engine.link_records(fams, None, trials, sec, resolver, LINK_CFG)
    assert set(engine.CANDIDATE_COLUMNS) <= set(cands.columns)
    assert cands["confidence"].between(0, 1).all()
    pairs = set(zip(cands.family_id, cands.record_id))
    # F3 (priority 2016) never links to the 2015 trial: records before priority are not candidates
    assert ("F3", "NCT91") not in pairs and ("F3", "NCT92") in pairs
    # beyond max_trial_lag_years (2030 - 2012 = 18 > 12): no candidate
    assert ("F1", "NCT93") not in pairs
    assert (cands["lag_years"] > 0).all() and (cands["lag_years"] <= 12).all()


def test_drug_code_bridge_links_across_sponsors(world):
    fams, trials, sec, resolver = world
    cands, _, _ = engine.link_records(fams, None, trials, sec, resolver, LINK_CFG)
    c = cands.set_index(["family_id", "record_id"])
    # F2's assignee (Orvex) has no relation to Novolis or Zalara, but its text names NOV-101
    row = c.loc[("F2", "NCT91")]
    assert row["drug_code_score"] == 1.0 and row["assignee_score"] == 0.0 and "code" in row["via"]
    assert c.loc[("F2", "A1"), "drug_code_score"] == 1.0  # SEC filing by an unrelated filer, same code


def test_program_grouping_anchors_time(world):
    fams, trials, sec, resolver = world
    r = engine.records_frame(trials, sec, resolver).set_index("record_id")
    # the phase 3 trial (INN name, code only in otherNames) belongs to the NOV-101 program
    assert r.loc["NCT92", "program_key"] == r.loc["NCT91", "program_key"]
    assert r.loc["NCT92", "program_first_date"] == min(r.loc["A1", "record_date"], r.loc["NCT91", "record_date"])


def test_scoring_monotone_in_each_component():
    base = pd.DataFrame({f"{c}_score": [0.5] for c in engine.COMPONENTS})
    w = LINK_CFG["weights"]
    c0 = engine.confidence(base, w)[0]
    for comp in engine.COMPONENTS:
        lo, hi = base.copy(), base.copy()
        lo[f"{comp}_score"], hi[f"{comp}_score"] = 0.0, 1.0
        assert engine.confidence(lo, w)[0] < c0 < engine.confidence(hi, w)[0], comp


def test_time_prior_shape():
    lags = np.array([0.2, 1.0, 2.5, 5.0, 10.0])
    v = engine.time_prior(lags, median_years=2.5, sigma=0.7, followon_weight=0.0)
    assert v.argmax() == 2 and v[2] == pytest.approx(1.0)
    assert np.all(np.diff(v[2:]) < 0) and np.all(np.diff(v[:3]) > 0)
    # learned piecewise prior via config dict
    tp = {"bins": [-12, 0, 2], "values": [0.1, 1.0, 0.3]}
    assert list(engine.time_prior_from_cfg(np.array([-5, 1, 7]), tp)) == [0.1, 1.0, 0.3]


def test_assignee_score_by_relation(world):
    fams, trials, sec, resolver = world
    cands, _, _ = engine.link_records(fams, None, trials, sec, resolver, LINK_CFG)
    c = cands.set_index(["family_id", "record_id"])
    assert c.loc[("F1", "NCT91"), "relation"] == "self" and c.loc[("F1", "NCT91"), "assignee_score"] == 1.0
    assert c.loc[("F1", "A1"), "assignee_score"] == 0.0  # Zalara is unrelated to Novolis
    # same record, same target/modality/time: the affiliated family scores higher than the unaffiliated one
    # once the code bridge is removed from the comparison
    f1, f2 = c.loc[("F1", "NCT91")], c.loc[("F2", "NCT91")]
    assert f1["time_score"] == f2["time_score"] and f1["assignee_score"] > f2["assignee_score"]


def test_cap_per_program_keeps_code_matches():
    df = pd.DataFrame({"program_key": ["P"] * 4, "source": ["ctgov"] * 4, "record_id": ["R"] * 4,
                       "confidence": [0.9, 0.8, 0.7, 0.6], "drug_code_score": [0, 0, 0, 1.0]})
    assert engine.cap_per_program(df, 2).tolist() == [True, True, False, True]
    assert engine.cap_per_program(df, None).all()


def test_fit_weights_recovers_signal():
    rng = np.random.default_rng(0)
    n = 4000
    X = pd.DataFrame({f"{c}_score": rng.random(n) for c in engine.COMPONENTS})
    z = -6 + 4 * X["assignee_score"] + 4 * X["target_score"] + 0 * X["modality_score"]
    y = rng.random(n) < 1 / (1 + np.exp(-z))
    w = engine.fit_weights(X, y.to_numpy())
    assert w["assignee"] > 2 and w["target"] > 2 and abs(w["modality"]) < 1
