"""Ownership changes: USPTO doc keys + reassignment query (DuckDB on CSVs), Wikidata alias rows,
until_year edges, extra alias tables, and later owners in linking."""

import pandas as pd

from oncopatent.ingest.ownership import (
    fetch_csv,
    tidy_reassignments,
    us_doc_keys,
    wikidata_alias_rows,
)
from oncopatent.link import engine
from oncopatent.link.entities import EntityResolver, load_alias_table


def test_us_doc_keys():
    k = us_doc_keys(["US-8864645-B2", "US-2009043149-A1", "US9808537B2", "US-RE49570-E", "US-D376419-S",
                     "EP-1234567-A1", "US-6159697-A", "US-20090043149-A1"])
    got = dict(zip(k["publication_number"], zip(k["grant_doc"], k["pgpub_doc"])))
    assert got["US-8864645-B2"] == ("8864645", None)
    assert got["US-2009043149-A1"] == (None, "20090043149")
    assert got["US-20090043149-A1"] == (None, "20090043149")
    assert got["US9808537B2"] == ("9808537", None)
    assert got["US-6159697-A"] == ("6159697", None)
    assert "US-RE49570-E" not in got and "US-D376419-S" not in got and "EP-1234567-A1" not in got


def _write(tmp, name, rows, cols):
    pd.DataFrame(rows, columns=cols).to_csv(tmp / f"{name}.csv", index=False)


def test_reassignment_query_on_release_csvs(tmp_path):
    _write(tmp_path, "documentid", [("1", "8864645", None), ("2", None, "20090043149"), ("3", "8864645", None),
                                    ("4", "9999999", None)], ["rf_id", "grant_doc_num", "pgpub_doc_num"])
    _write(tmp_path, "assignment_conveyance", [("1", "assignment", "0"), ("2", "merger", "0"), ("3", "assignment", "1"),
                                               ("4", "assignment", "0")], ["rf_id", "convey_ty", "employer_assign"])
    _write(tmp_path, "assignment", [("1", "2015-03-01"), ("2", "2012-01-05"), ("3", "2010-01-01"), ("4", "2016-01-01")],
           ["rf_id", "record_dt"])
    _write(tmp_path, "assignee", [("1", "BIGCO INC"), ("2", "NEWCO LLC"), ("3", "SMALL BIO"), ("4", "X")], ["rf_id", "ee_name"])
    _write(tmp_path, "assignor", [("1", "SMALL BIO", "2014-12-20"), ("2", "OLDCO", None), ("3", "DOE, JANE", "2009-12-01")],
           ["rf_id", "or_name", "exec_dt"])
    keys = us_doc_keys(["US-8864645-B2", "US-2009043149-A1"])
    raw = fetch_csv(tmp_path, keys)
    assert set(raw["new_owner"]) == {"BIGCO INC", "NEWCO LLC"}  # employer assignment dropped, rf 4 not ours
    out = tidy_reassignments(raw, pd.Series({"US-8864645-B2": "F1", "US-2009043149-A1": "F2"}))
    r = out.set_index("new_owner")
    assert r.loc["BIGCO INC", "family_id"] == "F1" and r.loc["BIGCO INC", "since_year"] == 2014  # execution date
    assert r.loc["NEWCO LLC", "since_year"] == 2012 and r.loc["NEWCO LLC", "conveyance"] == "merger"  # record date
    assert r.loc["BIGCO INC", "assignors"] == ["SMALL BIO"]


def _hand():
    return pd.DataFrame([("Pfizer Inc.", "pfizer", "Pfizer", "self", None, None, ""),
                         ("Merck & Co., Inc.", "merck_msd", "Merck & Co.", "self", None, None, "")],
                        columns=["alias", "entity_id", "entity_name", "relation", "since_year", "until_year", "note"])


def test_wikidata_alias_rows():
    names = pd.DataFrame([("Q1", "Pfizer", "label"), ("Q2", "Pfizer (Japan)", "label"), ("Q3", "Medivation", "label"),
                          ("Q4", "Wyeth", "label"), ("Q5", "Merck & Co.", "label"), ("Q6", "Merck KGaA", "label"),
                          ("Q6", "Merck", "alt"), ("Q7", "Supelco", "label"), ("Q8", "Coty", "label"),
                          ("Q9", "Investor Fund", "label")], columns=["qid", "name", "kind"])
    edges = pd.DataFrame([("Q2", "Q1", "P749", None, None), ("Q3", "Q1", "P355", None, None),
                          ("Q4", "Q1", "P355", None, None), ("Q7", "Q6", "P749", None, None),
                          ("Q8", "Q1", "P355", 1963, 1992), ("Q3", "Q9", "P127", 2010, None)],
                         columns=["child", "parent", "prop", "start", "end"])
    universe = {"Q1", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8"}
    rows, review = wikidata_alias_rows(edges, names, universe, _hand(), ended={"Q4": 2009})
    e = rows[rows["relation"] != "self"].set_index("alias")
    assert e.loc["Coty", "entity_id"] == "pfizer" and e.loc["Coty", "since_year"] == 2009 - 46  # dated: acquired
    assert e.loc["Coty", "until_year"] == 1992
    assert e.loc["Wyeth", "relation"] == "acquired" and e.loc["Wyeth", "since_year"] == 2009  # dissolution year
    # undated, independently named: left out for review
    assert "Medivation" not in e.index and sorted(review["alias"]) == ["Medivation", "Supelco"]
    assert "Pfizer (Japan)" not in e.index  # same name as the parent: merged into the hand entity
    # "Merck" names two companies: Merck KGaA must not become Merck & Co. (hand entity merck_msd)
    assert review.set_index("alias").loc["Supelco", "entity_id"] == "wd:Q6"
    assert not ((rows["relation"] == "self") & (rows["alias"] == "Merck")).any()
    assert "Investor Fund" not in set(rows["entity_name"])  # owned-by outside the universe ignored


def test_until_year_and_extra_tables(tmp_path):
    hand = tmp_path / "hand.csv"
    extra = tmp_path / "extra.csv"
    _hand().to_csv(hand, index=False)
    pd.DataFrame([("Pfizer Inc.", "wd:Q1", "Pfizer", "self", None, None, "dup identity, hand wins"),
                  ("Coty", "pfizer", "Pfizer", "acquired", 1963, 1992, "")],
                 columns=["alias", "entity_id", "entity_name", "relation", "since_year", "until_year", "note"]
                 ).to_csv(extra, index=False)
    al = load_alias_table(hand, [extra, tmp_path / "missing.csv"])
    assert len(al) == 3
    r = EntityResolver(al)
    assert r.resolve("Pfizer Inc.").entity_id == "pfizer"
    coty = r.resolve("Coty").entity_id
    assert r.affiliation(coty, "pfizer", 1980)[0] == "acquired"
    assert r.affiliation(coty, "pfizer", 1995) == ("none", 0.0)  # divested
    assert r.affiliation(coty, "pfizer", 1950) == ("none", 0.0)


def test_later_owner_links_from_transfer_year():
    al = pd.DataFrame([("Bigco Inc.", "BIG", "Bigco Inc.", "self", None, "")],
                      columns=["alias", "entity_id", "entity_name", "relation", "since_year", "note"])
    r = EntityResolver(al)
    fams = pd.DataFrame({"family_id": ["F1"], "priority_date": [pd.Timestamp("2010-01-01")],
                         "assignees": [["Smallco Bio"]], "title": ["anti-EGFR antibody"], "abstract": ["EGFR"], "claims": [""]})
    ra = pd.DataFrame({"family_id": ["F1", "F1"], "new_owner": ["BIGCO INC", "Smallco Bio"], "since_year": [2014, 2011]})
    fam = engine.family_features(fams, None, r, reassignments=ra)
    assert fam.loc[0, "later_owners"] == (("BIG", 1.0, 2014),)  # the front-page owner is not a later owner
    trials = pd.DataFrame({
        "nct_id": ["N2012", "N2016"], "title": ["EGFR mab"] * 2, "sponsor": ["Bigco Inc."] * 2, "collaborators": [[], []],
        "interventions": [[], []], "intervention_text": ["", ""], "conditions": [["cancer"]] * 2,
        "start_date": [pd.Timestamp("2012-06-01"), pd.Timestamp("2016-06-01")], "first_post_date": [pd.NaT, pd.NaT],
        "targets": [["EGFR"], ["EGFR"]], "modality": ["mab", "mab"], "drug_codes": [[], []],
        "phases": [["PHASE1"]] * 2, "study_type": ["INTERVENTIONAL"] * 2, "source_url": ["", ""]})
    rec = engine.records_frame(trials, None, r)
    pairs = engine.generate_candidates(fam, rec, r, 12)
    lc = {"weights": {"assignee": 2.5, "target": 2.0, "modality": 1.2, "drug_code": 3.5, "time": 1.0, "bias": -4.0},
          "relation_weights": {"assigned": 0.95}}
    c = engine.score_candidates(pairs, fam, rec, r, lc).set_index("record_id")
    assert c.loc["N2012", "assignee_score"] == 0  # trial before the transfer
    assert c.loc["N2016", "relation"] == "assigned" and abs(c.loc["N2016", "assignee_score"] - 0.95) < 1e-9


def test_wikidata_never_takes_a_hand_core_key():
    hand = pd.DataFrame([("Novartis AG", "novartis", "Novartis", "self", None, None, "")],
                        columns=["alias", "entity_id", "entity_name", "relation", "since_year", "until_year", "note"])
    names = pd.DataFrame([("Q1", "Novartis", "label"), ("Q2", "Novartis Pharma GmbH", "label"),
                          ("Q3", "Holdco Partners", "label"), ("Q4", "Novartis Gene Therapies", "label")],
                         columns=["qid", "name", "kind"])
    # Q2 is linked only to an unrelated holding company; Q4 is Novartis's own subsidiary
    edges = pd.DataFrame([("Q2", "Q3", "P749", None, None), ("Q4", "Q1", "P749", None, None)],
                         columns=["child", "parent", "prop", "start", "end"])
    rows, _ = wikidata_alias_rows(edges, names, {"Q1", "Q2", "Q3", "Q4"}, hand)
    ident = rows[rows["relation"] == "self"]
    assert "Novartis Pharma GmbH" not in set(ident["alias"])  # would make the core key NOVARTIS ambiguous
    r = EntityResolver(pd.concat([hand, rows], ignore_index=True))
    assert r.resolve("NOVARTIS PHARMA GMBH").entity_id == "novartis"
    gt = r.resolve("Novartis Gene Therapies").entity_id  # own core key: a separate entity, affiliated
    assert gt == "wd:Q4" and r.affiliation(gt, "novartis", 2020)[0] == "subsidiary"


def test_wikidata_alt_names_must_share_a_word_with_the_label():
    names = pd.DataFrame([("Q1", "Calico", "label"), ("Q1", "California Life Company", "alt"),
                          ("Q1", "Calico Life Sciences LLC", "official"), ("Q2", "Alphabet Inc.", "label"),
                          ("Q3", "Syneos Health", "label"), ("Q3", "INC Research", "alt"), ("Q4", "Holdco", "label")],
                         columns=["qid", "name", "kind"])
    edges = pd.DataFrame([("Q1", "Q2", "P749", 2013, None), ("Q3", "Q4", "P749", 2017, None)],
                         columns=["child", "parent", "prop", "start", "end"])
    rows, _ = wikidata_alias_rows(edges, names, {"Q1", "Q2", "Q3", "Q4"}, _hand())
    ident = set(rows.loc[rows["relation"] == "self", "alias"])
    assert {"Calico", "Calico Life Sciences LLC", "Syneos Health"} <= ident
    assert not ident & {"California Life Company", "INC Research"}
