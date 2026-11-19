"""Ingestion: oncology filter, flattening, family dedup, claim parsing, citation edges, config."""

from __future__ import annotations

import pandas as pd
import pytest

from oncopatent.config import load_config
from oncopatent.ingest.families import (
    build_families,
    build_family_citations,
    flatten_publications,
    independent_claims,
    split_claims,
)
from oncopatent.ingest.filters import OncologyFilter, bigquery_where_clause, cpc_matches

CFG = load_config(use_env=False)
FILT = OncologyFilter.from_config(CFG)


# ----------------------------------------------------------------------------- CPC / filter
@pytest.mark.parametrize(
    "codes,expected",
    [
        (["A61P35/00"], ["A61P35"]),
        (["A61P35/02", "C07K16/3015"], ["A61P35", "C07K16/30"]),
        (["C07K16/32"], ["C07K16/32"]),
        (["A61K47/6803"], ["A61K47/68"]),
        (["A61K47/60"], []),  # sibling of the conjugate group
        (["C07K16/28"], []),
        (["A61P3/00"], []),  # must not match A61P35 by naive prefix
    ],
)
def test_cpc_matches(codes, expected):
    assert cpc_matches(codes, CFG["ingest"]["cpc_prefixes"]) == expected


def test_filter_strong_cpc_is_oncology_even_without_keywords():
    f = FILT.flags(["A61P35/00"], "Novel compounds", "Compounds of formula I.")
    assert f["is_oncology"] and f["cpc_hit"] and not f["keyword_hit"]


def test_filter_tnf_conjugate_rejected():
    f = FILT.flags(["A61K47/6845", "A61P29/00"],
                   "Anti-tumor necrosis factor alpha antibody-drug conjugates",
                   "Conjugates binding tumor necrosis factor alpha for rheumatoid arthritis.")
    assert f["cpc_hit"] and f["keyword_hit"] and f["negative_hit"]
    assert not f["is_oncology"]


def test_filter_keyword_only_misclassified_oncology_kept():
    f = FILT.flags(["C07D401/14"], "KRAS G12C inhibitors", "Useful for treating non-small cell lung cancer.")
    assert f["is_oncology"] and not f["cpc_hit"]


def test_filter_tnf_with_real_oncology_keyword_kept():
    f = FILT.flags(["C07D401/14"], "TNF modulators", "Inhibitors of tumor necrosis factor for treating lymphoma.")
    assert f["is_oncology"]


def test_bigquery_where_clause_mentions_all_prefixes():
    sql = bigquery_where_clause(CFG["ingest"]["cpc_prefixes"], ["cancer", "tumor"])
    for p in CFG["ingest"]["cpc_prefixes"]:
        assert f"'{p}'" in sql
    assert "REGEXP_CONTAINS" in sql and "language = 'en'" in sql


# ----------------------------------------------------------------------------- claims
CLAIMS = """1. An antibody-drug conjugate comprising an anti-HER2 antibody and DXd.
2. The conjugate of claim 1, wherein the linker is GGFG.
3. A method of treating breast cancer comprising administering the conjugate of claim 1.
4. A pharmaceutical composition comprising the conjugate of any one of the preceding claims.
5. A method of treating gastric cancer, comprising administering an anti-HER2 conjugate."""


def test_split_and_independent_claims():
    parts = split_claims(CLAIMS)
    assert len(parts) == 5
    ind = independent_claims(CLAIMS)
    assert ind[0].startswith("An antibody-drug conjugate")
    assert any(c.startswith("A method of treating gastric") for c in ind)
    assert not any("of claim 1" in c for c in ind)
    assert len(ind) == 2


def test_split_claims_handles_empty():
    assert split_claims(None) == [] and independent_claims("") == []


# ----------------------------------------------------------------------------- flatten + families
def _row(pub, fam, cc, date, title="Anti-HER2 ADC for cancer", lang="en", claims=CLAIMS, cites=(), cpc=("A61P35/00",),
         assignee="ACME THERAPEUTICS INC", abstract="Treats breast cancer."):
    loc = lambda t: [{"text": t, "language": lang}] if t else []  # noqa: E731
    return {
        "publication_number": pub, "application_number": pub + "-app", "country_code": cc, "kind_code": "A1",
        "family_id": fam, "publication_date": date, "filing_date": 20190101, "priority_date": 20180315,
        "title_localized": loc(title), "abstract_localized": loc(abstract),
        "claims_localized": loc(claims) if lang == "en" else [], "description_localized": [],
        "assignee_harmonized": [{"name": assignee, "country_code": "US"}],
        "inventor_harmonized": [{"name": "DOE JANE", "country_code": "US"}],
        "cpc": [{"code": c, "inventive": i == 0, "first": i == 0} for i, c in enumerate(cpc)],
        "citation": [{"publication_number": c, "type": "", "category": "X", "filing_date": 0} for c in cites],
    }


@pytest.fixture()
def raw():
    return pd.DataFrame([
        _row("US-1-A1", "F1", "US", 20190915),
        _row("WO-1-A1", "F1", "WO", 20190910),
        _row("CN-1-A", "F1", "CN", 20200101, lang="zh"),
        _row("US-2-A1", "F2", "US", 20210101, cites=("US-1-A1", "CN-1-A", "XX-OUT")),
        _row("EP-2-A1", "F2", "EP", 20210301, cites=("WO-1-A1",)),
        _row("US-3-A1", "F3", "US", 20210101, title="TNF inhibitors", cpc=("A61P29/00",),
             abstract="Inhibitors of tumor necrosis factor for psoriasis."),  # not oncology
    ])


def test_flatten_and_families(raw):
    pubs = flatten_publications(raw, FILT)
    assert len(pubs) == 6
    assert pubs.loc[pubs.publication_number == "CN-1-A", "title"].isna().all()  # non-English text dropped
    fams = build_families(pubs, CFG["ingest"]["english_preference"])
    assert set(fams.family_id) == {"F1", "F2"}  # F3 filtered out
    f1 = fams.set_index("family_id").loc["F1"]
    assert f1.rep_publication_number == "WO-1-A1"  # WO preferred
    assert f1.n_publications == 3 and f1.n_jurisdictions == 3
    assert f1.priority_date == pd.Timestamp("2018-03-15")
    assert f1.n_claims == 5 and f1.n_independent_claims == 2
    assert f1.assignee_primary == "ACME THERAPEUTICS INC"


def test_family_citations_dedup_and_dates(raw):
    pubs = flatten_publications(raw, FILT)
    fams = build_families(pubs, CFG["ingest"]["english_preference"])
    e = build_family_citations(pubs, fams)
    assert len(e) == 1  # F2 -> F1 cited three times via different pubs; out-of-set dropped
    r = e.iloc[0]
    assert (r.citing_family_id, r.cited_family_id) == ("F2", "F1")
    assert r.citation_date == pd.Timestamp("2021-01-01")  # earliest carrying publication


# ----------------------------------------------------------------------------- config
def test_config_overrides_and_paths(monkeypatch):
    monkeypatch.setenv("ONCO__LABELS__WINDOW_YEARS", "10")
    c = load_config(overrides=["project.dataset=real"])
    assert c.labels.window_years == 10
    assert c.paths.labels().name == "labels_w10.parquet"
    assert c.paths.data.name == "real" and not c.is_synthetic
    c7 = load_config(["labels.window_years=7"], use_env=False)
    assert c7.paths.labels().name == "labels_w7.parquet"


# ----------------------------------------------------------------------------- synthetic world
@pytest.mark.slow
def test_synthetic_world_small(tmp_path):
    from oncopatent.ingest.synthetic import World

    cfg = load_config(overrides={"synthetic.n_families": 400, "paths.data_root": str(tmp_path)}, use_env=False)
    w = World(cfg)
    w.build()
    out = w.write(cfg.paths.ensure())
    assert out["n_families"] > 350 and out["n_trials"] > 0 and out["n_truth_links"] > 0
    pubs = pd.read_parquet(cfg.paths.raw_publications)
    # every publication visible as of the as_of date, synthetic numbers carry an S
    assert (pubs.publication_date <= int(cfg.as_of.strftime("%Y%m%d"))).all()
    assert pubs.publication_number.str.contains("S").all()
    truth = pd.read_parquet(cfg.paths.synthetic_dir / "truth_links.parquet")
    tf = pd.read_parquet(cfg.paths.synthetic_dir / "truth_families.parquet").set_index("family_id")
    # truth links never precede the family's priority date
    pr = tf.loc[truth.family_id, "priority_date"].to_numpy()
    assert (truth.record_date.to_numpy() > pr).all()


# ----------------------------------------------------------------------------- BigQuery SQL (cost control)
def test_bigquery_pass1_touches_only_light_columns():
    from oncopatent.ingest.bigquery import candidate_families_sql, family_publications_sql

    q1 = candidate_families_sql(CFG)
    assert q1.startswith("SELECT DISTINCT family_id")
    for heavy in ("claims_localized", "description_localized", "citation", "inventor_harmonized"):
        assert heavy not in q1  # BigQuery bills every referenced column over the whole table
    q2 = family_publications_sql(CFG, "proj.ds.families")
    assert "claims_localized" in q2 and "description_localized" not in q2 and "`proj.ds.families`" in q2
    q2_light = family_publications_sql(CFG, None, include_claims=False)
    assert "claims_localized" not in q2_light and "SELECT DISTINCT family_id" in q2_light  # pass 1 inlined


# ----------------------------------------------------------------------------- bounded-memory (bucketed) ingest
@pytest.mark.slow
def test_bucketed_ingest_matches_in_memory(tmp_path):
    from oncopatent.ingest.families import build_families, build_family_citations, flatten_publications
    from oncopatent.ingest.filters import OncologyFilter
    from oncopatent.ingest.streaming import ingest_bucketed
    from oncopatent.ingest.synthetic import World

    cfg = load_config(overrides={"synthetic.n_families": 400, "paths.data_root": str(tmp_path)}, use_env=False)
    w = World(cfg)
    w.build()
    w.write(cfg.paths.ensure())
    filt, pref = OncologyFilter.from_config(cfg), cfg["ingest"]["english_preference"]
    pubs = flatten_publications(pd.read_parquet(cfg.paths.raw_publications), filt)
    fam0 = build_families(pubs, pref)
    cit0 = build_family_citations(pubs, fam0)

    out = tmp_path / "pubs_bucketed.parquet"
    fam1, cit1, ev, n = ingest_bucketed(cfg.paths.raw_publications, tmp_path / "work", filt, pref, 300, out)
    assert n == len(pubs) and len(pd.read_parquet(out)) == len(pubs)
    assert ev.family_id.nunique() == len(ev) == pubs.family_id.nunique()
    key = ["family_id"]
    a = fam0.sort_values(key).reset_index(drop=True)
    b = fam1.sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_like=True)
    e0 = cit0.sort_values(["citing_family_id", "cited_family_id"]).reset_index(drop=True)
    e1 = cit1.sort_values(["citing_family_id", "cited_family_id"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(e0, e1)
    assert not (tmp_path / "work" / "buckets").exists()


def test_bucket_assignment_is_stable_and_covers_range():
    from oncopatent.ingest.streaming import bucket_of

    ids = [str(i) for i in range(5000)]
    b1, b2 = bucket_of(ids, 7), bucket_of(ids, 7)
    assert (b1 == b2).all() and set(b1) == set(range(7))


def test_write_batches_is_atomic(tmp_path):
    import pyarrow as pa

    from oncopatent.ingest.bigquery import write_batches

    out = tmp_path / "raw.parquet"

    def failing():
        yield pa.record_batch({"family_id": ["1", "2"]})
        raise ConnectionError("network dropped")

    with pytest.raises(ConnectionError):
        write_batches(failing(), out)
    assert not out.exists()  # a partial download never looks complete
    n = write_batches(iter([pa.record_batch({"family_id": ["1"]}), pa.record_batch({"family_id": ["2", "3"]})]), out)
    assert n == 3 and pd.read_parquet(out).family_id.tolist() == ["1", "2", "3"]


def test_existing_table_is_reused_without_query(monkeypatch):
    from oncopatent.ingest import bigquery as bq

    calls = []
    monkeypatch.setattr(bq, "table_exists", lambda cfg, t: True)
    monkeypatch.setattr(bq, "materialize", lambda cfg: calls.append("query") or "x")
    assert bq.materialize_or_reuse(CFG) == CFG.get("ingest.bigquery.destination_table") and not calls
    cfg = load_config(overrides={"ingest.bigquery.requery": True}, use_env=False)
    bq.materialize_or_reuse(cfg)
    assert calls == ["query"]


def test_families_skip_google_no_family_placeholder(raw):
    """family_id -1 is Google Patents' 'no family yet' placeholder; it must not become one giant family."""
    pubs = flatten_publications(raw, FILT)
    ghost = pubs[pubs.family_id == "F1"].copy()
    ghost["family_id"] = "-1"
    ghost["publication_number"] = ghost["publication_number"] + "-X"
    fams = build_families(pd.concat([pubs, ghost], ignore_index=True), CFG["ingest"]["english_preference"])
    assert set(fams.family_id) == {"F1", "F2"}
