"""Live API checks for the link sources (deselect with -m 'not network')."""

from __future__ import annotations

import pytest

from oncopatent.link.sources import CTGovSource, EdgarFTSSource, sec_frame, trials_frame

pytestmark = pytest.mark.network


def test_ctgov_search_paging_and_cache(tmp_path):
    src = CTGovSource(tmp_path / "ctgov", page_size=20)
    studies = src.search(intr="DS-8201", max_pages=2, sort="StartDate:asc")
    assert len(studies) > 20  # second page fetched through pageToken
    df = trials_frame(studies)
    assert "NCT02564900" in set(df["nct_id"])
    n = src.http.n_requests
    again = CTGovSource(tmp_path / "ctgov", page_size=20, offline=True).search(intr="DS-8201", max_pages=2, sort="StartDate:asc")
    assert len(again) == len(studies) and src.http.n_requests == n  # replayed from the on-disk cache


def test_ctgov_get_study(tmp_path):
    s = CTGovSource(tmp_path / "ctgov").get("NCT02564900")
    assert s["protocolSection"]["identificationModule"]["nctId"] == "NCT02564900"


def test_edgar_fts_search(tmp_path):
    src = EdgarFTSSource(tmp_path / "sec", user_agent="OncoPatentSignal research admin@example.org")
    hits = src.search('"DS-8201"', forms="10-K", startdt="2015-01-01", enddt="2019-12-31")
    assert hits
    df = sec_frame([(h, '"DS-8201"') for h in hits])
    assert (df["drug_codes"].apply(lambda c: "DS8201" in c)).all()
