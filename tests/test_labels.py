"""Tiered labels (spec section 5) on hand-built cases."""

from __future__ import annotations

import pandas as pd
import pytest

from oncopatent.config import load_config
from oncopatent.labels.stage import LABEL_COLUMNS, build_labels, compare_to_truth
from oncopatent.labels.stage import run as run_labels

AS_OF = pd.Timestamp("2026-11-08")


def _fams(rows):
    return pd.DataFrame(rows, columns=["family_id", "priority_date"]).assign(
        priority_date=lambda d: pd.to_datetime(d["priority_date"]))


def _link(fid, source, date, conf=0.9, interventional=True, rid=None):
    return {"family_id": fid, "source": source, "record_id": rid or f"{fid}-{source}-{date}",
            "record_date": pd.Timestamp(date), "confidence": conf,
            "is_interventional": bool(interventional and source == "ctgov")}


FAMS = _fams([
    ("boundary", "2010-01-01"),       # trial exactly on priority + 5y
    ("just_after", "2010-01-01"),     # trial one day after the window
    ("on_priority", "2010-01-01"),    # trial on the priority date itself
    ("sec_only", "2012-06-01"),
    ("observational", "2012-06-01"),  # observational study only
    ("obs_plus_sec", "2012-06-01"),
    ("trial_and_sec", "2011-03-15"),
    ("before_priority", "2011-03-15"),  # linked trial predates the patent
    ("low_conf", "2011-03-15"),       # trial link below min confidence
    ("nothing", "2005-05-05"),
    ("recent", "2023-02-01"),         # window not elapsed (even with a trial)
    ("trial_year6", "2008-01-01"),    # outside 5y, inside 7y
    ("prio_2018", "2018-01-01"),      # labelled at 5 and 7, excluded at 10
])
LINKS = pd.DataFrame([
    _link("boundary", "ctgov", "2015-01-01"),
    _link("just_after", "ctgov", "2015-01-02"),
    _link("on_priority", "ctgov", "2010-01-01"),
    _link("sec_only", "sec", "2013-02-01"),
    _link("observational", "ctgov", "2014-01-01", interventional=False),
    _link("obs_plus_sec", "ctgov", "2014-01-01", interventional=False),
    _link("obs_plus_sec", "sec", "2015-01-01"),
    _link("trial_and_sec", "ctgov", "2014-01-01"),
    _link("trial_and_sec", "sec", "2012-01-01"),
    _link("before_priority", "ctgov", "2010-01-01"),
    _link("low_conf", "ctgov", "2013-01-01", conf=0.3),
    _link("recent", "ctgov", "2024-01-01"),
    _link("trial_year6", "ctgov", "2014-01-01"),
    _link("prio_2018", "sec", "2019-01-01"),
])


def _tiers(window: int) -> dict:
    lab = build_labels(FAMS, LINKS, AS_OF, window, 0.5)
    return {r.family_id: (None if pd.isna(r.tier) else int(r.tier)) for r in lab.itertuples()}


def test_tiers_window5():
    t = _tiers(5)
    assert t["boundary"] == 2          # start date == priority + N is inside [p, p+N]
    assert t["just_after"] == 0
    assert t["on_priority"] == 2
    assert t["sec_only"] == 1
    assert t["observational"] == 0     # observational-only is not development evidence
    assert t["obs_plus_sec"] == 1
    assert t["trial_and_sec"] == 2
    assert t["before_priority"] == 0
    assert t["low_conf"] == 0
    assert t["nothing"] == 0
    assert t["recent"] is None         # excluded
    assert t["trial_year6"] == 0
    assert t["prio_2018"] == 1


def test_rerun_at_7_and_10():
    t7, t10 = _tiers(7), _tiers(10)
    assert t7["trial_year6"] == 2 and t10["trial_year6"] == 2
    assert t7["just_after"] == 2       # 2015-01-02 is inside a 7-year window
    assert t7["prio_2018"] == 1        # 2025-01-01 <= as_of
    assert t10["prio_2018"] is None    # 2028 > as_of -> excluded
    # a longer window can only move a family up a tier, never down
    t5 = _tiers(5)
    for fid, v in t5.items():
        if v is not None and t10[fid] is not None:
            assert t10[fid] >= v


def test_status_counts_and_dates():
    lab = build_labels(FAMS, LINKS, AS_OF, 5, 0.5).set_index("family_id")
    assert lab.loc["recent", "status"] == "excluded"
    assert lab.loc["boundary", "status"] == "labeled"
    assert lab.loc["boundary", "window_end"] == pd.Timestamp("2015-01-01")
    assert lab.loc["trial_and_sec", "first_trial_date"] == pd.Timestamp("2014-01-01")
    assert lab.loc["trial_and_sec", "first_sec_date"] == pd.Timestamp("2012-01-01")
    assert lab.loc["trial_and_sec", "n_linked_trials"] == 1
    assert lab.loc["trial_and_sec", "n_linked_filings"] == 1
    assert lab.loc["observational", "n_linked_trials"] == 0
    assert pd.isna(lab.loc["nothing", "first_trial_date"])
    assert lab.loc["nothing", "max_link_confidence"] == 0.0
    assert lab.loc["low_conf", "max_link_confidence"] == 0.0  # sub-threshold links are ignored entirely


def test_contract_columns_and_dtypes():
    lab = build_labels(FAMS, LINKS, AS_OF, 5, 0.5)
    assert list(lab.columns) == LABEL_COLUMNS
    assert str(lab["tier"].dtype) == "Int64"
    for c in ("priority_date", "window_end", "first_trial_date", "first_sec_date"):
        assert pd.api.types.is_datetime64_any_dtype(lab[c])
    assert lab["n_linked_trials"].dtype == "int64" and lab["n_linked_filings"].dtype == "int64"
    assert set(lab["status"]) <= {"labeled", "excluded"}
    assert lab.loc[lab["status"] == "excluded", "tier"].isna().all()
    assert lab.loc[lab["status"] == "labeled", "tier"].notna().all()


def test_leap_day_priority():
    f = _fams([("leap", "2012-02-29")])
    lk = pd.DataFrame([_link("leap", "ctgov", "2017-02-28")])
    lab = build_labels(f, lk, AS_OF, 5, 0.5)
    assert lab["window_end"].iloc[0] == pd.Timestamp("2017-02-28")
    assert lab["tier"].iloc[0] == 2


def test_compare_to_truth_confusion():
    link = build_labels(FAMS, LINKS, AS_OF, 5, 0.5)
    truth = link.copy()
    truth.loc[truth["family_id"] == "nothing", "tier"] = 2  # a link the engine missed
    c = compare_to_truth(link, truth)
    assert c["confusion"]["link0"]["truth2"] == 1
    assert c["pos_recall"] < 1.0 and c["pos_precision"] == 1.0


@pytest.mark.parametrize("window", [5, 7, 10])
def test_stage_reruns_cleanly(tmp_path, window):
    cfg = load_config(overrides={
        "project.dataset": "unit_labels", "paths.data_root": str(tmp_path / "data"),
        "paths.artifacts_root": str(tmp_path / "art"), "paths.reports_root": str(tmp_path / "rep"),
        "labels.window_years": window}, use_env=False)
    p = cfg.paths.ensure()
    FAMS.to_parquet(p.families)
    LINKS.to_parquet(p.links)
    out = run_labels(cfg)
    lab = pd.read_parquet(p.labels(window))
    assert p.labels(window).name == f"labels_w{window}.parquet"
    assert len(lab) == len(FAMS) and (lab["window_years"] == window).all()
    assert out["n_labeled"] + out["n_excluded"] == len(FAMS)
    rep = (tmp_path / "rep" / "unit_labels" / "04_labels.md").read_text(encoding="utf-8")
    assert "Class balance per window" in rep and "| 10 |" in rep
