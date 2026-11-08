"""Landscape: emergence math, lag handling, white-space scoring, labels, LLM labeler, Europe PMC client,
contract columns of a small end-to-end run."""

from __future__ import annotations

import datetime as dt
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from oncopatent.landscape import emergence as em
from oncopatent.landscape.europepmc import EuropePMCClient, build_query, target_terms
from oncopatent.landscape.labels import (
    LLMLabeler,
    cluster_profile,
    ctfidf_keywords,
    dedupe_labels,
    label_clusters,
    rules_label,
)
from oncopatent.landscape.mapping import relabel_by_size, top_k_neighbors
from oncopatent.landscape.whitespace import build_whitespace, score_whitespace

YEARS = list(range(2017, 2025))


# ----------------------------------------------------------------------------- emergence estimators
def _series(rate0: float, g: float, years=YEARS):
    return np.array([rate0 * np.exp(g * (y - years[0])) for y in years])


@pytest.mark.parametrize("method", ["poisson_slope", "window_ratio"])
def test_growth_sign_growing_flat_declining(method):
    fit = (lambda c: em.poisson_slope(c, YEARS)) if method == "poisson_slope" else \
        (lambda c: em.window_ratio(c, YEARS, 4))
    g_up, _ = fit(np.round(_series(10, 0.3)))
    g_flat, _ = fit(np.full(len(YEARS), 20.0))
    g_down, _ = fit(np.round(_series(40, -0.2)))
    assert g_up > 0.2 and abs(g_flat) < 1e-6 and g_down < -0.1
    assert g_up > g_flat > g_down


def test_poisson_slope_recovers_rate_and_se_shrinks_with_size():
    b, se = em.poisson_slope(_series(50, 0.25), YEARS)
    assert b == pytest.approx(0.25, abs=1e-6)
    b2, se2 = em.poisson_slope(_series(5, 0.25), YEARS)
    assert b2 == pytest.approx(0.25, abs=1e-6) and se2 > se


def test_poisson_slope_degenerate_series():
    b, se = em.poisson_slope(np.zeros(8), YEARS)
    assert b == 0.0 and np.isinf(se)
    b, se = em.poisson_slope(np.array([0, 0, 0, 0, 0, 0, 0, 5.0]), YEARS)
    assert np.isfinite(b) and b > 0


def test_eb_shrinkage_pulls_noisy_small_clusters_harder():
    est = np.array([0.5, 0.5, 0.0, -0.1, 0.05, 0.1])
    se = np.array([0.02, 0.5, 0.02, 0.02, 0.03, 0.03])
    post, tau2, m = em.eb_shrink(est, se, prior_mean=0.0)
    assert tau2 > 0
    assert post[0] > post[1]  # same estimate, the precise one keeps more of it
    assert abs(post[1]) < 0.5


def test_eb_no_heterogeneity_collapses_to_prior():
    post, tau2, _ = em.eb_shrink(np.array([0.01, -0.01, 0.0]), np.array([1.0, 1.0, 1.0]), prior_mean=0.0)
    assert tau2 == 0.0 and np.allclose(post, 0.0)


# ----------------------------------------------------------------------------- publication lag
def test_completeness_step_and_empirical():
    as_of = dt.date(2026, 11, 8)
    c = em.year_completeness([2023, 2024, 2025, 2026], as_of, None, lag_months=18)
    assert c[2023] == 1.0 and c[2024] == 1.0 and 0 < c[2025] < 0.5 and c[2026] == 0.0
    lags = np.full(200, 548.0)  # every family publishes exactly 18 months after priority
    c2 = em.year_completeness([2024, 2025], as_of, lags)
    assert c2[2024] == pytest.approx(1.0) and c2[2025] == pytest.approx(c[2025], abs=0.02)


def test_lag_days_uses_only_mature_families():
    fams = pd.DataFrame({
        "priority_date": pd.to_datetime(["2010-01-01", "2012-06-01", "2025-03-01"]),
        "earliest_publication_date": pd.to_datetime(["2011-07-01", "2013-12-01", "2026-09-01"]),
    })
    lags = em.lag_days(fams, dt.date(2026, 11, 8))
    assert len(lags) == 2


def _truncated_counts():
    """A truly flat cluster whose last two priority years are only partially published."""
    years = list(range(2015, 2027))
    true = {y: 40 for y in years}
    comp = {y: 1.0 for y in years}
    comp.update({2025: 0.3, 2026: 0.0})
    obs = {y: int(round(true[y] * comp[y])) for y in years}
    return years, obs, comp


def test_exclude_mode_drops_incomplete_years_and_avoids_fake_decline():
    years, obs, comp = _truncated_counts()
    counts = pd.DataFrame([obs], index=[0])
    field = pd.Series(obs)
    plan = em.plan_years(years, comp, 4, "exclude", 0.95)
    assert plan.last_year == 2024 and 2025 in plan.dropped_incomplete and 2026 in plan.dropped_incomplete
    t, info = em.emergence_table(counts, plan, field, 4)
    assert abs(t["growth_rate"].iloc[0]) < 1e-6
    # the naive reading through 2025 manufactures a decline
    assert em.naive_growth(counts, 2025, 4).iloc[0] < -0.05


def test_nowcast_mode_corrects_partial_year_with_exposure():
    years, obs, comp = _truncated_counts()
    counts = pd.DataFrame([obs], index=[0])
    plan = em.plan_years(years, comp, 4, "nowcast", 0.95, nowcast_min_completeness=0.25)
    assert plan.last_year == 2025 and plan.exposure[2025] == pytest.approx(0.3)
    t, _ = em.emergence_table(counts, plan, pd.Series(obs), 4)
    assert abs(t["growth_rate"].iloc[0]) < 0.02


def test_plan_never_uses_years_beyond_observed_data():
    comp = {y: 1.0 for y in range(2010, 2027)}
    plan = em.plan_years(range(2010, 2023), comp, 3)
    assert plan.last_year == 2022 and plan.years == list(range(2017, 2023))


def test_emergence_table_ranks_growing_over_flat_over_declining():
    yrs = list(range(2015, 2025))
    rows = {"grow": _series(10, 0.35, yrs), "flat": np.full(10, 30.0), "decline": _series(60, -0.25, yrs)}
    counts = pd.DataFrame({k: np.round(v) for k, v in rows.items()}, index=yrs).T
    field = counts.sum(axis=0)
    plan = em.plan_years(yrs, {y: 1.0 for y in yrs}, 4)
    t, _ = em.emergence_table(counts, plan, field, 4)
    t = t.set_index("cluster_id")
    assert t.loc["grow", "emergence_rank"] == 1 and t.loc["decline", "emergence_rank"] == 3
    assert t.loc["grow", "emergence_score"] > 0 > t.loc["decline", "emergence_score"]


# ----------------------------------------------------------------------------- white space
def test_whitespace_scores_literature_boom_with_thin_patents_highest():
    pat = pd.DataFrame({"recent": [20, 200, 50, 0], "prev": [18, 60, 45, 0]}, index=["BOOM", "PATHOT", "STEADY", "NOPAT"])
    pubs = pd.DataFrame({"recent": [6000, 2500, 2400, 900], "prev": [1500, 2000, 2000, 800]},
                        index=["BOOM", "PATHOT", "STEADY", "NOPAT"])
    out = score_whitespace(pat, pubs, n=5, density_weight=0.0)
    assert out.index[0] == "BOOM"
    assert out.loc["PATHOT", "whitespace_score"] < out.loc["STEADY", "whitespace_score"]
    # density term: bounded, so a target with no patents and flat literature cannot win on absence alone
    out2 = score_whitespace(pat, pubs, n=5, density_weight=0.25)
    assert out2["thinness"].abs().max() <= 2.0
    assert out2.loc["NOPAT", "thinness"] == 2.0


def test_whitespace_tiny_counts_do_not_dominate():
    pat = pd.DataFrame({"recent": [30, 1, 40, 35, 50], "prev": [30, 0, 38, 30, 52]}, index=list("ABCDE"))
    pubs = pd.DataFrame({"recent": [9000, 3, 2000, 2100, 1900], "prev": [3000, 1, 1900, 2000, 2000]}, index=list("ABCDE"))
    out = score_whitespace(pat, pubs, n=5, density_weight=0.0)
    assert out.index[0] == "A"  # 3x literature growth on large counts beats 1 -> 3 papers


def test_build_whitespace_contract_and_windows():
    topics = pd.DataFrame({"family_id": [f"F{i}" for i in range(6)],
                           "targets": [["T1"], ["T1"], ["T2"], ["T2", "T1"], [], ["T2"]],
                           "modality": ["adc", "mab", "adc", "adc", "other", "adc"]})
    py = pd.Series([2016, 2022, 2016, 2023, 2023, 2026])  # 2026 beyond last_year must be ignored
    lit = pd.DataFrame([(t, y, 100 + (y - 2015) * (50 if t == "T1" else 1)) for t in ("T1", "T2", "T3")
                        for y in range(2015, 2027)], columns=["target", "year", "n_publications"])
    ws, info = build_whitespace(topics, py, lit, last_year=2024, n=5, source="synthetic", by_modality=True)
    for c in ["topic", "modality", "n_patents_recent", "n_patents_prev", "n_pubs_recent", "n_pubs_prev",
              "patent_growth", "pub_growth", "whitespace_score", "source"]:
        assert c in ws.columns
    t = ws[ws["modality"].isna()].set_index("topic")
    assert set(t.index) == {"T1", "T2", "T3"}  # T3: literature only
    assert t.loc["T1", "n_patents_recent"] == 2 and t.loc["T2", "n_patents_prev"] == 1
    assert t.loc["T2", "n_patents_recent"] == 1  # the 2026 family is outside the window
    assert info["recent_window"] == [2020, 2024]
    assert (ws["source"] == "synthetic").all()


# ----------------------------------------------------------------------------- labels
def _toy_cluster():
    return pd.DataFrame({
        "targets": [["TACSTD2"]] * 8 + [["NECTIN4"]] * 2,
        "modality": ["adc"] * 9 + ["mab"],
        "payload": ["DXd"] * 5 + ["SN-38"] * 2 + [None] * 3,
        "assignee_primary": ["Daiichi"] * 6 + ["Gilead"] * 4,
    })


def test_rules_label_target_modality_payload():
    lab = rules_label(cluster_profile(_toy_cluster()), ["glycan", "site-specific"])
    assert lab == "TROP2 · ADC (topoisomerase payloads)"


def test_rules_label_keywords_and_mixed():
    df = pd.DataFrame({"targets": [["KRAS"]] * 6 + [[]] * 2, "modality": ["small_molecule"] * 8,
                       "payload": [None] * 8, "assignee_primary": ["A"] * 8})
    assert rules_label(cluster_profile(df), ["covalent", "g12c"]) == "KRAS · small molecule (covalent, g12c)"
    mixed = pd.DataFrame({"targets": [[f"T{i}"] for i in range(10)], "modality": ["other"] * 10,
                          "payload": [None] * 10, "assignee_primary": ["A"] * 10})
    assert rules_label(cluster_profile(mixed)).startswith("Other modalities")


def test_ctfidf_finds_distinctive_terms_and_excludes_aliases():
    docs = {0: ["Covalent KRAS inhibitors spirocyclic", "Spirocyclic covalent compounds as KRAS inhibitors"],
            1: ["Anti-TROP2 antibody drug conjugates glycan remodeling", "Glycan remodeled TROP2 conjugates"]}
    kw = ctfidf_keywords(docs, exclude={"kras", "trop2"})
    assert "spirocyclic" in kw[0] and "covalent" in kw[0]
    assert any("glycan" in k for k in kw[1])
    assert not any("kras" in k or "trop2" in k for k in kw[0] + kw[1])


def test_dedupe_labels_unique():
    out = dedupe_labels({0: "X · ADC", 1: "X · ADC", 2: "Y"}, {0: ["alpha"], 1: ["beta"]})
    assert len(set(out.values())) == 3 and out[2] == "Y"
    out2 = dedupe_labels({0: "X", 1: "X"}, {})
    assert out2 == {0: "X", 1: "X #2"}


# ----------------------------------------------------------------------------- LLM labeler (fake client)
class _FakeMessages:
    def __init__(self, text, stop_reason="end_turn"):
        self.text, self.stop_reason, self.calls = text, stop_reason, []

    def create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(stop_reason=self.stop_reason, content=[SimpleNamespace(type="text", text=self.text)])


def _fake_client(text, stop_reason="end_turn"):
    return SimpleNamespace(messages=_FakeMessages(text, stop_reason))


def _ft():
    n = 12
    return pd.DataFrame({
        "family_id": [f"F{i}" for i in range(n)],
        "title": ["Anti-TROP2 ADC with exatecan"] * 6 + ["KRAS G12C covalent inhibitors"] * 6,
        "abstract": ["An antibody-drug conjugate."] * 6 + ["Compounds of formula I."] * 6,
        "assignee_primary": ["A"] * n,
        "targets": [["TACSTD2"]] * 6 + [["KRAS"]] * 6,
        "modality": ["adc"] * 6 + ["small_molecule"] * 6,
        "payload": ["exatecan"] * 6 + [None] * 6,
    })


def test_llm_labeler_calls_api_once_then_caches(tmp_path):
    client = _fake_client(json.dumps({"label": "TROP2 · ADC (exatecan)", "description": "TROP2 ADCs."}))
    llm = LLMLabeler("claude-haiku-5-5", tmp_path, client=client)
    labels = np.array([0] * 6 + [1] * 6)
    reps = {0: ["F0", "F1"], 1: ["F6"]}
    out, info = label_clusters(_ft(), labels, reps, "llm", llm)
    assert (out["label_source"] == "llm:claude-haiku-5-5").all()
    assert info["n_llm"] == 2 and len(client.messages.calls) == 2
    kw = client.messages.calls[0]
    assert kw["model"] == "claude-haiku-5-5" and "temperature" not in kw
    assert kw["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert kw["output_config"]["format"]["type"] == "json_schema"
    assert "Anti-TROP2 ADC with exatecan" in kw["messages"][0]["content"]
    # second run: all answers from disk
    client2 = _fake_client("{}")
    out2, _ = label_clusters(_ft(), labels, reps, "llm", LLMLabeler("claude-haiku-5-5", tmp_path, client=client2))
    assert client2.messages.calls == [] and len(set(out2["label"])) == 2
    assert len(list(tmp_path.glob("*__cluster-label-v1.json"))) == 2


def test_llm_labeler_falls_back_to_rules_on_refusal_invalid_or_error(tmp_path):
    labels = np.array([0] * 6 + [1] * 6)
    reps = {0: ["F0"], 1: ["F6"]}
    for client in (_fake_client("not json at all"), _fake_client("{}", stop_reason="refusal")):
        out, info = label_clusters(_ft(), labels, reps, "llm", LLMLabeler("m", tmp_path / "x", client=client))
        assert (out["label_source"] == "rules").all()
        assert (out["label"] == out["rules_label"]).all()

    class Boom:
        class messages:  # noqa: N801
            @staticmethod
            def create(**kw):
                raise RuntimeError("no credentials")

    llm = LLMLabeler("m", tmp_path / "y", client=Boom)
    out, info = label_clusters(_ft(), labels, reps, "llm", llm)
    assert (out["label_source"] == "rules").all() and info["llm_disabled_reason"]


# ----------------------------------------------------------------------------- Europe PMC client (mocked HTTP)
class _Resp:
    def __init__(self, status, payload):
        self.status_code, self._p = status, payload

    def json(self):
        return self._p


class _Session:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def get(self, url, params=None, timeout=None, headers=None):
        self.calls.append(params)
        return self.responses.pop(0)


def test_europepmc_query_uses_aliases_and_skips_ambiguous():
    q = build_query("TACSTD2", 2021)
    assert 'TITLE_ABS:"TROP2"' in q and 'TITLE_ABS:"TACSTD2"' in q and "PUB_YEAR:2021" in q
    assert "TITLE_ABS:cancer" in q
    assert "MET" not in target_terms("MET") and target_terms("MET")  # English word dropped, protein names kept
    assert "neu" not in [t.lower() for t in target_terms("ERBB2")]


def test_europepmc_client_counts_caches_and_retries(tmp_path, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    sess = _Session([_Resp(503, {}), _Resp(200, {"hitCount": 42}), _Resp(200, {"hitCount": 7})])
    c = EuropePMCClient(tmp_path, session=sess, min_interval_s=0, max_retries=2)
    df = c.counts(["TACSTD2"], [2020, 2021], as_of=dt.date(2026, 11, 8))
    assert df["n_publications"].tolist() == [42, 7]
    assert len(sess.calls) == 3 and sess.calls[0]["pageSize"] == 1 and sess.calls[0]["format"] == "json"
    # resumable: a fresh client answers from the on-disk cache without HTTP
    c2 = EuropePMCClient(tmp_path, session=_Session([]), min_interval_s=0)
    df2 = c2.counts(["TACSTD2"], [2020, 2021])
    assert df2["n_publications"].tolist() == [42, 7] and c2.n_requests == 0 and c2.n_cache_hits == 2


def test_europepmc_client_gives_up_after_retries(tmp_path, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    c = EuropePMCClient(tmp_path, session=_Session([_Resp(500, {})] * 3), min_interval_s=0, max_retries=2)
    with pytest.raises(RuntimeError):
        c.hit_count("x")


@pytest.mark.network
def test_europepmc_live(tmp_path):
    c = EuropePMCClient(tmp_path, min_interval_s=0.3)
    n = c.hit_count(build_query("TACSTD2", 2022))
    assert n > 10


# ----------------------------------------------------------------------------- mapping helpers
def test_neighbors_exclude_self_and_sorted():
    rng = np.random.default_rng(0)
    V = rng.normal(size=(30, 8)).astype(np.float32)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    ids = [f"F{i}" for i in range(30)]
    nb = top_k_neighbors(V, ids, k=5, chunk=7)
    assert list(nb.columns) == ["family_id", "neighbor_family_id", "rank", "similarity"]
    assert len(nb) == 150 and (nb["family_id"] != nb["neighbor_family_id"]).all()
    for _, g in nb.groupby("family_id"):
        assert g["similarity"].is_monotonic_decreasing and g["rank"].tolist() == [1, 2, 3, 4, 5]
    i = 3
    sims = V @ V[i]
    sims[i] = -9
    assert nb[nb.family_id == "F3"]["neighbor_family_id"].iloc[0] == ids[int(np.argmax(sims))]


def test_relabel_by_size():
    assert relabel_by_size(np.array([5, 5, 2, -1, 2, 2, 7])).tolist() == [1, 1, 0, -1, 0, 0, 2]
