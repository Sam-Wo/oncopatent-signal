"""Development model: as-of-t* feature leakage tests, temporal split, embedding-tag safety, contracts."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from oncopatent.config import load_config
from oncopatent.devmodel.features import (
    assignee_key,
    choose_embedding_tag,
    compute_features,
    feature_columns,
    leaky_features,
    read_publications_light,
    t_star,
)
from oncopatent.devmodel.train import temporal_split, time_val_split

AS_OF = pd.Timestamp("2026-11-08")
H = 36
COUNTRIES = ["US", "WO", "EP", "CN", "JP", "KR", "CA", "AU"]
TARGETS = ["ERBB2", "EGFR", "CD19", "KRAS", "TACSTD2", "PDCD1"]
MODS = ["adc", "mab", "small_molecule", "car_t"]
CTYPES = ["composition_of_matter", "method_of_use", "formulation"]
ASSIGNEES = [f"ACME {i} THERAPEUTICS INC" for i in range(12)] + ["UNIVERSITY OF NOWHERE", "CANCER INSTITUTE X"]


def _d(base: pd.Timestamp, years: float) -> pd.Timestamp:
    return base + pd.Timedelta(days=int(round(years * 365.25)))


def make_world(n: int = 400, seed: int = 0) -> dict[str, pd.DataFrame]:
    """Small random world in the processed-data contract shapes, with plenty of post-t* activity."""
    rng = np.random.default_rng(seed)
    fams, pubs, ex, cites, links = [], [], [], [], []
    prio = sorted(pd.Timestamp("2000-01-01") + pd.Timedelta(days=int(x)) for x in rng.integers(0, 24 * 365, n))
    for i, p in enumerate(prio):
        fid = f"F{i:05d}"
        q = rng.normal()
        a = ASSIGNEES[int(rng.integers(len(ASSIGNEES)))]
        co = [ASSIGNEES[-1]] if rng.random() < 0.1 else []
        ccs = list(rng.choice(COUNTRIES, size=int(rng.integers(1, 5)), replace=False))
        claims = "1. An antibody comprising " + " ".join(["word"] * int(rng.integers(10, 60))) + \
                 ".\n2. The antibody of claim 1, which is humanized.\n3. A method of treating cancer comprising administering."
        rows = []
        delay = rng.uniform(3.5, 6.0) if rng.random() < 0.12 else 0.0  # some families publish only after t*
        for cc in ccs:
            rows.append((cc, _d(p, delay + rng.uniform(1.2, 2.8)), "A1"))
        rows.append((ccs[0], _d(p, rng.uniform(3.5, 7.0)), "B2"))  # late grant (post-t*)
        rows.append(("ZZ", _d(p, rng.uniform(4.0, 9.0)), "A"))     # late national phase in a new country
        pnums = []
        for k, (cc, dte, kind) in enumerate(rows):
            if dte > AS_OF:
                continue
            pn = f"{cc}-{dte.year}X{i:05d}{k}-{kind}"
            pnums.append(pn)
            pubs.append({"publication_number": pn, "family_id": fid, "country_code": cc, "publication_date": dte,
                         "claims": claims if kind != "A" else claims + "\n4. A kit.", "assignees": [a, *co],
                         "cited_publications": [f"US-1999X{int(rng.integers(1e6))}-A1" for _ in range(int(rng.integers(0, 4)))]})
        fams.append({"family_id": fid, "priority_date": p, "rep_publication_number": pnums[0] if pnums else None,
                     "n_jurisdictions": len({r[0] for r in rows}), "assignee_primary": a})
        ex.append({"family_id": fid, "targets": [TARGETS[int(rng.integers(len(TARGETS)))]],
                   "modality": MODS[int(rng.integers(len(MODS)))], "claim_type": CTYPES[int(rng.integers(len(CTYPES)))]})
        # citations to earlier families, made at various times (many after the cited family's t*)
        for j in rng.choice(i, size=min(i, int(rng.integers(0, 4))), replace=False) if i else []:
            cdate = _d(p, rng.uniform(1.2, 6.0))
            if cdate <= AS_OF:
                cites.append({"citing_family_id": fid, "cited_family_id": f"F{int(j):05d}", "citation_date": cdate,
                              "category": "X"})
        if rng.random() < 1 / (1 + np.exp(-(-1.5 + q))):
            t = _d(p, rng.uniform(0.5, 7.0))
            if t <= AS_OF:
                links.append({"family_id": fid, "source": "ctgov", "record_id": f"NCT{i}", "record_date": t,
                              "confidence": 0.9, "is_interventional": True})
            s = _d(p, rng.uniform(0.5, 4.0))
            if s <= AS_OF:
                links.append({"family_id": fid, "source": "sec", "record_id": f"SEC{i}", "record_date": s,
                              "confidence": 0.8, "is_interventional": False})
    families = pd.DataFrame(fams)
    families["priority_year"] = families["priority_date"].dt.year
    return {"families": families, "publications": pd.DataFrame(pubs),
            "citations": pd.DataFrame(cites).drop_duplicates(["citing_family_id", "cited_family_id"]),
            "extractions": pd.DataFrame(ex), "links": pd.DataFrame(links)}


def _emb(world, seed=1, dim=16):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(len(world["families"]), dim)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return world["families"]["family_id"].reset_index(drop=True), v


def _features(w, emb=None):
    return compute_features(w["families"], w["publications"], w["citations"], w["extractions"], w["links"], H,
                            0.5, emb).set_index("family_id")


@pytest.fixture(scope="module")
def world():
    return make_world()


# ----------------------------------------------------------------------------- leakage tests
def test_features_ignore_everything_after_cutoff(world):
    """Truncate/perturb the world after a cutoff C: features of families with t* <= C must not change."""
    C = pd.Timestamp("2016-06-30")
    emb = _emb(world)
    base = _features(world, emb)
    rng = np.random.default_rng(7)
    w = {k: v.copy() for k, v in world.items()}
    fam_ts = t_star(w["families"]["priority_date"], H)
    # 1) drop every publication after C and add fake ones after C (new countries, longer claims, citations)
    p = w["publications"]
    p = p[p["publication_date"] <= C]
    fake = p.sample(200, random_state=0, replace=True).assign(
        publication_date=lambda d: C + pd.to_timedelta(rng.integers(1, 3000, len(d)), unit="D"),
        country_code="QQ", claims="1. A totally different claim.",
        assignees=[["SOMEONE ELSE"]] * 200, cited_publications=[["X-1-A"] * 9] * 200)
    fake["publication_number"] = [f"FAKE-{i}" for i in range(len(fake))]
    w["publications"] = pd.concat([p, fake], ignore_index=True)
    # 2) citations: drop after C, add random ones after C
    c = w["citations"]
    c = c[c["citation_date"] <= C]
    ids = w["families"]["family_id"].to_numpy()
    extra = pd.DataFrame({"citing_family_id": rng.choice(ids, 500), "cited_family_id": rng.choice(ids, 500),
                          "citation_date": C + pd.to_timedelta(rng.integers(1, 3000, 500), unit="D"), "category": "X"})
    w["citations"] = pd.concat([c, extra], ignore_index=True)
    # 3) links: drop after C, add a trial after C for every family
    lk = w["links"]
    lk = lk[lk["record_date"] <= C]
    extra = pd.DataFrame({"family_id": ids, "source": "ctgov", "record_id": [f"LATE{i}" for i in range(len(ids))],
                          "record_date": C + pd.Timedelta(days=10), "confidence": 1.0, "is_interventional": True})
    w["links"] = pd.concat([lk, extra], ignore_index=True)
    # 4) "as of today" family columns scrambled
    w["families"] = w["families"].assign(n_jurisdictions=rng.integers(1, 9, len(ids)))
    # 5) embeddings of families that were not yet published by C are replaced
    first_pub = world["publications"].groupby("family_id")["publication_date"].min()
    late = (w["families"]["family_id"].map(first_pub) > C).to_numpy()
    v = emb[1].copy()
    v[late] = np.roll(v[late], 1, axis=1)
    pert = _features(w, (emb[0], v))
    keep = (fam_ts <= C).to_numpy()
    assert keep.sum() > 100 and (keep & late).sum() > 0
    fids = w["families"]["family_id"][keep]
    non_emb = [c for c in base.columns if not c.startswith("emb_")]
    pd.testing.assert_frame_equal(base.loc[fids, non_emb], pert.loc[fids, non_emb], check_exact=False, rtol=1e-6)
    # a family's own vector is legitimately its own content; families unpublished by C had theirs replaced,
    # so compare embedding novelty only for the others (they must not see any unpublished family)
    fids_e = w["families"]["family_id"][keep & ~late]
    pd.testing.assert_frame_equal(base.loc[fids_e], pert.loc[fids_e], check_exact=False, rtol=1e-6)
    # sanity: the perturbation really did change families whose t* is after C
    assert not base.loc[w["families"]["family_id"][~keep]].equals(pert.loc[w["families"]["family_id"][~keep]])


def test_removing_later_families_changes_nothing_earlier(world):
    C = pd.Timestamp("2014-12-31")
    base = _features(world, _emb(world))
    keep_f = world["families"]["priority_date"] <= C
    w = {k: v.copy() for k, v in world.items()}
    w["families"] = world["families"][keep_f]
    ids = set(w["families"]["family_id"])
    w["publications"] = w["publications"][w["publications"]["family_id"].isin(ids)]
    w["citations"] = w["citations"][w["citations"]["citing_family_id"].isin(ids) & w["citations"]["cited_family_id"].isin(ids)]
    e_ids, vec = _emb(world)
    pert = _features(w, (e_ids[keep_f.to_numpy()].reset_index(drop=True), vec[keep_f.to_numpy()]))
    fids = world["families"]["family_id"][(t_star(world["families"]["priority_date"], H) <= C).to_numpy()]
    pd.testing.assert_frame_equal(base.loc[fids], pert.loc[fids], check_exact=False, rtol=1e-6)


def test_publication_before_tstar_is_seen_and_after_is_not(world):
    """The test above is only meaningful if the features react to pre-t* changes."""
    fam = world["families"].iloc[50]
    ts = t_star(pd.Series([fam["priority_date"]]), H).iloc[0]
    base = _features(world).loc[fam["family_id"]]
    row = world["publications"][world["publications"]["family_id"] == fam["family_id"]].iloc[0].copy()
    for when, should_change in ((ts - pd.Timedelta(days=1), True), (ts + pd.Timedelta(days=1), False)):
        r = row.copy()
        r["publication_number"], r["country_code"], r["publication_date"] = "NEW-1", "XX", when
        w = dict(world, publications=pd.concat([world["publications"], r.to_frame().T], ignore_index=True))
        w["publications"]["publication_date"] = pd.to_datetime(w["publications"]["publication_date"])
        f = _features(w).loc[fam["family_id"]]
        changed = f["n_jurisdictions_t"] != base["n_jurisdictions_t"]
        assert changed == should_change


def test_prior_counts_match_bruteforce(world):
    """Oracle: prior-family counts only include earlier families already published by t*."""
    f = _features(world)
    fam = world["families"].set_index("family_id")
    first_pub = world["publications"].groupby("family_id")["publication_date"].min()
    tgt = world["extractions"].set_index("family_id")["targets"].map(lambda v: v[0])
    ts = t_star(fam["priority_date"], H)
    # assignee as of each family's own t*: first assignee on its earliest publication published by t*
    pubs = world["publications"].sort_values("publication_date")
    pubs = pubs[pubs["publication_date"].to_numpy() <= pubs["family_id"].map(ts).to_numpy()]
    key = pubs.groupby("family_id")["assignees"].first().map(lambda a: assignee_key(a[0])).reindex(fam.index)
    n_hidden = 0
    for fid in fam.index[::7]:
        p, t = fam.at[fid, "priority_date"], ts[fid]
        earlier = fam.index[(fam["priority_date"] < p).to_numpy()]
        vis = [j for j in earlier if j in first_pub.index and first_pub[j] <= t]
        n_hidden += len(earlier) - len(vis)
        assert f.at[fid, "target_prior_families"] == sum(tgt[j] == tgt[fid] for j in vis)
        if isinstance(key[fid], str):
            assert f.at[fid, "assignee_prior_families"] == sum(key[j] == key[fid] for j in vis)
    assert n_hidden > 0  # the world contains earlier-but-unpublished families, so the rule is exercised


def test_own_links_never_used(world):
    """A family's own trials/filings are the outcome, never a feature (at any date)."""
    base = _features(world)
    fid = world["families"]["family_id"].iloc[300]
    pr = world["families"]["priority_date"].iloc[300]
    extra = pd.DataFrame([{"family_id": fid, "source": "ctgov", "record_id": "OWN", "record_date": _d(pr, 0.5),
                           "confidence": 1.0, "is_interventional": True}])
    w = dict(world, links=pd.concat([world["links"], extra], ignore_index=True))
    pd.testing.assert_series_equal(base.loc[fid], _features(w).loc[fid])


def test_track_record_counts_only_pre_tstar_trials(world):
    """Moving a prior family's trial from before to after the later family's t* changes its track record."""
    f = world["families"]
    key = f["assignee_primary"].map(assignee_key)
    a = key.iloc[200]
    same = f[(key == a)]
    later = same.iloc[-1]
    earlier = same.iloc[0]
    ts = t_star(pd.Series([later["priority_date"]]), H).iloc[0]
    lk = world["links"][world["links"]["family_id"] != earlier["family_id"]]
    def feat(date):
        extra = pd.DataFrame([{"family_id": earlier["family_id"], "source": "ctgov", "record_id": "T",
                               "record_date": date, "confidence": 1.0, "is_interventional": True}])
        w = dict(world, links=pd.concat([lk, extra], ignore_index=True))
        return _features(w).loc[later["family_id"], "assignee_prior_trial_families"]
    before = feat(max(earlier["priority_date"], ts - pd.Timedelta(days=30)))
    after = feat(ts + pd.Timedelta(days=30))
    assert before == after + 1


def test_no_today_columns_in_features(world):
    feats = _features(world)
    cols = set(feature_columns(feats.reset_index()))
    assert not any(c.startswith("leak_") for c in cols)
    assert not {"n_jurisdictions", "n_publications", "n_backward_citations", "priority_year"} & cols
    lf = leaky_features(world["families"], world["citations"])
    assert {"leak_n_jurisdictions_today", "leak_fwd_citations_total"} <= set(lf.columns)


def test_embedding_similarity_only_to_earlier_visible_families(world):
    ids, v = _emb(world)
    # make the latest family identical to the first: only the later one may see the earlier
    v = v.copy()
    v[-1] = v[0]
    f = _features(world, (ids, v))
    assert f.loc[ids.iloc[-1], "emb_max_sim_prior"] == pytest.approx(1.0, abs=1e-5)
    assert f.loc[ids.iloc[0], "emb_max_sim_prior"] != pytest.approx(1.0, abs=1e-3)


def test_embedding_features_match_bruteforce(world):
    ids, v = _emb(world)
    f = _features(world, (ids, v))
    fam = world["families"].set_index("family_id")
    pubs = world["publications"]
    prio = pd.to_datetime(fam["priority_date"])
    ts = t_star(prio, H)
    fpub = pubs.groupby("family_id")["publication_date"].min()
    vv = v / np.linalg.norm(v, axis=1, keepdims=True)
    pos = {fid: i for i, fid in enumerate(ids)}
    for fid in list(ids.iloc[::37]):
        vis = [j for j in ids if prio[j] < prio[fid] and j in fpub.index and fpub[j] <= ts[fid]]
        if not vis:
            assert np.isnan(f.loc[fid, "emb_max_sim_prior"])
            continue
        sims = np.array([vv[pos[fid]] @ vv[pos[j]] for j in vis])
        assert f.loc[fid, "emb_max_sim_prior"] == pytest.approx(sims.max(), abs=1e-5)
        assert f.loc[fid, "emb_mean_sim_prior"] == pytest.approx(sims.mean(), abs=1e-5)
        assert f.loc[fid, "emb_top10_sim_prior"] == pytest.approx(np.sort(sims)[::-1][:10].mean(), abs=1e-5)


def test_streamed_claims_match_in_memory(world, tmp_path):
    path = tmp_path / "pubs.parquet"
    world["publications"].to_parquet(path, row_group_size=97)   # many row groups
    light = read_publications_light(path, list(world["publications"].columns))
    assert "claims" not in light.columns and light["has_claims"].dtype == bool
    a = _features(world)
    b = compute_features(world["families"], light, world["citations"], world["extractions"], world["links"], H,
                         0.5, None, claims_path=path).set_index("family_id")
    pd.testing.assert_frame_equal(a.sort_index(), b.sort_index()[a.columns], check_exact=False)


# ----------------------------------------------------------------------------- split tests
def test_temporal_split_no_overlap(world):
    feats = _features(world).reset_index()
    years = feats["priority_year"]
    labeled = pd.Series(np.random.default_rng(0).random(len(feats)) < 0.8)
    tr, te = temporal_split(years, labeled, 2018)
    assert not (tr & te).any()
    assert years[tr].max() < 2018 <= years[te].min()
    assert not set(feats["family_id"][tr]) & set(feats["family_id"][te])
    assert labeled[tr | te].all()
    fit, val = time_val_split(years[tr].to_numpy(), 2)
    assert years[tr].to_numpy()[fit].max() < years[tr].to_numpy()[val].min()
    tr2, te2 = temporal_split(years, labeled, 2018, train_before_year=2016)
    assert years[tr2].max() < 2016 and te2.sum() == te.sum()


# ----------------------------------------------------------------------------- embedding tag selection
def _write_tag(paths, tag, n=3, cutoff=None):
    d = paths.embedding_dir(tag)
    d.mkdir(parents=True, exist_ok=True)
    np.save(paths.embedding_vectors(tag), np.eye(n, 4, dtype=np.float32))
    pd.DataFrame({"family_id": [f"F{i}" for i in range(n)]}).to_parquet(paths.embedding_ids(tag))
    if cutoff:
        (d / "meta.json").write_text(json.dumps({"citation_cutoff": cutoff}), encoding="utf-8")


def test_embedding_tag_never_plain_finetuned(tmp_path):
    cfg = load_config(overrides={"project.dataset": "unit_emb", "paths.artifacts_root": str(tmp_path),
                                 "devmodel.test_from_year": 2018}, use_env=False)
    p = cfg.paths
    assert choose_embedding_tag(cfg, p)[0] is None
    _write_tag(p, "finetuned")
    assert choose_embedding_tag(cfg, p)[0] is None          # plain finetuned is leaky: never chosen
    _write_tag(p, "base")
    assert choose_embedding_tag(cfg, p)[0] == "base"
    _write_tag(p, "finetuned_pre2020", cutoff=2020)          # cutoff after test_from_year: unsafe
    assert choose_embedding_tag(cfg, p)[0] == "base"
    _write_tag(p, "finetuned_pre2014", cutoff=2014)
    _write_tag(p, "finetuned_pre2016", cutoff=2016)
    assert choose_embedding_tag(cfg, p)[:2] == ("finetuned_pre2016", 2016)
    cfg2 = load_config(overrides={"project.dataset": "unit_emb", "paths.artifacts_root": str(tmp_path),
                                  "devmodel.embedding_tag": "finetuned"}, use_env=False)
    assert choose_embedding_tag(cfg2, cfg2.paths)[0] != "finetuned"


# ----------------------------------------------------------------------------- end-to-end contracts
@pytest.mark.slow
def test_stage_end_to_end_contracts(tmp_path):
    from oncopatent.devmodel.stage import run as run_dev
    from oncopatent.labels.stage import run as run_labels

    w = make_world(n=700, seed=3)
    cfg = load_config(overrides={
        "project.dataset": "unit_dev", "paths.data_root": str(tmp_path / "data"),
        "paths.artifacts_root": str(tmp_path / "art"), "paths.reports_root": str(tmp_path / "rep"),
        "devmodel.test_from_year": 2016, "devmodel.tune_grid": {}, "devmodel.rolling_origins": [2012],
        "devmodel.xgb.n_estimators": 60}, use_env=False)
    p = cfg.paths.ensure()
    w["families"].to_parquet(p.families)
    w["publications"].to_parquet(p.publications)
    w["citations"].to_parquet(p.family_citations)
    w["extractions"].to_parquet(p.extractions)
    w["links"].to_parquet(p.links)
    _write_tag(p, "base", n=len(w["families"]))
    pd.DataFrame({"family_id": w["families"]["family_id"]}).to_parquet(p.embedding_ids("base"))
    rng = np.random.default_rng(0)
    v = rng.normal(size=(len(w["families"]), 8)).astype(np.float32)
    np.save(p.embedding_vectors("base"), v / np.linalg.norm(v, axis=1, keepdims=True))
    run_labels(cfg)
    out = run_dev(cfg)
    assert out["embedding_tag"] == "base"

    feats = pd.read_parquet(p.features())
    assert {"family_id", "priority_year"} <= set(feats.columns) and len(feats) == len(w["families"])
    sc = pd.read_parquet(p.dev_scores())
    assert list(sc.columns) == ["family_id", "score", "score_multiclass_tier2", "split", "tier"]
    assert set(sc["split"]) <= {"train", "test", "unlabeled"} and "unlabeled" in set(sc["split"])
    assert sc["score"].between(0, 1).all() and str(sc["tier"].dtype) == "Int64"
    yrs = feats.set_index("family_id")["priority_year"]
    assert yrs[sc.loc[sc["split"] == "train", "family_id"]].max() < 2016 <= yrs[sc.loc[sc["split"] == "test", "family_id"]].min()
    sh = pd.read_parquet(p.shap_values())
    assert list(sh.columns) == ["family_id", "feature", "value", "shap"]
    assert sh["family_id"].nunique() == len(feats)          # every family, incl. unlabeled
    # additivity: base + sum(shap) = logit(score)
    tot = sh.groupby("family_id")["shap"].sum()
    logit = np.log(sc.set_index("family_id")["score"] / (1 - sc.set_index("family_id")["score"]))
    assert np.allclose(tot.loc[logit.index], logit, atol=1e-3)
    m = json.loads((p.artifacts / "devmodel" / "metrics.json").read_text(encoding="utf-8"))
    for k in ("prevalence", "track_record_only", "logreg", "xgb_binary_weighted", "xgb_multiclass"):
        assert "pr_auc" in m["test"][k]["tier_ge1"] and "pr_auc" in m["test"][k]["tier2"]
    assert m["leakage_demo"]["variants"] and m["rolling_origin"]["rows"]
    assert (p.artifacts / "devmodel" / "shap_beeswarm.png").exists()
    assert (p.artifacts / "devmodel" / "calibration_test.png").exists()
    assert (tmp_path / "rep" / "unit_dev" / "06_devmodel.md").exists()


def test_linkability_subset_metrics():
    from oncopatent.devmodel.linkability import subset_metrics

    y = np.array([0, 0, 0, 1, 0, 1, 0, 0, 0, 1])
    r = subset_metrics(y, y.astype(float), baseline=np.full(len(y), np.nan), n_boot=20)
    assert r["pr_auc"] == 1.0 and r["roc_auc"] == 1.0 and r["lift"] == pytest.approx(1 / 0.3)
    assert r["baseline_pr_auc"] == pytest.approx(0.3)  # constant baseline = prevalence
    assert np.isnan(subset_metrics(np.zeros(5), np.arange(5.0))["pr_auc"])  # one class: undefined
