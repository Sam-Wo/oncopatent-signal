"""Embedding stage: retrieval split leakage, recall@k, hard negatives, batching, contract, tiny fine-tune.

No downloads: a tiny random-init BERT + WordPiece vocab is built in a temp dir.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from oncopatent.config import load_config
from oncopatent.embed import stage as embed_stage
from oncopatent.embed.finetune import finetune, no_duplicate_batches
from oncopatent.embed.retrieval import masked_scores, retrieval_metrics, topk_indices
from oncopatent.embed.split import (
    assert_no_leakage,
    build_texts,
    cpc_group,
    mine_hard_negatives,
    relevant_sets,
    retrieval_split,
    sample_citing,
    training_pairs,
)
from oncopatent.embed.store import leakage_safe_tag, load_embeddings, resolve_tag, save_embeddings

TOPICS = [("her2", "C07K16/32"), ("pd1", "C07K16/28"), ("kras", "C07D401/14"), ("cd19", "C12N5/06")]
WORDS = "antibody conjugate inhibitor cell therapy binding tumour cancer method compound use".split()


def toy_world(n: int = 120, seed: int = 0, out_deg: int = 3):
    """Families with topics and CPC codes; each cites earlier families, mostly of its own topic."""
    rng = np.random.default_rng(seed)
    prio = pd.Timestamp("2010-01-01") + pd.to_timedelta(np.sort(rng.integers(0, 13 * 365, n)), unit="D")
    topic = rng.integers(0, len(TOPICS), n)
    fams = pd.DataFrame({
        "family_id": [f"F{i:04d}" for i in range(n)],
        "priority_date": prio,
        "earliest_publication_date": prio + pd.Timedelta(days=548),
        "title": [f"{TOPICS[t][0]} {WORDS[i % len(WORDS)]}" for i, t in enumerate(topic)],
        "abstract": [" ".join([TOPICS[t][0]] * 2 + list(rng.choice(WORDS, 6))) for t in topic],
        "cpc_main": [TOPICS[t][1] for t in topic],
    })
    rows = []
    for i in range(10, n):
        earlier = np.flatnonzero(fams.earliest_publication_date.to_numpy() < fams.priority_date.to_numpy()[i])
        if not len(earlier):
            continue
        w = np.where(topic[earlier] == topic[i], 8.0, 1.0)
        pick = rng.choice(earlier, size=min(out_deg, len(earlier)), replace=False, p=w / w.sum())
        for j in pick:
            rows.append((fams.family_id[i], fams.family_id[j],
                         fams.earliest_publication_date[i] + pd.Timedelta(days=int(rng.integers(0, 400)))))
    cites = pd.DataFrame(rows, columns=["citing_family_id", "cited_family_id", "citation_date"])
    return fams, cites, topic


@pytest.fixture(scope="module")
def world():
    return toy_world()


# ------------------------------------------------------------------ split / leakage
def test_split_holds_out_late_queries_and_is_deterministic(world):
    fams, cites, _ = world
    q1 = retrieval_split(fams, cites, 0.1, 0.3, seed=7)
    q2 = retrieval_split(fams, cites, 0.1, 0.3, seed=7)
    assert q1 == q2 and len(q1) > 0
    citing = cites.citing_family_id.unique()
    prio = fams.set_index("family_id").priority_date
    cut = prio.reindex(citing).quantile(0.69)
    assert (prio.reindex(q1) >= cut).all(), "queries must come from the later-priority pool"


def test_training_pairs_have_no_query_edges(world):
    fams, cites, _ = world
    q = retrieval_split(fams, cites, 0.15, 0.4, seed=1)
    pairs = training_pairs(cites, q)
    assert_no_leakage(pairs, q)
    assert not pairs.citing_family_id.isin(q).any() and not pairs.cited_family_id.isin(q).any()
    # every outgoing edge of a query is excluded from training
    q_edges = set(map(tuple, cites[cites.citing_family_id.isin(q)][["citing_family_id", "cited_family_id"]].values))
    assert not q_edges & set(map(tuple, pairs[["citing_family_id", "cited_family_id"]].values))
    with pytest.raises(AssertionError):
        assert_no_leakage(cites, q)


def test_cutoff_pairs_and_sampling(world):
    fams, cites, _ = world
    cut = pd.Timestamp("2018-01-01")
    pairs = training_pairs(cites, [], cut)
    assert (pairs.citation_date < cut).all() and len(pairs) == (cites.citation_date < cut).sum()
    assert_no_leakage(pairs, [], cut)
    with pytest.raises(AssertionError):
        assert_no_leakage(training_pairs(cites, []), [], cut)
    s = sample_citing(pairs, 5, seed=0)
    assert s.citing_family_id.nunique() == 5
    assert set(map(tuple, s.values)) <= set(map(tuple, pairs.values))


def test_relevant_sets_only_earlier_priority(world):
    fams, cites, _ = world
    q = retrieval_split(fams, cites, 0.1, 0.3, seed=0)
    rel = relevant_sets(fams, cites, q)
    prio = fams.set_index("family_id").priority_date
    for k, v in rel.items():
        assert (prio.reindex(v) < prio[k]).all()


# ------------------------------------------------------------------ metrics
def test_recall_at_k_and_mrr_toy():
    # 1 query (index 0, latest priority) over 6 families; relevant = {2, 4}
    prio = np.array([10, 1, 2, 3, 4, 20])        # family 5 is later than the query -> masked
    sim = np.array([[9.0, 0.9, 0.8, 0.1, 0.5, 5.0]])  # ranks among valid (1..4): 1:0.9, 2:0.8, 4:0.5, 3:0.1
    s = masked_scores(sim, np.array([0]), prio)
    assert np.isinf(s[0, 0]) and np.isinf(s[0, 5])  # self and later family removed
    m = retrieval_metrics(s, [np.array([2, 4])], ks=[1, 2, 3, 4])
    assert m["recall@1"] == 0.0
    assert m["recall@2"] == 0.5
    assert m["recall@3"] == 1.0
    assert m["mrr"] == pytest.approx(0.5)
    assert topk_indices(s, 2).tolist() == [[1, 2]]


def test_recall_averaged_over_queries():
    prio = np.array([5, 5, 1, 2])
    sim = np.array([[0, 0, 1.0, 0.5], [0, 0, 0.2, 0.9]])
    s = masked_scores(sim, np.array([0, 1]), prio)
    m = retrieval_metrics(s, [np.array([2]), np.array([2])], ks=[1])
    assert m["recall@1"] == 0.5 and m["mrr"] == pytest.approx(0.75)


# ------------------------------------------------------------------ hard negatives / batching
def test_hard_negatives_same_group_earlier_unlinked(world):
    fams, cites, _ = world
    pairs = training_pairs(cites, [])
    negs = mine_hard_negatives(pairs, fams, cites, set(), seed=0)
    f = fams.set_index("family_id")
    linked = set(map(tuple, cites[["citing_family_id", "cited_family_id"]].values))
    same = 0
    for (a, p), n in zip(pairs[["citing_family_id", "cited_family_id"]].values, negs, strict=True):
        if n is None:
            continue
        assert n not in (a, p)
        assert (a, n) not in linked and (n, a) not in linked
        assert f.priority_date[n] < f.priority_date[a]
        same += cpc_group(f.cpc_main[n]) == cpc_group(f.cpc_main[p])
    assert same / sum(n is not None for n in negs) > 0.9


def test_no_duplicate_batches():
    ex = [("a", "b", "c"), ("a", "d", "e"), ("f", "b", "g"), ("h", "i", None), ("j", "k", "l")]
    batches = no_duplicate_batches(ex, batch_size=3, seed=0)
    assert sorted(i for b in batches for i in b) == list(range(len(ex)))
    for b in batches:
        ids = [x for i in b for x in ex[i] if x is not None]
        assert len(ids) == len(set(ids))



def _reference_batches(examples, batch_size, seed):
    """The original multi-pass planner (O(n^2 / batch)), kept as the specification."""
    rng = np.random.default_rng(seed)
    pending, batches = list(rng.permutation(len(examples))), []
    while pending:
        batch, seen, rest = [], set(), []
        for i in pending:
            ids = {x for x in examples[i] if x is not None}
            if len(batch) < batch_size and not (ids & seen):
                batch.append(int(i))
                seen |= ids
            else:
                rest.append(i)
        batches.append(batch)
        pending = rest
    return batches


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_no_duplicate_batches_matches_multipass(seed):
    rng = np.random.default_rng(seed)
    fam = [f"F{i}" for i in range(300)]
    hub = rng.zipf(1.6, size=(2000, 3)) % len(fam)  # heavy-tailed: some families appear in many pairs
    ex = [(fam[a], fam[b], fam[c] if c % 5 else None) for a, b, c in hub]
    for bs in (1, 7, 32):
        assert no_duplicate_batches(ex, bs, seed) == _reference_batches(ex, bs, seed)


def test_build_texts_handles_nulls():
    df = pd.DataFrame({"title": ["T.", None], "abstract": ["Abs", None]})
    assert build_texts(df, ["title", "abstract"]) == ["T. Abs", "(no text)"]


# ------------------------------------------------------------------ tiny model (no downloads)
@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory):
    from transformers import BertConfig, BertModel, BertTokenizerFast

    d = tmp_path_factory.mktemp("tinybert")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "."] + sorted({w for t, _ in TOPICS for w in [t]} | set(WORDS))
    (d / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    tok = BertTokenizerFast(vocab_file=str(d / "vocab.txt"))
    BertModel(BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                         intermediate_size=32, max_position_embeddings=64)).save_pretrained(d)
    tok.save_pretrained(d)
    return d


def _tiny_st(path, device="cpu", max_seq_length=None):
    from sentence_transformers import SentenceTransformer, models

    tr = models.Transformer(str(path), max_seq_length=32)
    return SentenceTransformer(modules=[tr, models.Pooling(tr.get_word_embedding_dimension()), models.Normalize()],
                               device="cpu")


def test_finetune_tiny_model_runs(world, tiny_model_dir):
    fams, cites, _ = world
    texts = dict(zip(fams.family_id, build_texts(fams, ["title", "abstract"]), strict=True))
    pairs = training_pairs(cites, [])[:40]
    negs = mine_hard_negatives(pairs, fams, cites, set(), seed=0)
    ex = [e for e in zip(pairs.citing_family_id, pairs.cited_family_id, negs, strict=True) if e[2] is not None]
    model = _tiny_st(tiny_model_dir)
    before = [p.detach().clone() for p in model.parameters()]
    info = finetune(model, ex, texts, epochs=1, batch_size=8, lr=1e-3, seed=0)
    assert info["steps"] >= len(ex) // 8 and info["hard_negatives_used"]
    assert any(not np.allclose(a.numpy(), b.detach().numpy()) for a, b in zip(before, model.parameters(), strict=True))


# ------------------------------------------------------------------ stage end-to-end + contract
def _toy_cfg(tmp_path, fams, cites, **extra):
    over = {"project.dataset": "toyembed", "paths.data_root": str(tmp_path / "data"),
            "paths.artifacts_root": str(tmp_path / "art"), "paths.reports_root": str(tmp_path / "rep"),
            "embeddings.candidates": ["tiny-a", "tiny-b"], "embeddings.gpu_candidates": [],
            "embeddings.cpu_sample_families": 20, "embeddings.batch_size": 8, "embeddings.lr": 1e-3,
            "embeddings.recall_ks": [1, 5, 10], "embeddings.temporal_cutoffs": [2018],
            "embeddings.device": "cpu", **extra}
    cfg = load_config(overrides=over, use_env=False)
    p = cfg.paths.ensure()
    fams.to_parquet(p.families, index=False)
    cites.to_parquet(p.family_citations, index=False)
    return cfg


def test_stage_writes_contract(tmp_path, world, tiny_model_dir, monkeypatch):
    fams, cites, topic = world
    cfg = _toy_cfg(tmp_path, fams, cites)
    cfg.paths.synthetic_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"family_id": fams.family_id, "true_targets": [[TOPICS[t][0].upper()] for t in topic],
                  "true_modality": ["adc" if t % 2 else "mab" for t in topic]}).to_parquet(
        cfg.paths.synthetic_dir / "truth_families.parquet", index=False)
    monkeypatch.setattr(embed_stage, "load_sentence_model", lambda name, device, msl=None: _tiny_st(tiny_model_dir))
    out = embed_stage.run(cfg)
    paths = cfg.paths
    assert out["n_queries"] > 0
    for tag in ("base", "finetuned", "finetuned_pre2018"):
        ids, vecs, meta = load_embeddings(paths, tag)
        assert ids == fams.family_id.tolist()                 # row order = families order
        assert vecs.dtype == np.float32 and vecs.shape[0] == len(fams)
        assert np.allclose(np.linalg.norm(vecs, axis=1), 1, atol=1e-4)
        assert meta["dim"] == vecs.shape[1] and "citation_cutoff" in meta and meta["text_fields"] == ["title", "abstract"]
    assert load_embeddings(paths, "finetuned")[2]["citation_cutoff"] is None
    assert load_embeddings(paths, "finetuned_pre2018")[2]["citation_cutoff"] == "2018-01-01"
    assert (paths.stage_artifacts("embed") / "model").exists()
    m = (paths.stage_artifacts("embed") / "metrics.json").read_text()
    assert "headline" in m and "tfidf" in m
    mj = json.loads(m)
    assert mj["topic_oracle_retrieval"]["recall@10"] > 0 and "finetuned" in mj["neighbour_truth_agreement"]
    assert paths.report("05_embeddings.md").exists()
    assert leakage_safe_tag(cfg, 2019) == "finetuned_pre2018"
    assert leakage_safe_tag(cfg, 2017) == "base"
    assert resolve_tag(cfg) == "finetuned"


def test_store_rejects_mismatch(tmp_path):
    cfg = load_config(overrides={"project.dataset": "toystore", "paths.artifacts_root": str(tmp_path)}, use_env=False)
    with pytest.raises(ValueError):
        save_embeddings(cfg.paths, "base", ["a", "b"], np.zeros((3, 4)), {})


@pytest.mark.parametrize("workers", [1, 3])
def test_chunked_evaluation_matches_full_matrix(workers):
    """Chunked (and, on POSIX, forked) scoring must give exactly the full-matrix metrics and top-k."""
    import scipy.sparse as sp

    rng = np.random.default_rng(0)
    n, nq = 60, 17
    fams = pd.DataFrame({"family_id": [f"F{i}" for i in range(n)],
                         "priority_date": pd.Timestamp("2000-01-01") + pd.to_timedelta(rng.permutation(n), unit="D")})
    queries = list(fams.sort_values("priority_date").family_id.iloc[-nq:])
    rel = {q: list(rng.choice(fams.family_id, 4, replace=False)) for q in queries}
    ev = embed_stage._Evaluator(fams, queries, rel, [1, 5, 10])
    vecs = rng.normal(size=(n, 8))
    full_m, full_top = ev(vecs[ev.q_idx] @ vecs.T)
    m, top = ev.dense(vecs)
    assert m == full_m and (top == full_top).all()
    X = sp.random(n, 30, density=0.3, format="csr", random_state=1)
    Xq, Xt = X[ev.q_idx], X.T.tocsr()
    full_m, full_top = ev((Xq @ Xt).toarray())
    m, top = ev.chunked(lambda s, e: (Xq[s:e] @ Xt).toarray(), chunk=4, workers=workers)
    assert m == full_m and (top == full_top).all()
