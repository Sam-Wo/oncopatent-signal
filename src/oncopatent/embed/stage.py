"""Stage 5 - citation-trained patent embeddings (spec 6a).

1. Held-out citation retrieval split (by query family, later priority, fixed seed).
2. Baselines: TF-IDF + every candidate encoder zero-shot; pick the best by `selection_metric`.
3. Fine-tune the best one with MultipleNegativesRankingLoss on (citing, cited) pairs + same-CPC
   hard negatives. Variants:
     `finetuned`            all citations except held-out queries (map / neighbours)
     `finetuned_pre{YEAR}`  only citations dated < YEAR-01-01 (leakage-safe for temporal tasks)
4. Recall@k before vs after on the same queries, truth-based neighbour sanity check, outputs.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import time

import numpy as np
import pandas as pd

from oncopatent.embed.encoders import encode, load_sentence_model, quiet_hf, setup_torch, tfidf_vectors
from oncopatent.embed.finetune import finetune
from oncopatent.embed.retrieval import (
    masked_scores,
    metrics_from_ranks,
    relevant_ranks,
    retrieval_metrics,
    topk_indices,
)
from oncopatent.embed.split import (
    assert_no_leakage,
    build_texts,
    mine_hard_negatives,
    relevant_sets,
    retrieval_split,
    sample_citing,
    training_pairs,
)
from oncopatent.embed.store import save_embeddings
from oncopatent.io import df_to_markdown, read_parquet, write_json, write_report

log = logging.getLogger(__name__)


def temporal_cutoffs(cfg) -> list[int]:
    """`auto` = one model at min(devmodel.test_from_year, gnn.split_year): it is leakage-safe for
    both (any cutoff <= a task's prediction date is safe) and costs one CPU fine-tune, not two."""
    v = cfg.get("embeddings.temporal_cutoffs", "auto")
    if v in (None, [], "none"):
        return []
    if v == "auto":
        ys = [cfg.get("devmodel.test_from_year"), cfg.get("gnn.split_year")]
        ys = [int(y) for y in ys if y is not None]
        return [min(ys)] if ys else []
    return sorted({int(y) for y in (v if isinstance(v, list) else [v])})


class _Evaluator:
    def __init__(self, fams: pd.DataFrame, queries: list[str], rel: dict[str, list[str]], ks: list[int]):
        self.idx = {f: i for i, f in enumerate(fams.family_id)}
        self.q_idx = np.array([self.idx[q] for q in queries])
        self.rel = [np.array([self.idx[r] for r in rel[q]]) for q in queries]
        self.prio = fams.priority_date.to_numpy().astype("datetime64[ns]").astype(np.int64)
        self.ks = ks

    def __call__(self, sim: np.ndarray, k_top: int = 10) -> tuple[dict, np.ndarray]:
        scores = masked_scores(sim, self.q_idx, self.prio)
        return retrieval_metrics(scores, self.rel, self.ks), topk_indices(scores, k_top)

    def _eval_chunk(self, sim: np.ndarray, s: int, e: int, k_top: int):
        scores = masked_scores(sim, self.q_idx[s:e], self.prio)
        return relevant_ranks(scores, self.rel[s:e]), topk_indices(scores, k_top)

    def chunked(self, sim_fn, k_top: int = 10, chunk: int = 256, workers: int = 1) -> tuple[dict, np.ndarray]:
        """Score the queries `chunk` at a time; `sim_fn(s, e)` returns the [e - s, n_families] similarities.
        Never materialises the full [n_queries, n_families] matrix (21.6k x 387k on real data = 67 GB).
        workers > 1 forks processes (POSIX only; for single-threaded work such as sparse TF-IDF products)."""
        n = len(self.q_idx)
        bounds = [(s, min(s + chunk, n)) for s in range(0, n, chunk)]
        if workers > 1 and len(bounds) > 1 and "fork" in mp.get_all_start_methods():
            _FORK_STATE["args"] = (self, sim_fn, k_top)
            try:
                with mp.get_context("fork").Pool(min(workers, len(bounds))) as pool:
                    parts = pool.map(_chunk_worker, bounds)
            finally:
                _FORK_STATE.clear()
        else:
            parts = [self._eval_chunk(sim_fn(s, e), s, e, k_top) for s, e in bounds]
        ranks = [r for p in parts for r in p[0]]
        return metrics_from_ranks(ranks, self.ks), np.concatenate([p[1] for p in parts])

    def dense(self, vecs: np.ndarray, k_top: int = 10):
        q = vecs[self.q_idx]
        return self.chunked(lambda s, e: q[s:e] @ vecs.T, k_top)


_FORK_STATE: dict = {}


def _chunk_worker(bounds):
    ev, sim_fn, k_top = _FORK_STATE["args"]
    s, e = bounds
    return ev._eval_chunk(sim_fn(s, e), s, e, k_top)


def neighbour_truth_agreement(fams: pd.DataFrame, truth: pd.DataFrame, q_idx: np.ndarray, top: np.ndarray) -> dict:
    """Share of (query, top-10 neighbour) pairs with overlapping true target / same true modality."""
    t = truth.set_index("family_id").reindex(fams.family_id)
    targets = [set(x) if isinstance(x, (list, np.ndarray)) else set() for x in t.true_targets]
    modality = t.true_modality.to_numpy()
    tgt = mod = both = n = 0
    for qi, row in zip(q_idx, top, strict=True):
        for j in row:
            st = bool(targets[qi] & targets[j])
            sm = modality[qi] == modality[j] and modality[qi] is not None
            tgt += st
            mod += sm
            both += st and sm
            n += 1
    return {"share_target": tgt / n, "same_modality": mod / n, "target_and_modality": both / n}


def _truth_reference(fams, truth, rel_q_idx, rel_idx) -> dict:
    """The same agreement rates for the true cited families (what a perfect retriever returns)."""
    t = truth.set_index("family_id").reindex(fams.family_id)
    targets = [set(x) if isinstance(x, (list, np.ndarray)) else set() for x in t.true_targets]
    modality = t.true_modality.to_numpy()
    pairs = [(q, r) for q, rs in zip(rel_q_idx, rel_idx, strict=True) for r in rs]
    st = np.mean([bool(targets[q] & targets[r]) for q, r in pairs])
    sm = np.mean([modality[q] == modality[r] for q, r in pairs])
    sb = np.mean([bool(targets[q] & targets[r]) and modality[q] == modality[r] for q, r in pairs])
    return {"share_target": float(st), "same_modality": float(sm), "target_and_modality": float(sb)}


def _topic_oracle_scores(fams, truth, q_idx, seed) -> np.ndarray:
    """Synthetic-only ceiling for any text retriever: rank by *true* topic (2 x target overlap +
    same modality), random within ties. Citations also follow popularity / quality / recency, which
    text cannot see, so this bounds what topic similarity alone can achieve."""
    t = truth.set_index("family_id").reindex(fams.family_id)
    targets = [set(x) if isinstance(x, (list, np.ndarray)) else set() for x in t.true_targets]
    modality = t.true_modality.to_numpy()
    rng = np.random.default_rng(seed)
    out = np.zeros((len(q_idx), len(fams)))
    for a, qi in enumerate(q_idx):
        st = np.fromiter((bool(targets[qi] & x) for x in targets), bool, len(targets))
        out[a] = 2.0 * st + (modality == modality[qi]) + 1e-3 * rng.random(len(fams))
    return out


def run(cfg) -> dict:
    t_stage = time.time()
    paths = cfg.paths.ensure()
    ec = cfg["embeddings"]
    quiet_hf()
    device = setup_torch(ec.get("device", "auto"), ec.get("cpu_threads", 8))
    seed = cfg.seed
    ks = [int(k) for k in ec["recall_ks"]]
    sel = ec.get("selection_metric", "recall@10")
    out_dir = paths.stage_artifacts("embed")

    fams = read_parquet(paths.families).reset_index(drop=True)
    fams["family_id"] = fams.family_id.astype(str)
    cites = read_parquet(paths.family_citations)
    ids = fams.family_id.tolist()
    texts = build_texts(fams, list(ec["text_fields"]))
    text_of = dict(zip(ids, texts, strict=True))

    queries = retrieval_split(fams, cites, float(ec["eval_holdout_fraction"]),
                              float(ec.get("eval_pool_fraction", 0.3)), seed)
    rel = relevant_sets(fams, cites, queries)
    queries = [q for q in queries if q in rel]
    ev = _Evaluator(fams, queries, rel, ks)
    q_prio = fams.set_index("family_id").priority_date.reindex(queries)
    split_info = {"n_queries": len(queries), "n_relevant": int(sum(len(v) for v in rel.values())),
                  "query_priority_min": q_prio.min(), "query_priority_max": q_prio.max(),
                  "holdout_fraction": float(ec["eval_holdout_fraction"]),
                  "pool_fraction": float(ec.get("eval_pool_fraction", 0.3)), "seed": seed}
    log.info("retrieval split: %d held-out queries (priority %s..%s), %d relevant citations",
             len(queries), q_prio.min().date(), q_prio.max().date(), split_info["n_relevant"])

    timings: dict[str, float] = {}
    baselines: dict[str, dict] = {}
    tops: dict[str, np.ndarray] = {}

    t = time.time()
    X = tfidf_vectors(texts)
    Xq, Xt = X[ev.q_idx], X.T.tocsr()
    baselines["tfidf"], tops["tfidf"] = ev.chunked(lambda s, e: (Xq[s:e] @ Xt).toarray(),
                                                   workers=int(ec.get("eval_workers") or min(32, os.cpu_count() or 1)))
    timings["tfidf"] = time.time() - t
    log.info("tfidf: %s", baselines["tfidf"])

    candidates = list(ec["candidates"]) + (list(ec.get("gpu_candidates") or []) if device == "cuda" else [])
    vec_cache: dict[str, np.ndarray] = {}
    errors: dict[str, str] = {}
    for name in candidates:
        t = time.time()
        try:
            model = load_sentence_model(name, device, ec.get("max_seq_length"))
            vec_cache[name] = encode(model, texts, int(ec.get("encode_batch_size", 64)))
            del model
        except Exception as e:  # download / load failure: record and continue with the others
            log.warning("candidate %s failed: %s", name, e)
            errors[name] = repr(e)[:300]
            continue
        baselines[name], tops[name] = ev.dense(vec_cache[name])
        timings[f"encode_{name}"] = time.time() - t
        log.info("%s zero-shot: %s (%.0fs)", name, baselines[name], timings[f"encode_{name}"])
    if not vec_cache:
        raise RuntimeError(f"no candidate encoder could be loaded: {errors}")

    base_name = ec.get("base_model", "auto")
    if base_name in (None, "auto"):
        base_name = max(vec_cache, key=lambda n: baselines[n][sel])
    elif base_name not in vec_cache:
        model = load_sentence_model(base_name, device, ec.get("max_seq_length"))
        vec_cache[base_name] = encode(model, texts)
        baselines[base_name], tops[base_name] = ev.dense(vec_cache[base_name])
    log.info("base model: %s (%s=%.3f)", base_name, sel, baselines[base_name][sel])
    common_meta = {"text_fields": list(ec["text_fields"]), "max_seq_length": ec.get("max_seq_length"),
                   "dataset": cfg.dataset}
    save_embeddings(paths, "base", ids, vec_cache[base_name],
                    {"model_name": base_name, "base_model": base_name, "citation_cutoff": None,
                     "citation_signal": "none (zero-shot)", **common_meta,
                     "leakage_safe_for": "everything (no citation signal)"})

    # ------------------------------------------------------------------ fine-tuning variants
    variants: list[tuple[str, pd.Timestamp | None]] = [("finetuned", None)]
    variants += [(f"finetuned_pre{y}", pd.Timestamp(year=y, month=1, day=1)) for y in temporal_cutoffs(cfg)]
    n_sample = ec.get("cpu_sample_families") if device == "cpu" else ec.get("gpu_sample_families")
    max_min = ec.get("cpu_max_minutes") if device == "cpu" else None
    finetuned: dict[str, dict] = {}
    for tag, cutoff in variants:
        t = time.time()
        pairs = training_pairs(cites, queries, cutoff)
        n_all = len(pairs)
        pairs = sample_citing(pairs, n_sample, seed)
        assert_no_leakage(pairs, queries, cutoff)
        link_cites = cites if cutoff is None else cites[cites.citation_date < cutoff]
        negs = (mine_hard_negatives(pairs, fams, link_cites, set(queries), seed,
                                    ec.get("hard_negative_cpc", "main_group"), cutoff)
                if ec.get("hard_negatives", True) else [None] * len(pairs))
        examples = list(zip(pairs.citing_family_id, pairs.cited_family_id, negs, strict=True))
        if any(n is None for n in negs) and ec.get("hard_negatives", True):
            examples = [e for e in examples if e[2] is not None]
        log.info("[%s] %d/%d training pairs (cutoff=%s), %d with hard negatives", tag, len(pairs), n_all,
                 cutoff.date() if cutoff is not None else None, sum(n is not None for n in negs))
        model = load_sentence_model(base_name, device, ec.get("max_seq_length"))
        info = finetune(model, examples, text_of, epochs=int(ec["epochs"]), batch_size=int(ec["batch_size"]),
                        lr=float(ec["lr"]), warmup_fraction=float(ec.get("warmup_fraction", 0.1)),
                        seed=seed, max_minutes=max_min, amp=bool(ec.get("amp", True)))
        vecs = encode(model, texts, int(ec.get("encode_batch_size", 64)))
        m, tops[tag] = ev.dense(vecs)
        model_dir = out_dir / ("model" if cutoff is None else f"model_pre{cutoff.year}")
        model.save(str(model_dir))
        info.update({"n_pairs_available": n_all, "n_pairs_used": len(pairs), "sample_families": n_sample,
                     "citation_cutoff": cutoff.date().isoformat() if cutoff is not None else None,
                     "model_dir": model_dir, "wall_clock_s": round(time.time() - t, 1), "retrieval": m})
        finetuned[tag] = info
        save_embeddings(paths, tag, ids, vecs, {
            "model_name": str(model_dir), "base_model": base_name,
            "citation_cutoff": info["citation_cutoff"],
            "citation_cutoff_year": cutoff.year if cutoff is not None else None,
            "citation_signal": ("all citations except held-out retrieval queries" if cutoff is None
                                else f"only citations dated before {cutoff.date()}, minus held-out queries"),
            "leakage_safe_for": ("non-temporal uses only (map, neighbours, search)" if cutoff is None
                                 else f"temporal tasks with prediction cutoff >= {cutoff.date()}"),
            "n_train_pairs": len(examples), "train_info": {k: v for k, v in info.items() if k != "retrieval"},
            **common_meta})
        log.info("[%s] after fine-tune: %s (%.0fs)", tag, m, info["wall_clock_s"])
        del model

    # ------------------------------------------------------------------ truth sanity check
    sanity = topic_oracle = None
    truth_p = paths.synthetic_dir / "truth_families.parquet"
    if truth_p.exists():
        truth = pd.read_parquet(truth_p, columns=["family_id", "true_targets", "true_modality"])
        sanity = {name: neighbour_truth_agreement(fams, truth, ev.q_idx, tops[name])
                  for name in ["tfidf", base_name, *finetuned]}
        sanity["true_citations (reference)"] = _truth_reference(fams, truth, ev.q_idx, ev.rel)
        topic_oracle = ev(_topic_oracle_scores(fams, truth, ev.q_idx, seed))[0]

    base_m = baselines[base_name]
    ft_m = finetuned["finetuned"]["retrieval"]
    metrics = {
        "split": split_info, "device": device, "base_model": base_name, "selection_metric": sel,
        "baselines": baselines, "candidate_errors": errors, "finetuned": finetuned,
        "headline": {"before": base_m, "after": ft_m,
                     "delta": {k: ft_m[k] - base_m[k] for k in [*(f"recall@{k}" for k in ks), "mrr"]}},
        "neighbour_truth_agreement": sanity, "topic_oracle_retrieval": topic_oracle, "timings_s": {k: round(v, 1) for k, v in timings.items()},
        "stage_wall_clock_s": round(time.time() - t_stage, 1),
    }
    write_json(metrics, out_dir / "metrics.json")
    _report(cfg, paths, metrics, ks)
    return {"base_model": base_name, "n_queries": len(queries),
            **{f"before_{k}": v for k, v in base_m.items() if k.startswith(("recall", "mrr"))},
            **{f"after_{k}": v for k, v in ft_m.items() if k.startswith(("recall", "mrr"))},
            "wall_clock_s": metrics["stage_wall_clock_s"]}


def _report(cfg, paths, m: dict, ks: list[int]) -> None:
    cols = [*(f"recall@{k}" for k in ks), "mrr"]
    rows = [{"model": n, **{c: v[c] for c in cols}} for n, v in m["baselines"].items()]
    base_tbl = df_to_markdown(pd.DataFrame(rows))
    hb = [{"model": f"{m['base_model']} (zero-shot)", **{c: m["headline"]["before"][c] for c in cols}}]
    for tag, info in m["finetuned"].items():
        hb.append({"model": f"{tag} (cutoff {info['citation_cutoff'] or 'none'})",
                   **{c: info["retrieval"][c] for c in cols}})
    head_tbl = df_to_markdown(pd.DataFrame(hb))
    train_rows = [{"tag": t, "pairs_used": i["n_pairs_used"], "pairs_available": i["n_pairs_available"],
                   "steps": i["steps"], "train_s": i["seconds"], "wall_clock_s": i["wall_clock_s"],
                   "stopped_early": i["stopped_early"]} for t, i in m["finetuned"].items()]
    sanity = ""
    if m["neighbour_truth_agreement"]:
        srows = [{"neighbours from": k, **v} for k, v in m["neighbour_truth_agreement"].items()]
        sanity = ("## Sanity check against synthetic truth\n\nShare of (query, top-10 neighbour) pairs whose "
                  "true targets overlap / whose true modality matches. The last row is the same rate for the "
                  "queries' actual citations.\n\n" + df_to_markdown(pd.DataFrame(srows)))
    if m.get("topic_oracle_retrieval"):
        o = m["topic_oracle_retrieval"]
        sanity += ("\n\n**Topic-oracle reference** (ranks each query's corpus by the *true* target/modality, random "
                   "within ties; synthetic only): " + ", ".join(f"{c} {o[c]:.3f}" for c in cols) + ". "
                   "Within a topic the synthetic citations follow popularity, latent quality and recency, which "
                   "text cannot see, so topic similarity alone tops out near this level. Fine-tuned recall at "
                   "large k can exceed it because citation training also picks up weaker cues correlated with "
                   "being cited.")
    s = m["split"]
    d = m["headline"]["delta"]
    errs = f"\nCandidates that failed to load: {m['candidate_errors']}\n" if m["candidate_errors"] else ""
    body = f"""Dataset **{cfg.dataset}**, device **{m['device']}**. Held-out citation retrieval: {s['n_queries']} query
families (latest {s['pool_fraction']:.0%} of citing families by priority date, {s['holdout_fraction']:.0%} sampled,
seed {s['seed']}; priority {pd.Timestamp(s['query_priority_min']).date()} to {pd.Timestamp(s['query_priority_max']).date()}),
{s['n_relevant']} relevant citations. Corpus per query = all families with an earlier priority date. No training
pair touches a held-out query (asserted).

## Baselines (zero-shot)
Base model picked by **{m['selection_metric']}**: **{m['base_model']}**.{errs}

{base_tbl}

## Headline: before vs after fine-tuning (same queries)

{head_tbl}

Change from fine-tuning (`finetuned` minus zero-shot): {", ".join(f"{k} {v:+.3f}" for k, v in d.items())}.

`finetuned_pre*` models only see citations dated before the cutoff, so they are weaker on these
(later) queries. That is the price of being leakage-safe for temporal downstream tasks (GNN backtest, dev model).

## Training runs (wall-clock)

{df_to_markdown(pd.DataFrame(train_rows))}

{sanity}

Stage wall-clock: {m['stage_wall_clock_s'] / 60:.1f} min.
"""
    write_report(paths.report("05_embeddings.md"), "Milestone 5 — Citation-trained embeddings", body)
