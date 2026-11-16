"""Real gold-set evaluation of the linking engine (spec 4.3).

    python -m oncopatent.link.gold            # live CT.gov / EDGAR queries, cached under data/real/cache/
    python -m oncopatent.link.gold --offline  # replay from the cache only (reproducible, no network)

Inputs (owned by the gold-set builder, read-only here):
    data/gold/gold_links.csv        labelled patent <-> record pairs (1 = true link, 0 = known non-link)
    data/gold/gold_patents.jsonl    the patents (title, abstract, claims, assignees, priority date, ...)
    data/aliases/company_aliases.csv

For every gold patent a family-like record is built, candidate records are retrieved from the live
registries exactly as the real pipeline would (sponsor names via the alias table, drug codes,
target + modality terms; see ``link.live``), and the same scorer as the synthetic run is applied.

Reported:
* end-to-end  - a gold pair is predicted positive iff its record was retrieved, survived blocking and
                the time gate, and scored >= link.min_confidence;
* scorer-only - every gold record is also fetched directly (by NCT id; SEC filings via full-text
                search on the program's codes) and the pair is scored without the retrieval step,
                separating retrieval failures from scoring failures;
* retrieval recall - was the gold record among the retrieved candidates at all;
* breakdowns by the gold rationale tag ([pos:licensee], [neg:before_priority], ...), source, window.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys

import numpy as np
import pandas as pd

from oncopatent.config import load_config
from oncopatent.io import df_to_markdown, read_json, setup_logging, write_json, write_report
from oncopatent.link import engine
from oncopatent.link.live import collect_records
from oncopatent.link.sources import CTGovSource, EdgarFTSSource, sec_frame, trials_frame
from oncopatent.link.stage import learned_model_path, link_cfg, load_reassignments, make_resolver

log = logging.getLogger(__name__)
TAG = re.compile(r"^\[(pos|neg):([a-z_]+)\]")


def load_gold(gold_dir) -> tuple[pd.DataFrame, pd.DataFrame]:
    links = pd.read_csv(gold_dir / "gold_links.csv", dtype=str)
    links["label"] = links["label"].astype(int)
    links["record_date"] = pd.to_datetime(links["record_date"])
    links["priority_date"] = pd.to_datetime(links["priority_date"])
    tags = links["rationale"].fillna("").str.extract(TAG)
    links["case"] = (tags[0] + ":" + tags[1]).fillna("unknown")
    with open(gold_dir / "gold_patents.jsonl", encoding="utf-8") as fh:
        pats = pd.DataFrame([json.loads(line) for line in fh if line.strip()])
    return links, pats


def gold_families(pats: pd.DataFrame) -> pd.DataFrame:
    """gold_patents.jsonl -> the columns of families.parquet the engine reads (family_id = publication number)."""
    return pd.DataFrame({
        "family_id": pats["publication_number"],
        "priority_date": pd.to_datetime(pats["priority_date"]),
        "assignees": pats["assignees"].apply(lambda a: list(a) if isinstance(a, list) else [a]),
        "title": pats["title"], "abstract": pats["abstract"], "claims": pats["claims"],
    })


def _sec_direct(edgar: EdgarFTSSource, row) -> tuple[dict, str] | None:
    """Find the gold SEC filing through full-text search on the program's codes (the FTS index has
    no lookup by accession number)."""
    y = int(row.record_date.year)
    for c in str(row.drug_codes or "").split(";"):
        c = c.strip()
        if not c:
            continue
        q = f'"{c}"'
        for h in edgar.search(q, startdt=f"{y}-01-01", enddt=f"{y}-12-31", max_pages=3):
            if (h.get("_source", {}).get("adsh") or h.get("_id", "").split(":")[0]) == row.record_id:
                return h, q
    return None


def _score_forced(gold: pd.DataFrame, fam, rec, resolver, lc, model) -> pd.DataFrame:
    """Score every gold pair whose record is known, bypassing blocking (time gate applied afterwards)."""
    rix = {(s, r): i for i, (s, r) in enumerate(zip(rec["source"], rec["record_id"]))}
    rows = []
    for g in gold.itertuples():
        i = rix.get((g.record_source, g.record_id))
        if i is None or g.publication_number not in set(fam["family_id"]):
            continue
        prio = fam.loc[fam["family_id"] == g.publication_number, "priority_date"].iloc[0]
        lag = (rec.loc[i, "record_date"] - prio).days / 365.25
        rows.append({"family_id": g.publication_number, "rix": rec.index[i], "via": "forced", "lag_years": lag})
    pairs = pd.DataFrame(rows)
    if pairs.empty:
        return pd.DataFrame(columns=engine.CANDIDATE_COLUMNS + engine.EXTRA_COLUMNS)
    return engine.score_candidates(pairs, fam, rec, resolver, {**lc, "time_prior": model["time_prior"]}, model["weights"])


def _metrics(df: pd.DataFrame, pred_col: str) -> dict:
    y = df["label"].to_numpy() == 1
    p = df[pred_col].to_numpy(bool)
    tp, fp, fn = int((p & y).sum()), int((p & ~y).sum()), int((~p & y).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
            "tp": tp, "fp": fp, "fn": fn, "tn": int((~p & ~y).sum()), "n": len(df)}


def models_to_compare(cfg) -> dict[str, dict]:
    lc = link_cfg(cfg)
    out = {"hand_set": {"weights": dict(lc["weights"]), "time_prior": dict(lc.get("time_prior") or {})}}
    p = learned_model_path(cfg)
    if p.exists():
        m = read_json(p)
        out["learned+lag_prior (synthetic)"] = {"weights": m["weights"], "time_prior": m["time_prior"]}
        cw = (m.get("per_split") or {}).get("company", {}).get("weights")
        if cw:
            out["learned_weights (synthetic), hand prior"] = {"weights": cw, "time_prior": dict(lc.get("time_prior") or {})}
    return out


def run_gold(cfg, offline: bool = False, retrieval: str = "live") -> dict:
    """retrieval: live = per-family queries (as measured so far); bulk = the corpus-scale path of
    ``link.bulk`` (all oncology CT.gov studies + lean EDGAR). Bulk results are written with a ``_bulk`` suffix."""
    from oncopatent.paths import Paths

    real = Paths(type(cfg)({**cfg, "project": {**cfg["project"], "dataset": "real"}})).ensure()
    gold_dir = real.gold
    if not (gold_dir / "gold_links.csv").exists() or not (gold_dir / "gold_patents.jsonl").exists():
        raise SystemExit(f"gold set not found in {gold_dir} (gold_links.csv, gold_patents.jsonl)")
    lc = link_cfg(cfg)
    thr = float(lc.get("min_confidence", 0.5))
    max_lag = float(lc.get("max_trial_lag_years", 12))
    window = int(cfg["labels"]["window_years"])
    gold, pats = load_gold(gold_dir)
    resolver = make_resolver(cfg, real.aliases_file, real.aliases_extra)
    fam = engine.family_features(gold_families(pats), None, resolver, reassignments=load_reassignments(cfg, real))
    ctgov = CTGovSource(real.cache / "ctgov", lc["ctgov"]["base_url"], int(lc["ctgov"].get("page_size", 100)),
                        float(lc["ctgov"].get("min_interval_s", 0.25)), offline=offline)
    edgar = EdgarFTSSource(real.cache / "sec", lc["sec"]["efts_url"], lc["sec"].get("user_agent"),
                           float(lc["sec"].get("min_interval_s", 0.15)), offline=offline)

    # ---- retrieval exactly as the real pipeline does it
    if retrieval == "bulk":
        from oncopatent.link.bulk import collect_sec_lean, fetch_trials_bulk

        bc = lc.get("bulk") or {}
        end = str(cfg.as_of)
        first = int(bc.get("first_year") or 2000)
        last = int(bc.get("last_year") or pd.Timestamp(end).year)
        trials_r = fetch_trials_bulk(ctgov, first, last, page_size=int(bc.get("ctgov_page_size", 1000)))
        sec_r, sq = collect_sec_lean(fam, resolver, edgar, str(bc.get("sec_start", "2001-01-01")), end,
                                     int(bc.get("sec_period_years", 5)))
        qlog = {"mode": "bulk", "n_trials": len(trials_r), "n_sec": len(sec_r), **sq}
    elif retrieval == "live":
        trials_r, sec_r, qlog = collect_records(fam, resolver, ctgov, edgar, max_lag,
                                                int((lc.get("live") or {}).get("max_pages", 3)))
    else:
        raise ValueError(f"retrieval must be live or bulk, got {retrieval!r}")
    sfx = "_bulk" if retrieval == "bulk" else ""
    retrieved = set(zip(["ctgov"] * len(trials_r), trials_r["nct_id"])) | set(zip(["sec"] * len(sec_r), sec_r["accession_no"]))

    # ---- direct fetch of every gold record (scorer-only analysis)
    direct_ct = [s for s in (ctgov.get(n) for n in sorted(set(gold.loc[gold.record_source == "ctgov", "record_id"]))) if s]
    direct_sec, sec_missing = [], []
    for row in gold[gold.record_source == "sec"].drop_duplicates("record_id").itertuples():
        hit = _sec_direct(edgar, row)
        if hit:
            direct_sec.append(hit)
        else:
            sec_missing.append(row.record_id)
            # fall back to the gold row's filer / date (features: the program codes the filing is known to name)
            direct_sec.append(({"accession_no": row.record_id, "company_name": row.record_sponsor, "form": None,
                                "filed_date": row.record_date.date().isoformat(), "cik": None,
                                "snippet": " ".join(str(row.drug_codes).split(";")),
                                "source_url": row.evidence_url_record}, None))
    trials_all = pd.concat([trials_r, trials_frame(direct_ct)], ignore_index=True).drop_duplicates("nct_id")
    from oncopatent.extract.trials import apply_trial_extractions, load_trial_extractions

    trials_all, _ = apply_trial_extractions(trials_all, load_trial_extractions(real))
    sec_all = sec_frame([*_raw_sec(sec_r), *direct_sec])
    rec = engine.records_frame(trials_all, sec_all, resolver)

    results, per_pair = {}, {}
    variants = {}
    for name, model in models_to_compare(cfg).items():
        variants[name] = (model, {})
        variants[name + " | CT.gov sponsor = current owner"] = (model, {"ctgov_sponsor_current_year": cfg.as_of.year})
    rec_retrieved = rec[[k in retrieved for k in zip(rec["source"], rec["record_id"])]]
    for vname, (model, extra) in variants.items():
        lcv = {**lc, **extra, "time_prior": model["time_prior"]}
        pairs = engine.generate_candidates(fam, rec_retrieved, resolver, max_lag)
        cands = engine.score_candidates(pairs, fam, rec_retrieved, resolver, lcv, model["weights"]) if len(pairs) else \
            pd.DataFrame(columns=engine.CANDIDATE_COLUMNS + engine.EXTRA_COLUMNS)
        forced = _score_forced(gold, fam, rec, resolver, lcv, model)
        g = gold.copy()
        key = list(zip(g.publication_number, g.record_source, g.record_id))
        ck = cands.set_index(["family_id", "source", "record_id"])["confidence"].to_dict()
        fk = forced.set_index(["family_id", "source", "record_id"])
        g["retrieved"] = [(s, r) in retrieved for _, s, r in key]
        g["candidate"] = [k in ck for k in key]
        g["confidence_e2e"] = [ck.get(k, np.nan) for k in key]
        g["pred_e2e"] = g["confidence_e2e"].fillna(0) >= thr
        g["confidence_scorer"] = [fk["confidence"].get(k, np.nan) for k in key]
        g["lag_years"] = (g["record_date"] - g["priority_date"]).dt.days / 365.25
        g["time_gate_ok"] = (g["lag_years"] > 0) & (g["lag_years"] <= max_lag)
        g["pred_scorer"] = (g["confidence_scorer"].fillna(0) >= thr) & g["time_gate_ok"]
        for c in ("assignee_score", "target_score", "modality_score", "drug_code_score", "time_score", "relation"):
            g[c] = [fk[c].get(k, np.nan) for k in key]
        # same evidence rules as the link stage (engine.link_mask)
        ev = engine.evidence_mask(g.fillna({c: 0.0 for c in ("assignee_score", "target_score", "drug_code_score")}), lc)
        g["pred_e2e"] &= ev
        g["pred_scorer"] &= ev
        res = {
            "end_to_end": _metrics(g, "pred_e2e"), "scorer_only": _metrics(g, "pred_scorer"),
            "retrieval_recall_positives": round(float(g.loc[g.label == 1, "retrieved"].mean()), 4),
            "candidate_recall_positives": round(float(g.loc[g.label == 1, "candidate"].mean()), 4),
            "by_source": {s: {"end_to_end": _metrics(d, "pred_e2e"), "scorer_only": _metrics(d, "pred_scorer"),
                              "retrieval_recall_positives": round(float(d.loc[d.label == 1, "retrieved"].mean()), 4)
                              if (d.label == 1).any() else None}
                          for s, d in g.groupby("record_source")},
            "by_case": (g.groupby("case").agg(n=("label", "size"), label=("label", "first"),
                                              retrieved=("retrieved", "mean"), pred_e2e=("pred_e2e", "mean"),
                                              pred_scorer=("pred_scorer", "mean"))
                        .round(3).reset_index().to_dict(orient="records")),
            "n_links_all_retrieved": int(engine.link_mask(cands, lc).sum()) if len(cands) else 0,
            "n_candidates_all_retrieved": len(cands),
        }
        pos = g[g.label == 1]
        res["window"] = {
            f"positives_within_{window}y": _metrics(pos[pos.lag_years <= window], "pred_scorer"),
            f"positives_beyond_{window}y": _metrics(pos[pos.lag_years > window], "pred_scorer"),
            "beyond_window_pairs": pos.loc[pos.lag_years > window, ["pair_id", "lag_years"]].round(2).to_dict(orient="records"),
            "excluded_by_max_trial_lag": pos.loc[pos.lag_years > max_lag, "pair_id"].tolist(),
        }
        results[vname] = res
        per_pair[vname] = g
    best = max(results, key=lambda k: (results[k]["end_to_end"]["f1"], results[k]["scorer_only"]["f1"]))
    metrics = {"threshold": thr, "n_pairs": len(gold), "n_positive": int(gold.label.sum()), "n_patents": len(pats),
               "retrieval": qlog, "sec_not_found_by_fts": sec_missing, "offline": offline, "variants": results,
               "best_variant": best}
    out = real.stage_artifacts("link")
    write_json(metrics, out / f"gold_metrics{sfx}.json")
    keep = ["pair_id", "label", "case", "publication_number", "record_source", "record_id", "record_sponsor", "lag_years",
            "retrieved", "candidate", "confidence_e2e", "confidence_scorer", "pred_e2e", "pred_scorer", "relation",
            "assignee_score", "target_score", "modality_score", "drug_code_score", "time_score"]
    for vname, g in per_pair.items():
        slug = re.sub(r"[^a-z0-9]+", "_", vname.lower()).strip("_")
        g[keep].to_csv(out / f"gold_pairs{sfx}__{slug}.csv", index=False)
    _report(cfg, real, metrics, per_pair, fam, sfx)
    return metrics


def _raw_sec(sec: pd.DataFrame) -> list[dict]:
    rows = []
    for r in sec.itertuples():
        rows.append({"accession_no": r.accession_no, "cik": r.cik, "company_name": r.company_name, "form": r.form,
                     "filed_date": pd.Timestamp(r.filed_date).date().isoformat() if pd.notna(r.filed_date) else None,
                     "snippet": r.snippet.replace("full-text match for", "") if r.snippet else "",
                     "source_url": r.source_url})
    return rows


def _report(cfg, real, metrics, per_pair, fam, sfx: str = "") -> None:
    rows = []
    for v, r in metrics["variants"].items():
        rows.append({"variant": v, "e2e P": r["end_to_end"]["precision"], "e2e R": r["end_to_end"]["recall"],
                     "e2e F1": r["end_to_end"]["f1"], "scorer P": r["scorer_only"]["precision"],
                     "scorer R": r["scorer_only"]["recall"], "scorer F1": r["scorer_only"]["f1"],
                     "retrieval R (pos)": r["retrieval_recall_positives"],
                     "links (all retrieved)": r["n_links_all_retrieved"]})
    best = metrics["best_variant"]
    g = per_pair[best]
    case = pd.DataFrame(metrics["variants"][best]["by_case"])
    src = pd.DataFrame([{"source": s, "e2e P": d["end_to_end"]["precision"], "e2e R": d["end_to_end"]["recall"],
                         "scorer P": d["scorer_only"]["precision"], "scorer R": d["scorer_only"]["recall"],
                         "retrieval R (pos)": d["retrieval_recall_positives"]}
                        for s, d in metrics["variants"][best]["by_source"].items()])
    errs = g[(g.pred_scorer != (g.label == 1)) | (g.pred_e2e != (g.label == 1))][
        ["pair_id", "label", "case", "publication_number", "record_id", "record_sponsor", "retrieved", "relation",
         "assignee_score", "target_score", "modality_score", "drug_code_score", "time_score", "confidence_scorer",
         "confidence_e2e"]]
    feats = fam[["family_id", "priority_date", "targets", "modality", "code_keys", "assignee_entities"]].copy()
    feats["targets"] = feats["targets"].apply(lambda t: ";".join(t[:4]))
    feats["code_keys"] = feats["code_keys"].apply(lambda t: ";".join(t[:4]))
    feats["assignee_entities"] = [";".join([e for e, _ in t] + [f"{e} (from {y})" for e, _, y in lo])
                                  for t, lo in zip(feats["assignee_entities"], fam["later_owners"])]
    w = metrics["variants"][best]["window"]
    body = f"""Real gold set: {metrics['n_pairs']} labelled pairs ({metrics['n_positive']} positive) on {metrics['n_patents']} patents.
Candidates retrieved live from ClinicalTrials.gov / EDGAR full-text search ({metrics['retrieval']}); every response
is cached under `data/real/cache/`, so `python -m oncopatent.link.gold --offline` reproduces this note without network.
Threshold {metrics['threshold']}. Best variant: **{best}**.

* **end-to-end**: pair predicted positive iff the record was retrieved, blocked, passed the time gate and scored >= threshold.
* **scorer-only**: the gold record is fetched directly and the pair scored without retrieval (separates retrieval from scoring).
* "CT.gov sponsor = current owner": CT.gov rewrites the lead sponsor to the current owner (Gilead on Immunomedics
  trials, BMS on the 2006 Medarex trial), so acquisition dates are evaluated at the as-of year for CT.gov sponsors.

## Variants

{df_to_markdown(pd.DataFrame(rows))}

## By gold case (best variant)

{df_to_markdown(case)}

## By source (best variant)

{df_to_markdown(src)}

## Window effects (best variant, scorer-only, positives)

Within {cfg['labels']['window_years']} years of priority: {w[f"positives_within_{cfg['labels']['window_years']}y"]}

Beyond: {w[f"positives_beyond_{cfg['labels']['window_years']}y"]} - pairs {w['beyond_window_pairs']}.
Excluded by `link.max_trial_lag_years`: {w['excluded_by_max_trial_lag'] or 'none'}.

## Errors (best variant)

{df_to_markdown(errs, max_rows=60)}

## Patent-side features (textmatch on title + abstract + claims)

{df_to_markdown(feats)}
"""
    write_report(real.report(f"03_linking_gold{sfx}.md"), "Milestone 3 - Linking: real gold-set evaluation"
                 + (" (bulk retrieval)" if sfx else ""), body,
                 {k: metrics[k] for k in ("threshold", "n_pairs", "n_positive", "best_variant")} |
                 {"best": {k: metrics["variants"][best][k] for k in ("end_to_end", "scorer_only", "retrieval_recall_positives")}})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m oncopatent.link.gold")
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="key=value")
    ap.add_argument("--offline", action="store_true", help="use cached responses only")
    ap.add_argument("--retrieval", choices=["live", "bulk"], default="live",
                    help="live = per-family queries; bulk = corpus-scale path used by the real link stage")
    args = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config, args.set)
    m = run_gold(cfg, offline=args.offline, retrieval=args.retrieval)
    print(json.dumps({"best_variant": m["best_variant"], **{k: {kk: v[kk] for kk in ("end_to_end", "scorer_only",
                     "retrieval_recall_positives")} for k, v in m["variants"].items()}}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
