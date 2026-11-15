"""Stage 2 - extraction: families -> structured facts per family (``paths.extractions``).

Modes (``extract.extractor``):

* ``rules``  - rule extractor on every family (free, deterministic).
* ``llm``    - LLM on the pilot sample (``extract.pilot_size`` families, seeded) or, once
  ``extract.allow_full_run: true``, on every family; rules for the rest.
* ``hybrid`` - rules everywhere, LLM only where the rules confidence is below
  ``extract.hybrid_confidence_threshold`` (restricted to the pilot sample until the full run is allowed).

Without an API key the LLM modes log a warning and fall back to rules (cached LLM responses are
still used). On the synthetic dataset every extractor is scored against the ground truth.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from oncopatent.config import REPO_ROOT
from oncopatent.extract import costs, evaluate, rules
from oncopatent.extract.llm import CHUNK_CAP, LLMExtractor, LLMSettings, llm_available
from oncopatent.io import df_to_markdown, read_parquet, write_json, write_parquet, write_report

log = logging.getLogger(__name__)

CONTRACT_COLUMNS = ["family_id", "targets", "modality", "payload", "linker", "indications", "claim_type",
                    "drug_codes", "extractor", "prompt_version", "valid"]

# Measured once on the synthetic dataset (seed 42, 5,771 oncology families) with the textmatch module as
# it was before Milestone 2 (context-free matchers on title + abstract + independent claims). Kept as a
# fixed reference so the report can show before/after (procedure: docs/extraction.md, "Evaluation").
BASELINE_V0_SYNTHETIC = {
    "n": 5771, "modality_acc": 0.9839, "claim_type_acc": 1.0, "payload_acc_adc": 0.7898,
    "payload_acc_adc_mentioned": 1.0, "linker_acc_adc": 0.7898, "targets_p": 0.8444, "targets_r": 0.9714,
    "targets_f1": 0.9034, "targets_exact": 0.7775, "any_target": 0.9874, "indications_p": 0.9885,
    "indications_r": 0.9639, "indications_f1": 0.9761, "indications_exact": 0.943, "codes_p": 0.9667,
    "codes_r": 0.9508, "codes_f1": 0.9587,
}
REAL_SIZES = {"per_1k": 1000, "real_150k": 150_000, "real_300k": 300_000}


def _row(fid: str, ext, extractor: str, prompt_version: str, valid: bool) -> dict:
    d = ext.model_dump()
    return {"family_id": str(fid), "targets": list(d["targets"]), "modality": d["modality"],
            "payload": d["payload"], "linker": d["linker"], "indications": list(d["indications"]),
            "claim_type": d["claim_type"], "drug_codes": list(d["drug_codes"]), "extractor": extractor,
            "prompt_version": prompt_version, "valid": bool(valid)}


def to_contract(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=CONTRACT_COLUMNS)
    for c in ("targets", "indications", "drug_codes"):
        df[c] = df[c].map(lambda v: [str(x) for x in v] if v is not None else [])
    df["payload"] = df["payload"].astype(object).where(df["payload"].notna(), None)
    df["linker"] = df["linker"].astype(object).where(df["linker"].notna(), None)
    df["valid"] = df["valid"].astype(bool)
    return df


def _family_rows(fams: pd.DataFrame) -> list[dict]:
    return [{"family_id": str(r.family_id), "title": r.title, "abstract": r.abstract,
             "independent_claims": list(r.independent_claims) if r.independent_claims is not None else []}
            for r in fams.itertuples(index=False)]


def run_rules(fams: pd.DataFrame, rcfg: rules.RulesConfig) -> tuple[list[dict], pd.DataFrame]:
    rows, details = [], []
    for r in fams.itertuples(index=False):
        res = rules.extract(r.title, r.abstract, r.independent_claims, rcfg)
        rows.append(_row(r.family_id, res.extraction, "rules", rules.RULES_VERSION, True))
        details.append({"family_id": str(r.family_id), "confidence": res.confidence,
                        "modality_conf": res.evidence["modality_conf"], "target_conf": res.evidence["target_conf"],
                        "claim_type_evidence": res.evidence["claim_type_evidence"],
                        "inferred_targets": list(res.evidence["inferred_targets"]),
                        "borderline_targets": list(res.evidence["borderline_targets"]),
                        "target_scores": json.dumps(res.target_scores), "modality_scores": json.dumps(res.modality_scores)})
    return rows, pd.DataFrame(details)


def _rules_key(fams: pd.DataFrame, rcfg: rules.RulesConfig) -> str:
    """Identity of a rules pass: rules version + settings + the exact family texts."""
    h = hashlib.sha256(f"{rules.RULES_VERSION}|{rcfg!r}".encode())
    cols = [c for c in ("family_id", "title", "abstract", "claims") if c in fams.columns]
    h.update(pd.util.hash_pandas_object(fams[cols].astype(str), index=False).to_numpy().tobytes())
    return h.hexdigest()[:20]


def run_rules_cached(fams: pd.DataFrame, rcfg: rules.RulesConfig, art: Path) -> tuple[list[dict], pd.DataFrame]:
    """Rules on every family, reused across runs while families and rules are unchanged.

    On the real corpus a rules pass takes ~40 min; chunked LLM runs would otherwise repeat it every time.
    """
    key = _rules_key(fams, rcfg)
    rows_p, det_p, meta_p = art / "rules_rows.parquet", art / "rules_details.parquet", art / "rules_meta.json"
    if rows_p.exists() and det_p.exists() and meta_p.exists():
        try:
            if json.loads(meta_p.read_text(encoding="utf-8")).get("key") == key:
                log.info("rules results reused (%s, key %s)", rules.RULES_VERSION, key)
                return pd.read_parquet(rows_p).to_dict("records"), pd.read_parquet(det_p)
        except (OSError, json.JSONDecodeError):
            pass
    log.info("rules extractor (%s) on %d families ...", rules.RULES_VERSION, len(fams))
    rule_rows, details = run_rules(fams, rcfg)
    write_parquet(to_contract(rule_rows), rows_p)
    write_parquet(details, det_p)
    write_json({"key": key, "rules_version": rules.RULES_VERSION, "n_families": len(fams)}, meta_p)
    return rule_rows, details


def priority_order(family_ids: list[str], rule_rows: list[dict], fams: pd.DataFrame, seed: int) -> list[str]:
    """Order for a full (chunked) LLM run: the families that matter most first.

    Tier 0: the rules found a drug code or a target (drug programmes; these feed linking and labels).
    Tier 1: English independent claims available (richest input).
    Tier 2: the rest.
    Within a tier the order is a seeded shuffle, so a partial run covers all years and assignees evenly.
    """
    rr = {r["family_id"]: r for r in rule_rows}
    has_claims = dict(zip(fams["family_id"].astype(str), fams["claims"].notna())) if "claims" in fams else {}

    def _len(v) -> int:  # lists, or numpy arrays when the rows come back from the parquet rules cache
        return 0 if v is None else len(v)

    def tier(f: str) -> int:
        r = rr.get(f) or {}
        if _len(r.get("drug_codes")) or _len(r.get("targets")):
            return 0
        return 1 if has_claims.get(f, False) else 2

    ids = np.array(list(map(str, family_ids)))
    shuffle = np.random.default_rng(seed).permutation(len(ids))
    tiers = np.array([tier(f) for f in ids])
    return ids[np.lexsort((shuffle, tiers))].tolist()


def pilot_sample(family_ids: list[str], size: int, seed: int) -> list[str]:
    ids = np.array(sorted(map(str, family_ids)))
    if size >= len(ids):
        return ids.tolist()
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(ids, size=int(size), replace=False).tolist())


def select_llm_families(mode: str, family_ids: list[str], conf: pd.Series, cfg) -> tuple[list[str], str]:
    e = cfg.get("extract", {}) or {}
    if mode == "rules":
        return [], "none"
    full = bool(e.get("allow_full_run", False))
    scope_ids = list(map(str, family_ids)) if full else pilot_sample(family_ids, int(e.get("pilot_size", 500)), cfg.seed)
    scope = "full" if full else "pilot"
    if mode == "hybrid":
        thr = float(e.get("hybrid_confidence_threshold", 0.85))
        low = set(conf[conf < thr].index.astype(str))
        scope_ids = [f for f in scope_ids if f in low]
        scope += f"+hybrid(conf<{thr})"
    elif mode != "llm":
        raise ValueError(f"extract.extractor must be rules | llm | hybrid, got {mode!r}")
    return scope_ids, scope


def _spend_log_path(cfg) -> Path:
    p = Path(cfg.get("extract.spend_log", "docs/spend_log.csv"))
    return p if p.is_absolute() else REPO_ROOT / p


def build_cost_model(cfg, meter_summary: dict, est: dict, n_families: int, hybrid_fraction: float | None) -> dict:
    s = LLMSettings.from_config(cfg)
    e = cfg.get("extract", {}) or {}
    measured = bool(meter_summary.get("families_measured"))
    if measured:
        user = meter_summary["mean_user_tokens_per_family"]
        system = meter_summary["mean_input_tokens_per_family"] - user
        out = meter_summary["mean_output_tokens_per_family"]
        src = f"measured over {meter_summary['families_measured']} families (API usage, incl. cached responses)"
    else:
        user, system = est["user_tokens"], est["system_tokens"]
        out = float(e.get("assumed_output_tokens", 200))
        src = (f"estimated (no API key): chars/{costs.CHARS_PER_TOKEN} for input, {out:.0f} output tokens assumed "
               f"(JSON ~110-150 tokens + low-effort thinking); replace with the pilot's measured numbers")
    system = max(system, 0.0)
    sizes = {"per_1k": 1000, "this_dataset": n_families, "real_150k": 150_000, "real_300k": 300_000}
    synthetic_text = costs.cost_model(s.model, user, system, out, sizes, src, s.pricing)
    real_user = float(e.get("real_data_user_tokens", 1250))
    real = {}
    for name, ut in (("low", real_user * 0.5), ("typical", real_user), ("high", real_user * 2)):
        real[name] = costs.cost_model(s.model, ut, system, out, REAL_SIZES,
                                      f"assumed {ut:.0f} user tokens/family for real abstracts + independent claims",
                                      s.pricing)
    model = {"synthetic_text": synthetic_text, "real_text_scenarios": real}
    if hybrid_fraction is not None:
        model["hybrid_real_typical"] = costs.cost_model(
            s.model, real_user, system, out, REAL_SIZES,
            f"typical real-text tokens, LLM on the {hybrid_fraction:.1%} lowest-confidence families "
            "(fraction measured on synthetic text; expect a larger share on real text)", s.pricing,
            llm_fraction=hybrid_fraction)
    return model


def _metrics_table(cols: dict[str, dict]) -> str:
    keys = ["n", "modality_acc", "claim_type_acc", "payload_acc_adc", "payload_acc_adc_mentioned", "linker_acc_adc",
            "targets_p", "targets_r", "targets_f1", "targets_exact", "any_target", "indications_p", "indications_r",
            "indications_f1", "indications_exact", "codes_p", "codes_r", "codes_f1"]
    rows = []
    for k in keys:
        row = {"metric": k}
        for name, m in cols.items():
            v = m.get(k) if m else None
            row[name] = "-" if v is None else (f"{int(v):,}" if k == "n" else f"{v:.3f}")
        rows.append(row)
    return df_to_markdown(pd.DataFrame(rows))


def _confusion_md(conf: dict) -> str:
    labels = [lab for lab in conf["labels"] if sum(conf["rows_true_cols_pred"][lab].values())]
    used = [lab for lab in conf["labels"] if any(conf["rows_true_cols_pred"][g][lab] for g in labels)]
    rows = [{"true \\ pred": g, **{p: conf["rows_true_cols_pred"][g][p] for p in used}} for g in labels]
    return df_to_markdown(pd.DataFrame(rows))


def synthetic_spotcheck_selftest(sample_csv: Path, truth: pd.DataFrame, out: Path) -> dict:
    """Fill the spot-check sample's gold columns from the synthetic truth and score it (tooling self-test)."""
    df = pd.read_csv(sample_csv, dtype=str, keep_default_na=False)
    t = truth.set_index("family_id")
    df = df[df.family_id.isin(t.index)].copy()
    j = lambda v: "|".join(map(str, v)) if v is not None else ""  # noqa: E731
    df["annotated"] = "1"
    df["gold_targets"] = df.family_id.map(lambda f: j(t.at[f, "true_targets"]))
    df["gold_indications"] = df.family_id.map(lambda f: j(t.at[f, "true_indications"]))
    df["gold_drug_codes"] = df.family_id.map(lambda f: j(t.at[f, "true_drug_codes"]))
    df["gold_modality"] = df.family_id.map(lambda f: t.at[f, "true_modality"])
    df["gold_claim_type"] = df.family_id.map(lambda f: t.at[f, "true_claim_type"])
    df["gold_payload"] = df.family_id.map(lambda f: t.at[f, "true_payload"] or "")
    df["gold_linker"] = df.family_id.map(lambda f: t.at[f, "true_linker"] or "")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8")
    return evaluate.score_spotcheck(out)


def run(cfg, client=None) -> dict:
    """Run the stage. ``client`` injects an Anthropic-compatible client (tests); default = real SDK if a key is set."""
    paths = cfg.paths.ensure()
    fams = read_parquet(paths.families)
    e = cfg.get("extract", {}) or {}
    mode = str(e.get("extractor", "rules"))
    settings = LLMSettings.from_config(cfg)
    rcfg = rules.RulesConfig.from_config(cfg)
    art = paths.stage_artifacts("extract")

    # ---- 1. rules on everything (also the fallback and the hybrid router)
    rule_rows, details = run_rules_cached(fams, rcfg, art)
    conf = details.set_index("family_id")["confidence"]

    # ---- 2. LLM subset
    llm_ids, scope = select_llm_families(mode, fams.family_id.astype(str).tolist(), conf, cfg)
    if scope.startswith("full"):
        llm_ids = priority_order(llm_ids, rule_rows, fams, cfg.seed)
    frows = {r["family_id"]: r for r in _family_rows(fams)}
    llm_results: dict = {}
    llm_status = "not requested"
    extractor = None
    if llm_ids:
        has_key = client is not None or llm_available(settings)
        extractor = LLMExtractor(settings, paths.extraction_cache, client=client)
        if not has_key:
            need = "the Claude Code CLI (logged in)" if settings.subscription else "ANTHROPIC_API_KEY"
            what = "Claude Code CLI" if settings.subscription else "API key"
            log.warning("extract.extractor=%s but %s is not available: falling back to the rules extractor "
                        "(only already-cached LLM responses for %s/%s are used). Provide it to run the LLM %s.",
                        mode, need, settings.prompt_version, settings.model, scope)
            llm_status = f"fallback: no {what} (cache-only)"
        else:
            llm_status = f"running ({scope})"
        if scope.startswith("pilot") and not bool(e.get("allow_full_run", False)):
            log.info("full LLM run is gated (extract.allow_full_run=false): LLM limited to the %d-family pilot", len(llm_ids))
        llm_results = extractor.extract_many([frows[f] for f in llm_ids])
        n_ok = sum(1 for r in llm_results.values() if r.valid)
        if has_key:
            llm_status = f"ran on {scope}: {n_ok}/{len(llm_ids)} valid"
            left = sum(1 for r in llm_results.values() if r.error == CHUNK_CAP)
            if left:
                llm_status += f"; {left} not yet reached (chunk cap {settings.max_new_per_run})"
        elif n_ok:
            llm_status += f"; {n_ok} cached LLM extractions reused"

    # ---- 3. merge -> contract
    out_rows = []
    llm_tag = f"llm:{settings.model}"
    rules_by_id = {r["family_id"]: r for r in rule_rows}
    for fid, rr in rules_by_id.items():
        res = llm_results.get(fid)
        if res is not None and res.valid and res.extraction is not None:
            out_rows.append(_row(fid, res.extraction, llm_tag, settings.prompt_version, True))
        elif res is not None and res.attempts > 0 and not res.valid and (res.error or "").startswith("model declined"):
            out_rows.append(rr)  # usage-policy refusal: the rules values stand, unflagged
        elif res is not None and res.attempts > 0 and not res.valid:
            # LLM answered but never validated: keep the rules values, flag the row
            out_rows.append({**rr, "extractor": llm_tag, "prompt_version": settings.prompt_version, "valid": False})
        else:
            out_rows.append(rr)
    out = to_contract(out_rows)
    write_parquet(out, paths.extractions)

    meter = extractor.meter.summary() if extractor else {}
    if meter.get("usd", 0) > 0:
        via = "Claude subscription via claude -p" if settings.subscription else "API"
        item = (f"extraction {scope} ({cfg.dataset}): {meter['calls']} calls ({via}), {settings.model}, prompt "
                f"{settings.prompt_version}; {meter['input_tokens']} in + {meter['cache_read_tokens']} cache-read + "
                f"{meter['cache_write_tokens']} cache-write + {meter['output_tokens']} out tokens")
        if settings.subscription:
            # no per-token billing: log $0 and record the API-equivalent cost for comparison
            item += f"; API-equivalent {meter['usd']:.4f} USD (notional)"
            costs.append_spend(_spend_log_path(cfg), item, 0.0)
        else:
            costs.append_spend(_spend_log_path(cfg), item, meter["usd"])
        log.info("%s %.4f USD appended to %s", "notional" if settings.subscription else "spend", meter["usd"],
                 _spend_log_path(cfg))

    # ---- 4. evaluation
    metrics: dict = {"dataset": cfg.dataset, "n_families": len(out), "extractor_mode": mode, "llm_scope": scope,
                     "llm_status": llm_status, "rules_version": rules.RULES_VERSION,
                     "prompt_version": settings.prompt_version, "model": settings.model,
                     "extractor_counts": out.extractor.value_counts().to_dict(),
                     "valid_fraction": float(out.valid.mean()), "llm_usage": meter,
                     "rules_confidence": {"mean": float(conf.mean()),
                                          "quantiles": {str(q): float(conf.quantile(q)) for q in (0.05, 0.25, 0.5, 0.75)}}}
    truth_path = paths.synthetic_dir / "truth_families.parquet"
    evals: dict[str, dict] = {}
    if truth_path.exists():
        truth = pd.read_parquet(truth_path)
        naive_rows = [_row(r.family_id, rules.extract_naive(r.title, r.abstract, r.independent_claims), "naive", "naive", True)
                      for r in fams.itertuples(index=False)]
        full = {"naive": evaluate.evaluate_synthetic(to_contract(naive_rows), truth, fams),
                "rules": evaluate.evaluate_synthetic(to_contract(rule_rows), truth, fams),
                "final": evaluate.evaluate_synthetic(out, truth, fams)}
        llm_ok = [f for f, r in llm_results.items() if r.valid]
        if llm_ok:
            sub = set(llm_ok)
            full["llm_subset"] = evaluate.evaluate_synthetic(out[out.family_id.isin(sub)], truth, fams)
            full["rules_on_llm_subset"] = evaluate.evaluate_synthetic(
                to_contract([r for r in rule_rows if r["family_id"] in sub]), truth, fams)
        evals = {k: evaluate.headline(v) for k, v in full.items()}
        metrics["synthetic_eval"] = {"baseline_v0": BASELINE_V0_SYNTHETIC, **evals}
        metrics["synthetic_eval_detail"] = full
        cal = evaluate.confidence_calibration(to_contract(rule_rows), truth, conf.reindex(out.family_id).reset_index(drop=True))
        metrics["rules_confidence_calibration"] = cal
    thr = float(e.get("hybrid_confidence_threshold", 0.85))
    hybrid_fraction = float((conf < thr).mean())
    metrics["hybrid"] = {"threshold": thr, "fraction_routed_to_llm": hybrid_fraction}
    if truth_path.exists():
        truth_onc = truth[truth.is_oncology.astype(bool)]
        rr = to_contract(rule_rows)
        lo_ids = set(conf[conf < thr].index)
        for name, ids in (("kept_by_rules", set(conf.index) - lo_ids), ("routed_to_llm", lo_ids)):
            if ids:
                metrics["hybrid"][f"rules_metrics_{name}"] = evaluate.headline(
                    evaluate.evaluate_synthetic(rr[rr.family_id.isin(ids)], truth_onc, fams))
        inf = details[details.inferred_targets.map(len) > 0].merge(truth_onc[["family_id", "true_targets"]], on="family_id")
        metrics["cd3_partner_rule"] = {"n_inferred": len(inf), "precision": float(
            np.mean([set(a) <= set(b) for a, b in zip(inf.inferred_targets, inf.true_targets)])) if len(inf) else None}

    refused = sorted(f for f, r in llm_results.items() if (r.error or "").startswith("model declined"))
    if refused:
        answered = sum(1 for r in llm_results.values() if r.valid) + len(refused)
        metrics["refusals"] = refusal_summary(refused, out, fams, answered)

    est_tokens = _estimate_tokens(settings, list(frows.values()))
    metrics["cost_model"] = build_cost_model(cfg, meter, est_tokens, len(out), hybrid_fraction)

    # ---- 5. spot-check (hand annotation; never overwritten)
    sc_path = paths.data / "annotation" / "extraction_spotcheck.csv"
    sc_path, created = evaluate.write_spotcheck(sc_path, fams, out, int(e.get("spot_check_size", 100)), cfg.seed)
    metrics["spotcheck"] = {"file": str(sc_path), "created_now": created, **evaluate.score_spotcheck(sc_path)}
    if truth_path.exists():
        metrics["spotcheck_selftest_synthetic"] = synthetic_spotcheck_selftest(
            sc_path, pd.read_parquet(truth_path), art / "spotcheck_autogold.csv")

    write_json(metrics, art / "metrics.json")
    write_report(paths.report("02_extraction.md"), "Milestone 2 — Extraction", _report_body(cfg, metrics, evals))
    return {k: metrics[k] for k in ("n_families", "extractor_mode", "llm_status", "extractor_counts", "valid_fraction")} | {
        "headline": evals.get("final", {}), "usd_per_1k_families": metrics["cost_model"]["real_text_scenarios"]["typical"]["usd_per_1k_families"]}


# topics that the usage-policy classifier tends to block in oncology patents (toxin and virus engineering)
REFUSAL_THEMES = {"toxin": r"toxin", "virus or viral vector": r"virus|viral", "vaccine": r"vaccin",
                  "oncolytic": r"oncolytic", "mentions cancer or tumour": r"cancer|tumou?r|neoplas|carcinom"}


def refusal_summary(refused: list[str], out: pd.DataFrame, fams: pd.DataFrame, answered: int, n_examples: int = 6) -> dict:
    """What the model declined: count, rate among answered families, rules modality mix, theme shares, example titles."""
    ids = set(refused)
    txt = fams[fams.family_id.isin(ids)].sort_values("family_id")
    t = (txt.title.fillna("") + " " + txt.abstract.fillna("")).str.lower()
    return {"n": len(refused), "rate": len(refused) / max(answered, 1),
            "rules_modality": out[out.family_id.isin(ids)].modality.value_counts().head(6).to_dict(),
            "themes": {k: float(t.str.contains(pat, regex=True).mean()) for k, pat in REFUSAL_THEMES.items()},
            "examples": [str(x) for x in txt.title.dropna().head(n_examples)]}


def _estimate_tokens(settings: LLMSettings, rows: list[dict]) -> dict:
    from oncopatent.extract.llm import load_prompt

    p = load_prompt(settings.prompt_version)
    n = max(len(rows), 1)
    chars = sum(len(p.render_user(r.get("abstract"), r.get("independent_claims"),
                                  r.get("title") if settings.include_title else None)) for r in rows)
    return {"user_tokens": chars / n / costs.CHARS_PER_TOKEN, "system_tokens": len(p.system) / costs.CHARS_PER_TOKEN}


def _cd3_caveat(m: dict) -> str:
    c = m.get("cd3_partner_rule") or {}
    acc = f"right for {c['precision']:.0%} of {c['n_inferred']} inferences on synthetic data" if c.get("precision") is not None else "unmeasured here"
    return ("- The CD3E partner rule (a bispecific that \"redirects T cells\" but names one antigen gets CD3E) is a prior: "
            f"{acc}. Inferred partners are flagged in `rules_details.parquet` (`inferred_targets`) and lower the "
            "rules confidence, so hybrid mode sends them to the LLM.")


def _fmt_usd(x: float) -> str:
    return f"${x:,.2f}" if x >= 1 else f"${x:.4f}"


def _report_body(cfg, m: dict, evals: dict) -> str:
    cm = m["cost_model"]
    st = cm["synthetic_text"]
    lines = [
        f"Dataset **{cfg.dataset}**, {m['n_families']:,} families. Extractor mode `{m['extractor_mode']}` "
        f"(LLM scope: {m['llm_scope']}; status: {m['llm_status']}). Rules `{m['rules_version']}`, "
        f"prompt `{m['prompt_version']}`, model `{m['model']}`.",
        "",
        "Rows by extractor: " + ", ".join(f"`{k}` {v:,}" for k, v in m["extractor_counts"].items())
        + f"; valid fraction {m['valid_fraction']:.3f}.",
        "",
    ]
    if "synthetic_eval" in m:
        se = m["synthetic_eval"]
        cols = {"v0 baseline": se["baseline_v0"], "naive (new matchers)": se.get("naive"), "rules v2": se.get("rules")}
        if "llm_subset" in se:
            cols["rules (LLM subset)"] = se["rules_on_llm_subset"]
            cols["LLM (subset)"] = se["llm_subset"]
        cols["final output"] = se.get("final")
        lines += [
            "## Accuracy on synthetic ground truth",
            "",
            "Oncology families only. Accuracy for modality, claim type, payload/linker (true ADCs); "
            "micro precision/recall/F1 and exact-set match for targets, indications and drug codes. "
            "`v0 baseline` is the pre-Milestone-2 matcher run on the concatenated text; `naive` uses the improved "
            "matchers without context handling; `rules v2` adds position weighting, negation/contrast/background cues, "
            "biomarker qualifiers and the bispecific CD3 partner rule.",
            "",
            _metrics_table(cols),
            "",
            "### Modality confusion (rules v2; rows = truth)",
            "",
            _confusion_md(m["synthetic_eval_detail"]["rules"]["modality_confusion"]),
            "",
            "### Rules confidence vs correctness (modality and exact target set both correct)",
            "",
            df_to_markdown(pd.DataFrame(m["rules_confidence_calibration"])),
            "",
        ]
    h = m["hybrid"]
    lines += [
        "## Hybrid routing",
        "",
        f"At confidence threshold {h['threshold']}, {h['fraction_routed_to_llm']:.1%} of families would go to the LLM.",
    ]
    if "rules_metrics_routed_to_llm" in h and "rules_metrics_kept_by_rules" in h:
        k, r = h["rules_metrics_kept_by_rules"], h["rules_metrics_routed_to_llm"]
        lines.append(f"Rules exact-target accuracy on synthetic text: {k['targets_exact']:.3f} on the kept families "
                     f"(n={k['n']:,}) vs {r['targets_exact']:.3f} on the routed ones (n={r['n']:,}).")
        if r["n"] < 30:
            lines.append("Too few families are routed on synthetic text to judge the router; real text will route far more.")
        lines.append("Most remaining synthetic errors are generator label noise (see caveats), which no confidence "
                     "score can detect, so on this dataset the router mainly picks up inferred CD3E partners and "
                     "claims with no recognised claim-type phrase.")
    lines += ["", "## Cost model", "",
              f"Model `{st['model']}` at ${st['pricing_usd_per_mtok']['input']}/MTok input, "
              f"${st['pricing_usd_per_mtok']['output']}/MTok output, cache reads ${st['pricing_usd_per_mtok']['cache_read']}/MTok "
              f"(pricing as of {st['pricing_as_of']}). The shared system prompt (~{st['tokens_per_family']['system_cached']:.0f} tokens) "
              "is read from the prompt cache; each family pays its user turn plus output.",
              "", f"Token source: {st['token_source']}.", ""]
    rows = [{"scenario": "synthetic text (this dataset)", "user tok": f"{st['tokens_per_family']['user_input']:.0f}",
             "out tok": f"{st['tokens_per_family']['output']:.0f}", "$/1k fam": _fmt_usd(st["usd_per_1k_families"]),
             "$/1k batch": _fmt_usd(st["usd_per_1k_families_batch"]),
             f"{st['totals']['this_dataset']['families']:,} fam": _fmt_usd(st["totals"]["this_dataset"]["usd"]),
             "150k": _fmt_usd(st["totals"]["real_150k"]["usd"]), "300k": _fmt_usd(st["totals"]["real_300k"]["usd"]),
             "300k batch": _fmt_usd(st["totals"]["real_300k"]["usd_batch"])}]
    for name, c in cm["real_text_scenarios"].items():
        rows.append({"scenario": f"real text, {name}", "user tok": f"{c['tokens_per_family']['user_input']:.0f}",
                     "out tok": f"{c['tokens_per_family']['output']:.0f}", "$/1k fam": _fmt_usd(c["usd_per_1k_families"]),
                     "$/1k batch": _fmt_usd(c["usd_per_1k_families_batch"]),
                     f"{st['totals']['this_dataset']['families']:,} fam": "-",
                     "150k": _fmt_usd(c["totals"]["real_150k"]["usd"]), "300k": _fmt_usd(c["totals"]["real_300k"]["usd"]),
                     "300k batch": _fmt_usd(c["totals"]["real_300k"]["usd_batch"])})
    if "hybrid_real_typical" in cm:
        c = cm["hybrid_real_typical"]
        rows.append({"scenario": f"hybrid, real typical ({c['llm_fraction']:.0%} to LLM)",
                     "user tok": f"{c['tokens_per_family']['user_input']:.0f}", "out tok": f"{c['tokens_per_family']['output']:.0f}",
                     "$/1k fam": _fmt_usd(c["usd_per_1k_families"]), "$/1k batch": _fmt_usd(c["usd_per_1k_families_batch"]),
                     f"{st['totals']['this_dataset']['families']:,} fam": "-",
                     "150k": _fmt_usd(c["totals"]["real_150k"]["usd"]), "300k": _fmt_usd(c["totals"]["real_300k"]["usd"]),
                     "300k batch": _fmt_usd(c["totals"]["real_300k"]["usd_batch"])})
    lines += [df_to_markdown(pd.DataFrame(rows)), "",
              "Batch = Message Batches API (50% off; not implemented in the stage yet, the synchronous path is). "
              "Real-text token counts are assumptions until the pilot runs on real data: real independent claims are "
              "far longer than the synthetic templates.", ""]
    u = m.get("llm_usage") or {}
    if u.get("calls") or u.get("cache_hits"):
        lines += ["## LLM run", "", f"{u.get('calls', 0)} API calls, {u.get('cache_hits', 0)} cache hits, "
                  f"{u.get('failures', 0)} failures, {u.get('validation_retries', 0)} validation retries, "
                  f"{u.get('retries', 0)} backoffs; spend this run ${u.get('usd', 0):.4f}.", ""]
    rf = m.get("refusals")
    if rf:
        lines += ["## Usage-policy refusals", "",
                  f"The model's usage-policy classifier declined {rf['n']:,} families ({rf['rate']:.2%} of those the LLM "
                  "answered). A refusal is cached once and never resent; those families keep their rules extraction "
                  "(`extractor = rules`). The refused set is not a random sample: it is concentrated in toxin and virus "
                  "engineering (dual-use biology), much of it only loosely oncology.", "",
                  "Share of refused families whose title or abstract mentions: "
                  + "; ".join(f"{k} {v:.0%}" for k, v in rf["themes"].items()) + ".", "",
                  "Rules modality of the refused families: "
                  + ", ".join(f"`{k}` {v:,}" for k, v in rf["rules_modality"].items()) + ".", "",
                  "Consequence: LLM coverage is thinner for immunotoxins, toxin payloads and oncolytic or vector-based "
                  "products, so modality and target counts in those classes lean on the rules. Tightening the oncology "
                  "filter would remove most refusals at the source (many are non-oncology toxins and veterinary vaccines).",
                  "", "Examples: " + "; ".join(f"\"{x}\"" for x in rf["examples"]) + ".", ""]
    sc = m["spotcheck"]
    lines += ["## Spot-check (hand annotation)", "",
              f"Sample file: `{sc['file']}` ({sc.get('n_rows', 0)} rows, {sc.get('n_annotated', 0)} annotated). "
              "Fill the `gold_*` columns (lists `|`-separated, empty = none), set `annotated=1`, rerun the stage.", ""]
    if sc.get("n_annotated"):
        lines += [f"Hand-annotated: modality accuracy {sc['modality_accuracy']:.3f} "
                  f"(95% CI {sc['modality_accuracy_95ci'][0]:.2f}-{sc['modality_accuracy_95ci'][1]:.2f}), "
                  f"targets F1 {sc['targets']['f1']:.3f}, indications F1 {sc['indications']['f1']:.3f}.", ""]
    if "spotcheck_selftest_synthetic" in m:
        s = m["spotcheck_selftest_synthetic"]
        lines += [f"Tooling self-test on synthetic data (gold filled from truth): n={s['n_annotated']}, modality "
                  f"{s['modality_accuracy']:.3f} (95% CI {s['modality_accuracy_95ci'][0]:.2f}-{s['modality_accuracy_95ci'][1]:.2f}), "
                  f"targets F1 {s['targets']['f1']:.3f}. A 100-record sample gives roughly ±5-10 points of uncertainty.", ""]
    lines += [
        "## Caveats",
        "",
        "- The synthetic abstracts and claims are template-generated. Phrasing, claim structure and length are far more "
        "regular than in real patents, so these numbers are an upper bound for the rules and say little about real-data "
        "accuracy. Real accuracy has to come from the hand-annotated spot-check.",
        "- Claim type scores 1.000 only because each synthetic first claim opens with a template phrase "
        "(\"A method of treating\", \"A pharmaceutical formulation comprising\"). Real claim sets mix preambles, "
        "product-by-process and Markush claims; expect clearly lower accuracy.",
        "- Payload/linker accuracy is capped by the text: about one ADC in five never names its payload in the abstract "
        "or independent claims (follow-on method/formulation filings). On ADCs whose text names it, accuracy is "
        "reported separately (`payload_acc_adc_mentioned`).",
        "- About 90 remaining target false positives are PDCD1 in combination families: claim 1 recites \"in combination "
        "with an anti-PD-1 antibody\", but the generator leaves PDCD1 out of the truth in ~18% of combination families. "
        "That is label noise in the generator, not an extraction error, and it caps exact-set accuracy at about 0.99.",
        _cd3_caveat(m),
        "- Drug codes are rare (about 4% of families); their precision and recall rest on a few hundred codes.",
    ]
    return "\n".join(lines)
