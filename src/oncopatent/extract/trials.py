"""Stage ``extract_trials`` - LLM targets / modality / development codes for ClinicalTrials.gov studies.

Why: CT.gov records rarely state a molecular target (text matching finds one for ~18% of real trials),
so a patent-to-trial link could only rest on "same sponsor, trial within the window". At corpus scale
that links a big sponsor's (or a university's) every patent to every one of its trials. With the
investigational agent's target known on the trial side, the linker can require a program match
(``link.require_program_evidence``).

Input: ``trial_llm_inputs.parquet`` (nct_id + rendered text), built from the raw CT.gov bulk download
(``data/{ds}/cache/ctgov``, the same studies the link stage reads) or, without that cache, from the
synthetic raw trials. The file is portable: copy it to the homelab worker instead of the CT.gov cache.

Scope: interventional studies with a drug-like intervention (drug, biological, genetic, combination
product); trials with a party-matched link candidate first. Chunked like the patent extraction
(``extract.trials.max_new_per_run``); answers are cached per (nct_id, prompt version, model).

Output: ``trial_extractions.parquet`` (valid LLM answers only). The link stage overrides the
text-matched trial targets / modality with these and adds the codes (``apply_trial_extractions``).
"""

from __future__ import annotations

import logging
from xml.sax.saxutils import escape

import pandas as pd
from pydantic import BaseModel, ValidationError

from oncopatent.extract import costs
from oncopatent.extract.llm import (
    CHUNK_CAP,
    InvalidOutput,
    LLMExtractor,
    LLMSettings,
    llm_available,
    normalize_codes,
)
from oncopatent.io import read_parquet, write_json, write_parquet, write_report
from oncopatent.vocab import MODALITIES

log = logging.getLogger(__name__)

TRIAL_MODALITIES = [*MODALITIES, "none"]
FIELDS = ("targets", "modality", "drug_codes")
LLM_INTERVENTION_TYPES = {"DRUG", "BIOLOGICAL", "GENETIC", "COMBINATION_PRODUCT"}
OUT_COLUMNS = ["nct_id", "targets", "modality", "drug_codes", "extractor", "prompt_version"]
# text budget per trial (characters): enough for the agent, short enough to keep calls cheap
MAX_SUMMARY, MAX_IV_DESC, MAX_IVS, MAX_ARMS, MAX_ARM_DESC = 1500, 300, 12, 8, 250


# ----------------------------------------------------------------------------- rendering
def _clip(s: str | None, n: int) -> str:
    s = " ".join(str(s or "").split())
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def render_study(study: dict) -> str:
    """Raw CT.gov v2 study -> the user turn of prompt trial-v1."""
    ps = study.get("protocolSection", {}) or {}
    idm = ps.get("identificationModule", {}) or {}
    aim = ps.get("armsInterventionsModule", {}) or {}
    cm = ps.get("conditionsModule", {}) or {}
    desc = ps.get("descriptionModule", {}) or {}
    parts = [f"<title>{escape(_clip(idm.get('briefTitle'), 400))}</title>"]
    if idm.get("officialTitle") and idm.get("officialTitle") != idm.get("briefTitle"):
        parts.append(f"<official_title>{escape(_clip(idm.get('officialTitle'), 600))}</official_title>")
    ivs = []
    for iv in (aim.get("interventions") or [])[:MAX_IVS]:
        name = iv.get("name", "")
        other = iv.get("otherNames") or []
        label = name + (f" ({', '.join(other[:6])})" if other else "")
        d = _clip(iv.get("description"), MAX_IV_DESC)
        ivs.append(f'<intervention type="{escape(str(iv.get("type") or ""))}">{escape(label)}'
                   + (f": {escape(d)}" if d else "") + "</intervention>")
    if ivs:
        parts.append("<interventions>\n" + "\n".join(ivs) + "\n</interventions>")
    arms = []
    for a in (aim.get("armGroups") or [])[:MAX_ARMS]:
        d = _clip(a.get("description"), MAX_ARM_DESC)
        arms.append(f'<arm type="{escape(str(a.get("type") or ""))}">{escape(_clip(a.get("label"), 120))}'
                    + (f": {escape(d)}" if d else "") + "</arm>")
    if arms:
        parts.append("<arms>\n" + "\n".join(arms) + "\n</arms>")
    conds = cm.get("conditions") or []
    if conds:
        parts.append(f"<conditions>{escape('; '.join(conds[:10]))}</conditions>")
    summ = _clip(desc.get("briefSummary"), MAX_SUMMARY)
    if summ:
        parts.append(f"<summary>{escape(summ)}</summary>")
    return "\n".join(parts)


def llm_eligible(study: dict) -> bool:
    """Interventional, with at least one drug-like intervention."""
    ps = study.get("protocolSection", {}) or {}
    if str((ps.get("designModule") or {}).get("studyType") or "").upper() != "INTERVENTIONAL":
        return False
    types = {str(iv.get("type") or "").upper() for iv in (ps.get("armsInterventionsModule") or {}).get("interventions") or []}
    return bool(types & LLM_INTERVENTION_TYPES)


def build_inputs(studies) -> pd.DataFrame:
    rows = {}
    for s in studies:
        nct = ((s.get("protocolSection") or {}).get("identificationModule") or {}).get("nctId")
        if nct and nct not in rows:
            rows[nct] = {"nct_id": nct, "eligible": llm_eligible(s), "text": render_study(s)}
    return pd.DataFrame(list(rows.values()), columns=["nct_id", "eligible", "text"])


# ----------------------------------------------------------------------------- schema / validation
def trial_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "targets": {"type": "array", "items": {"type": "string"}},
            "modality": {"type": "string", "enum": TRIAL_MODALITIES},
            "drug_codes": {"type": "array", "items": {"type": "string"}},
        },
        "required": list(FIELDS),
        "additionalProperties": False,
    }


class TrialExtraction(BaseModel):
    targets: list[str]
    modality: str
    drug_codes: list[str]


def normalize_trial_output(obj: dict) -> TrialExtraction:
    missing = [k for k in FIELDS if k not in obj]
    if missing:
        raise InvalidOutput(f"missing fields: {missing}")
    extra = [k for k in obj if k not in FIELDS]
    if extra:
        raise InvalidOutput(f"unexpected fields: {extra}")
    try:
        ext = TrialExtraction.model_validate(obj)
    except ValidationError as e:
        raise InvalidOutput(f"schema validation failed: {e.errors()[:3]}") from e
    mod = ext.modality.strip().lower()
    if mod not in TRIAL_MODALITIES:
        raise InvalidOutput(f"modality {ext.modality!r} not in {TRIAL_MODALITIES}")
    targets = list(dict.fromkeys(t.strip().upper() for t in ext.targets if t and t.strip()))
    if mod == "none":
        targets = []
    return TrialExtraction(targets=targets, modality=mod, drug_codes=normalize_codes(ext.drug_codes))


class TrialLLMExtractor(LLMExtractor):
    id_field = "nct_id"

    def render_row(self, r: dict) -> str:
        return self.prompt.user_template.replace("{{TRIAL}}", r["text"]).strip()

    def schema(self) -> dict:
        return trial_schema()

    def normalize(self, obj: dict) -> TrialExtraction:
        return normalize_trial_output(obj)


def trial_settings(cfg) -> LLMSettings:
    """extract.llm settings, with extract.trials overriding prompt_version / chunk cap / concurrency."""
    s = LLMSettings.from_config(cfg)
    t = cfg.get("extract.trials", {}) or {}
    s.prompt_version = str(t.get("prompt_version", "trial-v1"))
    s.max_new_per_run = t.get("max_new_per_run", s.max_new_per_run)
    if t.get("max_tokens"):
        s.max_tokens = int(t["max_tokens"])
    if t.get("max_usd") is not None:
        s.max_usd = float(t["max_usd"])
    return s


# ----------------------------------------------------------------------------- merge into the link stage
def apply_trial_extractions(trials: pd.DataFrame, tx: pd.DataFrame | None) -> tuple[pd.DataFrame, int]:
    """Trials frame with LLM targets / modality where an answer exists (modality "none" -> no modality,
    no targets) and LLM codes added to the text-matched ones. Returns (trials, n overridden)."""
    if tx is None or tx.empty or trials.empty:
        return trials, 0
    m = tx.set_index("nct_id")
    hit = trials["nct_id"].isin(m.index)
    if not hit.any():
        return trials, 0
    out = trials.copy()
    ids = out.loc[hit, "nct_id"]
    out.loc[hit, "targets"] = pd.Series([list(m.at[i, "targets"]) for i in ids], index=ids.index, dtype=object)
    out.loc[hit, "modality"] = [None if m.at[i, "modality"] == "none" else m.at[i, "modality"] for i in ids]
    out.loc[hit, "drug_codes"] = pd.Series(
        [list(dict.fromkeys(list(old or []) + list(m.at[i, "drug_codes"]))) for i, old in zip(ids, out.loc[hit, "drug_codes"])],
        index=ids.index, dtype=object)
    return out, int(hit.sum())


def load_trial_extractions(paths) -> pd.DataFrame | None:
    if paths.trial_extractions.exists():
        tx = pd.read_parquet(paths.trial_extractions)
        log.info("using trial_extractions.parquet (%d trials) for trial-side targets / modality / codes", len(tx))
        return tx
    return None


# ----------------------------------------------------------------------------- stage
def _raw_studies(cfg, paths):
    """Every raw study the link stage would read: synthetic jsonl, or the cached CT.gov bulk pages (offline)."""
    if cfg.is_synthetic:
        from oncopatent.link.sources import LocalTrialSource

        yield from LocalTrialSource(paths.synthetic_dir / "trials_raw.jsonl").all()
        return
    from oncopatent.link.bulk import bulk_years, iter_bulk_studies
    from oncopatent.link.sources import CTGovSource

    lc = cfg["link"]
    bc = lc.get("bulk") or {}
    ctgov = CTGovSource(paths.cache / "ctgov", lc["ctgov"]["base_url"], int(lc["ctgov"].get("page_size", 100)),
                        offline=True)
    first, last = bulk_years(read_parquet(paths.families, columns=["priority_date"])["priority_date"], bc, cfg.as_of)
    for _, studies in iter_bulk_studies(ctgov, first, last, page_size=int(bc.get("ctgov_page_size", 1000))):
        yield from studies


def load_or_build_inputs(cfg, paths, rebuild: bool = False) -> pd.DataFrame:
    p = paths.trial_llm_inputs
    have_raw = cfg.is_synthetic or (paths.cache / "ctgov").exists()
    if p.exists() and (not rebuild or not have_raw):
        return pd.read_parquet(p)
    if not have_raw:
        raise SystemExit(f"neither {p} nor the CT.gov cache {paths.cache / 'ctgov'} exists: run the link stage first")
    inp = build_inputs(_raw_studies(cfg, paths))
    write_parquet(inp, p)
    log.info("trial LLM inputs: %d studies, %d eligible -> %s", len(inp), int(inp.eligible.sum()), p)
    return inp


def add_priority(paths, inp: pd.DataFrame) -> pd.DataFrame:
    """``priority`` = 1 for trials with a party-matched link candidate (sponsor affiliated with an
    assignee, or a code match): their target decides whether a link counts. Stored in the inputs file,
    so a worker without ``link_candidates.parquet`` (the homelab) keeps the order."""
    if not paths.link_candidates.exists():
        if "priority" not in inp:
            inp = inp.assign(priority=0)
        return inp
    c = read_parquet(paths.link_candidates, columns=["source", "record_id", "assignee_score", "drug_code_score"])
    c = c[(c["source"] == "ctgov") & ((c["assignee_score"] > 0) | (c["drug_code_score"] >= 1.0))]
    pri = inp["nct_id"].isin(set(c["record_id"])).astype(int)
    if "priority" not in inp or not inp["priority"].equals(pri):
        inp = inp.assign(priority=pri)
        write_parquet(inp, paths.trial_llm_inputs)
    return inp


def priority_order(inp: pd.DataFrame) -> list[str]:
    """Priority trials first, otherwise input order (stable)."""
    return inp.sort_values("priority", ascending=False, kind="stable")["nct_id"].tolist()


def run(cfg, client=None) -> dict:
    paths = cfg.paths.ensure()
    t = cfg.get("extract.trials", {}) or {}
    mode = str(t.get("extractor", "off"))
    settings = trial_settings(cfg)
    inp = add_priority(paths, load_or_build_inputs(cfg, paths, rebuild=bool(t.get("rebuild_inputs", False))))
    elig = inp[inp["eligible"]]
    ids = priority_order(elig)
    rows = elig.set_index("nct_id").loc[ids].reset_index().to_dict("records")
    if mode != "llm":
        settings.max_new_per_run = 0  # cache-only: reuse answers already on disk, never call the LLM
    available = client is not None or llm_available(settings)
    if mode == "llm" and not available:
        log.warning("extract.trials.extractor=llm but no LLM provider is available: cache-only")
    ex = TrialLLMExtractor(settings, paths.trial_extraction_cache, client=client)
    res = ex.extract_many(rows)

    ok = [r for r in res.values() if r.valid and r.extraction is not None]
    out = pd.DataFrame([{"nct_id": r.family_id, "targets": r.extraction.targets, "modality": r.extraction.modality,
                         "drug_codes": r.extraction.drug_codes, "extractor": f"llm:{settings.model}",
                         "prompt_version": settings.prompt_version} for r in ok], columns=OUT_COLUMNS)
    write_parquet(out, paths.trial_extractions)

    meter = ex.meter.summary()
    if meter.get("usd", 0) > 0:
        item = (f"trial extraction ({cfg.dataset}): {meter['calls']} calls "
                f"({'Claude subscription via claude -p' if settings.subscription else 'API'}), {settings.model}, prompt "
                f"{settings.prompt_version}; {meter['input_tokens']} in + {meter['cache_read_tokens']} cache-read + "
                f"{meter['cache_write_tokens']} cache-write + {meter['output_tokens']} out tokens")
        from oncopatent.extract.stage import _spend_log_path

        if settings.subscription:
            costs.append_spend(_spend_log_path(cfg), item + f"; API-equivalent {meter['usd']:.4f} USD (notional)", 0.0)
        else:
            costs.append_spend(_spend_log_path(cfg), item, meter["usd"])

    refused = sum(1 for r in res.values() if (r.error or "").startswith("model declined"))
    invalid = sum(1 for r in res.values() if r.attempts > 0 and not r.valid) - refused
    pending = sum(1 for r in res.values() if r.error == CHUNK_CAP)
    mods = out["modality"].value_counts().to_dict() if len(out) else {}
    with_target = float((out["targets"].map(len) > 0).mean()) if len(out) else 0.0
    metrics = {"dataset": cfg.dataset, "mode": mode, "prompt_version": settings.prompt_version, "model": settings.model,
               "n_studies": len(inp), "n_eligible": len(elig), "n_extracted": len(out), "n_pending": pending,
               "n_refused": refused, "n_invalid": invalid, "fraction_with_target": round(with_target, 4),
               "modality_counts": mods, "llm_usage": meter}
    art = paths.stage_artifacts("extract")
    write_json(metrics, art / "trial_metrics.json")
    write_report(paths.report("02b_trial_extraction.md"), "Milestone 2b - Trial extraction", _report(metrics), metrics)
    log.info("trial extraction: %d/%d eligible trials extracted, %d pending, %d refused, %d invalid",
             len(out), len(elig), pending, refused, invalid)
    return {k: metrics[k] for k in ("n_eligible", "n_extracted", "n_pending", "n_refused", "fraction_with_target")}


def _report(m: dict) -> str:
    mods = "\n".join(f"| {k} | {v:,} |" for k, v in sorted(m["modality_counts"].items(), key=lambda kv: -kv[1]))
    return f"""Dataset **{m['dataset']}**, prompt `{m['prompt_version']}`, model `{m['model']}`.

{m['n_studies']:,} CT.gov studies; **{m['n_eligible']:,}** interventional with a drug-like intervention (in scope).
Extracted: **{m['n_extracted']:,}**; not reached yet (chunk cap): {m['n_pending']:,}; usage-policy refusals:
{m['n_refused']:,}; invalid after retries: {m['n_invalid']:,}. Trials without an answer keep their text-matched values.

Share of extracted trials with at least one target: **{m['fraction_with_target']:.1%}**
(text matching alone: ~18% of all real trials).

| modality | trials |
|---|---|
{mods}
"""
