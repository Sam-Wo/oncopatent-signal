"""Extraction stage: contract conformance, LLM pilot gating/fallback, spend log, evaluation, spot-check."""

import json
import logging
from types import SimpleNamespace

import pandas as pd
import pytest

from oncopatent.config import load_config
from oncopatent.extract import evaluate, stage
from oncopatent.vocab import CLAIM_TYPES, INDICATIONS, MODALITIES

FAMS = [
    ("F1", "Anti-HER2 antibody-drug conjugates", "Provided are antibody-drug conjugates comprising an anti-HER2 "
     "antibody conjugated via a valine-citrulline linker to MMAE. Unlike prior PD-1 inhibitors, no selection is "
     "needed. The conjugates are useful for treating HER2-low breast cancer.",
     ["An antibody-drug conjugate comprising an antibody that binds HER2, a valine-citrulline linker and MMAE."]),
    ("F2", "KRAS G12C inhibitors", "Provided are compounds of formula (I) that inhibit KRAS G12C, such as AMG 510, "
     "for treating non-small cell lung cancer.", ["A compound of formula (I) or a pharmaceutically acceptable salt thereof."]),
    ("F3", "BCMA x CD3 bispecific", "A BCMA x CD3 bispecific antibody that redirects T cells to myeloma cells.",
     ["A bispecific antibody comprising a first binding domain that binds BCMA and a second binding domain that binds CD3."]),
    ("F4", "Formulations", "Stable lyophilized formulations of an anti-PD-1 antibody are provided for melanoma.",
     ["A pharmaceutical formulation comprising an anti-PD-1 antibody, a buffer and a surfactant."]),
    ("F5", "Oncolytic viruses", "Disclosed are oncolytic viruses for treating solid tumours.", []),
]
TRUTH = [
    ("F1", ["ERBB2"], "adc", "MMAE", "valine-citrulline", ["breast cancer"], "composition_of_matter", []),
    ("F2", ["KRAS"], "small_molecule", None, None, ["non-small cell lung cancer"], "composition_of_matter", ["AMG 510"]),
    ("F3", ["TNFRSF17", "CD3E"], "bispecific", None, None, ["multiple myeloma"], "composition_of_matter", []),
    ("F4", ["PDCD1"], "mab", None, None, ["melanoma"], "formulation", []),
    ("F5", [], "other", None, None, ["solid tumors"], "composition_of_matter", []),
]


def families_df():
    return pd.DataFrame([{"family_id": f, "title": t, "abstract": a, "independent_claims": c,
                          "rep_publication_number": f"US-{f}"} for f, t, a, c in FAMS])


def truth_df():
    return pd.DataFrame([{"family_id": f, "is_oncology": True, "true_targets": tg, "true_modality": m,
                          "true_payload": p, "true_linker": lk, "true_indications": i, "true_claim_type": ct,
                          "true_drug_codes": dc} for f, tg, m, p, lk, i, ct, dc in TRUTH])


@pytest.fixture(autouse=True)
def no_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)


def make_cfg(tmp_path, with_truth=True, **over):
    cfg = load_config(overrides={
        "project.dataset": "unit_extract", "paths.data_root": str(tmp_path / "data"),
        "paths.artifacts_root": str(tmp_path / "art"), "paths.reports_root": str(tmp_path / "rep"),
        "extract.spend_log": str(tmp_path / "spend_log.csv"), "extract.pilot_size": 3,
        "extract.llm.provider": "anthropic", **over})  # never shell out to a real CLI in tests
    paths = cfg.paths.ensure()
    families_df().to_parquet(paths.families, index=False)
    if with_truth:
        paths.synthetic_dir.mkdir(parents=True, exist_ok=True)
        truth_df().to_parquet(paths.synthetic_dir / "truth_families.parquet", index=False)
    return cfg


def check_contract(df: pd.DataFrame):
    assert list(df.columns) == stage.CONTRACT_COLUMNS
    assert df.family_id.is_unique and df.family_id.map(type).eq(str).all()
    for c in ("targets", "indications", "drug_codes"):
        assert df[c].map(lambda v: hasattr(v, "__len__") and not isinstance(v, str)).all()
        assert all(isinstance(x, str) for v in df[c] for x in v)
    assert df.modality.isin(MODALITIES).all() and df.claim_type.isin(CLAIM_TYPES).all()
    non_adc = df.modality != "adc"
    assert df.loc[non_adc, "payload"].isna().all() and df.loc[non_adc, "linker"].isna().all()
    assert all(i in INDICATIONS or i == i.lower() for v in df.indications for i in v)
    assert all(c == c.upper() for v in df.drug_codes for c in v)
    assert df.valid.dtype == bool
    assert df.extractor.str.match(r"^(rules|llm:.+)$").all()


def test_rules_stage_contract_and_eval(tmp_path):
    cfg = make_cfg(tmp_path, **{"extract.extractor": "rules"})
    out = stage.run(cfg)
    df = pd.read_parquet(cfg.paths.extractions)
    check_contract(df)
    assert len(df) == 5 and set(df.extractor) == {"rules"} and df.valid.all()
    assert out["headline"]["targets_exact"] == 1.0 and out["headline"]["modality_acc"] == 1.0
    m = json.loads((cfg.paths.stage_artifacts("extract") / "metrics.json").read_text(encoding="utf-8"))
    assert {"baseline_v0", "naive", "rules", "final"} <= set(m["synthetic_eval"])
    assert m["synthetic_eval_detail"]["rules"]["modality_confusion"]["labels"] == MODALITIES
    assert m["cost_model"]["synthetic_text"]["token_source"].startswith("estimated")
    rep = cfg.paths.report("02_extraction.md").read_text(encoding="utf-8")
    assert "Accuracy on synthetic ground truth" in rep and "Cost model" in rep and "Caveats" in rep
    assert not (tmp_path / "spend_log.csv").exists()     # no real spend, nothing logged


def test_llm_mode_without_key_falls_back_to_rules(tmp_path, caplog):
    cfg = make_cfg(tmp_path, **{"extract.extractor": "llm"})
    with caplog.at_level(logging.WARNING):
        out = stage.run(cfg)
    assert "ANTHROPIC_API_KEY is not available" in caplog.text and "falling back to the rules extractor" in caplog.text
    assert out["llm_status"].startswith("fallback")
    df = pd.read_parquet(cfg.paths.extractions)
    check_contract(df)
    assert set(df.extractor) == {"rules"}


class FakeClient:
    def __init__(self, payload):
        self.payload, self.calls, self.messages = payload, [], self

    def create(self, **kw):
        self.calls.append(kw)
        text = json.dumps(self.payload)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason="end_turn", id="m",
                               usage=SimpleNamespace(input_tokens=250, output_tokens=90, cache_read_input_tokens=2400,
                                                     cache_creation_input_tokens=0))


PAYLOAD = {"targets": ["PD-1"], "modality": "mab", "payload": None, "linker": None, "indications": ["melanoma"],
           "claim_type": "formulation", "drug_codes": []}


def test_llm_pilot_is_gated_logged_and_cached(tmp_path):
    cfg = make_cfg(tmp_path, **{"extract.extractor": "llm", "extract.pilot_size": 2})
    fake = FakeClient(PAYLOAD)
    out = stage.run(cfg, client=fake)
    df = pd.read_parquet(cfg.paths.extractions)
    check_contract(df)
    assert len(fake.calls) == 2                                   # pilot only: full run gated
    assert (df.extractor == "llm:claude-haiku-5-5").sum() == 2 and out["extractor_counts"]["rules"] == 3
    llm_rows = df[df.extractor.str.startswith("llm")]
    assert (llm_rows.prompt_version == "v1").all() and llm_rows.valid.all()
    assert llm_rows.targets.map(list).tolist() == [["PDCD1"], ["PDCD1"]]
    # pilot sample is deterministic in the seed
    assert set(llm_rows.family_id) == set(stage.pilot_sample(df.family_id.tolist(), 2, cfg.seed))
    m = json.loads((cfg.paths.stage_artifacts("extract") / "metrics.json").read_text(encoding="utf-8"))
    assert m["cost_model"]["synthetic_text"]["token_source"].startswith("measured")
    assert m["cost_model"]["synthetic_text"]["tokens_per_family"]["user_input"] == 250
    assert "llm_subset" in m["synthetic_eval"]
    log_lines = (tmp_path / "spend_log.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(log_lines) == 2 and ",llm,," in log_lines[1]
    # rerun: everything from cache, no new calls, no new spend line
    fake2 = FakeClient(PAYLOAD)
    stage.run(cfg, client=fake2)
    assert fake2.calls == []
    assert len((tmp_path / "spend_log.csv").read_text(encoding="utf-8").strip().splitlines()) == 2


def test_full_run_flag_and_hybrid(tmp_path):
    cfg = make_cfg(tmp_path, **{"extract.extractor": "llm", "extract.allow_full_run": True})
    fake = FakeClient(PAYLOAD)
    stage.run(cfg, client=fake)
    assert len(fake.calls) == 5
    cfg2 = make_cfg(tmp_path / "h", **{"extract.extractor": "hybrid", "extract.allow_full_run": True,
                                       "extract.hybrid_confidence_threshold": 0.0})
    fake2 = FakeClient(PAYLOAD)
    stage.run(cfg2, client=fake2)
    assert fake2.calls == []                                     # nothing below confidence 0


def test_invalid_llm_output_keeps_rules_values_flagged(tmp_path):
    cfg = make_cfg(tmp_path, **{"extract.extractor": "llm", "extract.allow_full_run": True,
                                "extract.llm.max_validation_retries": 0})
    fake = FakeClient({**PAYLOAD, "modality": "antibody"})
    stage.run(cfg, client=fake)
    df = pd.read_parquet(cfg.paths.extractions)
    check_contract(df)
    assert (~df.valid).all() and df.extractor.str.startswith("llm").all()
    assert df.set_index("family_id").at["F2", "targets"].tolist() == ["KRAS"]   # rules fallback values


def test_select_llm_families_rejects_unknown_mode(tmp_path):
    cfg = make_cfg(tmp_path)
    with pytest.raises(ValueError):
        stage.select_llm_families("magic", ["F1"], pd.Series({"F1": 0.5}), cfg)


# ----------------------------------------------------------------------------- spot-check tooling
def test_spotcheck_written_once_and_scored(tmp_path):
    cfg = make_cfg(tmp_path, with_truth=False, **{"extract.extractor": "rules", "extract.spot_check_size": 4})
    stage.run(cfg)
    p = cfg.paths.data / "annotation" / "extraction_spotcheck.csv"
    sc = pd.read_csv(p, dtype=str, keep_default_na=False)
    assert len(sc) == 4 and {"gold_targets", "gold_modality", "pred_targets", "annotated"} <= set(sc.columns)
    assert (sc.filter(like="gold_") == "").all().all()
    assert evaluate.score_spotcheck(p)["n_annotated"] == 0
    # annotate: copy predictions as gold, then break one modality
    for c in ("targets", "indications", "drug_codes", "modality", "claim_type", "payload", "linker"):
        sc[f"gold_{c}"] = sc[f"pred_{c}"]
    sc.loc[0, "gold_modality"] = "vaccine"
    sc.loc[0, "gold_targets"] = "HER-2|cd3"        # free-text gold is normalised
    sc["annotated"] = "1"
    sc.to_csv(p, index=False)
    stage.run(cfg)                                  # must not overwrite annotations
    again = pd.read_csv(p, dtype=str, keep_default_na=False)
    assert (again.annotated == "1").all()
    s = evaluate.score_spotcheck(p)
    assert s["n_annotated"] == 4 and s["modality_accuracy"] == 0.75
    lo, hi = s["modality_accuracy_95ci"]
    assert lo < 0.75 < hi
    m = json.loads((cfg.paths.stage_artifacts("extract") / "metrics.json").read_text(encoding="utf-8"))
    assert m["spotcheck"]["n_annotated"] == 4


def test_set_metrics_and_evaluate_synthetic():
    m = evaluate.set_metrics([{"A", "B"}, set()], [{"A"}, {"C"}])
    assert (m["tp"], m["fp"], m["fn"]) == (1, 1, 1) and m["exact_set"] == 0.0
    pred = pd.DataFrame([{"family_id": "F1", "targets": ["ERBB2", "PDCD1"], "modality": "adc", "payload": "MMAE",
                          "linker": None, "indications": ["breast cancer"], "claim_type": "composition_of_matter",
                          "drug_codes": []}])
    r = evaluate.evaluate_synthetic(pred, truth_df(), families_df())
    assert r["n"] == 1 and r["targets"]["precision"] == 0.5 and r["targets"]["recall"] == 1.0
    assert r["payload_accuracy_adc"] == 1.0 and r["linker_accuracy_adc"] == 0.0
