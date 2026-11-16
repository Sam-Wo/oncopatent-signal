"""Trial extraction (prompt trial-v1) with a fake client, the link-stage merge and the program-evidence gate."""

import pandas as pd
import pytest

from oncopatent.extract.llm import InvalidOutput, LLMSettings, load_prompt
from oncopatent.extract.trials import (
    TRIAL_MODALITIES,
    TrialLLMExtractor,
    apply_trial_extractions,
    build_inputs,
    llm_eligible,
    normalize_trial_output,
    priority_order,
    render_study,
    trial_schema,
)
from oncopatent.link import engine
from test_extract_llm import FakeClient, resp


def study(nct="NCT00000001", study_type="INTERVENTIONAL", iv_type="DRUG", name="DS-8201a", summary="A <new> ADC."):
    return {"protocolSection": {
        "identificationModule": {"nctId": nct, "briefTitle": f"A Study of {name}", "officialTitle": "Phase 2 of an anti-HER2 ADC"},
        "designModule": {"studyType": study_type},
        "armsInterventionsModule": {
            "interventions": [{"type": iv_type, "name": name, "otherNames": ["trastuzumab deruxtecan"],
                               "description": "5.4 mg/kg IV"}],
            "armGroups": [{"type": "EXPERIMENTAL", "label": "Arm A", "description": "DS-8201a"}]},
        "conditionsModule": {"conditions": ["Breast Cancer"]},
        "descriptionModule": {"briefSummary": summary}}}


def test_render_and_eligibility():
    s = study()
    text = render_study(s)
    assert '<intervention type="DRUG">DS-8201a (trastuzumab deruxtecan): 5.4 mg/kg IV</intervention>' in text
    assert "&lt;new&gt;" in text and "<official_title>" in text and "<conditions>Breast Cancer</conditions>" in text
    assert llm_eligible(s)
    assert not llm_eligible(study(study_type="OBSERVATIONAL"))
    assert not llm_eligible(study(iv_type="BEHAVIORAL"))
    inp = build_inputs([s, study("NCT2", iv_type="PROCEDURE"), s])
    assert inp["nct_id"].tolist() == ["NCT00000001", "NCT2"] and inp["eligible"].tolist() == [True, False]


def test_long_summary_is_clipped():
    assert len(render_study(study(summary="word " * 2000))) < 3000


def test_prompt_and_schema():
    p = load_prompt("trial-v1")
    assert "{{" not in p.system and "{{TRIAL}}" in p.user_template and "none" in p.system
    assert trial_schema()["properties"]["modality"]["enum"] == TRIAL_MODALITIES


def test_normalize():
    ext = normalize_trial_output({"targets": ["erbb2", "ERBB2", " "], "modality": "ADC", "drug_codes": ["ds-8201a"]})
    assert ext.targets == ["ERBB2"] and ext.modality == "adc" and ext.drug_codes == ["DS-8201"]
    assert normalize_trial_output({"targets": ["X"], "modality": "none", "drug_codes": []}).targets == []
    for bad in ({"targets": [], "modality": "adc"}, {"targets": [], "modality": "antibody", "drug_codes": []},
                {"targets": [], "modality": "adc", "drug_codes": [], "extra": 1}):
        with pytest.raises(InvalidOutput):
            normalize_trial_output(bad)


def test_extractor_with_fake_client_and_cache(tmp_path):
    good = {"targets": ["ERBB2"], "modality": "adc", "drug_codes": ["DS-8201a"]}
    fake = FakeClient([resp(good)])
    s = LLMSettings(prompt_version="trial-v1", backoff_base_s=0.0)
    x = TrialLLMExtractor(s, tmp_path / "c", client=fake, sleep=lambda _: None)
    rows = [{"nct_id": "NCT1", "text": render_study(study("NCT1"))}]
    out = x.extract_many(rows)
    assert out["NCT1"].valid and out["NCT1"].extraction.targets == ["ERBB2"]
    kw = fake.calls[0]
    assert kw["output_config"]["format"]["schema"] == trial_schema()
    assert kw["messages"][0]["content"].startswith("<title>A Study of DS-8201a</title>")
    assert (tmp_path / "c" / "NCT1__trial-v1__claude-haiku-5-5.json").exists()
    again = TrialLLMExtractor(s, tmp_path / "c", client=FakeClient([]), sleep=lambda _: None).extract_many(rows)
    assert again["NCT1"].cached and again["NCT1"].valid


def test_priority_order_is_stable():
    inp = pd.DataFrame({"nct_id": ["a", "b", "c", "d"], "priority": [0, 1, 0, 1]})
    assert priority_order(inp) == ["b", "d", "a", "c"]


def test_apply_trial_extractions():
    trials = pd.DataFrame({"nct_id": ["N1", "N2", "N3"], "targets": [[], ["EGFR"], ["KRAS"]],
                           "modality": [None, "small_molecule", "mab"], "drug_codes": [["AB-1"], [], []]})
    tx = pd.DataFrame({"nct_id": ["N1", "N3"], "targets": [["ERBB2"], []], "modality": ["adc", "none"],
                       "drug_codes": [["DS-8201"], []]})
    out, n = apply_trial_extractions(trials, tx)
    assert n == 2
    assert out.loc[0, "targets"] == ["ERBB2"] and out.loc[0, "modality"] == "adc" and out.loc[0, "drug_codes"] == ["AB-1", "DS-8201"]
    assert out.loc[1, "targets"] == ["EGFR"]  # untouched
    assert out.loc[2, "targets"] == [] and out.loc[2, "modality"] is None
    assert apply_trial_extractions(trials, None)[1] == 0


def test_program_evidence_gate():
    c = pd.DataFrame({  # same sponsor + unknown target | same sponsor + target | code only | name + sponsor | nothing
        "assignee_score": [1.0, 1.0, 0.0, 0.9, 0.0], "target_score": [0.5, 1.0, 0.5, 0.5, 1.0],
        "drug_code_score": [0.0, 0.0, 1.0, 0.5, 0.0], "confidence": [0.8] * 5,
        "program_key": list("abcde"), "source": ["ctgov"] * 5, "record_id": list("vwxyz")})
    assert engine.program_evidence(c).tolist() == [False, True, True, True, False]
    assert engine.link_mask(c, {"min_confidence": 0.5, "require_party_match": True}).tolist() == [True, True, True, True, False]
    assert engine.link_mask(c, {"min_confidence": 0.5, "require_program_evidence": True}).tolist() == \
        [False, True, True, True, False]
    assert engine.link_mask(c, {"min_confidence": 0.5}).all()
