"""Rule extractor on hand-written, real-world-style snippets (no synthetic templates)."""

import numpy as np
import pytest

from oncopatent.extract import rules
from oncopatent.schemas import PatentExtraction


def ex(abstract, claims=(), title=None, **kw):
    return rules.extract(title, abstract, list(claims), rules.RulesConfig(**kw))


def test_trastuzumab_deruxtecan_with_contrast_sentence():
    r = ex("Disclosed is the use of trastuzumab deruxtecan (DS-8201a) for treating HER2-low breast cancer. "
           "Unlike prior HER2-targeted ADCs such as trastuzumab emtansine, DS-8201a carries a topoisomerase I "
           "inhibitor payload.",
           ["A method of treating HER2-low metastatic breast cancer comprising administering trastuzumab "
            "deruxtecan (DS-8201a) to a patient."],
           title="Anti-HER2 antibody-drug conjugate")
    e = r.extraction
    assert isinstance(e, PatentExtraction)
    assert e.targets == ["ERBB2"]
    assert e.modality == "adc"
    assert e.payload == "DXd"            # from the INN, not the contrasted emtansine
    assert e.linker == "GGFG tetrapeptide"
    assert e.indications == ["breast cancer"]
    assert e.claim_type == "method_of_use"
    assert e.drug_codes == ["DS-8201"]


def test_sacituzumab_govitecan_anti_trop2():
    e = ex("The invention relates to sacituzumab govitecan, an anti-TROP-2 antibody conjugated to SN-38 via the "
           "hydrolysable CL2A linker, for use in triple-negative breast cancer.",
           ["An antibody-drug conjugate comprising an anti-TROP-2 antibody, a CL2A linker and SN-38."]).extraction
    assert (e.targets, e.modality, e.payload, e.linker) == (["TACSTD2"], "adc", "SN-38", "CL2A")
    assert e.claim_type == "composition_of_matter"


def test_inn_only_resolves_target_payload_and_linker():
    e = ex("Methods of treating urothelial carcinoma with sacituzumab govitecan are provided.",
           ["A method of treating urothelial cancer comprising administering sacituzumab govitecan."]).extraction
    assert e.targets == ["TACSTD2"] and e.payload == "SN-38" and e.linker == "CL2A"
    assert e.indications == ["urothelial cancer"]


def test_kras_g12c_inhibitor_and_code():
    e = ex("Provided are compounds of formula (I) that are covalent KRAS G12C inhibitors, useful for treating "
           "KRAS G12C-mutant non-small cell lung cancer. In some embodiments the compound is AMG 510.",
           ["A compound of formula (I) or a pharmaceutically acceptable salt thereof."],
           title="KRAS G12C inhibitors").extraction
    assert e.targets == ["KRAS"] and e.modality == "small_molecule"
    assert e.drug_codes == ["AMG 510"]
    assert e.payload is None and e.linker is None


def test_psma_617_radioligand_ignores_background_ar():
    e = ex("Provided is 177Lu-PSMA-617 for radioligand therapy of metastatic castration-resistant prostate cancer "
           "after progression on androgen receptor pathway inhibitors.",
           ["A method of treating prostate cancer comprising administering 177Lu-PSMA-617."]).extraction
    assert e.targets == ["FOLH1"]          # AR only appears as prior therapy
    assert e.modality == "radioligand"
    assert e.drug_codes == ["PSMA-617"]
    assert e.indications == ["prostate cancer"]


def test_bcma_cd3_bispecific_both_arms():
    e = ex("Described is a BCMA x CD3 bispecific antibody that redirects T cells to multiple myeloma cells.",
           ["A bispecific antibody comprising a first binding domain that binds BCMA and a second binding domain "
            "that binds CD3."]).extraction
    assert e.targets == ["TNFRSF17", "CD3E"] and e.modality == "bispecific"
    assert e.indications == ["multiple myeloma"]


def test_cd3_partner_inferred_only_with_redirection_cue():
    abstract = "Methods of treating multiple myeloma with a GPRC5D bispecific antibody that redirects T cells are provided."
    claims = ["A method of treating multiple myeloma comprising administering a GPRC5D bispecific antibody."]
    r = ex(abstract, claims)
    assert r.extraction.targets == ["GPRC5D", "CD3E"] and r.evidence["inferred_targets"] == ["CD3E"]
    assert ex(abstract, claims, infer_cd3_partner=False).extraction.targets == ["GPRC5D"]
    r2 = ex("Methods of treating myeloma with a GPRC5D bispecific antibody are provided.", claims)
    assert r2.extraction.targets == ["GPRC5D"]
    assert r.confidence < r2.confidence     # an inferred partner lowers confidence (hybrid -> LLM)


def test_unlike_prior_distractor_is_dropped():
    e = ex("Provided are monoclonal antibodies that bind human TIGIT. Unlike prior PD-1 inhibitors, the antibodies "
           "do not require PD-L1 expression. The antibodies are useful for treating NSCLC.",
           ["An isolated antibody or antigen-binding fragment thereof that binds TIGIT."]).extraction
    assert e.targets == ["TIGIT"] and e.modality == "mab"


def test_background_and_hedged_combination_are_dropped():
    e = ex("The invention relates to compounds of formula (I) and their use as inhibitors of MDM2. Resistance to "
           "existing LAG-3-directed therapies remains a significant clinical problem. Combination with standard of "
           "care, such as CTLA-4 blockade, is contemplated.",
           ["A compound of formula (I) or a pharmaceutically acceptable salt thereof, wherein the compound "
            "inhibits MDM2."]).extraction
    assert e.targets == ["MDM2"]


def test_biomarker_population_is_not_a_target():
    e = ex("Provided are MET inhibitors for treating EGFR-mutant NSCLC that has acquired resistance to osimertinib.",
           ["A compound of formula (I), wherein the compound inhibits c-Met."]).extraction
    assert e.targets == ["MET"]
    e2 = ex("Compounds of formula (I) inhibit CDK4 and are useful for treating HER2-low breast cancer.",
            ["A method of treating HER2-low breast cancer comprising administering a CDK4 inhibitor."]).extraction
    assert e2.targets == ["CDK4"] and e2.indications == ["breast cancer"]


def test_negation_does_not_bind():
    e = ex("Provided are antibodies that bind CLDN18.2 but do not bind EGFR, for gastric cancer.",
           ["An isolated antibody that specifically binds claudin 18.2."]).extraction
    assert e.targets == ["CLDN18"]


def test_claimed_combination_partner_is_a_target_and_modality_is_the_invention():
    e = ex("Provided are combinations of a small-molecule PD-L1 inhibitor with an anti-PD-1 antibody for treating "
           "NSCLC. The compounds show nanomolar potency and good oral bioavailability.",
           ["A method of treating cancer comprising administering a PD-L1 inhibitor in combination with an "
            "anti-PD-1 antibody."]).extraction
    assert set(e.targets) == {"CD274", "PDCD1"}
    assert e.modality == "small_molecule"     # the partner antibody does not decide the modality
    assert e.claim_type == "combination"


def test_engineered_tcr_cell_therapy():
    e = ex("Provided are engineered T cells expressing a T cell receptor that recognizes an NY-ESO-1-derived "
           "peptide presented by HLA-A*02.",
           ["An engineered T cell comprising a T cell receptor that binds an NY-ESO-1 peptide."]).extraction
    assert e.modality == "cell_therapy" and e.targets == ["CTAG1B"]


def test_empty_and_array_inputs():
    r = rules.extract(None, None, None)
    assert r.extraction.targets == [] and r.extraction.modality == "other"
    # parquet gives numpy arrays for list columns
    r2 = rules.extract("Anti-CD38 antibodies", "Provided are antibodies that bind CD38.",
                       np.array(["An isolated antibody that binds CD38."], dtype=object))
    assert r2.extraction.targets == ["CD38"]


def test_non_adc_never_gets_payload():
    e = ex("Provided are antibodies that bind HER2, unlike conjugates carrying MMAE.",
           ["An isolated antibody that binds HER2."]).extraction
    assert e.modality == "mab" and e.payload is None and e.linker is None


def test_naive_baseline_keeps_distractors():
    abstract = "Provided are antibodies that bind TIGIT. Unlike prior PD-1 inhibitors, they need no selection."
    assert set(rules.extract_naive(None, abstract, []).targets) == {"TIGIT", "PDCD1"}
    assert ex(abstract).extraction.targets == ["TIGIT"]


@pytest.mark.parametrize("claims", [["A method of treating breast cancer."], []])
def test_confidence_in_unit_interval(claims):
    r = ex("Provided are antibodies.", claims)
    assert 0.0 <= r.confidence <= 1.0
