"""Edge cases for the shared dictionary/regex matchers (also used by the linking engine)."""

import pytest

from oncopatent import textmatch as tm


# ----------------------------------------------------------------------------- targets
@pytest.mark.parametrize("text, expected", [
    ("Inhibitors of the MET receptor tyrosine kinase", ["MET"]),
    ("all inclusion criteria were met", []),
    ("c-Met amplified tumours", ["MET"]),
    ("A kit comprising the antibody and instructions", []),
    ("imatinib inhibits c-Kit (CD117)", ["KIT"]),
    ("anti-TROP-2 antibody", ["TACSTD2"]),
    ("HER2/neu-positive", ["ERBB2"]),
    ("Claudin 18.2 and CLDN18.2", ["CLDN18"]),
    ("BCMA x CD3 bispecific", ["TNFRSF17", "CD3E"]),
    ("177Lu-PSMA-617", ["FOLH1"]),
    ("KRAS G12C inhibitor", ["KRAS"]),
    ("PD-1 and PD-L1", ["PDCD1", "CD274"]),
])
def test_find_targets(text, expected):
    assert tm.find_targets(text) == expected


def test_context_gated_aliases():
    # "B4" (old CD19 name) and "neu" only count in an explicit binding/targeting context
    assert tm.find_targets("an antibody that binds B4") == ["CD19"]
    assert tm.find_targets("vitamin B4 supplementation") == []
    assert tm.find_targets("an anti-neu antibody") == ["ERBB2"]
    assert tm.find_targets("neu cells were plated") == []


def test_all_caps_text_does_not_turn_words_into_genes():
    assert tm.find_targets("KIT COMPRISING A VIAL AND A SYRINGE") == []
    assert tm.find_targets("METHOD OF TREATMENT THAT MET THE ENDPOINT") == []
    # with a role context the symbol is still found in all-caps text
    assert tm.find_targets("AN ANTIBODY THAT BINDS KIT AND IS HUMANIZED") == ["KIT"]


def test_target_mentions_positions_and_overlap():
    text = "anti-HER2 antibody; human epidermal growth factor receptor 2"
    m = tm.target_mentions(text)
    assert [s for s, _, _ in m] == ["ERBB2", "ERBB2"]
    assert m[0][2] == text.index("HER2")
    # the long alias is one mention, not "epidermal growth factor receptor" (EGFR) inside it
    assert "EGFR" not in tm.find_targets("human epidermal growth factor receptor 2")


def test_known_drugs_and_adc_inn():
    drugs = tm.find_known_drugs("trastuzumab deruxtecan and pembrolizumab")
    assert [d["name"] for d in drugs] == ["trastuzumab", "pembrolizumab"]
    assert drugs[0]["targets"] == ["ERBB2"]
    assert tm.adc_inn_parts("sacituzumab govitecan") == ("SN-38", "CL2A")
    assert tm.adc_inn_parts("enfortumab vedotin") == ("MMAE", "valine-citrulline")
    assert tm.adc_inn_parts("an antibody") == (None, None)


# ----------------------------------------------------------------------------- drug codes
@pytest.mark.parametrize("text, expected", [
    ("SEQ ID NO: 123 and SEQ ID NO 456", []),
    ("presented at ASCO 2021, ESMO2020 and in FY2019", []),
    ("In 2019 the trial started", []),
    ("WO 2019/123456 and US 10123456", []),
    ("MDA-MB-231, HCT116 and BT474 cells", []),
    ("deposited as ATCC PTA-1234", []),
    ("CD340 and IL-2 and HER2", []),
    ("anti-GA733-1 antibody", []),
    ("trastuzumab deruxtecan (DS-8201a)", ["DS-8201"]),
    ("AMG 510 and MK-3475", ["AMG 510", "MK-3475"]),
    ("177Lu-PSMA-617", ["PSMA-617"]),
    ("ABBV-400 (telisotuzumab adizutecan)", ["ABBV-400"]),
    ("TLR-240, an EZH2 inhibitor", ["TLR-240"]),  # gene-family prefix, number outside the TLR range
])
def test_find_drug_codes(text, expected):
    assert tm.find_drug_codes(text) == expected


def test_normalize_code():
    assert tm.normalize_code("DS-8201") == tm.normalize_code("ds 8201") == "DS8201"


# ----------------------------------------------------------------------------- modality
@pytest.mark.parametrize("text, expected", [
    ("an antibody-drug conjugate comprising an anti-HER2 antibody", "adc"),
    ("trastuzumab deruxtecan", "adc"),
    ("a BCMA x CD3 bispecific T cell engager", "bispecific"),
    ("teclistamab", "bispecific"),
    ("a compound of formula (I) or a pharmaceutically acceptable salt thereof", "small_molecule"),
    ("a humanized monoclonal antibody that binds PD-1", "mab"),
    ("chimeric antigen receptor T cells", "car_t"),
    ("engineered T cells expressing a T cell receptor that recognizes NY-ESO-1", "cell_therapy"),
    ("177Lu-PSMA-617 radioligand", "radioligand"),
    ("an siRNA targeting KRAS", "rna"),
    ("a neoantigen cancer vaccine", "vaccine"),
    ("an oncolytic virus", "other"),
    ("", None),
])
def test_find_modality(text, expected):
    assert tm.find_modality(text)[0] == expected


# ----------------------------------------------------------------------------- indications / ADC parts
@pytest.mark.parametrize("text, expected", [
    ("useful for treating advanced solid tumours", ["solid tumors"]),
    ("gastroenteropancreatic neuroendocrine tumors", ["neuroendocrine tumors"]),
    ("inhibitors of anaplastic lymphoma kinase for NSCLC", ["non-small cell lung cancer"]),
    ("HER2-low breast cancer and NSCLC", ["breast cancer", "non-small cell lung cancer"]),
    ("diffuse large B-cell lymphoma", ["diffuse large B-cell lymphoma"]),
    ("follicular lymphoma", ["lymphoma"]),
    ("treatment of cancer", ["solid tumors"]),
    ("acute myeloid leukemia (AML)", ["acute myeloid leukemia"]),
    ("the aml gene", []),
])
def test_find_indications(text, expected):
    assert tm.find_indications(text) == expected


def test_payload_and_linker():
    assert tm.find_payload("conjugated via a cleavable linker to monomethyl auristatin E") == "MMAE"
    assert tm.find_payload("an exatecan derivative (DXd)") == "DXd"
    assert tm.find_linker("a maleimidocaproyl mc-vc-PABC linker") == "valine-citrulline"
    assert tm.find_linker("a sulfo-SPDB linker") == "disulfide"
    assert tm.find_payload("an antibody") is None


# ----------------------------------------------------------------------------- claim type
@pytest.mark.parametrize("claims, title, expected", [
    (["A method of treating breast cancer comprising administering an antibody"], None, "method_of_use"),
    (["A method of treating cancer comprising administering X in combination with an anti-PD-1 antibody"], None, "combination"),
    (["A pharmaceutical formulation comprising an antibody, a buffer and a surfactant"], None, "formulation"),
    (["A process for preparing an antibody-drug conjugate"], None, "process"),
    (["An isolated antibody that binds HER2"], None, "composition_of_matter"),
    (["A kit comprising the antibody of claim 1 and instructions for use"], None, "composition_of_matter"),
    (["A kit comprising a PD-1 antibody and a second therapeutic agent"], None, "combination"),
    ([], "Lyophilized formulation of an antibody", "formulation"),
    (None, None, "composition_of_matter"),
])
def test_claim_type(claims, title, expected):
    assert tm.claim_type(claims, title) == expected
