"""Shared oncology vocabulary: targets (HGNC symbols + aliases), modalities,
ADC payloads/linkers, indications, claim types.

Used by the rule-based extractor, target normalisation, the linking engine and
the synthetic world generator. Extend here; do not duplicate lists elsewhere.
"""

from __future__ import annotations

# HGNC symbol -> common aliases / protein names seen in patents and trial records.
# Aliases are matched case-insensitively on word boundaries.
TARGETS: dict[str, list[str]] = {
    "ERBB2": ["HER2", "HER-2", "HER2/neu", "neu", "ErbB-2", "ErbB2", "human epidermal growth factor receptor 2", "CD340"],
    "ERBB3": ["HER3", "HER-3", "ErbB-3"],
    "EGFR": ["HER1", "ErbB-1", "epidermal growth factor receptor"],
    "TACSTD2": ["TROP2", "TROP-2", "Trop-2", "trophoblast cell-surface antigen 2", "EGP-1", "GA733-1"],
    "NECTIN4": ["Nectin-4", "nectin 4", "PVRL4"],
    "CLDN18": ["Claudin 18.2", "CLDN18.2", "claudin-18.2", "claudin 18 isoform 2"],
    "CD276": ["B7-H3", "B7H3"],
    "SLC39A6": ["LIV-1", "LIV1", "ZIP6"],
    "FOLR1": ["folate receptor alpha", "FRalpha", "FRα", "FR-alpha"],
    "MSLN": ["mesothelin"],
    "CEACAM5": ["CEA", "carcinoembryonic antigen", "CD66e"],
    "MUC16": ["CA125", "CA-125", "mucin 16"],
    "MUC1": ["mucin 1", "CA15-3"],
    "CDH6": ["cadherin-6", "cadherin 6", "K-cadherin"],
    "DLL3": ["delta-like ligand 3", "delta-like 3"],
    "FOLH1": ["PSMA", "prostate-specific membrane antigen", "glutamate carboxypeptidase II"],
    "SSTR2": ["somatostatin receptor 2", "somatostatin receptor type 2"],
    "MS4A1": ["CD20"],
    "CD19": ["B4"],
    "CD22": ["Siglec-2"],
    "CD33": ["Siglec-3"],
    "CD38": ["cyclic ADP ribose hydrolase"],
    "TNFRSF17": ["BCMA", "B-cell maturation antigen", "CD269"],
    "GPRC5D": ["G protein-coupled receptor class C group 5 member D"],
    "CD3E": ["CD3", "CD3 epsilon", "CD3ε"],
    "PDCD1": ["PD-1", "PD1", "programmed death-1", "programmed cell death protein 1", "CD279"],
    "CD274": ["PD-L1", "PDL1", "B7-H1", "programmed death-ligand 1"],
    "CTLA4": ["CTLA-4", "cytotoxic T-lymphocyte-associated protein 4", "CD152"],
    "LAG3": ["LAG-3", "lymphocyte-activation gene 3", "CD223"],
    "TIGIT": ["T cell immunoreceptor with Ig and ITIM domains"],
    "HAVCR2": ["TIM-3", "TIM3"],
    "KRAS": ["K-Ras", "KRAS G12C", "KRAS G12D", "Kirsten rat sarcoma"],
    "BRAF": ["B-Raf", "BRAF V600E"],
    "ALK": ["anaplastic lymphoma kinase"],
    "MET": ["c-Met", "cMET", "hepatocyte growth factor receptor"],
    "FGFR2": ["FGFR-2", "fibroblast growth factor receptor 2"],
    "PIK3CA": ["PI3K alpha", "PI3Kα", "p110 alpha"],
    "MTOR": ["mammalian target of rapamycin"],
    "CDK4": ["cyclin-dependent kinase 4"],
    "CDK6": ["cyclin-dependent kinase 6"],
    "PARP1": ["PARP-1", "PARP", "poly(ADP-ribose) polymerase 1"],
    "BTK": ["Bruton's tyrosine kinase", "Bruton tyrosine kinase"],
    "BCL2": ["Bcl-2", "B-cell lymphoma 2"],
    "EZH2": ["enhancer of zeste homolog 2"],
    "IDH1": ["isocitrate dehydrogenase 1"],
    "KIT": ["c-Kit", "CD117"],
    "VEGFA": ["VEGF", "VEGF-A", "vascular endothelial growth factor"],
    "KDR": ["VEGFR2", "VEGFR-2", "VEGF receptor 2"],
    "ROR1": ["receptor tyrosine kinase-like orphan receptor 1"],
    "ESR1": ["estrogen receptor alpha", "ERα", "oestrogen receptor"],
    "AR": ["androgen receptor"],
    "MDM2": ["mouse double minute 2"],
    "WEE1": ["WEE1 kinase"],
    "MAGEA4": ["MAGE-A4"],
    "CTAG1B": ["NY-ESO-1"],
    "RET": ["RET kinase", "rearranged during transfection", "RET fusion"],
    "EPAS1": ["HIF-2α", "HIF-2alpha", "HIF-2 alpha", "HIF2A", "HIF-2a", "hypoxia-inducible factor 2 alpha"],
    "ENPP3": ["CD203c", "ectonucleotide pyrophosphatase/phosphodiesterase 3"],
    "FLT3": ["FLT-3", "CD135", "FMS-like tyrosine kinase 3"],
    "AXL": ["AXL receptor tyrosine kinase"],
}

# Aliases too ambiguous to match on their own (common words / generic acronyms).
AMBIGUOUS_ALIASES = {"neu", "B4", "CEA", "CD3", "PARP", "VEGF", "AR"}

MODALITIES = [
    "small_molecule",
    "mab",
    "adc",
    "bispecific",
    "car_t",
    "cell_therapy",
    "vaccine",
    "rna",
    "radioligand",
    "other",
]

MODALITY_LABELS = {
    "small_molecule": "Small molecule",
    "mab": "Monoclonal antibody",
    "adc": "Antibody-drug conjugate",
    "bispecific": "Bispecific",
    "car_t": "CAR-T",
    "cell_therapy": "Cell therapy",
    "vaccine": "Vaccine",
    "rna": "RNA",
    "radioligand": "Radioligand",
    "other": "Other",
}

# Phrases signalling a modality (lower-case, substring match). Order matters for
# precedence in the rule extractor: more specific modalities first.
MODALITY_PHRASES: dict[str, list[str]] = {
    "adc": ["antibody-drug conjugate", "antibody drug conjugate", "immunoconjugate", " adc", "adcs",
            "drug-linker", "drug linker conjugate", "conjugated to a cytotoxic"],
    "radioligand": ["radioligand", "radiopharmaceutical", "radiolabeled", "radiolabelled", "lutetium",
                    "177lu", "lu-177", "actinium", "225ac", "radionuclide", "radioconjugate"],
    "car_t": ["chimeric antigen receptor", "car-t", "car t cell", "car t-cell", "cart cell"],
    "bispecific": ["bispecific", "bi-specific", "t cell engager", "t-cell engager", "bite", "dual-targeting antibody",
                   "multispecific"],
    "cell_therapy": ["tumor-infiltrating lymphocyte", "tumour-infiltrating lymphocyte", "nk cell therapy",
                     "natural killer cell", "tcr-t", "engineered t cell receptor", "adoptive cell"],
    "vaccine": ["vaccine", "neoantigen", "immunogenic composition", "dendritic cell vaccine"],
    "rna": ["sirna", "antisense oligonucleotide", "mrna", "messenger rna", "rnai", "small interfering rna",
            "oligonucleotide"],
    "mab": ["monoclonal antibody", "humanized antibody", "humanised antibody", "antibody or antigen-binding fragment",
            "antigen-binding fragment", "fully human antibody", "anti-", "antibody"],
    "small_molecule": ["compound of formula", "compounds of formula", "small molecule", "inhibitor", "pharmaceutically acceptable salt",
                       "degrader", "protac", "kinase inhibitor", "heterocyclic"],
    "other": ["oncolytic virus", "oncolytic", "gene therapy", "viral vector"],
}

ADC_PAYLOADS: dict[str, list[str]] = {
    "MMAE": ["monomethyl auristatin E", "MMAE", "vedotin"],
    "MMAF": ["monomethyl auristatin F", "MMAF", "mafodotin"],
    "DXd": ["DXd", "deruxtecan", "exatecan derivative"],
    "exatecan": ["exatecan"],
    "SN-38": ["SN-38", "SN38", "govitecan"],
    "DM1": ["DM1", "emtansine", "mertansine"],
    "DM4": ["DM4", "ravtansine", "soravtansine"],
    "PBD": ["pyrrolobenzodiazepine", "PBD dimer", "tesirine"],
    "calicheamicin": ["calicheamicin", "ozogamicin"],
    "duocarmycin": ["duocarmycin", "duocarmazine"],
    "eribulin": ["eribulin"],
    "topoisomerase I inhibitor": ["topoisomerase I inhibitor", "camptothecin"],
}

ADC_LINKERS: dict[str, list[str]] = {
    "valine-citrulline": ["valine-citrulline", "val-cit", "vc linker", "mc-vc-PAB", "Val-Cit"],
    "GGFG tetrapeptide": ["GGFG", "glycine-glycine-phenylalanine-glycine", "tetrapeptide-based linker"],
    "SMCC (non-cleavable)": ["SMCC", "non-cleavable thioether", "MCC linker"],
    "CL2A": ["CL2A", "hydrolysable linker"],
    "hydrazone": ["hydrazone", "acid-labile linker"],
    "disulfide": ["disulfide linker", "SPDB", "SPP linker"],
    "glucuronide": ["glucuronide", "beta-glucuronide"],
    "valine-alanine": ["valine-alanine", "val-ala"],
}

INDICATIONS: dict[str, list[str]] = {
    "breast cancer": ["breast cancer", "breast carcinoma", "mammary carcinoma"],
    "non-small cell lung cancer": ["non-small cell lung cancer", "nsclc", "non-small-cell lung"],
    "small cell lung cancer": ["small cell lung cancer", "sclc"],
    "gastric cancer": ["gastric cancer", "stomach cancer", "gastroesophageal junction"],
    "colorectal cancer": ["colorectal cancer", "colon cancer", "rectal cancer"],
    "urothelial cancer": ["urothelial", "bladder cancer"],
    "prostate cancer": ["prostate cancer", "mcrpc", "castration-resistant prostate"],
    "ovarian cancer": ["ovarian cancer", "ovarian carcinoma"],
    "pancreatic cancer": ["pancreatic cancer", "pancreatic ductal adenocarcinoma", "pdac"],
    "melanoma": ["melanoma"],
    "hepatocellular carcinoma": ["hepatocellular carcinoma", "liver cancer", "hcc"],
    "renal cell carcinoma": ["renal cell carcinoma", "kidney cancer"],
    "head and neck cancer": ["head and neck", "hnscc"],
    "glioblastoma": ["glioblastoma", "glioma"],
    "neuroendocrine tumors": ["neuroendocrine tumor", "neuroendocrine tumour", "gep-net"],
    "acute myeloid leukemia": ["acute myeloid leukemia", "acute myeloid leukaemia", "aml"],
    "acute lymphoblastic leukemia": ["acute lymphoblastic leukemia", "b-all"],
    "chronic lymphocytic leukemia": ["chronic lymphocytic leukemia", "cll"],
    "multiple myeloma": ["multiple myeloma", "myeloma"],
    "diffuse large B-cell lymphoma": ["diffuse large b-cell lymphoma", "dlbcl"],
    "lymphoma": ["lymphoma", "non-hodgkin"],
    "solid tumors": ["solid tumor", "solid tumour", "advanced cancer", "cancer"],
}

CLAIM_TYPES = ["composition_of_matter", "method_of_use", "formulation", "combination", "process"]

# Words/phrases signalling claim types in independent claims (lower-case).
CLAIM_TYPE_PHRASES: dict[str, list[str]] = {
    "combination": ["in combination with", "combination therapy", "a combination comprising", "co-administ",
                    "and a second therapeutic agent", "kit comprising"],
    "formulation": ["pharmaceutical formulation", "lyophilized", "lyophilised", "aqueous formulation",
                    "dosage form", "buffer", "excipient", "tablet", "subcutaneous formulation"],
    "process": ["process for preparing", "method of preparing", "method for producing", "method of manufacturing",
                "process for producing", "method of making", "purification"],
    "method_of_use": ["method of treating", "method for treating", "method of treatment", "use of",
                      "for use in", "administering to a subject", "method of inhibiting"],
    "composition_of_matter": ["a compound", "an antibody", "an isolated antibody", "a conjugate",
                              "an antibody-drug conjugate", "a chimeric antigen receptor", "a bispecific",
                              "a composition comprising", "a nucleic acid", "a polypeptide", "an immunoconjugate"],
}

# Typical (target -> plausible modalities) used by the synthetic generator.
TARGET_MODALITIES: dict[str, list[str]] = {
    "ERBB2": ["adc", "mab", "bispecific", "small_molecule", "car_t", "vaccine"],
    "ERBB3": ["adc", "mab"],
    "EGFR": ["small_molecule", "mab", "adc", "bispecific"],
    "TACSTD2": ["adc", "mab"],
    "NECTIN4": ["adc", "radioligand"],
    "CLDN18": ["adc", "car_t", "mab", "bispecific"],
    "CD276": ["adc", "car_t", "mab", "radioligand"],
    "SLC39A6": ["adc"],
    "FOLR1": ["adc", "mab"],
    "MSLN": ["adc", "car_t", "mab"],
    "CEACAM5": ["adc", "bispecific"],
    "MUC16": ["adc", "bispecific", "car_t"],
    "MUC1": ["vaccine", "car_t", "adc"],
    "CDH6": ["adc"],
    "DLL3": ["bispecific", "adc", "car_t", "radioligand"],
    "FOLH1": ["radioligand", "adc", "car_t", "bispecific"],
    "SSTR2": ["radioligand"],
    "MS4A1": ["mab", "bispecific", "car_t"],
    "CD19": ["car_t", "bispecific", "mab", "adc"],
    "CD22": ["adc", "car_t"],
    "CD33": ["adc", "bispecific", "car_t"],
    "CD38": ["mab", "adc", "car_t"],
    "TNFRSF17": ["car_t", "bispecific", "adc"],
    "GPRC5D": ["bispecific", "car_t"],
    "PDCD1": ["mab", "bispecific", "small_molecule"],
    "CD274": ["mab", "bispecific", "small_molecule", "vaccine"],
    "CTLA4": ["mab", "bispecific"],
    "LAG3": ["mab", "bispecific"],
    "TIGIT": ["mab", "bispecific"],
    "HAVCR2": ["mab"],
    "KRAS": ["small_molecule", "vaccine", "rna", "cell_therapy"],
    "BRAF": ["small_molecule"],
    "ALK": ["small_molecule"],
    "MET": ["small_molecule", "adc", "bispecific", "mab"],
    "FGFR2": ["small_molecule", "mab"],
    "PIK3CA": ["small_molecule"],
    "MTOR": ["small_molecule"],
    "CDK4": ["small_molecule"],
    "CDK6": ["small_molecule"],
    "PARP1": ["small_molecule"],
    "BTK": ["small_molecule"],
    "BCL2": ["small_molecule", "rna"],
    "EZH2": ["small_molecule"],
    "IDH1": ["small_molecule"],
    "KIT": ["small_molecule", "mab"],
    "VEGFA": ["mab", "small_molecule", "rna"],
    "KDR": ["small_molecule", "mab"],
    "ROR1": ["adc", "car_t", "mab"],
    "ESR1": ["small_molecule"],
    "AR": ["small_molecule"],
    "MDM2": ["small_molecule"],
    "WEE1": ["small_molecule"],
    "MAGEA4": ["cell_therapy", "vaccine"],
    "CTAG1B": ["cell_therapy", "vaccine"],
}


def alias_index() -> dict[str, str]:
    """lower-case alias (and symbol) -> HGNC symbol."""
    idx: dict[str, str] = {}
    for sym, aliases in TARGETS.items():
        idx[sym.lower()] = sym
        for a in aliases:
            idx.setdefault(a.lower(), sym)
    return idx


def normalize_target(name: str) -> str | None:
    """Map a free-text target mention to an HGNC symbol, or None if unknown."""
    if not name:
        return None
    key = name.strip().lower()
    idx = alias_index()
    if key in idx:
        return idx[key]
    # tolerate "anti-HER2", "HER2-directed", "HER2-positive"
    for prefix in ("anti-", "anti "):
        if key.startswith(prefix) and key[len(prefix):] in idx:
            return idx[key[len(prefix):]]
    for suffix in ("-directed", "-targeted", "-targeting", "-positive", "-expressing", " protein", " gene"):
        if key.endswith(suffix) and key[: -len(suffix)] in idx:
            return idx[key[: -len(suffix)]]
    return None
