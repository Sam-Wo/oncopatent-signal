"""Synthetic oncology patent world.

Generates a realistic, fully offline stand-in for the real data sources so the
whole pipeline can be developed, tested and demonstrated without BigQuery
credentials or API keys:

* BigQuery-shaped nested publication rows (same column names as
  ``patents-public-data.patents.publications``), several publications per family
  across jurisdictions, English and non-English text, CPC codes, harmonised
  assignee names with realistic variation, and publication-level citations.
* ClinicalTrials.gov v2-shaped study records and EDGAR-like SEC filing records.
* A latent "development program" process: some families seed real programs whose
  trials/SEC mentions appear years after the priority date, sometimes sponsored by
  a parent, acquirer or licensee rather than the assignee. Decoy programs (same
  sponsor/target/modality but no patent in the set) make linking non-trivial.
* Topic dynamics: emerging (TROP2 ADCs, KRAS G12C, PSMA radioligands, ...) and
  declining topics, so landscape/emergence analysis has something to find.
* Non-oncology decoy publications that hit the candidate query, so the oncology
  filter can be evaluated.
* Ground truth tables for every latent quantity (``truth_*.parquet``).

Everything here is fictional: company names, drug codes, publication numbers
(contain an ``S``), NCT ids (``NCT9...``). Gene symbols are real.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from oncopatent.io import write_parquet
from oncopatent.vocab import ADC_LINKERS, ADC_PAYLOADS, TARGET_MODALITIES, TARGETS

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------
# static tables
# --------------------------------------------------------------------------------------

SYL_A = ["Cor", "Ver", "Hel", "Ast", "Nov", "Zen", "Ori", "Cal", "Lum", "Ary", "Sol", "Tes", "Vel", "Myr",
         "Ond", "Pra", "Kin", "Xan", "Bel", "Quo", "Tal", "Era", "Iso", "Ner", "Vas", "Ryn", "Oph", "Sev",
         "Ul", "Gal", "Ard", "Bri", "Dax", "Fen", "Gry", "Hal", "Jor", "Kal", "Mor", "Pel", "Ran", "Sta",
         "Tor", "Vin", "Wex", "Yor", "Zal", "Cyn", "Elo", "Ivo"]
SYL_B = ["vantis", "idor", "ixa", "eon", "ara", "ova", "ion", "era", "ithra", "onix", "ylos", "ena", "axis",
         "umen", "orra", "enta", "iva", "ex", "yra", "anta", "ovia", "ent", "arix", "olis", "ane", "imor",
         "una", "esta", "ago", "ilon"]
KIND_SUFFIX = {
    "big_pharma": ["Pharma AG", "Pharmaceutical Co., Ltd.", "plc", "Inc.", "S.A."],
    "mid_pharma": ["Pharmaceuticals, Inc.", "Biopharma Inc.", "Therapeutics Ltd", "Pharma Co., Ltd."],
    "biotech": ["Therapeutics, Inc.", "Bio, Inc.", "Biosciences Inc.", "Oncology Inc.", "Biologics Ltd",
                "Therapeutics Ltd", "Immunotherapeutics Inc."],
    "academic": ["University", "Institute for Cancer Research", "Medical Center", "Cancer Center"],
    "external": ["Pharma GmbH", "Therapeutics, Inc.", "Bio Co., Ltd.", "Oncology Ltd"],
}
SUFFIX_UPPER = {
    "Pharma AG": "PHARMA AG", "Pharmaceutical Co., Ltd.": "PHARMACEUTICAL CO LTD", "plc": "PLC", "Inc.": "INC",
    "S.A.": "SA", "Pharmaceuticals, Inc.": "PHARMACEUTICALS INC", "Biopharma Inc.": "BIOPHARMA INC",
    "Therapeutics Ltd": "THERAPEUTICS LTD", "Pharma Co., Ltd.": "PHARMA CO LTD",
    "Therapeutics, Inc.": "THERAPEUTICS INC", "Bio, Inc.": "BIO INC", "Biosciences Inc.": "BIOSCIENCES INC",
    "Oncology Inc.": "ONCOLOGY INC", "Biologics Ltd": "BIOLOGICS LTD",
    "Immunotherapeutics Inc.": "IMMUNOTHERAPEUTICS INC", "University": "UNIVERSITY",
    "Institute for Cancer Research": "INSTITUTE FOR CANCER RESEARCH", "Medical Center": "MEDICAL CENTER",
    "Cancer Center": "CANCER CENTER", "Pharma GmbH": "PHARMA GMBH", "Bio Co., Ltd.": "BIO CO LTD",
    "Oncology Ltd": "ONCOLOGY LTD", "Biologics GmbH": "BIOLOGICS GMBH", "Research Ltd": "RESEARCH LTD",
}
COUNTRIES = ["US", "US", "US", "JP", "DE", "CH", "GB", "CN", "KR", "FR"]
SURNAMES = ["SMITH", "TANAKA", "MULLER", "CHEN", "GARCIA", "KIM", "ROSSI", "NOVAK", "SATO", "WANG", "LEE",
            "MARTIN", "SCHMIDT", "LI", "JOHNSON", "SUZUKI", "BROWN", "PARK", "FISCHER", "ZHANG", "MOREAU",
            "LOPEZ", "WEBER", "ITO", "NGUYEN", "PATEL", "COHEN", "LARSEN", "OKAFOR", "SILVA"]
GIVEN = ["JOHN", "YUKI", "ANNA", "WEI", "MARIA", "JI-HOON", "LUCA", "PETRA", "HIROSHI", "LING", "DAVID",
         "SOPHIE", "KLAUS", "MEI", "SARAH", "KENJI", "ROBERT", "MIN-JI", "LENA", "XIAO", "CLAIRE", "CARLOS",
         "JONAS", "AIKO", "THU", "RAVI", "NOA", "ERIK", "CHIDI", "ANA"]

# modality base curves: (midpoint year, steepness, floor, ceiling)
MODALITY_CURVE = {
    "small_molecule": (2005, 0.15, 0.85, 1.25),
    "mab": (2006, 0.30, 0.50, 1.00),
    "adc": (2017, 0.45, 0.10, 1.40),
    "bispecific": (2018, 0.50, 0.06, 1.00),
    "car_t": (2015, 0.60, 0.02, 0.85),
    "cell_therapy": (2018, 0.50, 0.10, 1.10),
    "vaccine": (2019, 0.40, 0.40, 1.00),
    "rna": (2017, 0.45, 0.25, 1.10),
    "radioligand": (2020, 0.60, 0.05, 0.90),
    "other": (2010, 0.20, 0.20, 0.35),
}
# topic breakouts: (target, modality) -> breakout year (strong growth afterwards)
BREAKOUTS = {
    ("TACSTD2", "adc"): 2016, ("NECTIN4", "adc"): 2016, ("ERBB2", "adc"): 2013, ("KRAS", "small_molecule"): 2016,
    ("FOLH1", "radioligand"): 2017, ("CLDN18", "adc"): 2019, ("CD276", "adc"): 2019, ("DLL3", "bispecific"): 2018,
    ("GPRC5D", "bispecific"): 2019, ("TNFRSF17", "car_t"): 2016, ("TNFRSF17", "bispecific"): 2018,
    ("CDH6", "adc"): 2020, ("SSTR2", "radioligand"): 2017, ("CD19", "car_t"): 2012, ("PDCD1", "mab"): 2010,
    ("CD274", "mab"): 2011, ("CLDN18", "car_t"): 2019, ("ERBB3", "adc"): 2019, ("MET", "adc"): 2019,
    ("CEACAM5", "adc"): 2019, ("TIGIT", "mab"): 2018, ("KRAS", "vaccine"): 2020, ("CD3E", "bispecific"): 2017,
}
# topics that decline after a year
DECLINES = {("PDCD1", "mab"): 2017, ("CTLA4", "mab"): 2012, ("VEGFA", "mab"): 2010, ("BRAF", "small_molecule"): 2014,
            ("MTOR", "small_molecule"): 2011, ("CD274", "mab"): 2018, ("MS4A1", "mab"): 2009,
            ("KDR", "small_molecule"): 2012, ("EGFR", "mab"): 2010}
# literature booms without matching patent growth (white space)
LIT_BOOMS = {"CDH6": 2016, "MAGEA4": 2017, "ROR1": 2016, "HAVCR2": 2016, "WEE1": 2017, "LAG3": 2015,
             "MUC1": 2019, "CTAG1B": 2018}

TARGET_INDICATIONS = {
    "ERBB2": ["breast cancer", "gastric cancer", "colorectal cancer"],
    "ERBB3": ["breast cancer", "non-small cell lung cancer"],
    "EGFR": ["non-small cell lung cancer", "colorectal cancer", "head and neck cancer"],
    "TACSTD2": ["breast cancer", "non-small cell lung cancer", "urothelial cancer"],
    "NECTIN4": ["urothelial cancer", "breast cancer"],
    "CLDN18": ["gastric cancer", "pancreatic cancer"],
    "CD276": ["prostate cancer", "small cell lung cancer", "head and neck cancer"],
    "SLC39A6": ["breast cancer"], "FOLR1": ["ovarian cancer"], "MSLN": ["ovarian cancer", "pancreatic cancer"],
    "CEACAM5": ["colorectal cancer", "non-small cell lung cancer"], "MUC16": ["ovarian cancer"],
    "MUC1": ["breast cancer", "pancreatic cancer"], "CDH6": ["ovarian cancer", "renal cell carcinoma"],
    "DLL3": ["small cell lung cancer"], "FOLH1": ["prostate cancer"], "SSTR2": ["neuroendocrine tumors"],
    "MS4A1": ["diffuse large B-cell lymphoma", "chronic lymphocytic leukemia"],
    "CD19": ["diffuse large B-cell lymphoma", "acute lymphoblastic leukemia"],
    "CD22": ["acute lymphoblastic leukemia"], "CD33": ["acute myeloid leukemia"], "CD38": ["multiple myeloma"],
    "TNFRSF17": ["multiple myeloma"], "GPRC5D": ["multiple myeloma"], "CD3E": ["solid tumors"],
    "PDCD1": ["melanoma", "non-small cell lung cancer"], "CD274": ["non-small cell lung cancer", "urothelial cancer"],
    "CTLA4": ["melanoma"], "LAG3": ["melanoma"], "TIGIT": ["non-small cell lung cancer"], "HAVCR2": ["melanoma"],
    "KRAS": ["non-small cell lung cancer", "colorectal cancer", "pancreatic cancer"], "BRAF": ["melanoma"],
    "ALK": ["non-small cell lung cancer"], "MET": ["non-small cell lung cancer"], "FGFR2": ["gastric cancer"],
    "PIK3CA": ["breast cancer"], "MTOR": ["renal cell carcinoma"], "CDK4": ["breast cancer"],
    "CDK6": ["breast cancer"], "PARP1": ["ovarian cancer", "prostate cancer"],
    "BTK": ["chronic lymphocytic leukemia"], "BCL2": ["chronic lymphocytic leukemia", "acute myeloid leukemia"],
    "EZH2": ["lymphoma"], "IDH1": ["acute myeloid leukemia", "glioblastoma"], "KIT": ["solid tumors"],
    "VEGFA": ["colorectal cancer", "renal cell carcinoma"], "KDR": ["hepatocellular carcinoma"],
    "ROR1": ["chronic lymphocytic leukemia", "breast cancer"], "ESR1": ["breast cancer"],
    "AR": ["prostate cancer"], "MDM2": ["solid tumors"], "WEE1": ["ovarian cancer"],
    "MAGEA4": ["solid tumors"], "CTAG1B": ["melanoma"],
}
INDICATION_TEXT = {
    "breast cancer": ["breast cancer", "HER2-low breast cancer", "triple-negative breast cancer"],
    "non-small cell lung cancer": ["non-small cell lung cancer", "NSCLC"],
    "small cell lung cancer": ["small cell lung cancer", "SCLC"],
    "gastric cancer": ["gastric cancer", "gastroesophageal junction adenocarcinoma"],
    "colorectal cancer": ["colorectal cancer", "metastatic colorectal cancer"],
    "urothelial cancer": ["urothelial carcinoma", "bladder cancer"],
    "prostate cancer": ["metastatic castration-resistant prostate cancer", "prostate cancer"],
    "ovarian cancer": ["ovarian cancer", "platinum-resistant ovarian cancer"],
    "pancreatic cancer": ["pancreatic cancer", "pancreatic ductal adenocarcinoma"],
    "melanoma": ["melanoma", "metastatic melanoma"],
    "hepatocellular carcinoma": ["hepatocellular carcinoma"],
    "renal cell carcinoma": ["renal cell carcinoma"],
    "head and neck cancer": ["head and neck squamous cell carcinoma"],
    "glioblastoma": ["glioblastoma"],
    "neuroendocrine tumors": ["gastroenteropancreatic neuroendocrine tumors", "neuroendocrine tumors"],
    "acute myeloid leukemia": ["acute myeloid leukemia"],
    "acute lymphoblastic leukemia": ["acute lymphoblastic leukemia", "B-cell acute lymphoblastic leukemia"],
    "chronic lymphocytic leukemia": ["chronic lymphocytic leukemia"],
    "multiple myeloma": ["multiple myeloma", "relapsed or refractory multiple myeloma"],
    "diffuse large B-cell lymphoma": ["diffuse large B-cell lymphoma"],
    "lymphoma": ["non-Hodgkin lymphoma", "follicular lymphoma"],
    "solid tumors": ["solid tumors", "advanced solid tumours"],
}
MODALITY_CPC = {
    "adc": ["A61K47/6803", "A61K47/6849", "A61K47/6851", "C07K16/30", "A61P35/00"],
    "mab": ["C07K16/2803", "C07K16/30", "A61K39/39558", "A61P35/00"],
    "bispecific": ["C07K16/2809", "C07K16/468", "C07K16/30", "A61P35/00"],
    "small_molecule": ["C07D401/14", "C07D471/04", "C07D487/04", "A61K31/505", "A61P35/00"],
    "car_t": ["C07K14/7051", "C12N5/0636", "A61K40/11", "A61P35/00"],
    "cell_therapy": ["C12N5/0646", "C07K14/7051", "A61K40/15", "A61P35/00"],
    "vaccine": ["A61K39/0011", "A61K39/001102", "A61P35/00"],
    "rna": ["C12N15/1135", "A61K31/713", "A61P35/00"],
    "radioligand": ["A61K51/0482", "A61K51/088", "A61P35/00"],
    "other": ["A61K35/768", "C12N15/86", "A61P35/00"],
}
HEME = {"acute myeloid leukemia", "acute lymphoblastic leukemia", "chronic lymphocytic leukemia",
        "multiple myeloma", "diffuse large B-cell lymphoma", "lymphoma"}
CHEM = ["pyrimidine", "quinazoline", "pyrazolopyrimidine", "indazole", "pyridone", "tetrahydroisoquinoline",
        "macrocyclic", "spirocyclic", "imidazopyridine", "quinoline", "benzimidazole", "piperazine"]
MODALITY_NOUN = {
    "adc": "antibody-drug conjugate", "mab": "antibody", "bispecific": "bispecific antibody",
    "small_molecule": "compound", "car_t": "CAR T cell", "cell_therapy": "engineered T cell",
    "vaccine": "vaccine", "rna": "oligonucleotide", "radioligand": "radiopharmaceutical",
    "other": "oncolytic virus",
}
INN_STEM = {"adc": "mab", "mab": "mab", "bispecific": "tamab", "small_molecule": "sib", "car_t": "cel",
            "cell_therapy": "cel", "vaccine": "vac", "rna": "rsen", "radioligand": "tide", "other": "vec"}
PAYLOAD_ERA = {  # payload -> (start, end) years of popularity
    "MMAE": (2003, 2030), "MMAF": (2006, 2018), "DXd": (2014, 2030), "exatecan": (2017, 2030),
    "SN-38": (2010, 2030), "DM1": (2003, 2016), "DM4": (2006, 2020), "PBD": (2011, 2019),
    "calicheamicin": (2000, 2012), "duocarmycin": (2010, 2020), "eribulin": (2016, 2030),
    "topoisomerase I inhibitor": (2017, 2030),
}
PAYLOAD_LINKER = {"MMAE": "valine-citrulline", "MMAF": "SMCC (non-cleavable)", "DXd": "GGFG tetrapeptide",
                  "exatecan": "GGFG tetrapeptide", "SN-38": "CL2A", "DM1": "SMCC (non-cleavable)",
                  "DM4": "disulfide", "PBD": "valine-alanine", "calicheamicin": "hydrazone",
                  "duocarmycin": "valine-citrulline", "eribulin": "valine-citrulline",
                  "topoisomerase I inhibitor": "glucuronide"}
BOILERPLATE = [
    "Pharmaceutical compositions comprising the {noun} and a pharmaceutically acceptable carrier are also provided.",
    "Also provided are nucleic acids, vectors, host cells and methods of producing the {noun}.",
    "The {noun} exhibits favourable pharmacokinetic properties and an improved therapeutic index in preclinical models.",
    "Methods of diagnosing and monitoring patients are further described.",
    "The disclosure further relates to kits and articles of manufacture.",
    "Dosing regimens and routes of administration are described.",
]
DISTRACTOR = [
    "Resistance to existing {alias}-directed therapies remains a significant clinical problem.",
    "Unlike prior {alias} inhibitors, the present approach does not require patient pre-selection.",
    "Combination with standard of care, such as {alias} blockade, is contemplated.",
]


def _logistic(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


@dataclass
class Company:
    company_id: str
    name_stem: str
    suffix: str
    kind: str
    size: float
    public: bool
    cik: str | None
    country: str
    prefix: str
    founded: int
    parent_id: str | None = None
    acquired_by: str | None = None
    acquired_year: int | None = None
    focus_modalities: list[str] = field(default_factory=list)
    focus_targets: list[str] = field(default_factory=list)
    inventors: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        if self.kind == "academic":
            return f"{self.name_stem} {self.suffix}" if self.suffix != "University" else f"University of {self.name_stem}"
        return f"{self.name_stem} {self.suffix}"

    @property
    def name_upper(self) -> str:
        if self.kind == "academic" and self.suffix == "University":
            return f"UNIV {self.name_stem.upper()}"
        return f"{self.name_stem.upper()} {SUFFIX_UPPER.get(self.suffix, self.suffix.upper())}"

    def aliases(self) -> list[str]:
        base = self.name_stem
        out = [self.name, self.name_upper, base if self.kind != "academic" else self.name]
        out.append(self.name.replace(",", "").replace(".", ""))
        return list(dict.fromkeys(out))


class World:
    """Holds the generator state; call ``build()`` then ``write(paths)``."""

    def __init__(self, cfg):
        sc = cfg["synthetic"]
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.n_target = int(sc["n_families"])
        self.decoy_fraction = float(sc["decoy_fraction"])
        self.y0, self.y1 = int(sc["start_year"]), int(sc["end_year"])
        self.as_of = cfg.as_of
        self.alias_coverage = float(sc["alias_table_coverage"])
        self.companies: dict[str, Company] = {}
        self.external: dict[str, Company] = {}
        self.families: list[dict] = []
        self.programs: list[dict] = []
        self.trials: list[dict] = []
        self.sec: list[dict] = []
        self.truth_links: list[dict] = []
        self.pubs: list[dict] = []
        self._seq = 0
        self._used_names: set[str] = set()
        self._used_prefixes: set[str] = set()
        self._nct = 0
        self._acc = 0
        self._code_numbers: dict[str, int] = {}

    # ------------------------------------------------------------------ helpers
    def _choice(self, seq, p=None):
        idx = self.rng.choice(len(seq), p=p)
        return seq[idx]

    def _date_in_year(self, year: float) -> dt.date:
        y = int(math.floor(year))
        day = int((year - y) * 365) if year != y else int(self.rng.integers(0, 365))
        return dt.date(y, 1, 1) + dt.timedelta(days=min(day, 364))

    @staticmethod
    def _add_years(d: dt.date, years: float) -> dt.date:
        return d + dt.timedelta(days=int(round(years * 365.25)))

    def _new_stem(self) -> str:
        for _ in range(1000):
            s = self._choice(SYL_A) + self._choice(SYL_B)
            if s not in self._used_names:
                self._used_names.add(s)
                return s
        raise RuntimeError("name space exhausted")

    def _new_prefix(self, stem: str) -> str:
        cands = [stem[:3].upper(), (stem[0] + stem[2] + stem[-1]).upper(), (stem[:2] + stem[-1]).upper()]
        for c in cands:
            if c not in self._used_prefixes:
                self._used_prefixes.add(c)
                return c
        while True:
            c = "".join(self.rng.choice(list("ABCDEFGHJKLMNPRSTVWXYZ"), 3))
            if c not in self._used_prefixes:
                self._used_prefixes.add(c)
                return c

    # ------------------------------------------------------------------ companies
    def _make_company(self, kind: str, idx: int, external: bool = False) -> Company:
        r = self.rng
        stem = self._new_stem()
        suffix = self._choice(KIND_SUFFIX[kind])
        size = {"big_pharma": r.uniform(0.8, 1.0), "mid_pharma": r.uniform(0.45, 0.7),
                "biotech": r.uniform(0.05, 0.3), "academic": r.uniform(0.1, 0.3),
                "external": r.uniform(0.1, 0.9)}[kind]
        public = kind in ("big_pharma", "mid_pharma") or (kind == "biotech" and r.random() < 0.5) or (
            kind == "external" and r.random() < 0.6)
        founded = self.y0 - 20 if kind in ("big_pharma", "mid_pharma", "academic") else int(r.integers(self.y0 - 5, self.y1 - 4))
        cid = f"{'X' if external else 'C'}{idx:03d}"
        mods = list(MODALITY_CURVE)
        if kind in ("big_pharma", "mid_pharma"):
            fm = list(r.choice(mods, size=int(r.integers(4, 8)), replace=False))
            ft = list(r.choice(list(TARGET_MODALITIES), size=int(r.integers(8, 16)), replace=False))
        elif kind == "academic":
            fm = list(r.choice(["car_t", "cell_therapy", "vaccine", "mab", "small_molecule", "rna", "radioligand"],
                               size=3, replace=False))
            ft = list(r.choice(list(TARGET_MODALITIES), size=int(r.integers(4, 8)), replace=False))
        else:
            fm = list(r.choice([m for m in mods if m != "other"], size=int(r.integers(1, 3)), replace=False))
            compatible = [t for t, ms in TARGET_MODALITIES.items() if set(ms) & set(fm)]
            ft = list(r.choice(compatible, size=min(len(compatible), int(r.integers(2, 5))), replace=False))
        inv = [f"{self._choice(SURNAMES)} {self._choice(GIVEN)}" for _ in range(int(r.integers(8, 40)))]
        return Company(
            company_id=cid, name_stem=stem, suffix=suffix, kind=kind, size=float(size), public=bool(public),
            cik=f"99{int(r.integers(10_000_000, 99_999_999))}" if public else None,
            country=self._choice(COUNTRIES), prefix=self._new_prefix(stem), founded=founded,
            focus_modalities=fm, focus_targets=ft, inventors=list(dict.fromkeys(inv)),
        )

    def build_companies(self) -> None:
        r = self.rng
        counts = {"big_pharma": 12, "mid_pharma": 20, "biotech": 75, "academic": 18}
        i = 0
        for kind, n in counts.items():
            for _ in range(n):
                i += 1
                c = self._make_company(kind, i)
                self.companies[c.company_id] = c
        bigs = [c for c in self.companies.values() if c.kind in ("big_pharma",)]
        mids = [c for c in self.companies.values() if c.kind == "mid_pharma"]
        # subsidiaries of big pharma (file patents under their own name; parent sponsors trials)
        for parent in bigs:
            for _ in range(int(r.integers(1, 3))):
                i += 1
                sub = self._make_company("biotech", i)
                sub.kind = "subsidiary"
                sub.parent_id = parent.company_id
                sub.public = False
                sub.cik = None
                sub.size = parent.size * 0.6
                sub.founded = self.y0 - 10
                if r.random() < 0.5:  # derived name, e.g. "Orvanta Biologics GmbH"
                    sub.name_stem = parent.name_stem
                    sub.suffix = self._choice(["Biologics GmbH", "Research Ltd"])
                sub.focus_modalities = list(r.choice(parent.focus_modalities, size=min(2, len(parent.focus_modalities)), replace=False))
                sub.focus_targets = list(r.choice(parent.focus_targets, size=min(4, len(parent.focus_targets)), replace=False))
                self.companies[sub.company_id] = sub
        # acquisitions of biotechs
        acquirers = bigs + mids
        for c in list(self.companies.values()):
            if c.kind == "biotech" and r.random() < 0.38:
                yr = int(r.integers(max(c.founded + 4, 2006), self.y1 + 2))
                if yr <= self.as_of.year:
                    acq = self._choice(acquirers)
                    c.acquired_by, c.acquired_year = acq.company_id, yr
        # external companies: sponsor decoy programs, never appear as assignees
        for j in range(60):
            kind = "external"
            e = self._make_company(kind, j + 1, external=True)
            self.external[e.company_id] = e

    def developer_at(self, company_id: str, year: float) -> tuple[str, str]:
        """Entity that sponsors development for a company at a given year, plus relationship."""
        c = self.companies[company_id]
        if c.parent_id:
            return c.parent_id, "subsidiary"
        if c.acquired_by and c.acquired_year is not None and year >= c.acquired_year:
            return c.acquired_by, "acquired"
        return company_id, "self"

    def company(self, cid: str) -> Company:
        return self.companies.get(cid) or self.external[cid]

    # ------------------------------------------------------------------ topics
    def topic_intensity(self, target: str, modality: str, year: int, base: float) -> float:
        mid, k, floor, ceil = MODALITY_CURVE[modality]
        v = floor + (ceil - floor) * _logistic(k * (year - mid))
        b = BREAKOUTS.get((target, modality))
        if b is not None:
            v *= 1.0 + 4.0 * _logistic(0.9 * (year - b - 1.5)) if year >= b - 3 else 0.6
        d = DECLINES.get((target, modality))
        if d is not None and year > d:
            v *= math.exp(-0.18 * (year - d))
        return base * v

    def build_topics(self) -> pd.DataFrame:
        r = self.rng
        rows = []
        for t, mods in TARGET_MODALITIES.items():
            for rank, m in enumerate(mods):
                base = float(r.lognormal(0.0, 0.5)) * (1.4 if rank == 0 else 1.0 / (1 + 0.3 * rank))
                if t in LIT_BOOMS:
                    base *= 0.45
                for y in range(self.y0, self.y1 + 1):
                    rows.append((t, m, y, self.topic_intensity(t, m, y, base)))
        df = pd.DataFrame(rows, columns=["target", "modality", "year", "intensity"])
        # overall field growth ~ +4%/yr
        df["intensity"] *= np.exp(0.04 * (df["year"] - self.y0))
        return df

    # ------------------------------------------------------------------ text
    def alias(self, sym: str) -> str:
        aliases = [a for a in TARGETS.get(sym, []) if len(a) <= 40]
        p = self.rng.random()
        if sym == "CLDN18":
            return self._choice(["Claudin 18.2", "CLDN18.2", "claudin-18.2"])
        if p < 0.3 or not aliases:
            return sym
        if p < 0.75:
            return aliases[0]
        return self._choice(aliases)

    def indication_text(self, ind: str) -> str:
        return self._choice(INDICATION_TEXT.get(ind, [ind]))

    def make_text(self, fam: dict) -> None:
        """Title, abstract, claims, description for a family (English)."""
        r = self.rng
        t, m, ct = fam["true_targets"][0], fam["true_modality"], fam["true_claim_type"]
        T = self.alias(t)
        T2 = self.alias(fam["true_targets"][1]) if len(fam["true_targets"]) > 1 else None
        noun = MODALITY_NOUN[m]
        P = fam.get("true_payload")
        L = fam.get("true_linker")
        P_txt = self._choice(ADC_PAYLOADS[P]) if P else None
        L_txt = self._choice(ADC_LINKERS[L]).removesuffix(" linker") if L else None
        inds = [self.indication_text(i) for i in fam["true_indications"]]
        IND = inds[0]
        code = fam["true_drug_codes"][0] if fam["true_drug_codes"] else None
        chem = self._choice(CHEM)

        com_titles = {
            "adc": [f"Anti-{T} antibody-drug conjugates and uses thereof", f"{T}-targeting immunoconjugates comprising {P_txt}",
                    f"Antibody-drug conjugate comprising an anti-{T} antibody and {P_txt}", f"Novel {T} ADCs with cleavable linkers"],
            "mab": [f"Anti-{T} antibodies and methods of use", f"Humanized antibodies against {T}",
                    f"Antibodies binding {T} and uses thereof"],
            "bispecific": [f"Bispecific antibodies binding {T} and {T2}", f"{T} x {T2} T cell engaging molecules",
                           f"Multispecific antigen-binding proteins targeting {T}"],
            "small_molecule": [f"{chem.capitalize()} compounds as {T} inhibitors", f"Substituted {chem} derivatives for inhibiting {T}",
                               f"Heterocyclic compounds useful as {T} inhibitors", f"Covalent inhibitors of {T}"],
            "car_t": [f"Chimeric antigen receptors targeting {T}", f"{T}-specific CAR T cells and uses thereof"],
            "cell_therapy": [f"Engineered T cell receptors recognizing {T}", f"Natural killer cells redirected against {T}"],
            "vaccine": [f"{T} peptide vaccines for cancer", f"Neoantigen vaccine compositions targeting {T}",
                        f"mRNA cancer vaccines encoding {T} epitopes"],
            "rna": [f"siRNA compositions for inhibiting {T} expression", f"Antisense oligonucleotides targeting {T}"],
            "radioligand": [f"Radiolabeled {T} ligands for imaging and therapy", f"{T}-targeting radiopharmaceuticals",
                            f"Lutetium-177 labeled compounds binding {T}"],
            "other": [f"Oncolytic viruses encoding anti-{T} agents", f"Gene therapy vectors targeting {T}-expressing tumors"],
        }
        thing = f"{T} {noun}" if m != "small_molecule" else f"{T} inhibitor"
        other_titles = {
            "method_of_use": [f"Methods of treating {IND} with a {thing}", f"Use of an anti-{T} {noun} in {IND}",
                              f"Treatment of {T}-positive cancers", f"Dosing regimens for {code or 'a ' + thing}"],
            "combination": [f"Combination of a {thing} with a PD-1 inhibitor", f"Combination therapies comprising {code or 'a ' + thing}",
                            f"Synergistic combinations for treating {IND}"],
            "formulation": [f"Stable formulations of anti-{T} {noun}s", f"Lyophilized formulation comprising {code or 'a ' + thing}",
                            f"Subcutaneous formulations of a {thing}"],
            "process": [f"Process for preparing {noun}s targeting {T}", f"Methods of manufacturing {T}-directed {noun}s",
                        f"Purification process for a {thing}"],
        }
        title = self._choice(com_titles[m]) if ct == "composition_of_matter" else self._choice(other_titles[ct])

        opening = {
            "adc": f"The present invention provides antibody-drug conjugates comprising an anti-{T} antibody conjugated via a {L_txt} linker to {P_txt}.",
            "mab": f"Provided herein are monoclonal antibodies and antigen-binding fragments that specifically bind human {T}.",
            "bispecific": f"Disclosed are bispecific antibodies comprising a first binding domain specific for {T} and a second binding domain specific for {T2}.",
            "small_molecule": f"The invention relates to compounds of formula (I), pharmaceutically acceptable salts thereof, and their use as inhibitors of {T}.",
            "car_t": f"Described are chimeric antigen receptors comprising an antigen-binding domain that binds {T}, and T cells expressing them.",
            "cell_therapy": f"Provided are engineered immune cells expressing a T cell receptor that recognizes a {T}-derived peptide.",
            "vaccine": f"The disclosure provides immunogenic compositions comprising {T} antigens for use as cancer vaccines.",
            "rna": f"Provided are oligonucleotides, including siRNA and antisense molecules, that reduce expression of {T}.",
            "radioligand": f"The invention provides radioligands comprising a {T}-binding moiety, a chelator and a radionuclide such as lutetium-177.",
            "other": f"Disclosed are oncolytic viruses engineered to express agents directed against {T}.",
        }[m]
        mech = {
            "adc": f"Upon internalization by {T}-expressing tumor cells, the payload is released and induces cell death.",
            "mab": f"The antibodies block {T} signalling and mediate potent antitumor activity.",
            "bispecific": "The molecules redirect T cells to kill tumor cells and show activity in xenograft models.",
            "small_molecule": f"The compounds show nanomolar potency against {T} and good oral bioavailability.",
            "car_t": "The CAR T cells show robust expansion and tumor clearance in vivo.",
            "cell_therapy": "The cells mediate specific lysis of antigen-positive tumor cells.",
            "vaccine": "Immunization elicits antigen-specific T cell responses.",
            "rna": f"The oligonucleotides achieve durable knockdown of {T} in tumor tissue.",
            "radioligand": "The radioligands show high tumor uptake and rapid renal clearance.",
            "other": "The viruses replicate selectively in tumor cells.",
        }[m]
        use = f"The {noun}s are useful for treating {', '.join(inds[:-1]) + ' and ' + inds[-1] if len(inds) > 1 else IND}."
        if ct != "composition_of_matter":
            lead = {
                "method_of_use": f"Methods of treating {IND} comprising administering a {thing}{' (' + code + ')' if code else ''} are provided.",
                "combination": f"Provided are combinations of a {thing}{' such as ' + code if code else ''} with an anti-PD-1 antibody for treating {IND}.",
                "formulation": f"Stable pharmaceutical formulations of a {thing}{' such as ' + code if code else ''} are provided.",
                "process": f"Processes for manufacturing a {thing}{' such as ' + code if code else ''} with improved yield are disclosed.",
            }[ct]
            sentences = [lead, opening if r.random() < 0.6 else mech]
        else:
            sentences = [opening, mech]
            if code and r.random() < 0.7:
                sentences.append(f"An exemplary {noun} is designated {code}.")
        sentences.append(use)
        if r.random() < 0.6:
            sentences.append(self._choice(BOILERPLATE).format(noun=noun))
        if fam.get("distractor"):
            sentences.insert(1, self._choice(DISTRACTOR).format(alias=self.alias(fam["distractor"])))
        abstract = " ".join(sentences)

        # claims
        n_ind = fam["n_independent_claims"]
        n_claims = fam["n_claims"]
        breadth_words = fam["claim1_words"]
        c1_core = {
            "composition_of_matter": {
                "adc": f"An antibody-drug conjugate comprising an antibody that binds {T}, a {L_txt} linker, and {P_txt}",
                "mab": f"An isolated antibody or antigen-binding fragment thereof that binds {T}",
                "bispecific": f"A bispecific antibody comprising a first antigen-binding domain that binds {T} and a second antigen-binding domain that binds {T2}",
                "small_molecule": f"A compound of formula (I) or a pharmaceutically acceptable salt thereof, wherein the compound inhibits {T}",
                "car_t": f"A chimeric antigen receptor comprising an extracellular antigen-binding domain that binds {T}, a transmembrane domain and an intracellular signalling domain",
                "cell_therapy": f"An engineered T cell comprising a T cell receptor that binds a {T} peptide",
                "vaccine": f"An immunogenic composition comprising a {T} antigen and an adjuvant",
                "rna": f"A double-stranded oligonucleotide that inhibits expression of {T}",
                "radioligand": f"A compound comprising a {T}-binding moiety, a linker and a chelator complexed with a radionuclide",
                "other": f"A recombinant oncolytic virus comprising a nucleic acid encoding an anti-{T} agent",
            }[m],
            "method_of_use": f"A method of treating {IND} in a subject, comprising administering to the subject an effective amount of a {thing}",
            "combination": f"A method of treating cancer comprising administering a {thing} in combination with an anti-PD-1 antibody",
            "formulation": f"A pharmaceutical formulation comprising a {thing}, a buffer, a sugar and a surfactant, wherein the formulation has a pH of 5.0 to 6.5",
            "process": f"A process for preparing a {thing}, comprising the steps of culturing, purifying and formulating",
        }[ct]
        filler = {
            "seq": "wherein the {noun} comprises a heavy chain variable region having at least {pct}% sequence identity to SEQ ID NO: {n}",
            "seq2": "and a light chain variable region comprising CDR-L1, CDR-L2 and CDR-L3 of SEQ ID NO: {n}",
            "sub": "wherein R1 is selected from the group consisting of hydrogen, halogen, C1-6 alkyl and C3-6 cycloalkyl",
            "sub2": "and R2 is optionally substituted aryl or heteroaryl",
            "dose": "wherein the {noun} is administered at a dose of {d} mg/kg",
            "dar": "wherein the average drug-to-antibody ratio is from 2 to {dar}",
            "ph": "wherein the composition has a pH of 5.0 to 6.5",
            "bind": "wherein the {noun} binds with a KD of less than {kd} nM",
        }
        keys = {"adc": ["seq", "seq2", "dar", "bind"], "mab": ["seq", "seq2", "bind"], "bispecific": ["seq", "seq2", "bind"],
                "small_molecule": ["sub", "sub2"], "car_t": ["seq", "bind"], "cell_therapy": ["seq", "bind"]}.get(m, ["bind", "dose"])
        if ct == "formulation":
            keys = ["ph", "dose"]
        clauses = [c1_core]
        used = set()
        while len(" ".join(clauses).split()) < breadth_words and len(used) < len(keys):
            k_ = self._choice([k for k in keys if k not in used])
            used.add(k_)
            clauses.append(filler[k_].format(noun=noun, pct=self._choice([85, 90, 95, 98]), n=int(r.integers(1, 60)),
                                             d=self._choice([0.5, 1, 3, 5.4, 10]), dar=self._choice([4, 6, 8]),
                                             kd=self._choice([1, 5, 10, 50])))
        claims = [f"1. {', '.join(clauses)}."]
        dep_tpl = [
            "The {noun} of claim {k}, wherein the {noun} is humanized.",
            "The {noun} of claim {k}, wherein the subject has {ind}.",
            "The {noun} of claim {k}, wherein the dose is from 0.5 mg/kg to 10 mg/kg.",
            "The {noun} of claim {k}, further comprising a pharmaceutically acceptable carrier.",
            "The {noun} of claim {k}, wherein the cancer is {ind}.",
            "The {noun} of claim {k}, administered intravenously every three weeks.",
        ]
        ind_tpl = [
            f"A pharmaceutical composition comprising the {noun} of any one of the preceding claims.",
            f"A method of treating {self._choice(inds)}, comprising administering the {noun} of claim 1 to a patient in need thereof.",
            f"A nucleic acid encoding the {noun} of claim 1.",
            f"Use of the {noun} of claim 1 in the manufacture of a medicament for treating {IND}.",
            f"A kit comprising the {noun} of claim 1 and instructions for use.",
        ]
        ind_positions = sorted(r.choice(range(2, max(n_claims, 3) + 1), size=max(0, n_ind - 1), replace=False)) if n_ind > 1 else []
        k = 2
        last_ind = 1
        while k <= n_claims:
            if ind_positions and k == ind_positions[0]:
                txt = self._choice(ind_tpl)
                # "of claim 1" makes it dependent in form; keep independent wording for some
                if "claim 1" in txt and r.random() < 0.5:
                    txt = txt.replace(" of claim 1", "").replace(" of any one of the preceding claims", " described herein")
                claims.append(f"{k}. {txt}")
                last_ind = k
                ind_positions.pop(0)
            else:
                claims.append(f"{k}. " + self._choice(dep_tpl).format(noun=noun, k=int(r.integers(last_ind, k)), ind=self._choice(inds)))
            k += 1
        claims_text = "\n".join(claims)
        description = (
            f"BACKGROUND. {self._choice(DISTRACTOR).format(alias=self.alias(self._choice(list(TARGET_MODALITIES))))} "
            f"There remains a need for improved therapies for {IND}. SUMMARY. {opening} {mech} "
            f"DETAILED DESCRIPTION. The {noun}s described herein may be administered alone or in combination."
        )
        fam["title"], fam["abstract"], fam["claims"], fam["description"] = title, abstract, claims_text, description

    # ------------------------------------------------------------------ families
    def pick_assignee(self, target: str, modality: str, year: int) -> str:
        cos = [c for c in self.companies.values()
               if c.founded <= year and not (c.acquired_year and year > c.acquired_year + 2)]
        w = []
        for c in cos:
            kw = {"big_pharma": 1.6, "mid_pharma": 1.1, "biotech": 1.1, "academic": 0.8, "subsidiary": 1.0}[c.kind]
            kw *= 3.0 if modality in c.focus_modalities else 0.15
            kw *= 3.0 if target in c.focus_targets else 0.6
            w.append(kw)
        w = np.asarray(w)
        return cos[int(self.rng.choice(len(cos), p=w / w.sum()))].company_id

    def _payload_for(self, year: int) -> str:
        names = list(PAYLOAD_ERA)
        w = np.array([1.0 if a <= year <= b else 0.08 for a, b in PAYLOAD_ERA.values()])
        w *= np.array([2.0 if n in ("MMAE", "DXd") else 1.0 for n in names])
        return names[int(self.rng.choice(len(names), p=w / w.sum()))]

    def new_family(self, target: str, modality: str, year: int, claim_type: str, company_id: str,
                   prio: dt.date | None = None) -> dict:
        r = self.rng
        self._seq += 1
        fid = f"S{self._seq:08d}"
        c = self.companies[company_id]
        prio = prio or self._date_in_year(year)
        targets = [target]
        if modality == "bispecific":
            partner = "CD3E" if r.random() < 0.75 or target == "CD3E" else self._choice([t for t in TARGET_MODALITIES if t != target])
            if partner == target:
                partner = "CD3E" if target != "CD3E" else "CD19"
            targets.append(partner)
        if claim_type == "combination" and r.random() < 0.8:
            if "PDCD1" not in targets:
                targets.append("PDCD1")
        payload = linker = None
        if modality == "adc":
            payload = self._payload_for(prio.year)
            linker = PAYLOAD_LINKER[payload] if r.random() < 0.8 else self._choice(list(ADC_LINKERS))
        inds_pool = TARGET_INDICATIONS.get(target, ["solid tumors"])
        n_inds = int(min(len(inds_pool), r.integers(1, 3)))
        inds = list(r.choice(inds_pool, size=n_inds, replace=False))
        q = float(r.normal())
        n_jur = int(min(8, 1 + r.poisson(1.0 + 2.5 * c.size + 0.8 * max(q, 0.0) + (0.5 if claim_type == "composition_of_matter" else 0.0))))
        n_ind = int(min(5, 1 + r.poisson(0.9 if claim_type == "composition_of_matter" else 0.6)))
        n_claims = int(max(n_ind + 2, r.integers(8, 36)))
        claim1_words = int(max(15, r.normal(55, 25)))
        fam = dict(
            family_id=fid, company_id=company_id, priority_date=prio, priority_year=prio.year,
            true_targets=targets, true_modality=modality, true_payload=payload, true_linker=linker,
            true_indications=inds, true_claim_type=claim_type, true_drug_codes=[], program_id=None,
            is_program_seed=False, latent_quality=q, n_jurisdictions=n_jur, n_independent_claims=n_ind,
            n_claims=n_claims, claim1_words=claim1_words, is_oncology=True, decoy_type=None,
            distractor=self._choice([t for t in TARGET_MODALITIES if t not in targets]) if r.random() < 0.15 else None,
            co_assignee=None,
        )
        if c.kind == "biotech" and r.random() < 0.08:
            acads = [a for a in self.companies.values() if a.kind == "academic"]
            fam["co_assignee"] = self._choice(acads).company_id
        return fam

    def build_families(self, topics: pd.DataFrame) -> None:
        r = self.rng
        n_base = int(self.n_target / 1.13)
        p = topics["intensity"].to_numpy()
        counts = r.multinomial(n_base, p / p.sum())
        ct_names = ["composition_of_matter", "method_of_use", "combination", "formulation", "process"]
        ct_p = np.array([0.52, 0.24, 0.08, 0.07, 0.09])
        for (t, m, y), n in zip(topics[["target", "modality", "year"]].itertuples(index=False), counts):
            for _ in range(int(n)):
                ct = ct_names[int(r.choice(5, p=ct_p))]
                cid = self.pick_assignee(t, m, y)
                self.families.append(self.new_family(t, m, int(y), ct, cid))

    def _topic_hotness(self, topics: pd.DataFrame) -> dict:
        # growth of intensity over the trailing 3 years at each (topic, year)
        piv = topics.pivot_table(index=["target", "modality"], columns="year", values="intensity")
        hot = {}
        for (t, m), row in piv.iterrows():
            vals = row.to_numpy()
            for i, y in enumerate(piv.columns):
                prev = vals[max(0, i - 3)]
                hot[(t, m, y)] = float(np.log((vals[i] + 1e-6) / (prev + 1e-6)))
        return hot

    def build_programs(self, topics: pd.DataFrame) -> None:
        r = self.rng
        hot = self._topic_hotness(topics)
        prior_counts: dict[str, int] = {}
        fams = sorted(self.families, key=lambda f: f["priority_date"])
        logits = []
        for f in fams:
            c = self.companies[f["company_id"]]
            t = f["true_targets"][0]
            crowd = prior_counts.get(t, 0)
            prior_counts[t] = crowd + 1
            x = (1.4 * (f["true_claim_type"] == "composition_of_matter") + 1.3 * c.size + 0.7 * f["latent_quality"]
                 + 0.35 * (f["n_jurisdictions"] - 3) + 0.8 * hot.get((t, f["true_modality"], f["priority_year"]), 0.0)
                 - 0.6 * (c.kind == "academic") + 0.3 * (f["true_modality"] in ("adc", "bispecific", "radioligand"))
                 - 0.25 * math.log1p(crowd / 20.0) - 0.006 * (f["claim1_words"] - 55)
                 + (0.4 if c.focus_targets and t in c.focus_targets else 0.0))
            logits.append(x)
        logits = np.asarray(logits)
        # calibrate the bias so ~11% of base families seed programs
        lo, hi = -15.0, 5.0
        for _ in range(60):
            mid = (lo + hi) / 2
            rate = (1 / (1 + np.exp(-(logits + mid)))).mean()
            lo, hi = (mid, hi) if rate < 0.11 else (lo, mid)
        probs = 1 / (1 + np.exp(-(logits + lo)))
        seeds = [f for f, pr in zip(fams, probs) if r.random() < pr]
        bigmid = [c.company_id for c in self.companies.values() if c.kind in ("big_pharma", "mid_pharma")]
        for f in seeds:
            self._make_program(f, bigmid)
        # follow-on families
        follow = []
        for prog in self.programs:
            seed = self._fam_by_id[prog["seed_family_id"]]
            for _ in range(int(r.poisson(1.2))):
                lag = float(r.uniform(1.0, 6.0))
                prio = self._add_years(seed["priority_date"], lag)
                if prio.year > self.y1:
                    continue
                owner = seed["company_id"]
                if prog["relationship"] in ("acquired", "licensee") and r.random() < 0.6 and prog["developer_company_id"] in self.companies:
                    owner = prog["developer_company_id"]
                ct = self._choice(["formulation", "method_of_use", "combination", "process", "method_of_use"])
                fam = self.new_family(prog["target"], prog["modality"], prio.year, ct, owner, prio=prio)
                fam["program_id"] = prog["program_id"]
                fam["latent_quality"] = float(r.normal(0.3, 0.8))
                if seed["true_payload"]:
                    fam["true_payload"], fam["true_linker"] = seed["true_payload"], seed["true_linker"]
                fam["true_indications"] = seed["true_indications"]
                if lag > 1.0 and r.random() < 0.45:
                    fam["true_drug_codes"] = [prog["drug_code"]]
                fam["follow_on_of"] = seed["family_id"]
                follow.append(fam)
        self.families.extend(follow)
        for f in follow:
            self._fam_by_id[f["family_id"]] = f

    def _new_code(self, company: Company) -> str:
        n = self._code_numbers.get(company.prefix, int(self.rng.integers(100, 900)))
        n += int(self.rng.integers(1, 40))
        self._code_numbers[company.prefix] = n
        return f"{company.prefix}-{n}"

    def _inn(self, modality: str, payload: str | None) -> str:
        stem = (self._choice(SYL_A) + self._choice(["li", "ra", "to", "ve", "sa", "mo"])).lower()
        base = stem + INN_STEM[modality]
        if modality == "adc":
            suffix = {"MMAE": "vedotin", "DXd": "deruxtecan", "SN-38": "govitecan", "DM1": "emtansine",
                      "DM4": "soravtansine", "PBD": "tesirine", "MMAF": "mafodotin", "calicheamicin": "ozogamicin"}.get(payload or "", "")
            base = stem + "tuzumab" + (f" {suffix}" if suffix else "")
        elif modality == "radioligand":
            base = f"lutetium Lu 177 {stem}tide"
        elif modality == "car_t":
            base = stem + "cabtagene autoleucel"
        return base

    def _make_program(self, seed: dict, bigmid: list[str]) -> None:
        r = self.rng
        pid = f"P{len(self.programs) + 1:05d}"
        origin = self.companies[seed["company_id"]]
        reach_trial = r.random() < 0.82
        lag = float(r.lognormal(math.log(3.3), 0.42))
        first_trial = self._add_years(seed["priority_date"], lag) if reach_trial else None
        ref_year = (first_trial or self._add_years(seed["priority_date"], 2)).year
        if origin.kind == "academic" or (r.random() < 0.2 and origin.kind == "biotech"):
            dev_id, rel = self._choice([b for b in bigmid if b != origin.company_id]), "licensee"
            if origin.kind == "academic" and r.random() < 0.35:
                biotechs = [c.company_id for c in self.companies.values() if c.kind == "biotech"]
                dev_id = self._choice(biotechs)
                dev_id, rel2 = self.developer_at(dev_id, ref_year)
                rel = "licensee"
        else:
            dev_id, rel = self.developer_at(origin.company_id, ref_year)
        developer = self.companies[dev_id]
        code_owner = origin if origin.kind != "academic" else developer
        code = self._new_code(code_owner)
        if rel == "licensee" and r.random() < 0.5:
            code = self._new_code(developer)  # licensee renames the asset
        prog = dict(program_id=pid, company_id=origin.company_id, developer_company_id=dev_id,
                    target=seed["true_targets"][0], modality=seed["true_modality"], drug_code=code,
                    seed_family_id=seed["family_id"], first_trial_date=None, first_sec_date=None,
                    relationship=rel, in_set=True, inn=None)
        seed["program_id"], seed["is_program_seed"] = pid, True
        if r.random() < 0.04:
            seed["true_drug_codes"] = [code]
        self.programs.append(prog)
        self._emit_program_records(prog, seed, first_trial, seed["true_indications"], seed.get("true_payload"))

    def _emit_program_records(self, prog: dict, seed: dict | None, first_trial: dt.date | None,
                              indications: list[str], payload: str | None) -> None:
        """Trials + SEC filings for a program (in-set or decoy)."""
        r = self.rng
        dev = self.company(prog["developer_company_id"])
        origin = self.company(prog["company_id"])
        start_ref = seed["priority_date"] if seed else prog["_ref_date"]
        trials = []
        if first_trial is not None:
            dates = [first_trial]
            phases = [["PHASE1"] if r.random() < 0.7 else ["PHASE1", "PHASE2"]]
            if r.random() < 0.55:
                dates.append(self._add_years(first_trial, float(r.uniform(1.5, 3.0))))
                phases.append(["PHASE2"])
                if r.random() < 0.6:
                    dates.append(self._add_years(dates[-1], float(r.uniform(1.5, 3.0))))
                    phases.append(["PHASE3"])
            for d, ph in zip(dates, phases):
                if d > self.as_of:
                    break
                trials.append(self._make_trial(prog, dev, origin, d, ph, indications, payload,
                                               interventional=True))
            if trials and r.random() < 0.15:
                d = self._add_years(first_trial, float(r.uniform(0.5, 2.5)))
                if d <= self.as_of:
                    trials.append(self._make_trial(prog, dev, origin, d, ["NA"], indications, payload, interventional=False))
        if trials:
            prog["first_trial_date"] = min(t["_start"] for t in trials if t["_interventional"]) if any(
                t["_interventional"] for t in trials) else None
        for t in trials:
            self.trials.append(t)
            if seed is not None:
                self._program_records.setdefault(prog["program_id"], []).append(("ctgov", t["protocolSection"]["identificationModule"]["nctId"], t["_start"]))
        # SEC: developer (if public at the time) mentions program in 10-K yearly
        sec_dates = []
        d = self._add_years(start_ref, float(r.uniform(0.8, 2.5)))
        last = self._add_years(first_trial or start_ref, 3.0 if first_trial else 3.5)
        while d <= min(last, self.as_of) and len(sec_dates) < 5:
            sec_dates.append(d)
            d = self._add_years(d, float(r.uniform(0.9, 1.3)))
        made = []
        for d in sec_dates:
            filer = dev
            if isinstance(filer, Company) and not filer.public:
                continue
            made.append(self._make_sec(prog, filer, d, payload))
        if prog.get("relationship") == "licensee" and dev.public and sec_dates:
            made.append(self._make_sec(prog, dev, sec_dates[0], payload, form="8-K", deal_with=origin))
        if made:
            prog["first_sec_date"] = min(m["filed_date_obj"] for m in made)
        for m in made:
            self.sec.append(m)
            if seed is not None:
                self._program_records.setdefault(prog["program_id"], []).append(("sec", m["accession_no"], m["filed_date_obj"]))

    def _sponsor_string(self, c: Company) -> str:
        r = self.rng.random()
        if c.kind == "academic":
            return c.name
        if r < 0.45:
            return c.name_stem + " " + c.suffix.split(",")[0].replace(" Inc.", "").replace(" Ltd", "").replace(" Co.", "").strip()
        if r < 0.8:
            return c.name
        return c.name.replace(",", "").replace(".", "")

    def _make_trial(self, prog, dev: Company, origin: Company, start: dt.date, phases, indications, payload,
                    interventional: bool) -> dict:
        r = self.rng
        self._nct += 1
        nct = f"NCT9{self._nct:07d}"
        T = self.alias(prog["target"])
        m = prog["modality"]
        name = prog["drug_code"]
        other_names = []
        if "PHASE2" in phases or "PHASE3" in phases:
            if prog.get("inn") is None:
                prog["inn"] = self._inn(m, payload)
            if r.random() < 0.6:
                name, other_names = prog["inn"], [prog["drug_code"]] if r.random() < 0.6 else []
        ind_txt = [self.indication_text(i) for i in indications]
        mod_phrase = {"adc": "antibody-drug conjugate", "mab": "monoclonal antibody", "bispecific": "bispecific T-cell engager",
                      "small_molecule": "oral inhibitor", "car_t": "autologous CAR T-cell therapy",
                      "cell_therapy": "TCR-T cell therapy", "vaccine": "cancer vaccine", "rna": "siRNA therapeutic",
                      "radioligand": "radioligand therapy", "other": "oncolytic virus"}[m]
        desc_parts = []
        if r.random() < 0.72:
            desc_parts.append(f"{T}-directed")
        if r.random() < 0.82:
            desc_parts.append(mod_phrase)
        desc = " ".join(desc_parts) or "investigational agent"
        ph_txt = {"PHASE1": "Phase 1", "PHASE2": "Phase 2", "PHASE3": "Phase 3", "NA": "Observational"}
        ph = "/".join(ph_txt[p] for p in phases)
        cond = ind_txt[0]
        brief = (f"A {ph} Study of {name} in Patients With {cond.title() if r.random() < 0.5 else cond}"
                 if interventional else f"Biomarker Study in Patients Receiving {name}")
        official = f"A {ph}, Open-label Study of {name}, a {desc}, in Subjects With Advanced {cond}"
        collabs = []
        if prog.get("relationship") == "licensee" and r.random() < 0.4:
            collabs.append({"name": self._sponsor_string(origin), "class": "INDUSTRY" if origin.kind != "academic" else "OTHER"})
        start_str = start.strftime("%Y-%m") if r.random() < 0.6 else start.isoformat()
        post = start - dt.timedelta(days=int(r.integers(5, 90)))
        rec = {
            "protocolSection": {
                "identificationModule": {"nctId": nct, "briefTitle": brief, "officialTitle": official,
                                         "orgStudyIdInfo": {"id": f"{prog['drug_code']}-{int(r.integers(100, 400))}"}},
                "statusModule": {"overallStatus": self._choice(["RECRUITING", "COMPLETED", "ACTIVE_NOT_RECRUITING", "TERMINATED"]),
                                 "startDateStruct": {"date": start_str},
                                 "studyFirstPostDateStruct": {"date": post.isoformat()}},
                "sponsorCollaboratorsModule": {"leadSponsor": {"name": self._sponsor_string(dev),
                                                               "class": "INDUSTRY" if dev.kind != "academic" else "OTHER"},
                                               "collaborators": collabs},
                "conditionsModule": {"conditions": ind_txt, "keywords": [T] if r.random() < 0.4 else []},
                "designModule": {"studyType": "INTERVENTIONAL" if interventional else "OBSERVATIONAL",
                                 "phases": phases if interventional else []},
                "armsInterventionsModule": {"interventions": [{
                    "type": "BIOLOGICAL" if m in ("mab", "adc", "bispecific", "car_t", "cell_therapy", "vaccine") else "DRUG",
                    "name": name, "description": f"{name} is a {desc}." if r.random() < 0.85 else "",
                    "otherNames": other_names}]},
            },
            "synthetic": True,
            "_start": start,
            "_interventional": interventional,
            "_program_id": prog["program_id"],
        }
        return rec

    def _make_sec(self, prog, filer: Company, d: dt.date, payload, form: str = "10-K",
                  deal_with: Company | None = None) -> dict:
        r = self.rng
        self._acc += 1
        T = self.alias(prog["target"])
        mod = {"adc": "antibody-drug conjugate", "mab": "monoclonal antibody", "bispecific": "bispecific antibody",
               "small_molecule": "small molecule inhibitor", "car_t": "CAR-T cell therapy", "cell_therapy": "cell therapy",
               "vaccine": "cancer vaccine", "rna": "RNA therapeutic", "radioligand": "radioligand therapy",
               "other": "oncolytic virus"}[prog["modality"]]
        code = prog["drug_code"] if r.random() < 0.9 else "our lead candidate"
        t_txt = f"{T}-targeting " if r.random() < 0.75 else ""
        m_txt = mod if r.random() < 0.8 else "product candidate"
        stage = self._choice(["in IND-enabling studies", "in a Phase 1 clinical trial", "in preclinical development",
                              "advancing toward clinical development"])
        if deal_with is not None:
            form = "8-K"
            snippet = (f"On {d:%B %d, %Y}, the Company entered into an exclusive license agreement with "
                       f"{deal_with.name} for {code}, a {t_txt}{m_txt}.")
        else:
            snippet = f"{code}, our {t_txt}{m_txt}, is {stage}."
        return {
            "accession_no": f"99{int(r.integers(10_000_000, 99_999_999))}-{d.year % 100:02d}-{self._acc:06d}",
            "cik": filer.cik, "company_name": filer.name_upper.replace(" INC", ", INC.") if r.random() < 0.5 else filer.name_upper,
            "form": form, "filed_date": d.isoformat(), "filed_date_obj": d, "snippet": snippet,
            "synthetic": True, "_program_id": prog["program_id"],
        }

    def build_decoy_programs(self) -> None:
        """Programs with no patent in the set: external sponsors and in-licensed assets of in-set companies."""
        r = self.rng
        n_in = len([p for p in self.programs if p["in_set"]])
        topics = [(t, m) for t, ms in TARGET_MODALITIES.items() for m in ms]
        # external sponsors, same targets
        for _ in range(int(1.4 * n_in)):
            t, m = topics[int(r.integers(len(topics)))]
            e = self.external[self._choice(list(self.external))]
            ref = self._date_in_year(float(r.integers(self.y0, self.y1)))
            self._decoy(e, e, t, m, ref)
        # in-set companies' in-licensed programs (hard negatives: same sponsor, same target)
        cos = [c for c in self.companies.values() if c.kind in ("big_pharma", "mid_pharma", "biotech")]
        for _ in range(int(0.35 * n_in)):
            c = self._choice(cos)
            if not c.focus_targets:
                continue
            t = self._choice(c.focus_targets)
            ms = [m for m in TARGET_MODALITIES[t] if m in c.focus_modalities] or TARGET_MODALITIES[t]
            m = self._choice(ms)
            ref = self._date_in_year(float(r.integers(max(self.y0, c.founded), self.y1)))
            dev_id, _ = self.developer_at(c.company_id, ref.year + 3)
            self._decoy(c, self.companies[dev_id], t, m, ref)

    def _decoy(self, origin: Company, dev: Company, t: str, m: str, ref: dt.date) -> None:
        r = self.rng
        pid = f"D{len(self.programs) + 1:05d}"
        payload = self._payload_for(ref.year) if m == "adc" else None
        prog = dict(program_id=pid, company_id=origin.company_id, developer_company_id=dev.company_id,
                    target=t, modality=m, drug_code=self._new_code(origin), seed_family_id=None,
                    first_trial_date=None, first_sec_date=None, relationship="self", in_set=False, inn=None,
                    _ref_date=ref)
        self.programs.append(prog)
        first = self._add_years(ref, float(r.lognormal(math.log(2.5), 0.4)))
        self._emit_program_records(prog, None, first, TARGET_INDICATIONS.get(t, ["solid tumors"])[:1], payload)

    # ------------------------------------------------------------------ decoy (non-oncology) publications
    def build_decoy_families(self) -> None:
        r = self.rng
        n = int(self.decoy_fraction * len(self.families))
        cos = [c.company_id for c in self.companies.values() if c.kind in ("big_pharma", "mid_pharma", "biotech")]
        for _ in range(n):
            kind = self._choice(["tnf_conjugate", "tnf_inhibitor", "benign", "conjugate_infection"])
            year = int(r.integers(self.y0, self.y1 + 1))
            fam = self.new_family("ERBB2", "mab", year, "composition_of_matter", self._choice(cos))
            fam.update(is_oncology=False, decoy_type=kind, true_targets=[], true_modality="other",
                       true_indications=[], true_payload=None, true_linker=None, distractor=None)
            if kind == "tnf_conjugate":
                fam["title"] = "Anti-tumor necrosis factor alpha antibody-drug conjugates with glucocorticoid payloads"
                fam["abstract"] = ("Provided are antibody-drug conjugates comprising an antibody that binds tumor necrosis factor alpha "
                                   "(TNF-alpha) conjugated to a glucocorticoid receptor agonist, for treating rheumatoid arthritis and "
                                   "inflammatory bowel disease.")
                fam["cpc"] = ["A61K47/6845", "A61P29/00", "A61P37/06"]
            elif kind == "tnf_inhibitor":
                fam["title"] = "Tumor necrosis factor inhibitors for inflammatory diseases"
                fam["abstract"] = ("The invention relates to small molecule inhibitors of tumor necrosis factor signalling, useful in "
                                   "the treatment of psoriasis, Crohn's disease and other autoimmune conditions.")
                fam["cpc"] = ["C07D401/14", "A61P29/00"]
            elif kind == "benign":
                fam["title"] = "Methods for treating uterine fibroids"
                fam["abstract"] = ("Disclosed are compositions for reducing benign tumor volume in uterine fibroids, "
                                   "comprising a progesterone receptor modulator.")
                fam["cpc"] = ["A61K31/567", "A61P15/00"]
            else:
                fam["title"] = "Antibody-antibiotic conjugates for treating bacterial infections"
                fam["abstract"] = ("Antibody-antibiotic conjugates directed against Staphylococcus aureus surface antigens "
                                   "are provided for treating persistent bacterial infections.")
                fam["cpc"] = ["A61K47/6849", "A61P31/04"]
            fam["claims"] = "1. A composition as described in the abstract. 2. The composition of claim 1 for use in therapy."
            fam["description"] = None
            fam["n_claims"], fam["n_independent_claims"] = 2, 1
            self.families.append(fam)
            self._fam_by_id[fam["family_id"]] = fam

    # ------------------------------------------------------------------ publications & citations
    def build_publications(self) -> None:
        r = self.rng
        for f in self.families:
            if f["is_oncology"]:
                self.make_text(f)
                cpc = list(MODALITY_CPC[f["true_modality"]])
                if any(i in HEME for i in f["true_indications"]):
                    cpc = [("A61P35/02" if c == "A61P35/00" else c) for c in cpc]
                if r.random() < 0.06:  # misclassified: no oncology CPC, rely on keyword pass
                    cpc = [c for c in cpc if not c.startswith(("A61P35", "C07K16/30", "A61K47/68"))] or ["C07K16/00"]
                f["cpc"] = cpc
            n_jur = f["n_jurisdictions"]
            pool = ["US", "WO", "EP", "CN", "JP", "KR", "CA", "AU"]
            ccs = ["US"] if r.random() < 0.85 else []
            if n_jur >= 2 and r.random() < 0.75:
                ccs.append("WO")
            for cc in pool:
                if len(ccs) >= n_jur:
                    break
                if cc not in ccs and r.random() < 0.7:
                    ccs.append(cc)
            if not ccs:
                ccs = [self._choice(["US", "WO", "EP", "CN"])]
            prio = f["priority_date"]
            pubs = []
            for cc in ccs:
                lag = {"US": 1.5, "WO": 1.5, "EP": 1.7, "CN": 2.0, "JP": 2.2, "KR": 2.3, "CA": 2.4, "AU": 2.1}[cc]
                pdate = self._add_years(prio, lag + float(r.uniform(0, 0.15)))
                kinds = [{"US": "A1", "WO": "A1", "EP": "A1", "CN": "A", "JP": "A", "KR": "A", "CA": "A1", "AU": "A1"}[cc]]
                dates = [pdate]
                if cc in ("US", "EP", "CN", "JP") and r.random() < (0.6 if cc == "US" else 0.4):
                    kinds.append({"US": "B2", "EP": "B1", "CN": "B", "JP": "B2"}[cc])
                    dates.append(self._add_years(pdate, float(r.uniform(1.5, 4.0))))
                for kind, d in zip(kinds, dates):
                    if d > self.as_of:
                        continue
                    pubs.append(self._pub_row(f, cc, kind, d))
            f["_pubs"] = pubs
            self.pubs.extend(pubs)
        visible = {p["family_id"] for p in self.pubs}
        self.families = [f for f in self.families if f["family_id"] in visible]
        self._fam_by_id = {f["family_id"]: f for f in self.families}

    def _assignee_string(self, c: Company) -> str:
        p = self.rng.random()
        if p < 0.75:
            return c.name_upper
        if p < 0.92:
            return c.name_upper.replace(" INC", "").replace(" LTD", "").replace(" CO", "").strip()
        return c.name_upper.replace("THERAPEUTICS", "THERAPEUTIC")  # typo-level variant

    def _pub_row(self, f: dict, cc: str, kind: str, d: dt.date) -> dict:
        r = self.rng
        self._seq += 1
        num = f"{cc}-{d.year}S{self._seq:06d}-{kind}"
        english = cc in ("US", "WO", "EP", "CA", "AU")
        c = self.companies[f["company_id"]]
        assignees = [self._assignee_string(c)]
        if f.get("co_assignee"):
            assignees.append(self._assignee_string(self.companies[f["co_assignee"]]))
        inventors = list(r.choice(c.inventors, size=min(len(c.inventors), int(r.integers(1, 6))), replace=False))
        lang = "en" if english else {"CN": "zh", "JP": "ja", "KR": "ko"}[cc]

        def loc(text):
            if text is None:
                return []
            return [{"text": text if english else f"[{lang}] {text}", "language": lang, "truncated": False}]

        filing = f["priority_date"] if cc == "US" and r.random() < 0.5 else self._add_years(f["priority_date"], 1.0)
        return {
            "publication_number": num,
            "application_number": f"{cc}-{filing.year}S{self._seq:06d}-A",
            "country_code": cc, "kind_code": kind, "family_id": f["family_id"],
            "publication_date": int(d.strftime("%Y%m%d")),
            "filing_date": int(filing.strftime("%Y%m%d")),
            "priority_date": int(f["priority_date"].strftime("%Y%m%d")),
            "title_localized": loc(f["title"]),
            "abstract_localized": loc(f["abstract"]),
            "claims_localized": loc(f["claims"]) if english else [],
            "description_localized": loc(f["description"]) if (cc == "US" and f.get("description")) else [],
            "assignee": [a.title() for a in assignees],
            "assignee_harmonized": [{"name": a, "country_code": c.country} for a in assignees],
            "inventor_harmonized": [{"name": i, "country_code": c.country} for i in inventors],
            "cpc": [{"code": code, "inventive": i == 0, "first": i == 0} for i, code in enumerate(f["cpc"])],
            "citation": [],
            "_date": d,
        }

    def build_citations(self) -> None:
        r = self.rng
        fams = sorted([f for f in self.families], key=lambda f: f["priority_date"])
        n = len(fams)
        tgt_codes = {t: i for i, t in enumerate(TARGET_MODALITIES)}
        mod_codes = {m: i for i, m in enumerate(MODALITY_CURVE)}
        tgt = np.array([tgt_codes.get(f["true_targets"][0], -1) if f["true_targets"] else -1 for f in fams])
        mod = np.array([mod_codes.get(f["true_modality"], -1) for f in fams])
        com = np.array([int(f["company_id"][1:]) for f in fams])
        years = np.array([f["priority_date"].toordinal() / 365.25 for f in fams])
        qual = np.array([f["latent_quality"] for f in fams])
        seed = np.array([1.6 if f["is_program_seed"] else 1.0 for f in fams])
        onc = np.array([f["is_oncology"] for f in fams])
        first_pub = np.array([min(p["_date"] for p in f["_pubs"]).toordinal() for f in fams])
        indeg = np.zeros(n)
        prog_seed_idx = {}
        for i, f in enumerate(fams):
            if f["is_program_seed"]:
                prog_seed_idx[f["program_id"]] = i
        for i, f in enumerate(fams):
            if i == 0:
                continue
            k = int(r.poisson(2.2 + 0.4 * f["n_jurisdictions"] + 0.5 * (years[i] - self.y0) / 10))
            cand = np.arange(i)
            sim = 0.01 + 1.0 * ((tgt[:i] == tgt[i]) & (mod[:i] == mod[i])) + 0.3 * (tgt[:i] == tgt[i]) + 0.08 * (mod[:i] == mod[i])
            sim = sim * np.where(com[:i] == com[i], 2.0, 1.0) * np.where(onc[:i] == onc[i], 1.0, 0.1)
            w = sim * (1 + indeg[:i]) ** 0.7 * np.exp(-(years[i] - years[:i]) / 8.0) * np.exp(0.45 * qual[:i]) * seed[:i]
            chosen = set()
            if f.get("follow_on_of"):
                si = prog_seed_idx.get(f["program_id"])
                if si is not None and si < i:
                    chosen.add(int(si))
            if k > 0 and w.sum() > 0:
                kk = min(k, i)
                picks = r.choice(cand, size=kk, replace=False, p=w / w.sum())
                chosen.update(int(x) for x in picks)
            for j in chosen:
                cited = fams[j]
                # carrying publication: any pub of the citing family dated after the cited family's first publication
                carriers = [p for p in f["_pubs"] if p["_date"].toordinal() > first_pub[j]]
                if not carriers:
                    continue
                p = carriers[int(r.integers(len(carriers)))]
                target_pub = cited["_pubs"][int(r.integers(len(cited["_pubs"])))]
                if target_pub["_date"] >= p["_date"]:
                    target_pub = min(cited["_pubs"], key=lambda x: x["_date"])
                p["citation"].append({"publication_number": target_pub["publication_number"],
                                      "type": "", "category": self._choice(["X", "Y", "A", "A", ""]),
                                      "filing_date": 0})
                indeg[j] += 1
            # out-of-set prior art
            for _ in range(int(r.poisson(5))):
                pub = f["_pubs"][0]
                pub["citation"].append({"publication_number": f"US-{int(r.integers(1990, 2020))}S9{int(r.integers(10**5, 10**6))}-A1",
                                        "type": "", "category": "A", "filing_date": 0})

    # ------------------------------------------------------------------ links truth & literature
    def build_truth_links(self) -> None:
        recs = self._program_records
        for f in self.families:
            pid = f.get("program_id")
            if not pid or pid not in recs:
                continue
            for src, rid, d in recs[pid]:
                if d > f["priority_date"]:
                    self.truth_links.append({"family_id": f["family_id"], "source": src, "record_id": rid,
                                             "record_date": pd.Timestamp(d)})

    def literature(self, topics: pd.DataFrame) -> pd.DataFrame:
        r = self.rng
        pat = topics.groupby(["target", "year"])["intensity"].sum().reset_index()
        rows = []
        for t, g in pat.groupby("target"):
            base = float(r.lognormal(4.0, 0.6))
            for y in range(self.y0, min(self.as_of.year, 2026) + 1):
                pv = g.loc[g["year"] == min(y, self.y1), "intensity"]
                patent_like = float(pv.iloc[0]) if len(pv) else 0.0
                lit = base * (0.6 + 0.4 * patent_like / (g["intensity"].mean() + 1e-9)) * math.exp(0.05 * (y - self.y0))
                if t in LIT_BOOMS:
                    lit *= 1.0 + 5.0 * _logistic(0.8 * (y - LIT_BOOMS[t] - 2))
                rows.append((t, y, int(r.poisson(max(lit, 1.0)))))
        return pd.DataFrame(rows, columns=["target", "year", "n_publications"])

    # ------------------------------------------------------------------ alias seed table
    def alias_seed(self) -> pd.DataFrame:
        r = self.rng
        rows = []
        for c in self.companies.values():
            ent_id, rel, since = c.company_id, "self", None
            if c.parent_id:
                ent_id, rel = c.parent_id, "subsidiary"
            if r.random() < 0.85:  # most companies have their canonical name in the table
                rows.append((c.name, ent_id if rel == "subsidiary" and r.random() < self.alias_coverage else c.company_id,
                             self.companies[ent_id].name if rel == "subsidiary" else c.name,
                             rel if rel == "subsidiary" else "self", since, "synthetic seed"))
            if c.acquired_by and r.random() < self.alias_coverage:
                rows.append((c.name, c.acquired_by, self.companies[c.acquired_by].name, "acquired", c.acquired_year,
                             "synthetic seed"))
        for p in self.programs:
            if p.get("in_set") and p["relationship"] == "licensee" and r.random() < self.alias_coverage * 0.6:
                o, d = self.companies[p["company_id"]], self.companies[p["developer_company_id"]]
                rows.append((o.name, d.company_id, d.name, "licensee", None, f"licence {p['drug_code']}"))
        df = pd.DataFrame(rows, columns=["alias", "entity_id", "entity_name", "relation", "since_year", "note"])
        return df.drop_duplicates(["alias", "entity_id", "relation"])

    # ------------------------------------------------------------------ orchestration
    def build(self) -> None:
        self._fam_by_id: dict[str, dict] = {}
        self._program_records: dict[str, list] = {}
        self.build_companies()
        topics = self.build_topics()
        self.topics = topics
        self.build_families(topics)
        self._fam_by_id = {f["family_id"]: f for f in self.families}
        self.build_programs(topics)
        self.build_decoy_programs()
        self.build_decoy_families()
        self.build_publications()
        self.build_citations()
        self.build_truth_links()
        log.info("synthetic world: %d families (%d oncology), %d publications, %d programs (%d in-set), %d trials, %d SEC",
                 len(self.families), sum(f["is_oncology"] for f in self.families), len(self.pubs),
                 len(self.programs), sum(p["in_set"] for p in self.programs), len(self.trials), len(self.sec))

    def write(self, paths) -> dict:
        out = paths.synthetic_dir
        out.mkdir(parents=True, exist_ok=True)
        pubs = pd.DataFrame([{k: v for k, v in p.items() if not k.startswith("_")} for p in self.pubs])
        write_parquet(pubs, paths.raw_publications)
        tf = pd.DataFrame([{
            "family_id": f["family_id"], "is_oncology": f["is_oncology"], "decoy_type": f["decoy_type"],
            "true_targets": f["true_targets"], "true_modality": f["true_modality"], "true_payload": f["true_payload"],
            "true_linker": f["true_linker"], "true_indications": f["true_indications"],
            "true_claim_type": f["true_claim_type"], "true_drug_codes": f["true_drug_codes"],
            "program_id": f["program_id"], "is_program_seed": f["is_program_seed"],
            "latent_quality": f["latent_quality"], "company_id": f["company_id"],
            "priority_date": pd.Timestamp(f["priority_date"]),
        } for f in self.families])
        write_parquet(tf, out / "truth_families.parquet")
        tp = pd.DataFrame([{k: (pd.Timestamp(v) if isinstance(v, dt.date) else v) for k, v in p.items() if not k.startswith("_")}
                           for p in self.programs])
        write_parquet(tp, out / "truth_programs.parquet")
        write_parquet(pd.DataFrame(self.truth_links, columns=["family_id", "source", "record_id", "record_date"]),
                      out / "truth_links.parquet")
        comp = pd.DataFrame([{
            "company_id": c.company_id, "name": c.name, "name_upper": c.name_upper, "kind": c.kind, "size": c.size,
            "public": c.public, "cik": c.cik, "parent_id": c.parent_id, "acquired_by": c.acquired_by,
            "acquired_year": c.acquired_year, "aliases": c.aliases(), "external": cid.startswith("X"),
            "drug_code_prefix": c.prefix,
        } for cid, c in {**self.companies, **self.external}.items()])
        write_parquet(comp, out / "companies.parquet")
        with open(out / "trials_raw.jsonl", "w", encoding="utf-8") as fh:
            for t in self.trials:
                fh.write(json.dumps({k: v for k, v in t.items() if not k.startswith("_")}) + "\n")
        with open(out / "sec_raw.jsonl", "w", encoding="utf-8") as fh:
            for s in self.sec:
                fh.write(json.dumps({k: v for k, v in s.items() if not k.startswith("_") and k != "filed_date_obj"}) + "\n")
        write_parquet(self.literature(self.topics), out / "literature_counts.parquet")
        self.alias_seed().to_csv(out / "aliases_seed.csv", index=False)
        write_parquet(self.topics, out / "topic_intensity.parquet")
        return {
            "n_families": len(self.families), "n_oncology": int(sum(f["is_oncology"] for f in self.families)),
            "n_publications": len(self.pubs), "n_programs_in_set": int(sum(p["in_set"] for p in self.programs)),
            "n_decoy_programs": int(sum(not p["in_set"] for p in self.programs)),
            "n_trials": len(self.trials), "n_sec": len(self.sec), "n_truth_links": len(self.truth_links),
        }


def generate(cfg, paths) -> dict:
    w = World(cfg)
    w.build()
    return w.write(paths)
