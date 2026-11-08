"""Generate small, contract-conformant fixture tables for the web / export layer.

    .venv/Scripts/python.exe scripts/make_fixtures.py [--n 2000] [--seed 7] [--export]

Writes every processed table from docs/data_contracts.md to
``data/fixture/processed/`` (via ``cfg.paths`` with ``project.dataset=fixture``),
so the export stage, the API and the web app can be built and tested without
running the real pipeline. It never touches ``data/synthetic`` or ``data/real``.

The world is fictional: company names, drug codes, trial and filing numbers are
made up. It is designed to *look* plausible: clusters are 2-D blobs with a
theme (target x modality), ADC families carry payloads and linkers, link
confidences follow the configured logistic weights, labels follow the window
rule, and SHAP values sum (with a base value) to the logit of the score.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from oncopatent.config import load_config  # noqa: E402
from oncopatent.io import write_parquet  # noqa: E402
from oncopatent.vocab import MODALITY_LABELS, TARGETS  # noqa: E402

FIXTURE_DATASET = "fixture"

# --------------------------------------------------------------------------------------
# World definition
# --------------------------------------------------------------------------------------

# (label, targets, modality weights, weight, growth) - growth > 0 means filings skew recent.
THEMES: list[dict] = [
    dict(label="HER2-directed ADCs", targets=["ERBB2"], mod={"adc": 0.8, "mab": 0.1, "bispecific": 0.1}, w=1.3, growth=0.10),
    dict(label="TROP2 & Nectin-4 ADCs", targets=["TACSTD2", "NECTIN4"], mod={"adc": 0.9, "mab": 0.1}, w=1.0, growth=0.16),
    dict(label="Next-gen ADC targets (B7-H3, CLDN18.2, CDH6)", targets=["CD276", "CLDN18", "CDH6", "SLC39A6"],
         mod={"adc": 0.85, "car_t": 0.08, "mab": 0.07}, w=0.8, growth=0.28),
    dict(label="PD-1 / PD-L1 checkpoint antibodies", targets=["PDCD1", "CD274"], mod={"mab": 0.8, "bispecific": 0.12, "small_molecule": 0.08},
         w=1.5, growth=-0.02),
    dict(label="TIGIT, LAG-3 & TIM-3 immunotherapy", targets=["TIGIT", "LAG3", "HAVCR2", "CTLA4"], mod={"mab": 0.7, "bispecific": 0.3},
         w=0.9, growth=0.12),
    dict(label="KRAS inhibitors", targets=["KRAS"], mod={"small_molecule": 0.9, "rna": 0.05, "vaccine": 0.05}, w=1.0, growth=0.22),
    dict(label="EGFR, ALK & MET kinase inhibitors", targets=["EGFR", "ALK", "MET"], mod={"small_molecule": 0.85, "mab": 0.08, "bispecific": 0.07},
         w=1.4, growth=-0.04),
    dict(label="CDK4/6, PI3K & ER breast cancer agents", targets=["CDK4", "CDK6", "PIK3CA", "ESR1"], mod={"small_molecule": 1.0}, w=1.1, growth=0.02),
    dict(label="PARP & DNA damage response", targets=["PARP1", "WEE1"], mod={"small_molecule": 1.0}, w=0.8, growth=-0.03),
    dict(label="BTK & BCL-2 haematology small molecules", targets=["BTK", "BCL2"], mod={"small_molecule": 0.9, "rna": 0.1}, w=0.9, growth=0.0),
    dict(label="CD19 & BCMA CAR-T", targets=["CD19", "TNFRSF17", "CD22"], mod={"car_t": 0.85, "cell_therapy": 0.15}, w=1.0, growth=0.08),
    dict(label="T-cell engaging bispecifics", targets=["TNFRSF17", "GPRC5D", "DLL3", "MS4A1", "CD3E"],
         mod={"bispecific": 0.9, "mab": 0.1}, w=1.0, growth=0.20),
    dict(label="PSMA & SSTR2 radioligands", targets=["FOLH1", "SSTR2"], mod={"radioligand": 0.9, "adc": 0.1}, w=0.7, growth=0.26),
    dict(label="Neoantigen & cancer vaccines", targets=["KRAS", "MUC1", "CD274"], mod={"vaccine": 0.9, "rna": 0.1}, w=0.7, growth=0.18),
    dict(label="Oligonucleotide & RNA therapeutics", targets=["BCL2", "KRAS", "VEGFA"], mod={"rna": 0.9, "other": 0.1}, w=0.6, growth=0.06),
    dict(label="TCR-T & engineered cell therapy", targets=["MAGEA4", "CTAG1B"], mod={"cell_therapy": 0.9, "vaccine": 0.1}, w=0.5, growth=0.14),
    dict(label="VEGF / angiogenesis", targets=["VEGFA", "KDR"], mod={"mab": 0.5, "small_molecule": 0.5}, w=1.0, growth=-0.08),
    dict(label="Mesothelin, FRα & CEACAM5 conjugates", targets=["MSLN", "FOLR1", "CEACAM5", "MUC16"],
         mod={"adc": 0.65, "car_t": 0.2, "bispecific": 0.15}, w=0.8, growth=0.10),
]

TARGET_INDICATIONS: dict[str, list[str]] = {
    "ERBB2": ["breast cancer", "gastric cancer", "non-small cell lung cancer", "colorectal cancer"],
    "TACSTD2": ["breast cancer", "urothelial cancer", "non-small cell lung cancer"],
    "NECTIN4": ["urothelial cancer"],
    "CD276": ["prostate cancer", "small cell lung cancer", "solid tumors"],
    "CLDN18": ["gastric cancer", "pancreatic cancer"],
    "CDH6": ["ovarian cancer", "renal cell carcinoma"],
    "SLC39A6": ["breast cancer"],
    "PDCD1": ["melanoma", "non-small cell lung cancer", "renal cell carcinoma", "head and neck cancer"],
    "CD274": ["non-small cell lung cancer", "urothelial cancer", "solid tumors"],
    "TIGIT": ["non-small cell lung cancer", "solid tumors"],
    "LAG3": ["melanoma"],
    "HAVCR2": ["acute myeloid leukemia", "solid tumors"],
    "CTLA4": ["melanoma", "renal cell carcinoma"],
    "KRAS": ["non-small cell lung cancer", "colorectal cancer", "pancreatic cancer"],
    "EGFR": ["non-small cell lung cancer", "colorectal cancer", "head and neck cancer"],
    "ALK": ["non-small cell lung cancer"],
    "MET": ["non-small cell lung cancer", "hepatocellular carcinoma"],
    "CDK4": ["breast cancer"],
    "CDK6": ["breast cancer"],
    "PIK3CA": ["breast cancer"],
    "ESR1": ["breast cancer"],
    "PARP1": ["ovarian cancer", "breast cancer", "prostate cancer"],
    "WEE1": ["ovarian cancer", "solid tumors"],
    "BTK": ["chronic lymphocytic leukemia", "lymphoma"],
    "BCL2": ["chronic lymphocytic leukemia", "acute myeloid leukemia"],
    "CD19": ["diffuse large B-cell lymphoma", "acute lymphoblastic leukemia"],
    "CD22": ["acute lymphoblastic leukemia"],
    "TNFRSF17": ["multiple myeloma"],
    "GPRC5D": ["multiple myeloma"],
    "DLL3": ["small cell lung cancer"],
    "MS4A1": ["diffuse large B-cell lymphoma", "lymphoma"],
    "CD3E": ["solid tumors", "lymphoma"],
    "FOLH1": ["prostate cancer"],
    "SSTR2": ["neuroendocrine tumors"],
    "MUC1": ["breast cancer", "pancreatic cancer"],
    "VEGFA": ["colorectal cancer", "renal cell carcinoma", "hepatocellular carcinoma"],
    "KDR": ["hepatocellular carcinoma", "renal cell carcinoma"],
    "MAGEA4": ["solid tumors"],
    "CTAG1B": ["melanoma", "solid tumors"],
    "MSLN": ["ovarian cancer", "pancreatic cancer"],
    "FOLR1": ["ovarian cancer"],
    "CEACAM5": ["colorectal cancer", "non-small cell lung cancer"],
    "MUC16": ["ovarian cancer"],
}

# Fictional companies: (name, size, public, code prefix)
COMPANIES = [
    ("Halvorsen Therapeutics", "large", True, "HLV"),
    ("Meridian Oncology", "large", True, "MRD"),
    ("Kestrel Biosciences", "mid", True, "KST"),
    ("Aurelian Pharma", "large", True, "AUR"),
    ("Northgate Biologics", "mid", True, "NGB"),
    ("Corvid Bio", "small", False, "CVB"),
    ("Tessellate Medicines", "small", True, "TSM"),
    ("Brightwater Pharmaceuticals", "large", True, "BWP"),
    ("Ostara Immunotherapeutics", "small", False, "OST"),
    ("Lindqvist & Moreau", "large", True, "LMX"),
    ("Pinnacle Conjugates", "small", False, "PCJ"),
    ("Saffron Genomics", "small", True, "SFG"),
    ("Veridian Cell Therapies", "mid", True, "VCT"),
    ("Quillon Pharma", "mid", True, "QLN"),
    ("Arbor Radiopharma", "small", False, "ARP"),
    ("Helix Ridge Biotech", "small", False, "HRB"),
    ("Caldera Therapeutics", "mid", True, "CLD"),
    ("Tamsin Biopharma", "small", False, "TMB"),
    ("Westbrook University", "academic", False, "WBU"),
    ("Institut Valmont", "academic", False, "IVM"),
    ("Sorrel Bioworks", "small", False, "SRB"),
    ("Granite Peak Oncology", "mid", True, "GPO"),
    ("Kaito Pharmaceutical", "large", True, "KTO"),
    ("Ember Immunology", "small", True, "EMB"),
    ("Fjordline Biologics", "mid", False, "FJB"),
    ("Mosaic Antibody Co.", "small", False, "MAC"),
    ("Riverside Cancer Center", "academic", False, "RCC"),
    ("Obsidian Molecular", "small", False, "OBM"),
]
SIZE_N = {"large": 3, "mid": 2, "small": 1, "academic": 1}

FIRST = ["Anna", "Ben", "Chen", "Daniela", "Erik", "Fatima", "Gustav", "Hiro", "Ines", "Jonas", "Keiko", "Lars",
         "Maya", "Nikhil", "Olga", "Pedro", "Quinn", "Rosa", "Sven", "Tomoko", "Uma", "Viktor", "Wen", "Yara"]
LAST = ["Andersson", "Brandt", "Costa", "Dubois", "Eriksen", "Fischer", "Garcia", "Hoffmann", "Ito", "Jensen",
        "Kowalski", "Larsen", "Moreno", "Nakamura", "Okafor", "Petrov", "Rossi", "Sato", "Tanaka", "Weber", "Zhang"]

FEATURES = [
    "n_independent_claims", "mean_indep_claim_words", "claim_type_com", "modality_novelty", "target_novelty",
    "assignee_size_log", "assignee_prior_programs", "family_size", "n_jurisdictions", "fwd_citations_36m",
    "embedding_novelty", "n_backward_citations",
]

TARGET_DISPLAY = {sym: (aliases[0] if aliases and len(aliases[0]) <= 12 else sym) for sym, aliases in TARGETS.items()}
TARGET_DISPLAY.update({"CLDN18": "Claudin 18.2", "CD276": "B7-H3", "FOLH1": "PSMA", "TNFRSF17": "BCMA", "MS4A1": "CD20",
                       "CD3E": "CD3", "TACSTD2": "TROP2", "NECTIN4": "Nectin-4", "SLC39A6": "LIV-1", "FOLR1": "FRα",
                       "PDCD1": "PD-1", "CD274": "PD-L1", "CTLA4": "CTLA-4", "LAG3": "LAG-3", "HAVCR2": "TIM-3"})

PAYLOAD_WEIGHTS = {"MMAE": 0.24, "DXd": 0.2, "exatecan": 0.1, "SN-38": 0.08, "DM1": 0.1, "DM4": 0.05, "PBD": 0.07,
                   "MMAF": 0.04, "calicheamicin": 0.03, "duocarmycin": 0.03, "eribulin": 0.03,
                   "topoisomerase I inhibitor": 0.03}
PAYLOAD_LINKER = {
    "MMAE": ["valine-citrulline", "glucuronide"], "MMAF": ["SMCC (non-cleavable)", "valine-citrulline"],
    "DXd": ["GGFG tetrapeptide"], "exatecan": ["GGFG tetrapeptide", "glucuronide", "valine-alanine"],
    "SN-38": ["CL2A"], "DM1": ["SMCC (non-cleavable)"], "DM4": ["disulfide"], "PBD": ["valine-alanine"],
    "calicheamicin": ["hydrazone"], "duocarmycin": ["valine-citrulline"], "eribulin": ["valine-citrulline"],
    "topoisomerase I inhibitor": ["GGFG tetrapeptide", "CL2A", "glucuronide"],
}

MODALITY_PHRASE = {
    "adc": "antibody-drug conjugate", "mab": "monoclonal antibody", "bispecific": "bispecific T-cell engager",
    "small_molecule": "small-molecule inhibitor", "car_t": "chimeric antigen receptor T cell", "cell_therapy": "engineered T-cell therapy",
    "vaccine": "cancer vaccine", "rna": "antisense oligonucleotide", "radioligand": "radioligand", "other": "oncolytic virus",
}


def _a(word: str) -> str:
    """Indefinite article: 'an MMAE', 'a DXd'."""
    return ("an " if word[:1].lower() in "aeiou" or word[:2] in ("MM", "SN", "MA") else "a ") + word


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _choice(rng, d: dict):
    keys = list(d)
    p = np.array([d[k] for k in keys], dtype=float)
    return keys[rng.choice(len(keys), p=p / p.sum())]


# --------------------------------------------------------------------------------------
# Generator
# --------------------------------------------------------------------------------------


def build(n: int, seed: int, as_of: dt.date, window: int, link_weights: dict, min_conf: float) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    as_of_ts = pd.Timestamp(as_of)
    start_year, end_year = 2000, 2024
    years = np.arange(start_year, end_year + 1)

    # --- cluster geometry: blobs placed by rejection sampling (min distance), ADC themes share a region
    k = len(THEMES)
    adc_idx = {i for i, t in enumerate(THEMES) if max(t["mod"], key=t["mod"].get) == "adc"}
    centers = np.zeros((k, 2))
    placed: list[int] = []
    for i in sorted(range(k), key=lambda j: j not in adc_idx):
        for _ in range(5000):
            if i in adc_idx:
                c = np.array([rng.uniform(1.5, 9.5), rng.uniform(-1.0, 7.5)])
            else:
                a, r = rng.uniform(0, 2 * np.pi), 10 * np.sqrt(rng.uniform(0.05, 1))
                c = np.array([r * np.cos(a), r * np.sin(a) * 0.8])
            if all(np.linalg.norm(c - centers[j]) > 3.6 for j in placed):
                break
        centers[i] = c
        placed.append(i)
    spread = rng.uniform(0.6, 0.95, k)
    emb_dim = 24
    emb_centers = rng.normal(0, 1, (k, emb_dim))

    weights = np.array([t["w"] for t in THEMES])
    noise_frac = 0.06
    cluster_true = rng.choice(k, size=n, p=weights / weights.sum())
    is_noise = rng.random(n) < noise_frac

    # priority year per family, theme-specific growth
    pri_year = np.empty(n, dtype=int)
    for c in range(k):
        idx = np.where(cluster_true == c)[0]
        g = THEMES[c]["growth"]
        p = np.exp(g * (years - start_year)) * (1 + 0.04 * (years - start_year))
        p[-1] *= 0.55  # last year is incomplete in publication terms
        pri_year[idx] = rng.choice(years, size=len(idx), p=p / p.sum())

    comp_names = [c[0] for c in COMPANIES]
    comp_w = np.array([SIZE_N[c[1]] for c in COMPANIES], dtype=float)
    comp_prefix = {c[0]: c[3] for c in COMPANIES}
    comp_size = {c[0]: c[1] for c in COMPANIES}
    comp_public = {c[0]: c[2] for c in COMPANIES}
    comp_cik = {c[0]: f"{1700000 + i * 3137:010d}" for i, c in enumerate(COMPANIES)}

    fam_rows, ext_rows, pt_rows, emb = [], [], [], np.zeros((n, emb_dim), dtype=np.float32)
    used_ids: set[str] = set()
    for i in range(n):
        c = int(cluster_true[i])
        theme = THEMES[c]
        while True:
            fid = str(int(rng.integers(30_000_000, 89_999_999)))
            if fid not in used_ids:
                used_ids.add(fid)
                break
        modality = _choice(rng, theme["mod"])
        n_t = 1 if rng.random() < 0.78 else 2
        targets = list(dict.fromkeys(rng.choice(theme["targets"], size=n_t).tolist()))
        if modality == "bispecific" and "CD3E" not in targets and rng.random() < 0.6:
            targets.append("CD3E")
        payload = linker = None
        if modality == "adc":
            payload = _choice(rng, PAYLOAD_WEIGHTS)
            if pri_year[i] < 2012 and payload in ("DXd", "exatecan") and rng.random() < 0.7:
                payload = "DM1" if rng.random() < 0.5 else "MMAE"
            linker = str(rng.choice(PAYLOAD_LINKER[payload]))
            if rng.random() < 0.06:
                linker = None  # sometimes not disclosed in claims
        inds_pool = sorted({ind for t in targets for ind in TARGET_INDICATIONS.get(t, ["solid tumors"])})
        n_i = int(min(len(inds_pool), rng.integers(1, 4)))
        indications = rng.choice(inds_pool, size=n_i, replace=False).tolist()
        claim_type = _choice(rng, {"composition_of_matter": 0.55, "method_of_use": 0.22, "combination": 0.1,
                                   "formulation": 0.07, "process": 0.06})
        assignee = comp_names[rng.choice(len(comp_names), p=comp_w / comp_w.sum())]
        co_assignee = comp_names[rng.integers(len(comp_names))] if rng.random() < 0.08 else None
        assignees = [assignee] + ([co_assignee] if co_assignee and co_assignee != assignee else [])
        drug_codes = []
        if rng.random() < (0.12 if comp_size[assignee] != "academic" else 0.02):
            drug_codes = [f"{comp_prefix[assignee]}-{rng.integers(100, 999)}"]

        # dates
        pdate = pd.Timestamp(year=int(pri_year[i]), month=int(rng.integers(1, 13)), day=int(rng.integers(1, 29)))
        fdate = pdate + pd.Timedelta(days=int(rng.integers(0, 366)))
        pubdate = pdate + pd.Timedelta(days=int(rng.integers(540, 600)))
        if pubdate > as_of_ts:
            pubdate = as_of_ts - pd.Timedelta(days=int(rng.integers(1, 60)))

        # text
        tdisp = " / ".join(TARGET_DISPLAY.get(t, t) for t in targets)
        mphrase = MODALITY_PHRASE[modality]
        if modality == "adc":
            title = f"Anti-{tdisp} antibody-drug conjugate" + (f" comprising {_a(payload)} payload" if payload else "")
            title += " and uses thereof" if rng.random() < 0.5 else ""
        elif modality == "small_molecule":
            title = rng.choice([f"Heterocyclic compounds as {tdisp} inhibitors",
                                f"Substituted pyrimidines for inhibiting {tdisp}",
                                f"{tdisp} inhibitors and methods of use in cancer",
                                f"Crystalline forms of a {tdisp} inhibitor"])
        elif modality == "car_t":
            title = f"{tdisp}-targeting chimeric antigen receptors and engineered immune cells"
        elif modality == "bispecific":
            title = f"Bispecific antibodies binding {tdisp}" + (" and CD3" if "CD3E" not in targets else "")
        elif modality == "radioligand":
            title = f"{tdisp}-targeted radioligands and their use in imaging and therapy"
        elif modality == "vaccine":
            title = f"Cancer vaccine compositions comprising {tdisp} epitopes"
        elif modality == "rna":
            title = f"Oligonucleotides for reducing {tdisp} expression"
        elif modality == "cell_therapy":
            title = f"T cell receptors recognising {tdisp} and engineered cells"
        else:
            title = f"Anti-{tdisp} {mphrase} and methods of treating cancer"
        if claim_type == "combination":
            title += " in combination therapy"
        elif claim_type == "formulation":
            title = "Pharmaceutical formulation of " + title[0].lower() + title[1:]
        ind_txt = ", ".join(indications)
        abstract = (
            f"The invention provides {_a(mphrase)} directed against {tdisp}"
            + (f", in which the antibody is conjugated through a {linker or 'cleavable'} linker to {payload}" if modality == "adc" else "")
            + f". Also provided are pharmaceutical compositions and methods of treating {ind_txt} in a subject."
        )
        n_ind = int(rng.integers(1, 5))
        n_claims = int(n_ind + rng.integers(8, 40))
        indep = [f"{_a(mphrase)[0].upper()}{_a(mphrase)[1:]} that binds {tdisp}" + (f", conjugated to {payload}" if payload else "") + "."]
        if n_ind > 1:
            indep.append(f"A method of treating {indications[0]}, comprising administering {_a(mphrase)} that binds {tdisp} to a subject in need thereof.")
        for j in range(2, n_ind):
            indep.append(f"A pharmaceutical composition comprising the {mphrase} and a pharmaceutically acceptable carrier (variant {j}).")
        claims = "\n".join(f"{j + 1}. {c}" for j, c in enumerate(indep))
        countries = ["WO", "US"] + rng.choice(["EP", "JP", "CN", "KR", "CA", "AU", "GB"], size=int(rng.integers(0, 6)), replace=False).tolist()
        pubs = [f"{cc}-{pri_year[i] + 1}F{rng.integers(0, 999999):06d}-{'A1' if cc != 'EP' else 'A2'}" for cc in countries]
        inventors = list(dict.fromkeys(f"{rng.choice(FIRST)} {rng.choice(LAST)}" for _ in range(int(rng.integers(1, 6)))))
        cpc_main = {"adc": "A61K47/6803", "small_molecule": "C07D401/14", "radioligand": "A61K51/0497",
                    "car_t": "C07K14/7051", "vaccine": "A61K39/0011", "rna": "C12N15/113"}.get(modality, "C07K16/2863")
        cpc = [cpc_main, "A61P35/00"] + (["C07K16/30"] if modality in ("mab", "adc", "bispecific") else [])

        fam_rows.append(dict(
            family_id=fid, rep_publication_number=pubs[0], priority_date=pdate, earliest_filing_date=fdate,
            earliest_publication_date=pubdate, priority_year=int(pri_year[i]), title=title, abstract=abstract,
            claims=claims, independent_claims=indep, n_claims=n_claims, n_independent_claims=len(indep),
            assignees=assignees, assignee_primary=assignee, inventors=inventors, cpc_codes=cpc, cpc_main=cpc_main,
            countries=countries, n_publications=len(pubs), n_jurisdictions=len(set(countries)), publication_numbers=pubs,
            n_backward_citations=int(rng.poisson(14)),
        ))
        ext_rows.append(dict(
            family_id=fid, targets=targets, modality=modality, payload=payload, linker=linker, indications=indications,
            claim_type=claim_type, drug_codes=drug_codes, extractor="rules", prompt_version="v1", valid=True,
        ))
        # 2-D point: blob, slightly elongated, ordered by year within cluster (drift)
        if is_noise[i]:
            xy = rng.uniform(-12, 12, 2) * np.array([1.0, 0.85])
            cl = -1
        else:
            drift = (pri_year[i] - 2012) / 12.0 * 0.6
            xy = centers[c] + rng.normal(0, spread[c], 2) * np.array([1.0, 0.75]) + np.array([drift, drift * 0.3])
            cl = c
        pt_rows.append(dict(family_id=fid, x=float(xy[0]), y=float(xy[1]), cluster_id=int(cl)))
        emb[i] = emb_centers[c] + rng.normal(0, 0.55, emb_dim)

    families = pd.DataFrame(fam_rows)
    extractions = pd.DataFrame(ext_rows)
    points = pd.DataFrame(pt_rows)
    ids = families["family_id"].to_numpy()

    # --- citations (later cites earlier, mostly within theme) -------------------------
    order = np.argsort(families["priority_date"].to_numpy())
    cit_rows = []
    by_cluster = {c: np.where(cluster_true == c)[0] for c in range(k)}
    pdates = families["priority_date"].to_numpy()
    for i in range(n):
        c = int(cluster_true[i])
        pool = by_cluster[c] if rng.random() < 0.8 else order
        earlier = pool[pdates[pool] < pdates[i]]
        if len(earlier) == 0:
            continue
        m = int(min(len(earlier), rng.poisson(3)))
        for j in rng.choice(earlier, size=m, replace=False):
            cit_rows.append(dict(citing_family_id=ids[i], cited_family_id=ids[j],
                                 citation_date=pd.Timestamp(families.at[i, "earliest_publication_date"]),
                                 category=str(rng.choice(["X", "Y", "A", None], p=[0.15, 0.2, 0.55, 0.1]) or "") or None))
    family_citations = pd.DataFrame(cit_rows).drop_duplicates(["citing_family_id", "cited_family_id"])
    fwd = family_citations.groupby("cited_family_id").size()

    # --- latent development propensity -> programs -> trials / filings ----------------
    size_score = families["assignee_primary"].map(lambda a: {"large": 1.0, "mid": 0.4, "small": -0.1, "academic": -1.0}[comp_size[a]]).to_numpy()
    fwd_arr = families["family_id"].map(fwd).fillna(0).to_numpy()
    is_com = (extractions["claim_type"] == "composition_of_matter").to_numpy().astype(float)
    has_code = extractions["drug_codes"].map(len).to_numpy() > 0
    latent = -2.8 + 0.9 * size_score + 0.25 * np.log1p(fwd_arr) + 0.6 * is_com + 1.6 * has_code + rng.normal(0, 0.9, n)
    has_program = rng.random(n) < _sigmoid(latent)

    trials, secs, cands = [], [], []
    nct_used: set[int] = set()
    phases_pool = [["PHASE1"], ["PHASE1", "PHASE2"], ["PHASE2"], ["PHASE3"]]
    w = link_weights

    def conf(a, t, m, d, tm):
        z = w["bias"] + w["assignee"] * a + w["target"] * t + w["modality"] * m + w["drug_code"] * d + w["time"] * tm
        return float(_sigmoid(z))

    for i in np.where(has_program)[0]:
        fam = families.iloc[i]
        ext = extractions.iloc[i]
        sponsor = fam["assignee_primary"]
        code = ext["drug_codes"][0] if ext["drug_codes"] else f"{comp_prefix[sponsor]}-{rng.integers(100, 999)}"
        lag = float(rng.gamma(2.2, 1.5))
        start = fam["priority_date"] + pd.Timedelta(days=int(lag * 365.25))
        if start > as_of_ts:
            continue
        n_trials = int(rng.integers(1, 4)) if rng.random() < 0.8 else 0
        for tix in range(n_trials):
            tstart = start + pd.Timedelta(days=int(tix * rng.integers(200, 700)))
            if tstart > as_of_ts:
                break
            while True:
                num = int(rng.integers(1_000_000, 7_999_999))
                if num not in nct_used:
                    nct_used.add(num)
                    break
            nct = f"NCT0{num}"
            phase = phases_pool[min(tix + int(rng.integers(0, 2)), 3)]
            interventional = rng.random() > 0.05
            trials.append(dict(
                nct_id=nct,
                title=f"A Study of {code} in Participants With {ext['indications'][0].title()}",
                sponsor=sponsor, collaborators=[], interventions=[code], intervention_text=f"Drug: {code}",
                conditions=list(ext["indications"]), start_date=tstart, first_post_date=tstart - pd.Timedelta(days=int(rng.integers(10, 90))),
                study_type="INTERVENTIONAL" if interventional else "OBSERVATIONAL", phases=phase,
                targets=list(ext["targets"]), modality=ext["modality"], drug_codes=[code],
                source_url=f"https://clinicaltrials.gov/study/{nct}",
            ))
            a_s = 1.0 if rng.random() < 0.85 else float(rng.uniform(0.5, 0.85))
            t_s = 1.0 if rng.random() < 0.9 else 0.5
            m_s = 1.0 if rng.random() < 0.9 else 0.0
            d_s = 1.0 if ext["drug_codes"] else 0.0
            tm_s = float(np.clip(1.0 - max(0.0, (tstart - fam["priority_date"]).days / 365.25 - 6) / 6, 0, 1))
            cands.append(dict(family_id=fam["family_id"], source="ctgov", record_id=nct, record_date=tstart, sponsor=sponsor,
                              assignee_score=a_s, target_score=t_s, modality_score=m_s, drug_code_score=d_s, time_score=tm_s,
                              confidence=conf(a_s, t_s, m_s, d_s, tm_s), lag_years=round((tstart - fam["priority_date"]).days / 365.25, 2),
                              is_interventional=bool(interventional), phase="/".join(phase)))
        if comp_public[sponsor] and rng.random() < 0.6:
            filed = fam["priority_date"] + pd.Timedelta(days=int(max(0.3, lag - rng.uniform(0, 1.5)) * 365.25))
            if filed <= as_of_ts:
                acc = f"{comp_cik[sponsor][-7:]}-{filed.year % 100:02d}-{rng.integers(1, 99999):06d}"
                form = str(rng.choice(["10-K", "10-Q", "8-K", "S-1"], p=[0.45, 0.3, 0.2, 0.05]))
                tname = TARGET_DISPLAY.get(ext["targets"][0], ext["targets"][0])
                secs.append(dict(
                    accession_no=acc, cik=comp_cik[sponsor], company_name=sponsor, form=form, filed_date=filed,
                    snippet=f"...{code}, our {MODALITY_LABELS[ext['modality']].lower()} targeting {tname}, is being advanced toward "
                            f"IND-enabling studies in {ext['indications'][0]}...",
                    targets=list(ext["targets"]), modality=ext["modality"], drug_codes=[code],
                    source_url=f"https://www.sec.gov/Archives/edgar/data/{int(comp_cik[sponsor])}/{acc.replace('-', '')}",
                ))
                a_s, t_s, m_s = 1.0, 1.0, (1.0 if rng.random() < 0.8 else 0.0)
                d_s = 1.0 if ext["drug_codes"] else 0.0
                cands.append(dict(family_id=fam["family_id"], source="sec", record_id=acc, record_date=filed, sponsor=sponsor,
                                  assignee_score=a_s, target_score=t_s, modality_score=m_s, drug_code_score=d_s, time_score=1.0,
                                  confidence=conf(a_s, t_s, m_s, d_s, 1.0), lag_years=round((filed - fam["priority_date"]).days / 365.25, 2),
                                  is_interventional=False, phase=""))

    trials_df = pd.DataFrame(trials)
    sec_df = pd.DataFrame(secs)
    # spurious low-confidence candidates: same target, different sponsor
    all_records = [(r["nct_id"], "ctgov", r["start_date"], r["sponsor"], r["targets"], r["modality"], r["phases"], r["study_type"]) for r in trials]
    for i in rng.choice(n, size=int(n * 0.35), replace=False):
        fam = families.iloc[i]
        ext = extractions.iloc[i]
        same = [r for r in all_records if set(r[4]) & set(ext["targets"]) and r[2] > fam["priority_date"] and r[3] != fam["assignee_primary"]]
        if not same:
            continue
        r = same[int(rng.integers(len(same)))]
        a_s = float(rng.choice([0.0, 0.0, 0.3, 0.6]))
        m_s = 1.0 if r[5] == ext["modality"] else 0.0
        lag = (r[2] - fam["priority_date"]).days / 365.25
        tm_s = float(np.clip(1.0 - max(0.0, lag - 6) / 6, 0, 1))
        cands.append(dict(family_id=fam["family_id"], source="ctgov", record_id=r[0], record_date=r[2], sponsor=r[3],
                          assignee_score=a_s, target_score=1.0, modality_score=m_s, drug_code_score=0.0, time_score=tm_s,
                          confidence=conf(a_s, 1.0, m_s, 0.0, tm_s), lag_years=round(lag, 2),
                          is_interventional=r[7] == "INTERVENTIONAL", phase="/".join(r[6])))
    link_candidates = pd.DataFrame(cands).drop_duplicates(["family_id", "source", "record_id"])
    links = link_candidates[link_candidates["confidence"] >= min_conf].reset_index(drop=True)

    company_entities = pd.DataFrame([
        dict(raw_name=name.upper() if j % 2 else name, entity_id=f"E{j:03d}", entity_name=name, relation="self",
             match_score=1.0, since_year=None)
        for j, (name, *_rest) in enumerate(COMPANIES)
    ])

    # --- labels ------------------------------------------------------------------------
    lab_rows = []
    lk = links.copy()
    for fam in families.itertuples(index=False):
        pdate = fam.priority_date
        wend = pdate + pd.DateOffset(years=window)
        fl = lk[lk["family_id"] == fam.family_id]
        tr = fl[(fl["source"] == "ctgov") & fl["is_interventional"]]
        sc = fl[fl["source"] == "sec"]
        ft = tr["record_date"].min() if len(tr) else pd.NaT
        fs = sc["record_date"].min() if len(sc) else pd.NaT
        elapsed = wend <= as_of_ts
        if pd.notna(ft) and ft <= wend:
            tier = 2
        elif pd.notna(fs) and fs <= wend:
            tier = 1
        elif elapsed:
            tier = 0
        else:
            tier = None
        status = "labeled" if (elapsed or tier is not None) else "excluded"
        if not elapsed:  # contract: excluded if window not elapsed (positives inside window are still known, but keep it strict)
            status, tier = "excluded", None
        lab_rows.append(dict(family_id=fam.family_id, priority_date=pdate, window_years=window, window_end=wend, status=status,
                             tier=tier, first_trial_date=ft, first_sec_date=fs,
                             max_link_confidence=float(fl["confidence"].max()) if len(fl) else 0.0,
                             n_linked_trials=int((fl["source"] == "ctgov").sum()), n_linked_filings=int((fl["source"] == "sec").sum())))
    labels = pd.DataFrame(lab_rows)
    labels["tier"] = labels["tier"].astype("Int64")

    # --- features, scores, SHAP ----------------------------------------------------------
    target_first_year: dict[str, int] = {}
    for fam, ext in zip(families.itertuples(index=False), extractions.itertuples(index=False)):
        for t in ext.targets:
            target_first_year[t] = min(target_first_year.get(t, 9999), fam.priority_year)
    prior_programs: dict[str, int] = {}
    feat_rows = []
    for i in np.argsort(families["priority_date"].to_numpy()):
        fam = families.iloc[i]
        ext = extractions.iloc[i]
        a = fam["assignee_primary"]
        tn = float(np.mean([max(0, 10 - (fam["priority_year"] - target_first_year[t])) / 10 for t in ext["targets"]]))
        feat_rows.append(dict(
            family_id=fam["family_id"],
            n_independent_claims=int(fam["n_independent_claims"]),
            mean_indep_claim_words=float(np.mean([len(c.split()) for c in fam["independent_claims"]])),
            claim_type_com=float(ext["claim_type"] == "composition_of_matter"),
            modality_novelty=float(rng.uniform(0, 1)),
            target_novelty=round(tn, 3),
            assignee_size_log=float(np.log1p({"large": 5000, "mid": 600, "small": 60, "academic": 20}[comp_size[a]] * rng.uniform(0.7, 1.3))),
            assignee_prior_programs=int(prior_programs.get(a, 0)),
            family_size=int(fam["n_publications"]),
            n_jurisdictions=int(fam["n_jurisdictions"]),
            fwd_citations_36m=int(min(fwd_arr[i], rng.poisson(max(fwd_arr[i] * 0.6, 0.1)))),
            embedding_novelty=float(np.clip(rng.beta(2, 5) + (0.2 if is_noise[i] else 0), 0, 1)),
            n_backward_citations=int(fam["n_backward_citations"]),
            priority_year=int(fam["priority_year"]),
        ))
        if has_program[i]:
            prior_programs[a] = prior_programs.get(a, 0) + 1
    features = pd.DataFrame(feat_rows).set_index("family_id").loc[ids].reset_index()

    # additive "model" in log-odds space: shap_j = coef_j * (x_j - mean_j)
    coefs = {"n_independent_claims": 0.12, "mean_indep_claim_words": -0.015, "claim_type_com": 0.55, "modality_novelty": -0.25,
             "target_novelty": 0.35, "assignee_size_log": 0.32, "assignee_prior_programs": 0.09, "family_size": 0.07,
             "n_jurisdictions": 0.11, "fwd_citations_36m": 0.18, "embedding_novelty": -0.6, "n_backward_citations": -0.01}
    X = features[FEATURES].astype(float)
    shap_mat = np.zeros_like(X.to_numpy())
    for j, f in enumerate(FEATURES):
        col = X[f].to_numpy()
        contrib = coefs[f] * (col - col.mean())
        # mild non-linearity so it is not perfectly linear
        contrib += 0.05 * np.tanh(contrib * 3) * rng.normal(1, 0.2, n)
        shap_mat[:, j] = contrib
    shap_mat[:, FEATURES.index("assignee_prior_programs")] = np.clip(shap_mat[:, FEATURES.index("assignee_prior_programs")], -0.6, 1.4)
    base_value = -1.35
    logit = base_value + shap_mat.sum(1) + 0.9 * has_code + rng.normal(0, 0.15, n)
    # attribute the drug-code signal to fwd citations + claim type so SHAP still sums to the logit
    resid = logit - base_value - shap_mat.sum(1)
    shap_mat[:, FEATURES.index("fwd_citations_36m")] += resid * 0.6
    shap_mat[:, FEATURES.index("claim_type_com")] += resid * 0.4
    score = _sigmoid(base_value + shap_mat.sum(1))

    lab_idx = labels.set_index("family_id").loc[ids]
    split = np.where(lab_idx["status"].to_numpy() == "excluded", "unlabeled",
                     np.where(families["priority_year"].to_numpy() >= 2018, "test", "train"))
    dev_scores = pd.DataFrame(dict(
        family_id=ids, score=score.round(5), score_multiclass_tier2=(score * rng.uniform(0.45, 0.8, n)).round(5),
        split=split, tier=lab_idx["tier"].to_numpy(),
    ))
    dev_scores["tier"] = dev_scores["tier"].astype("Int64")
    shap_long = pd.DataFrame(dict(
        family_id=np.repeat(ids, len(FEATURES)),
        feature=np.tile(FEATURES, n),
        value=X.to_numpy().ravel(),
        shap=shap_mat.ravel().round(5),
    ))

    # --- neighbours (cosine on fake embeddings, top 10) --------------------------------
    e = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    sims = e @ e.T
    np.fill_diagonal(sims, -1)
    top = np.argsort(-sims, axis=1)[:, :10]
    neighbors = pd.DataFrame(dict(
        family_id=np.repeat(ids, 10),
        neighbor_family_id=ids[top.ravel()],
        rank=np.tile(np.arange(1, 11), n),
        similarity=np.take_along_axis(sims, top, 1).ravel().round(4),
    ))

    # --- clusters ----------------------------------------------------------------------
    recent_years = 4
    last_complete = min(end_year, as_of.year - 1)
    cl_rows = []
    for c in range(k):
        idx = np.where((points["cluster_id"] == c).to_numpy())[0]
        if len(idx) == 0:
            continue
        sub_e = extractions.iloc[idx]
        sub_f = families.iloc[idx]
        tcount = pd.Series([t for ts in sub_e["targets"] for t in ts]).value_counts()
        mcount = sub_e["modality"].value_counts()
        acount = sub_f["assignee_primary"].value_counts()
        yc = sub_f["priority_year"].value_counts().sort_index()
        ycd = {str(int(y)): int(yc.get(y, 0)) for y in years}
        rec = sum(ycd[str(y)] for y in range(last_complete - recent_years + 1, last_complete + 1) if str(y) in ycd)
        prev = sum(ycd[str(y)] for y in range(last_complete - 2 * recent_years + 1, last_complete - recent_years + 1) if str(y) in ycd)
        growth = (rec + 1) / (prev + 1) - 1
        emergence = growth * math.log1p(len(idx)) / math.log1p(max(1, n / k)) if growth > 0 else growth
        cs = dev_scores.iloc[idx]["score"].to_numpy()
        reps = families.iloc[idx[np.argsort(-cs)[:5]]]["family_id"].tolist()
        cl_rows.append(dict(
            cluster_id=c, label=THEMES[c]["label"], size=len(idx), top_targets=tcount.index[:5].tolist(),
            top_modalities=mcount.index[:3].tolist(), top_assignees=acount.index[:5].tolist(),
            representative_family_ids=reps, yearly_counts=json.dumps(ycd), growth_rate=round(growth, 4),
            emergence_score=round(float(emergence), 4), emergence_rank=0,
            forecast_citation_score=None,
        ))
    clusters = pd.DataFrame(cl_rows)
    clusters["emergence_rank"] = clusters["emergence_score"].rank(ascending=False, method="first").astype(int)

    # --- GNN forecast ------------------------------------------------------------------
    growth_by_cluster = {c: THEMES[c]["growth"] for c in range(k)}
    recency = (families["priority_year"].to_numpy() - start_year) / (end_year - start_year)
    g = np.array([growth_by_cluster[int(c)] for c in cluster_true])
    pred = np.exp(0.8 * np.log1p(fwd_arr) + 4 * g + 1.2 * recency + rng.normal(0, 0.35, n))
    gnn_forecast = pd.DataFrame(dict(family_id=ids, predicted_future_citations=pred.round(4), split_year=2019))
    fc = pd.Series(pred, index=points["cluster_id"].to_numpy()).groupby(level=0).mean()
    clusters["forecast_citation_score"] = clusters["cluster_id"].map(fc / fc.max()).round(4)

    # --- white space -------------------------------------------------------------------
    ws_years = 5
    rec_lo, rec_hi = last_complete - ws_years + 1, last_complete
    prev_lo, prev_hi = rec_lo - ws_years, rec_lo - 1
    ex = extractions[["family_id", "targets", "modality"]].merge(families[["family_id", "priority_year"]])
    ex = ex.explode("targets").rename(columns={"targets": "topic"})
    ws_rows = []
    lit_trend = {t: rng.normal(0.25, 0.35) for t in ex["topic"].unique()}
    for t in ["CD276", "CLDN18", "GPRC5D", "DLL3", "KRAS", "TACSTD2", "NECTIN4", "CDH6", "MAGEA4"]:
        lit_trend[t] = lit_trend.get(t, 0) + 0.6
    for (topic, mod), grp in list(ex.groupby(["topic", "modality"])) + [((t, None), gg) for t, gg in ex.groupby("topic")]:
        npr = int(grp["priority_year"].between(rec_lo, rec_hi).sum())
        npp = int(grp["priority_year"].between(prev_lo, prev_hi).sum())
        if npr + npp < (6 if mod is None else 8):
            continue
        base_pubs = rng.integers(400, 6000) * (1 if mod is None else rng.uniform(0.15, 0.5))
        pubs_prev = int(base_pubs)
        pubs_rec = int(base_pubs * (1 + lit_trend[topic]) * rng.uniform(0.9, 1.1))
        pg = (npr + 1) / (npp + 1) - 1
        lg = (pubs_rec + 1) / (pubs_prev + 1) - 1
        ws_rows.append(dict(topic=topic, modality=mod, n_patents_recent=npr, n_patents_prev=npp, n_pubs_recent=pubs_rec,
                            n_pubs_prev=pubs_prev, patent_growth=round(pg, 4), pub_growth=round(lg, 4),
                            whitespace_score=round(float(np.log1p(max(lg, -0.99)) - np.log1p(max(pg, -0.99))), 4), source="synthetic"))
    ws_cols = ["topic", "modality", "n_patents_recent", "n_patents_prev", "n_pubs_recent", "n_pubs_prev", "patent_growth",
               "pub_growth", "whitespace_score", "source"]
    whitespace = pd.DataFrame(ws_rows, columns=ws_cols).sort_values("whitespace_score", ascending=False).reset_index(drop=True)

    return dict(
        families=families, family_citations=family_citations, extractions=extractions, trials=trials_df,
        sec_filings=sec_df, company_entities=company_entities, link_candidates=link_candidates, links=links,
        labels=labels, features=features, dev_scores=dev_scores, shap_values=shap_long, landscape_points=points,
        clusters=clusters, neighbors=neighbors, whitespace=whitespace, gnn_forecast=gnn_forecast,
    )


def write_fixtures(cfg, n: int = 2000, seed: int = 7) -> dict[str, tuple[Path, int]]:
    """Generate the fixture world and write every table through ``cfg.paths``.

    Refuses to run unless ``cfg.dataset == "fixture"`` so it can never clobber pipeline data.
    """
    if cfg.dataset != FIXTURE_DATASET:
        raise SystemExit(f"fixtures are only written for project.dataset={FIXTURE_DATASET!r} (got {cfg.dataset!r})")
    paths = cfg.paths
    if paths.data.name != FIXTURE_DATASET:  # belt and braces
        raise SystemExit(f"refusing to write outside a '{FIXTURE_DATASET}' data dir: {paths.data}")
    window = paths.window
    tables = build(n, seed, cfg.as_of, window, dict(cfg["link"]["weights"]), float(cfg["link"]["min_confidence"]))
    target_path = {
        "families": paths.families, "family_citations": paths.family_citations, "extractions": paths.extractions,
        "trials": paths.trials, "sec_filings": paths.sec_filings, "company_entities": paths.company_entities,
        "link_candidates": paths.link_candidates, "links": paths.links, "labels": paths.labels(window),
        "features": paths.features(window), "dev_scores": paths.dev_scores(window), "shap_values": paths.shap_values(window),
        "landscape_points": paths.landscape_points, "clusters": paths.clusters, "neighbors": paths.neighbors,
        "whitespace": paths.whitespace, "gnn_forecast": paths.gnn_forecast,
    }
    out = {}
    for name, df in tables.items():
        write_parquet(df, target_path[name])
        out[name] = (target_path[name], len(df))
    return out


def fixture_config(root: Path | None = None, **overrides):
    """Config for the fixture dataset; with ``root`` every data/artifact/report path lives under it (tests)."""
    o = {"project.dataset": FIXTURE_DATASET}
    if root is not None:
        root = Path(root)
        o.update({"paths.data_root": str(root / "data"), "paths.artifacts_root": str(root / "artifacts"),
                  "paths.reports_root": str(root / "reports")})
    o.update(overrides)
    return load_config(overrides=o)


def make_fixture_env(root: Path, n: int = 400, seed: int = 7, export: bool = True, **overrides):
    """Write fixtures under ``root`` and (optionally) run the export stage. Returns the config."""
    cfg = fixture_config(root, **overrides)
    cfg.paths.ensure()
    write_fixtures(cfg, n=n, seed=seed)
    if export:
        from oncopatent.export.stage import run as run_export

        run_export(cfg)
    return cfg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=2000, help="number of families")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--export", action="store_true", help="also run the export stage on the fixture dataset")
    ap.add_argument("--copy-to-web", action="store_true", help="with --export: copy the static export into web/public/data")
    args = ap.parse_args(argv)

    cfg = load_config(overrides={"project.dataset": FIXTURE_DATASET})
    written = write_fixtures(cfg, n=args.n, seed=args.seed)
    for name, (path, rows) in written.items():
        print(f"  {name:<18} {rows:>7} rows -> {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")

    if args.export:
        from oncopatent.export.stage import run as run_export

        overrides = {"project.dataset": FIXTURE_DATASET}
        if args.copy_to_web:
            overrides["export.copy_to_web"] = True
        out = run_export(load_config(overrides=overrides))
        print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
