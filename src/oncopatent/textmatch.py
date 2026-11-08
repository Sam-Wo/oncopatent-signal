"""Dictionary/regex matchers shared by the rule-based extractor and the linking engine.

Stable function signatures (other stages import these):

    find_targets(text) -> list[str]                      HGNC symbols, in order of first mention
    target_mentions(text) -> list[tuple[str, str, int]]  (symbol, surface form, char position)
    find_modality(text) -> tuple[str | None, dict]       best modality + per-modality scores
    decide_modality(scores) -> str | None                the decision rule used by find_modality
    find_drug_codes(text) -> list[str]                   upper-case surface forms ("DS-8201", "AMG 510")
    normalize_code(code) -> str                          comparison key ("DS8201")
    find_indications(text) -> list[str]                  canonical keys of vocab.INDICATIONS
    find_payload(text) / find_linker(text) -> str | None canonical keys of vocab.ADC_PAYLOADS / ADC_LINKERS
    find_known_drugs(text) -> list[dict]                 INN / brand names with their known targets
    adc_inn_parts(text) -> tuple[str | None, str | None] (payload, linker) implied by an ADC INN suffix
    claim_type(independent_claims, title=None) -> str

These are deliberately context-free (a mention is a mention). Context handling
(negation, contrast, background, biomarker qualifiers, position weighting) lives
in ``oncopatent.extract.rules`` so that the linker keeps simple, predictable matchers.
"""

from __future__ import annotations

import re
from functools import lru_cache

from oncopatent.vocab import (
    ADC_LINKERS,
    ADC_PAYLOADS,
    CLAIM_TYPE_PHRASES,
    INDICATIONS,
    MODALITY_PHRASES,
    TARGETS,
)

_NOT_ALNUM_BEFORE = r"(?<![A-Za-z0-9])"
_NOT_ALNUM_AFTER = r"(?![A-Za-z0-9])"

# Aliases too ambiguous to match as free text. "B4" (old CD19 name) is accepted only in an
# explicit binding/targeting context (see _CONTEXT_GATED); "neu" only inside "HER2/neu".
_SKIP_ALIASES = {"neu", "b4"}
_CONTEXT_GATED = {"B4": "CD19", "neu": "ERBB2"}
_ROLE_BEFORE = re.compile(
    r"(?:anti-|anti |binds?(?: to)?|binding(?: to)?|specific (?:for|to)|against|targeting|directed (?:against|to)|"
    r"recogni[sz]\w*)\s*(?:human |the |a |an )?$",
    re.IGNORECASE,
)
_ROLE_AFTER = re.compile(r"^(?:\s*x\s|\s*×|-(?:directed|targeting|specific|binding)|\s+(?:antibod|bispecific|CAR\b|ADC))",
                         re.IGNORECASE)

# Gene symbols that are also ordinary English words. In ALL-CAPS text (old US titles,
# some claim sets) case is no evidence, so these need an explicit role context there.
_WORDLIKE_SYMBOLS = {"MET", "KIT", "AR"}

# Supplementary modality evidence (phrase -> (modality, weight)). Extends vocab.MODALITY_PHRASES
# without editing the shared vocabulary; candidates to move into vocab.py later.
_EXTRA_MODALITY_PHRASES: dict[str, tuple[str, float]] = {
    "engineered immune cell": ("cell_therapy", 1.0),
    "engineered t cell": ("cell_therapy", 1.0),
    "engineered t-cell": ("cell_therapy", 1.0),
    "t cell receptor": ("cell_therapy", 1.0),
    "t-cell receptor": ("cell_therapy", 1.0),
    " tcr ": ("cell_therapy", 0.8),
    " tcrs": ("cell_therapy", 0.8),
    "nk cell": ("cell_therapy", 0.8),
    "drug-to-antibody ratio": ("adc", 1.0),
    "drug to antibody ratio": ("adc", 1.0),
    "payload": ("adc", 0.4),
    "chelator": ("radioligand", 0.6),
    "oral bioavailability": ("small_molecule", 1.0),
    "orally available": ("small_molecule", 1.0),
    "formula (i)": ("small_molecule", 1.0),
    "compounds": ("small_molecule", 0.5),
    "peptide vaccine": ("vaccine", 1.0),
    "cancer vaccine": ("vaccine", 1.0),
    "immunization": ("vaccine", 0.4),
    "antisense": ("rna", 1.0),
}
# INN stems (WHO): -tamab bispecifics (2021+ scheme), -cabtagene autoleucel CAR-T,
# kinase/enzyme inhibitor stems, ADC payload suffixes, plain -mab antibodies.
_INN_MODALITY: list[tuple[re.Pattern, str, float]] = [
    (re.compile(r"\b[a-z]{3,}tamab\b"), "bispecific", 1.5),
    (re.compile(r"\b[a-z]{3,}cabtagene\b|\bautoleucel\b|\blecleucel\b"), "car_t", 1.5),
    (re.compile(r"\b[a-z]{3,}(?:tinib|ciclib|parib|rasib|lisib|rafenib|zomib|degib|toclax|lutamide|strant)\b"),
     "small_molecule", 1.5),
    (re.compile(r"\b(?:vedotin|deruxtecan|govitecan|emtansine|mertansine|soravtansine|ravtansine|tesirine|"
                r"talirine|ozogamicin|mafodotin|duocarmazine)\b"), "adc", 1.5),
    (re.compile(r"\b[a-z]{3,}(?<!ta)mab\b"), "mab", 0.5),
]


def _case_sensitive(alias: str) -> bool:
    # short or all-caps tokens (MET, KIT, ALK, CEA, AR) are case-sensitive to avoid English words
    letters = re.sub(r"[^A-Za-z]", "", alias)
    return len(alias) <= 5 or (letters.isupper() and len(letters) <= 6)


def _is_all_caps(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return len(letters) >= 12 and sum(c.isupper() for c in letters) / len(letters) > 0.85


@lru_cache(maxsize=1)
def _target_regexes() -> tuple[re.Pattern, re.Pattern, dict[str, str]]:
    ci, cs, idx = [], [], {}
    for sym, aliases in TARGETS.items():
        for a in [sym, *aliases]:
            if a.lower() in _SKIP_ALIASES:
                continue
            idx.setdefault(a.lower(), sym)
            (cs if _case_sensitive(a) else ci).append(a)
    ci.sort(key=len, reverse=True)
    cs.sort(key=len, reverse=True)
    pat_ci = re.compile(_NOT_ALNUM_BEFORE + "(" + "|".join(re.escape(a) for a in ci) + ")" + _NOT_ALNUM_AFTER, re.IGNORECASE)
    pat_cs = re.compile(_NOT_ALNUM_BEFORE + "(" + "|".join(re.escape(a) for a in cs) + ")" + _NOT_ALNUM_AFTER)
    return pat_ci, pat_cs, idx


_GATED_RE = re.compile(_NOT_ALNUM_BEFORE + "(B4|[Nn]eu)" + _NOT_ALNUM_AFTER)


def _has_role_context(text: str, start: int, end: int) -> bool:
    return bool(_ROLE_BEFORE.search(text[max(0, start - 40):start]) or _ROLE_AFTER.search(text[end:end + 20]))


def target_mentions(text: str | None) -> list[tuple[str, str, int]]:
    """(symbol, surface form, position) for every target mention, sorted by position."""
    if not text:
        return []
    pat_ci, pat_cs, idx = _target_regexes()
    caps = _is_all_caps(text)
    found: list[tuple[int, int, str, str]] = []
    for pat in (pat_ci, pat_cs):
        for m in pat.finditer(text):
            sym = idx[m.group(1).lower()]
            if caps and pat is pat_cs and m.group(1).upper() in _WORDLIKE_SYMBOLS \
                    and not _has_role_context(text, m.start(), m.end()):
                continue  # "KIT COMPRISING", "MET THE CRITERIA"
            found.append((m.start(), m.end(), sym, m.group(1)))
    for m in _GATED_RE.finditer(text):
        if _has_role_context(text, m.start(), m.end()):
            found.append((m.start(), m.end(), _CONTEXT_GATED[m.group(1) if m.group(1) == "B4" else "neu"], m.group(1)))
    # drop mentions overlapped by a longer one
    found.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    out, last_end = [], -1
    for s, e, sym, surf in found:
        if s < last_end:
            continue
        out.append((sym, surf, s))
        last_end = e
    return out


def find_targets(text: str | None) -> list[str]:
    return list(dict.fromkeys(sym for sym, _, _ in target_mentions(text)))


# ----------------------------------------------------------------------------- known drugs
# INN / code-name -> targets (HGNC, restricted to vocab.TARGETS) and modality. Real-world names
# only; used to resolve "trastuzumab deruxtecan" style mentions that carry no target alias.
KNOWN_DRUGS: dict[str, tuple[list[str], str]] = {
    "trastuzumab": (["ERBB2"], "mab"), "pertuzumab": (["ERBB2"], "mab"), "margetuximab": (["ERBB2"], "mab"),
    "zanidatamab": (["ERBB2"], "bispecific"), "tucatinib": (["ERBB2"], "small_molecule"),
    "lapatinib": (["ERBB2", "EGFR"], "small_molecule"), "neratinib": (["ERBB2", "EGFR"], "small_molecule"),
    "patritumab": (["ERBB3"], "mab"), "cetuximab": (["EGFR"], "mab"), "panitumumab": (["EGFR"], "mab"),
    "amivantamab": (["EGFR", "MET"], "bispecific"), "osimertinib": (["EGFR"], "small_molecule"),
    "gefitinib": (["EGFR"], "small_molecule"), "erlotinib": (["EGFR"], "small_molecule"),
    "afatinib": (["EGFR"], "small_molecule"), "sacituzumab": (["TACSTD2"], "mab"),
    "datopotamab": (["TACSTD2"], "mab"), "enfortumab": (["NECTIN4"], "mab"), "zolbetuximab": (["CLDN18"], "mab"),
    "mirvetuximab": (["FOLR1"], "mab"), "anetumab": (["MSLN"], "mab"), "ifinatamab": (["CD276"], "mab"),
    "ladiratuzumab": (["SLC39A6"], "mab"), "tarlatamab": (["DLL3", "CD3E"], "bispecific"),
    "rovalpituzumab": (["DLL3"], "mab"), "rituximab": (["MS4A1"], "mab"), "obinutuzumab": (["MS4A1"], "mab"),
    "mosunetuzumab": (["MS4A1", "CD3E"], "bispecific"), "glofitamab": (["MS4A1", "CD3E"], "bispecific"),
    "epcoritamab": (["MS4A1", "CD3E"], "bispecific"), "blinatumomab": (["CD19", "CD3E"], "bispecific"),
    "tafasitamab": (["CD19"], "mab"), "loncastuximab": (["CD19"], "mab"), "inotuzumab": (["CD22"], "mab"),
    "gemtuzumab": (["CD33"], "mab"), "daratumumab": (["CD38"], "mab"), "isatuximab": (["CD38"], "mab"),
    "belantamab": (["TNFRSF17"], "mab"), "teclistamab": (["TNFRSF17", "CD3E"], "bispecific"),
    "elranatamab": (["TNFRSF17", "CD3E"], "bispecific"), "linvoseltamab": (["TNFRSF17", "CD3E"], "bispecific"),
    "talquetamab": (["GPRC5D", "CD3E"], "bispecific"), "idecabtagene": (["TNFRSF17"], "car_t"),
    "ciltacabtagene": (["TNFRSF17"], "car_t"), "tisagenlecleucel": (["CD19"], "car_t"),
    "axicabtagene": (["CD19"], "car_t"), "lisocabtagene": (["CD19"], "car_t"), "brexucabtagene": (["CD19"], "car_t"),
    "pembrolizumab": (["PDCD1"], "mab"), "nivolumab": (["PDCD1"], "mab"), "cemiplimab": (["PDCD1"], "mab"),
    "dostarlimab": (["PDCD1"], "mab"), "atezolizumab": (["CD274"], "mab"), "durvalumab": (["CD274"], "mab"),
    "avelumab": (["CD274"], "mab"), "ipilimumab": (["CTLA4"], "mab"), "tremelimumab": (["CTLA4"], "mab"),
    "relatlimab": (["LAG3"], "mab"), "tiragolumab": (["TIGIT"], "mab"), "sotorasib": (["KRAS"], "small_molecule"),
    "adagrasib": (["KRAS"], "small_molecule"), "divarasib": (["KRAS"], "small_molecule"),
    "vemurafenib": (["BRAF"], "small_molecule"), "dabrafenib": (["BRAF"], "small_molecule"),
    "encorafenib": (["BRAF"], "small_molecule"), "crizotinib": (["ALK", "MET"], "small_molecule"),
    "alectinib": (["ALK"], "small_molecule"), "lorlatinib": (["ALK"], "small_molecule"),
    "capmatinib": (["MET"], "small_molecule"), "tepotinib": (["MET"], "small_molecule"),
    "telisotuzumab": (["MET"], "mab"), "alpelisib": (["PIK3CA"], "small_molecule"),
    "everolimus": (["MTOR"], "small_molecule"), "palbociclib": (["CDK4", "CDK6"], "small_molecule"),
    "ribociclib": (["CDK4", "CDK6"], "small_molecule"), "abemaciclib": (["CDK4", "CDK6"], "small_molecule"),
    "olaparib": (["PARP1"], "small_molecule"), "niraparib": (["PARP1"], "small_molecule"),
    "talazoparib": (["PARP1"], "small_molecule"), "ibrutinib": (["BTK"], "small_molecule"),
    "acalabrutinib": (["BTK"], "small_molecule"), "zanubrutinib": (["BTK"], "small_molecule"),
    "venetoclax": (["BCL2"], "small_molecule"), "tazemetostat": (["EZH2"], "small_molecule"),
    "ivosidenib": (["IDH1"], "small_molecule"), "imatinib": (["KIT"], "small_molecule"),
    "bevacizumab": (["VEGFA"], "mab"), "ramucirumab": (["KDR"], "mab"), "zilovertamab": (["ROR1"], "mab"),
    "elacestrant": (["ESR1"], "small_molecule"), "fulvestrant": (["ESR1"], "small_molecule"),
    "enzalutamide": (["AR"], "small_molecule"), "apalutamide": (["AR"], "small_molecule"),
    "darolutamide": (["AR"], "small_molecule"), "adavosertib": (["WEE1"], "small_molecule"),
    "afamitresgene": (["MAGEA4"], "cell_therapy"), "vipivotide": (["FOLH1"], "radioligand"),
    "pluvicto": (["FOLH1"], "radioligand"), "dotatate": (["SSTR2"], "radioligand"),
    "lutathera": (["SSTR2"], "radioligand"), "enhertu": (["ERBB2"], "adc"), "kadcyla": (["ERBB2"], "adc"),
    "trodelvy": (["TACSTD2"], "adc"), "padcev": (["NECTIN4"], "adc"), "elahere": (["FOLR1"], "adc"),
    "keytruda": (["PDCD1"], "mab"), "opdivo": (["PDCD1"], "mab"), "lumakras": (["KRAS"], "small_molecule"),
}
# ADC INN payload suffix -> (payload, linker) per the INN definitions.
_ADC_INN_SUFFIX: dict[str, tuple[str, str | None]] = {
    "vedotin": ("MMAE", "valine-citrulline"), "deruxtecan": ("DXd", "GGFG tetrapeptide"),
    "govitecan": ("SN-38", "CL2A"), "emtansine": ("DM1", "SMCC (non-cleavable)"), "mertansine": ("DM1", None),
    "soravtansine": ("DM4", "disulfide"), "ravtansine": ("DM4", "disulfide"), "tesirine": ("PBD", "valine-alanine"),
    "talirine": ("PBD", "valine-alanine"), "ozogamicin": ("calicheamicin", "hydrazone"), "mafodotin": ("MMAF", None),
    "duocarmazine": ("duocarmycin", "valine-citrulline"),
}
_KNOWN_RE = re.compile(r"\b(" + "|".join(sorted(KNOWN_DRUGS, key=len, reverse=True)) + r")\b", re.IGNORECASE)
_ADC_INN_RE = re.compile(r"\b(" + "|".join(_ADC_INN_SUFFIX) + r")\b", re.IGNORECASE)


def find_known_drugs(text: str | None) -> list[dict]:
    """Known INN/brand names: [{"name", "targets", "modality", "position"}], in order of mention."""
    if not text:
        return []
    out, seen = [], set()
    for m in _KNOWN_RE.finditer(text):
        name = m.group(1).lower()
        if name in seen:
            continue
        seen.add(name)
        targets, modality = KNOWN_DRUGS[name]
        out.append({"name": name, "targets": list(targets), "modality": modality, "position": m.start()})
    return out


def adc_inn_parts(text: str | None) -> tuple[str | None, str | None]:
    """(payload, linker) implied by the first ADC INN suffix in the text ("... deruxtecan")."""
    if not text:
        return None, None
    m = _ADC_INN_RE.search(text)
    return _ADC_INN_SUFFIX[m.group(1).lower()] if m else (None, None)


# ----------------------------------------------------------------------------- modality
_MODALITY_WEIGHTS = {
    # generic phrases carry little weight so that specific ones win
    "antibody": 0.3, "anti-": 0.2, "inhibitor": 0.4, "oligonucleotide": 0.6, "pharmaceutically acceptable salt": 0.6,
    "mrna": 0.5, " adc": 1.0,
}
_PRECEDENCE = list(MODALITY_PHRASES)  # dict order = precedence for ties


def modality_scores(text: str | None) -> dict[str, float]:
    """Per-modality evidence scores for one piece of text (no decision)."""
    if not text:
        return {}
    t = " " + text.lower() + " "
    scores: dict[str, float] = {}
    for mod, phrases in MODALITY_PHRASES.items():
        s = 0.0
        for ph in phrases:
            n = t.count(ph)
            if n:
                s += _MODALITY_WEIGHTS.get(ph, 1.0) * min(n, 3)
        if s:
            scores[mod] = s
    for ph, (mod, w) in _EXTRA_MODALITY_PHRASES.items():
        n = t.count(ph)
        if n:
            scores[mod] = scores.get(mod, 0.0) + w * min(n, 3)
    for pat, mod, w in _INN_MODALITY:
        n = len(pat.findall(t))
        if n:
            scores[mod] = scores.get(mod, 0.0) + w * min(n, 2)
    # a T-cell receptor phrase inside CAR text ("CAR ... T cell receptor zeta") is not a TCR therapy
    if scores.get("car_t", 0) >= 1.0 and "cell_therapy" in scores:
        scores["cell_therapy"] = min(scores["cell_therapy"], 0.5)
    return scores


def decide_modality(scores: dict[str, float]) -> str | None:
    """Best modality from evidence scores. Specific modalities dominate generic antibody evidence."""
    scores = {k: v for k, v in scores.items() if v > 0}
    if not scores:
        return None
    best = max(scores, key=lambda m: (scores[m], -_PRECEDENCE.index(m)))
    if best == "mab":
        for specific in ("adc", "bispecific", "car_t", "radioligand", "cell_therapy"):
            if scores.get(specific, 0) >= 1.0:
                best = specific
                break
    if best == "small_molecule" and scores.get("mab", 0) >= 1.0 and scores["small_molecule"] < 1.5:
        best = "mab"  # "PD-1 inhibitor" antibodies
    return best


def find_modality(text: str | None) -> tuple[str | None, dict[str, float]]:
    scores = modality_scores(text)
    return decide_modality(scores), scores


# ----------------------------------------------------------------------------- drug codes
_CODE_RE = re.compile(r"(?<![A-Za-z0-9-])([A-Z]{2,5})(?:-| )?(\d{3,8})([A-Za-z]?)(?![A-Za-z0-9])")
# radiolabelled codes such as "177Lu-PSMA-617" (the isotope prefix defeats the plain pattern)
_RADIO_CODE_RE = re.compile(r"(?<![A-Za-z0-9])\d{2,3}(?:Lu|Ac|Ga|Y|In|Pb|Cu|Tc|I|Th|At)-([A-Z]{2,5})-(\d{3,4})(?![A-Za-z0-9])")
_CODE_EXCLUDE_PREFIX = {
    "SEQ", "CD", "IL", "HLA", "NCT", "HEK", "PEG", "CDK", "BCL", "EC", "IC", "ED", "LD", "PD", "ISO", "EP", "US",
    "WO", "JP", "CN", "KR", "DIN", "ASTM", "USP", "GMP", "IGG", "TNF", "CDR", "SPDB", "NO", "ID", "PCT", "GB", "DE",
    "FR", "CA", "AU", "CFR", "UV", "PH", "RPM", "CHO", "DNA", "RNA", "EU", "FDA", "EMA", "NDA", "BLA", "IND",
    "MAGE", "HER", "MUC", "FGFR", "VEGFR", "SSTR", "CLDN", "ERBB", "KDR", "CTLA", "LAG", "TIM", "PDL", "ATCC",
    "DSM", "NRRL", "CCR", "CXCR", "TLR", "HPV", "EBV", "CMV", "HIV", "SNAP", "OD", "AUC", "MTD", "RP", "DLT",
    "ORR", "PFS", "OS", "FY", "Q", "SEC", "CIK", "NASDAQ", "NYSE", "DOI", "PMID", "CPC", "IPC", "MSLN", "ROR",
    "GPRC", "DLL", "TROP", "CEACAM", "FOLR", "CDH", "SLC", "TNFRSF", "HAVCR", "NECTIN", "PIK", "EZH", "IDH",
    "AML", "CLL", "MM", "NSCLC", "SCLC", "HCC", "RCC", "CRC",
    # deposit / registry / catalogue numbers
    "PTA", "NCIMB", "KCTC", "KCCM", "CGMCC", "CNCM", "FERM", "BP", "CAS", "RRID", "NITE", "IFO", "JCM",
    # common cancer cell lines (HCT116, BT474, SW480, RPMI8226, ...)
    "HCT", "BT", "SW", "MDA", "NCI", "SK", "SKBR", "OVCAR", "RPMI", "KMS", "MOLM", "PANC", "CAPAN", "HPAF",
    "LOVO", "COLO", "DLD", "LS", "MCF", "JIMT", "KPL", "MKN", "OE", "NUGC", "SNU", "HT", "HL", "THP",
    # regulatory / units / misc
    "ICD", "CTCAE", "RECIST", "ECOG", "WHO", "GLP", "IU", "KDA", "KD", "MG", "ML", "NM", "UM",
}
# gene-family / standards prefixes that real development codes rarely use: excluded, except in the
# hyphenated "ABC-123" code form with a number outside the gene family's range ("TLR-240", "ISO-658")
_SOFT_EXCLUDE = {"TLR": 15, "IL": 40, "CD": 400, "CCR": 12, "CXCR": 8, "ISO": 0, "RNA": 0, "DNA": 0, "LAG": 3,
                 "TIM": 4, "ROR": 2, "DLL": 4, "PD": 2}
_CONFERENCES = {"ASCO", "ESMO", "ASH", "AACR", "SABCS", "EHA", "WCLC", "SITC", "ISPOR", "JPM", "ESMOGI"}
_GENE_SYMBOLS = set(TARGETS)


def normalize_code(code: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", code.upper())


def find_drug_codes(text: str | None) -> list[str]:
    if not text:
        return []
    out: list[tuple[int, str]] = []
    target_spans = [(pos, pos + len(surf)) for _, surf, pos in target_mentions(text)]
    for m in _CODE_RE.finditer(text):
        prefix, num, suf = m.group(1), m.group(2), m.group(3)
        if prefix in _CODE_EXCLUDE_PREFIX:
            hyphenated = text[m.start() + len(prefix):m.start() + len(prefix) + 1] == "-"
            if not (prefix in _SOFT_EXCLUDE and hyphenated and int(num) > _SOFT_EXCLUDE[prefix]):
                continue
        if any(s <= m.start() < e for s, e in target_spans):
            continue  # antigen aliases such as "GA733-1"
        surface = m.group(0).strip()
        if suf and suf.islower():
            surface = surface[:-1]  # "DS-8201a" -> "DS-8201" (salt/form letter in patent literature)
        if normalize_code(surface) in _GENE_SYMBOLS:
            continue
        if len(num) == 4 and num.startswith(("19", "20")) and (" " in surface or prefix in _CONFERENCES):
            continue  # "FY 2019", "ASCO 2021", "ESMO2020"
        out.append((m.start(), surface.upper()))
    for m in _RADIO_CODE_RE.finditer(text):
        out.append((m.start(1), f"{m.group(1)}-{m.group(2)}"))
    seen, uniq = set(), []
    for _, c in sorted(out):
        k = normalize_code(c)
        if k not in seen:
            seen.add(k)
            uniq.append(c)
    return uniq


# ----------------------------------------------------------------------------- indications / ADC parts
def _phrase_regex(d: dict[str, list[str]], case_sensitive_short: bool = True) -> list[tuple[re.Pattern, str]]:
    pats = []
    for key, phrases in d.items():
        for ph in sorted(phrases, key=len, reverse=True):
            flags = 0 if (case_sensitive_short and len(ph) <= 4 and ph.upper() == ph) else re.IGNORECASE
            pats.append((re.compile(_NOT_ALNUM_BEFORE + re.escape(ph) + _NOT_ALNUM_AFTER, flags), key))
    return pats


# extra real-world phrasings (extend vocab.INDICATIONS without editing it)
_EXTRA_INDICATIONS: dict[str, list[str]] = {
    "head and neck cancer": ["head-and-neck"],
    "urothelial cancer": ["bladder carcinoma"],
    "gastric cancer": ["gastric adenocarcinoma", "gastric carcinoma"],
    "hepatocellular carcinoma": ["hepatoma"],
}
_PLURAL = r"(?:s|es)?"
_NOT_GENE_CONTEXT = r"(?!\s+(?:kinase|receptor|gene|protein|virus))"  # "anaplastic lymphoma kinase"


@lru_cache(maxsize=1)
def _indication_pats():
    # abbreviations like "aml"/"nsclc" are stored lower-case in vocab; match them only when written
    # upper-case in text. Phrases tolerate a plural ("solid tumours") and refuse gene-name contexts.
    pats = []
    merged = {k: list(v) + _EXTRA_INDICATIONS.get(k, []) for k, v in INDICATIONS.items()}
    for key, phrases in merged.items():
        for ph in sorted(phrases, key=len, reverse=True):
            if len(ph) <= 5 and ph.isalpha():
                rx = _NOT_ALNUM_BEFORE + re.escape(ph.upper()) + _NOT_ALNUM_AFTER
                pats.append((re.compile(rx), key))
            else:
                rx = _NOT_ALNUM_BEFORE + re.escape(ph) + (_PLURAL if ph[-1].isalpha() else "") + _NOT_ALNUM_AFTER
                pats.append((re.compile(rx + _NOT_GENE_CONTEXT, re.IGNORECASE), key))
    return sorted(pats, key=lambda pk: -len(pk[0].pattern))


def find_indications(text: str | None) -> list[str]:
    if not text:
        return []
    hits: list[tuple[int, str]] = []
    covered: list[tuple[int, int]] = []
    for pat, key in _indication_pats():
        for m in pat.finditer(text):
            if any(s <= m.start() < e or s < m.end() <= e for s, e in covered):
                continue
            covered.append((m.start(), m.end()))
            hits.append((m.start(), key))
    keys = list(dict.fromkeys(k for _, k in sorted(hits)))
    specific = [k for k in keys if k not in ("solid tumors", "lymphoma")]
    if "lymphoma" in keys and "diffuse large B-cell lymphoma" not in keys:
        specific.append("lymphoma")
    return specific or (["solid tumors"] if keys else [])


_EXTRA_PAYLOADS = {"MMAE": ["vcMMAE", "monomethyl auristatin-E"], "PBD": ["SG3199", "talirine"],
                   "duocarmycin": ["seco-DUBA"], "DXd": ["Dxd"], "DM4": ["sulfo-SPDB-DM4"]}
_EXTRA_LINKERS = {"valine-citrulline": ["mc-vc-PABC", "vc-PAB", "valine citrulline", "Val-Cit-PABC"],
                  "disulfide": ["sulfo-SPDB", "disulfide-linked"], "SMCC (non-cleavable)": ["MCC"],
                  "hydrazone": ["AcBut"]}


@lru_cache(maxsize=1)
def _payload_pats():
    return _phrase_regex({k: v + _EXTRA_PAYLOADS.get(k, []) for k, v in ADC_PAYLOADS.items()})


@lru_cache(maxsize=1)
def _linker_pats():
    return _phrase_regex({k: v + _EXTRA_LINKERS.get(k, []) for k, v in ADC_LINKERS.items()})


def _first_key(text: str | None, pats) -> str | None:
    if not text:
        return None
    best = None
    for pat, key in pats:
        m = pat.search(text)
        if m and (best is None or m.start() < best[0] or (m.start() == best[0] and m.end() > best[1])):
            best = (m.start(), m.end(), key)
    return best[2] if best else None


def find_payload(text: str | None) -> str | None:
    return _first_key(text, _payload_pats())


def find_linker(text: str | None) -> str | None:
    return _first_key(text, _linker_pats())


# ----------------------------------------------------------------------------- claim type
_CT_ORDER = ["process", "formulation", "combination", "method_of_use", "composition_of_matter"]


def claim_type_detail(independent_claims: list[str] | None, title: str | None = None) -> tuple[str, str]:
    """(claim_type, evidence) where evidence is 'claim', 'claim_prefix', 'title' or 'default'."""
    claims = [c for c in (independent_claims if independent_claims is not None else []) if c]
    first = (claims[0] if claims else "").lower()
    head = first[:160]
    for ct in _CT_ORDER:
        hits = [ph for ph in CLAIM_TYPE_PHRASES[ct] if ph in head]
        if ct == "combination" and hits == ["kit comprising"] and "instructions" in first and "second" not in head:
            continue  # "a kit comprising the antibody and instructions for use" is not a combination
        if hits:
            if ct == "method_of_use" and any(ph in head for ph in CLAIM_TYPE_PHRASES["combination"]):
                return "combination", "claim"
            return ct, "claim"
    if head.startswith(("a method", "method")):
        return "method_of_use", "claim_prefix"
    t = (title or "").lower()
    for ct in _CT_ORDER:
        if any(ph in t for ph in CLAIM_TYPE_PHRASES[ct]):
            return ct, "title"
    return "composition_of_matter", "default"


def claim_type(independent_claims: list[str] | None, title: str | None = None) -> str:
    """Claim type from the first independent claim (the broadest), title as tie-breaker."""
    return claim_type_detail(independent_claims, title)[0]
