"""Extraction evaluation.

* ``evaluate_synthetic(pred, truth)``: per-field metrics against the synthetic ground truth
  (truth is read only here, never by the extractors).
* ``write_spotcheck`` / ``score_spotcheck``: real-data hand-annotation workflow. A stratified
  random sample is written to ``data/{dataset}/annotation/extraction_spotcheck.csv`` with the
  predicted fields and empty ``gold_*`` columns; an annotator fills the gold columns, sets
  ``annotated=1`` and the next ``run extract`` scores the filled rows.

List fields in the CSV are ``|``-separated. An empty gold cell on an annotated row means
"none" (e.g. no drug code). Free-text gold values are normalised the same way as predictions
(targets via ``vocab.normalize_target``, indications/payload/linker via the textmatch vocab).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from oncopatent import textmatch as tm
from oncopatent.vocab import ADC_LINKERS, ADC_PAYLOADS, INDICATIONS, MODALITIES, normalize_target

log = logging.getLogger(__name__)

LIST_FIELDS = ["targets", "indications", "drug_codes"]
SCALAR_FIELDS = ["modality", "claim_type", "payload", "linker"]


def _as_set(v, key=None) -> set:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return set()
    items = list(v) if not isinstance(v, str) else [x for x in v.split("|")]
    out = set()
    for x in items:
        x = str(x).strip()
        if x:
            out.add(key(x) if key else x)
    return out


def _none_if_blank(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    s = str(v).strip()
    return s if s and s.lower() not in ("none", "null", "nan", "-") else None


def set_metrics(pred: list[set], gold: list[set]) -> dict:
    tp = sum(len(p & g) for p, g in zip(pred, gold))
    fp = sum(len(p - g) for p, g in zip(pred, gold))
    fn = sum(len(g - p) for p, g in zip(pred, gold))
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    exact = float(np.mean([p == g for p, g in zip(pred, gold)])) if pred else float("nan")
    return {"precision": prec, "recall": rec, "f1": f1, "exact_set": exact, "n": len(pred), "tp": tp, "fp": fp, "fn": fn}


def confusion(pred: list[str], gold: list[str], labels: list[str]) -> dict:
    m = {g: {p: 0 for p in labels} for g in labels}
    for p, g in zip(pred, gold):
        if g in m and p in m[g]:
            m[g][p] += 1
    return {"labels": labels, "rows_true_cols_pred": m}


def _mentioned(text: str, key: str | None, table: dict[str, list[str]]) -> bool:
    if not key:
        return False
    low = text.lower()
    return any(a.lower() in low for a in [key, *table.get(key, [])])


def evaluate_synthetic(pred: pd.DataFrame, truth: pd.DataFrame, families: pd.DataFrame | None = None) -> dict:
    """pred: extraction-contract frame; truth: truth_families. Oncology families only."""
    j = pred.merge(truth, on="family_id", how="inner")
    if "is_oncology" in j:
        n_decoy = int((~j.is_oncology.astype(bool)).sum())
        j = j[j.is_oncology.astype(bool)]
    else:
        n_decoy = 0
    out: dict = {"n": len(j), "n_non_oncology_excluded": n_decoy}
    if not len(j):
        return out
    out["modality_accuracy"] = float((j.modality == j.true_modality).mean())
    out["claim_type_accuracy"] = float((j.claim_type == j.true_claim_type).mean())
    adc = j[j.true_modality == "adc"]
    out["n_adc"] = len(adc)
    if len(adc):
        out["payload_accuracy_adc"] = float((adc.payload.fillna("∅") == adc.true_payload.fillna("∅")).mean())
        out["linker_accuracy_adc"] = float((adc.linker.fillna("∅") == adc.true_linker.fillna("∅")).mean())
        if families is not None:
            # ceiling-adjusted: only ADCs whose input text names the payload/linker at all
            f = families.set_index("family_id")
            txt = adc.family_id.map(lambda fid: " ".join([str(f.at[fid, "title"] or ""), str(f.at[fid, "abstract"] or ""),
                                                          *[str(c) for c in (f.at[fid, "independent_claims"] if f.at[fid, "independent_claims"] is not None else [])]]))
            pm = np.array([_mentioned(t, k, ADC_PAYLOADS) for t, k in zip(txt, adc.true_payload)])
            lm = np.array([_mentioned(t, k, ADC_LINKERS) for t, k in zip(txt, adc.true_linker)])
            out["payload_mentioned_frac_adc"] = float(pm.mean())
            if pm.any():
                out["payload_accuracy_adc_when_mentioned"] = float((adc.payload[pm] == adc.true_payload[pm]).mean())
            if lm.any():
                out["linker_accuracy_adc_when_mentioned"] = float((adc.linker[lm] == adc.true_linker[lm]).mean())
    tp = [_as_set(v) for v in j.targets]
    tt = [_as_set(v) for v in j.true_targets]
    out["targets"] = set_metrics(tp, tt)
    hits = [bool(p & g) for p, g in zip(tp, tt) if g]
    out["targets"]["any_target_hit"] = float(np.mean(hits)) if hits else None
    out["indications"] = set_metrics([_as_set(v) for v in j.indications], [_as_set(v) for v in j.true_indications])
    out["drug_codes"] = set_metrics([_as_set(v, tm.normalize_code) for v in j.drug_codes],
                                    [_as_set(v, tm.normalize_code) for v in j.true_drug_codes])
    has_code = j.true_drug_codes.map(len) > 0
    out["drug_codes"]["families_with_true_code"] = int(has_code.sum())
    out["modality_confusion"] = confusion(j.modality.tolist(), j.true_modality.tolist(), MODALITIES)
    return out


def headline(m: dict) -> dict:
    """Flat dict of the headline numbers (for tables)."""
    if not m or not m.get("n"):
        return {}
    return {
        "n": m["n"],
        "modality_acc": m.get("modality_accuracy"),
        "claim_type_acc": m.get("claim_type_accuracy"),
        "payload_acc_adc": m.get("payload_accuracy_adc"),
        "payload_acc_adc_mentioned": m.get("payload_accuracy_adc_when_mentioned"),
        "linker_acc_adc": m.get("linker_accuracy_adc"),
        "targets_p": m["targets"]["precision"], "targets_r": m["targets"]["recall"], "targets_f1": m["targets"]["f1"],
        "targets_exact": m["targets"]["exact_set"], "any_target": m["targets"]["any_target_hit"],
        "indications_p": m["indications"]["precision"], "indications_r": m["indications"]["recall"],
        "indications_f1": m["indications"]["f1"], "indications_exact": m["indications"]["exact_set"],
        "codes_p": m["drug_codes"]["precision"], "codes_r": m["drug_codes"]["recall"], "codes_f1": m["drug_codes"]["f1"],
    }


def confidence_calibration(pred: pd.DataFrame, truth: pd.DataFrame, conf: pd.Series, bins=(0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01)) -> list[dict]:
    """Accuracy (modality correct AND exact target set) by rules-confidence bucket."""
    j = pred.assign(confidence=conf.values).merge(truth, on="family_id")
    j = j[j.is_oncology.astype(bool)] if "is_oncology" in j else j
    ok = (j.modality == j.true_modality) & np.array([_as_set(a) == _as_set(b) for a, b in zip(j.targets, j.true_targets)])
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (j.confidence >= lo) & (j.confidence < hi)
        if sel.any():
            rows.append({"conf_bin": f"[{lo:.1f},{min(hi, 1.0):.1f})", "n": int(sel.sum()), "frac": float(sel.mean()),
                         "core_fields_correct": float(ok[sel].mean())})
    return rows


# ----------------------------------------------------------------------------- real-data spot-check
def _join(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    if isinstance(v, str):
        return v
    return "|".join(str(x) for x in list(v))


def write_spotcheck(path: Path, families: pd.DataFrame, extractions: pd.DataFrame, n: int, seed: int) -> tuple[Path, bool]:
    """Write the annotation sample unless it exists (never overwrite annotations). Returns (path, created)."""
    if path.exists():
        return path, False
    ex = extractions.set_index("family_id")
    fam = families[families.family_id.isin(ex.index)]
    # stratify by predicted modality so rare modalities are represented
    rng = np.random.default_rng(seed)
    mods = ex.loc[fam.family_id, "modality"].to_numpy()
    take: list[str] = []
    ids = fam.family_id.to_numpy()
    per = max(1, n // max(len(set(mods)), 1))
    for m in sorted(set(mods)):
        pool = ids[mods == m]
        k = min(len(pool), max(2, int(round(n * len(pool) / len(ids)))), per * 2)
        take += list(rng.choice(pool, size=k, replace=False))
    rest = np.setdiff1d(ids, take)
    if len(take) < n and len(rest):
        take += list(rng.choice(rest, size=min(n - len(take), len(rest)), replace=False))
    take = take[:n]
    f = fam.set_index("family_id")
    rows = []
    for fid in take:
        e, r = ex.loc[fid], f.loc[fid]
        ic = r.independent_claims if r.independent_claims is not None else []
        rows.append({
            "family_id": fid, "rep_publication_number": r.get("rep_publication_number", ""), "title": r.title,
            "abstract": r.abstract, "independent_claims": "\n---\n".join(str(c) for c in ic),
            "extractor": e.extractor,
            **{f"pred_{c}": _join(e[c]) for c in LIST_FIELDS + SCALAR_FIELDS},
            "annotated": "",
            **{f"gold_{c}": "" for c in LIST_FIELDS + SCALAR_FIELDS},
            "notes": "",
        })
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")
    return path, True


def _norm_target(x: str) -> str:
    return normalize_target(x) or x.upper()


def _norm_indication(x: str) -> str:
    if x in INDICATIONS:
        return x
    found = tm.find_indications(x)
    return found[0] if found else x.lower()


def _norm_part(x, finder, table) -> str | None:
    x = _none_if_blank(x)
    if x is None:
        return None
    return x if x in table else (finder(x) or x)


def score_spotcheck(path: Path) -> dict:
    """Score the rows marked annotated=1/y/true. Returns {} if nothing annotated yet."""
    if not Path(path).exists():
        return {}
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    done = df[df.get("annotated", "").astype(str).str.strip().str.lower().isin(["1", "y", "yes", "true", "x"])]
    out: dict = {"file": str(path), "n_rows": len(df), "n_annotated": len(done)}
    if not len(done):
        out["note"] = "fill the gold_* columns, set annotated=1 and rerun `python -m oncopatent run extract`"
        return out
    out["modality_accuracy"] = float((done.pred_modality.str.strip() == done.gold_modality.str.strip()).mean())
    out["claim_type_accuracy"] = float((done.pred_claim_type.str.strip() == done.gold_claim_type.str.strip()).mean())
    adc = done[done.gold_modality.str.strip() == "adc"]
    if len(adc):
        for c, finder, table in (("payload", tm.find_payload, ADC_PAYLOADS), ("linker", tm.find_linker, ADC_LINKERS)):
            p = [_norm_part(v, finder, table) for v in adc[f"pred_{c}"]]
            g = [_norm_part(v, finder, table) for v in adc[f"gold_{c}"]]
            out[f"{c}_accuracy_adc"] = float(np.mean([a == b for a, b in zip(p, g)]))
        out["n_adc"] = len(adc)
    norms = {"targets": _norm_target, "indications": _norm_indication, "drug_codes": tm.normalize_code}
    for c in LIST_FIELDS:
        out[c] = set_metrics([_as_set(v, norms[c]) for v in done[f"pred_{c}"]],
                             [_as_set(v, norms[c]) for v in done[f"gold_{c}"]])
    # 95% Wilson interval for the modality accuracy, so n=100 is reported honestly
    k, n = out["modality_accuracy"] * len(done), len(done)
    z = 1.96
    centre = (k + z * z / 2) / (n + z * z)
    half = z * np.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    out["modality_accuracy_95ci"] = [float(centre - half), float(centre + half)]
    return out
