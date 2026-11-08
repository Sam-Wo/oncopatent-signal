"""Landscape inputs, each with a documented fallback so the stage runs on partial upstreams.

- embeddings: ``embeddings.use_for_downstream`` tag -> ``base`` -> TF-IDF + TruncatedSVD on title/abstract
- topics (targets / modality per family): ``extractions.parquet`` -> ``oncopatent.textmatch`` on title/abstract
- GNN forecast: ``gnn_forecast.parquet`` if present, else None
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from oncopatent import textmatch

log = logging.getLogger(__name__)


@dataclass
class Embeddings:
    family_ids: list[str]
    vectors: np.ndarray  # float32 [n, d], L2-normalised, row order = family_ids
    source: str  # "finetuned" | "base" | "tfidf_svd"
    notes: list[str] = field(default_factory=list)


def _l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def family_text(fams: pd.DataFrame) -> pd.Series:
    return (fams["title"].fillna("") + ". " + fams["abstract"].fillna("")).str.strip()


def tfidf_embeddings(texts: list[str], dim: int = 128, seed: int = 42) -> np.ndarray:
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(sublinear_tf=True, min_df=2, max_df=0.6, ngram_range=(1, 2), stop_words="english",
                          max_features=50000)
    X = vec.fit_transform(texts)
    k = int(max(2, min(dim, X.shape[1] - 1, X.shape[0] - 1)))
    Z = TruncatedSVD(n_components=k, random_state=seed).fit_transform(X)
    return _l2(Z)


def load_embeddings(cfg, fams: pd.DataFrame) -> Embeddings:
    """Embeddings aligned to ``fams.family_id`` (families missing from a stored matrix -> fallback)."""
    paths = cfg.paths
    want = str(cfg.get("embeddings.use_for_downstream", "finetuned") or "finetuned")
    notes: list[str] = []
    ids = fams["family_id"].astype(str).tolist()
    for tag in dict.fromkeys([want, "base"]):
        vp, ip = paths.embedding_vectors(tag), paths.embedding_ids(tag)
        if not (vp.exists() and ip.exists()):
            notes.append(f"embeddings[{tag}] missing ({vp})")
            continue
        try:
            V = np.load(vp)
            eids = pd.read_parquet(ip)["family_id"].astype(str).tolist()
        except Exception as e:  # corrupt / half-written by a concurrent run
            notes.append(f"embeddings[{tag}] unreadable: {e}")
            continue
        if len(eids) != len(V):
            notes.append(f"embeddings[{tag}] ids/vectors length mismatch ({len(eids)} vs {len(V)})")
            continue
        pos = {f: i for i, f in enumerate(eids)}
        cover = sum(f in pos for f in ids) / max(len(ids), 1)
        if cover < 0.98:
            notes.append(f"embeddings[{tag}] cover only {cover:.1%} of families")
            continue
        idx = [pos.get(f) for f in ids]
        missing = [i for i, j in enumerate(idx) if j is None]
        M = np.zeros((len(ids), V.shape[1]), dtype=np.float32)
        ok = [i for i, j in enumerate(idx) if j is not None]
        M[ok] = V[[idx[i] for i in ok]]
        if missing:  # tiny gap: fill with the mean vector (logged)
            M[missing] = V.mean(axis=0)
            notes.append(f"embeddings[{tag}]: {len(missing)} families filled with the mean vector")
        if tag != want:
            notes.append(f"fell back from '{want}' to '{tag}'")
        log.info("landscape embeddings: %s (%s, dim=%d)", tag, vp, M.shape[1])
        return Embeddings(ids, _l2(M), tag, notes)
    dim = int(cfg.get("landscape.tfidf_dim", 128))
    log.warning("landscape embeddings: no stored embeddings usable (%s) -> TF-IDF+SVD fallback", "; ".join(notes))
    notes.append(f"TF-IDF + TruncatedSVD({dim}) fallback on title+abstract")
    return Embeddings(ids, tfidf_embeddings(family_text(fams).tolist(), dim, cfg.seed), "tfidf_svd", notes)


def _as_list(v) -> list:
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        return list(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, float) and np.isnan(v):
        return []
    return [v]


def textmatch_topics(fams: pd.DataFrame) -> pd.DataFrame:
    """Rule fallback: targets and modality from title + abstract via ``oncopatent.textmatch``."""
    rows = []
    for fid, title, abstract in fams[["family_id", "title", "abstract"]].itertuples(index=False):
        txt = f"{title or ''}. {abstract or ''}"
        mod, _ = textmatch.find_modality(txt)
        rows.append({"family_id": str(fid), "targets": textmatch.find_targets(txt), "modality": mod or "other",
                     "payload": textmatch.find_payload(txt)})
    return pd.DataFrame(rows)


def load_topics(cfg, fams: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """family_id, targets (list), modality, payload — and the source used."""
    p = cfg.paths.extractions
    if p.exists():
        try:
            ex = pd.read_parquet(p)
            ex["family_id"] = ex["family_id"].astype(str)
            if "valid" in ex.columns:
                ex = ex[ex["valid"].fillna(True).astype(bool)]
            cover = ex["family_id"].isin(set(fams["family_id"].astype(str))).sum() / max(len(fams), 1)
            if cover >= 0.9:
                ex = ex.drop_duplicates("family_id")
                out = pd.DataFrame({
                    "family_id": ex["family_id"],
                    "targets": ex["targets"].map(_as_list),
                    "modality": ex["modality"].fillna("other").astype(str),
                    "payload": ex["payload"] if "payload" in ex.columns else None,
                })
                # families absent from the extraction table get the rule fallback
                rest = fams[~fams["family_id"].astype(str).isin(set(out["family_id"]))]
                if len(rest):
                    out = pd.concat([out, textmatch_topics(rest)], ignore_index=True)
                extractor = ex["extractor"].mode().iat[0] if "extractor" in ex.columns and len(ex) else "unknown"
                return out, f"extractions.parquet ({extractor})"
            log.warning("extractions cover only %.1f%% of families -> textmatch fallback", 100 * cover)
        except Exception as e:  # concurrent writer, schema drift
            log.warning("extractions unreadable (%s) -> textmatch fallback", e)
    log.info("landscape topics: textmatch fallback on title/abstract")
    return textmatch_topics(fams), "textmatch (title/abstract fallback)"


def load_gnn_forecast(cfg) -> pd.DataFrame | None:
    p = cfg.paths.gnn_forecast
    if not p.exists():
        return None
    try:
        g = pd.read_parquet(p)
        g["family_id"] = g["family_id"].astype(str)
        return g[["family_id", "predicted_future_citations"]]
    except Exception as e:
        log.warning("gnn_forecast unreadable (%s); skipping", e)
        return None
