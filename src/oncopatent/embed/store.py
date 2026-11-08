"""Read/write the embedding contract (`paths.embedding_*`), plus tag resolution for downstream stages.

Tags
- `base`                 zero-shot vectors of the selected base model (no citation signal at all)
- `finetuned`            fine-tuned on all non-held-out citations (map / neighbours / search)
- `finetuned_pre{YEAR}`  fine-tuned only on citations dated before 1 Jan YEAR; leakage-safe for any
                         temporal task whose prediction cutoff is >= YEAR (GNN backtest, dev model)
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import numpy as np
import pandas as pd

from oncopatent.io import read_json, write_json


def save_embeddings(paths, tag: str, ids: list[str], vectors: np.ndarray, meta: dict) -> Path:
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or len(ids) != vectors.shape[0]:
        raise ValueError(f"ids ({len(ids)}) and vectors {vectors.shape} disagree")
    d = paths.embedding_dir(tag)
    d.mkdir(parents=True, exist_ok=True)
    np.save(paths.embedding_vectors(tag), vectors)
    pd.DataFrame({"family_id": pd.Series(ids, dtype=str)}).to_parquet(paths.embedding_ids(tag), index=False)
    meta = {"tag": tag, "dim": int(vectors.shape[1]), "n": int(vectors.shape[0]),
            "created": dt.datetime.now().isoformat(timespec="seconds"), **meta}
    write_json(meta, d / "meta.json")
    return d


def load_embeddings(paths, tag: str) -> tuple[list[str], np.ndarray, dict]:
    ids = pd.read_parquet(paths.embedding_ids(tag))["family_id"].astype(str).tolist()
    vecs = np.load(paths.embedding_vectors(tag)).astype(np.float32)
    meta_p = paths.embedding_dir(tag) / "meta.json"
    meta = read_json(meta_p) if meta_p.exists() else {}
    return ids, vecs, meta


def available_tags(paths) -> list[str]:
    root = paths.embedding_dir("x").parent
    if not root.exists():
        return []
    return sorted(p.name for p in root.iterdir() if (p / "vectors.npy").exists() and (p / "ids.parquet").exists())


def resolve_tag(cfg, tag: str | None = None) -> str:
    """Tag requested (default `embeddings.use_for_downstream`), falling back to `base`."""
    tag = tag or cfg.get("embeddings.use_for_downstream", "finetuned")
    tags = available_tags(cfg.paths)
    if tag in tags:
        return tag
    if "base" in tags:
        return "base"
    raise FileNotFoundError("no embeddings found - run `python -m oncopatent run embed` first")


def leakage_safe_tag(cfg, cutoff_year: int) -> str:
    """Best tag carrying no citation signal from on/after 1 Jan `cutoff_year`:
    the `finetuned_pre{Y}` with the largest Y <= cutoff_year, else `base`."""
    best = None
    for t in available_tags(cfg.paths):
        m = re.fullmatch(r"finetuned_pre(\d{4})", t)
        if m and int(m.group(1)) <= cutoff_year and (best is None or int(m.group(1)) > best):
            best = int(m.group(1))
    if best is not None:
        return f"finetuned_pre{best}"
    if "base" in available_tags(cfg.paths):
        return "base"
    raise FileNotFoundError("no embeddings found - run `python -m oncopatent run embed` first")


def aligned(ids: list[str], vectors: np.ndarray, family_ids) -> np.ndarray:
    """Reorder vectors to `family_ids` (zeros for missing ids)."""
    pos = {f: i for i, f in enumerate(ids)}
    out = np.zeros((len(family_ids), vectors.shape[1]), dtype=np.float32)
    for j, f in enumerate(family_ids):
        i = pos.get(f)
        if i is not None:
            out[j] = vectors[i]
    return out
