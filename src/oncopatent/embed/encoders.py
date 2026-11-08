"""Text encoders: TF-IDF sanity baseline and sentence-transformer models."""

from __future__ import annotations

import logging
import os

import numpy as np

log = logging.getLogger(__name__)


def quiet_hf() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()
    except ImportError:  # pragma: no cover
        pass


def setup_torch(device: str = "auto", cpu_threads: int | None = 8) -> str:
    """Resolve the device and cap CPU threads (other jobs share the box)."""
    import torch

    if cpu_threads:
        torch.set_num_threads(int(cpu_threads))
    if device in (None, "auto"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return device


def l2_normalise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(n, 1e-12)).astype(np.float32)


def tfidf_vectors(texts: list[str]):
    """Sparse L2-normalised TF-IDF rows (fit on the whole corpus - unsupervised, no labels)."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_df=0.5, stop_words="english")
    return vec.fit_transform(texts)


def load_sentence_model(name: str, device: str, max_seq_length: int | None = None):
    quiet_hf()
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(name, device=device)
    if max_seq_length:
        model.max_seq_length = int(max_seq_length)
    return model


def encode(model, texts: list[str], batch_size: int = 64) -> np.ndarray:
    """float32, L2-normalised."""
    import torch

    model.eval()
    with torch.inference_mode():
        v = model.encode(texts, batch_size=batch_size, convert_to_numpy=True, normalize_embeddings=True,
                         show_progress_bar=False)
    return l2_normalise(v)
