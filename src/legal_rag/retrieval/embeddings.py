"""
Text embedders.

* ``SentenceTransformerEmbedder`` - retrieval-trained models (default: BGE-small).
  Some models expect an instruction prefix on *queries only*; see QUERY_PREFIXES.
* ``MeanPoolEmbedder`` - legacy path for plain encoders such as LegalBERT
  (an MLM, not trained for retrieval). Kept so the two can be compared in evals.

All embedders return L2-normalised float32 vectors, so cosine == dot product.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from legal_rag.obs.logging import get_logger

logger = get_logger(__name__)

Vectors = npt.NDArray[np.float32]

# From each model's card. Documents are embedded without a prefix.
QUERY_PREFIXES: dict[str, str] = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: ",
}

# Plain encoders that need manual mean pooling (no sentence-transformers config).
MEAN_POOL_MODELS = {"nlpaueb/legal-bert-base-uncased"}


class Embedder(Protocol):
    model_name: str
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> Vectors: ...

    def embed_query(self, text: str) -> Vectors: ...


def _normalise(v: npt.NDArray[Any]) -> Vectors:
    v = np.asarray(v, dtype=np.float32)
    norms = np.linalg.norm(v, axis=-1, keepdims=True)
    out: Vectors = (v / np.clip(norms, 1e-9, None)).astype(np.float32)
    return out


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, device: str, batch_size: int = 32, revision: str | None = None) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name, device=device, revision=revision)
        get_dim = getattr(self._model, "get_embedding_dimension", None) or self._model.get_sentence_embedding_dimension
        self.dim = int(get_dim() or 0)
        self._batch = batch_size
        self._prefix = QUERY_PREFIXES.get(model_name, "")

    def _encode(self, texts: Sequence[str]) -> Vectors:
        out = self._model.encode(
            list(texts),
            batch_size=self._batch,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 64,
        )
        return _normalise(out)

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._encode(texts)

    def embed_query(self, text: str) -> Vectors:
        vec: Vectors = self._encode([self._prefix + text])[0]
        return vec


class MeanPoolEmbedder:
    def __init__(self, model_name: str, device: str, batch_size: int = 16, revision: str | None = None) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self._device = device
        self._tok: Any = AutoTokenizer.from_pretrained(model_name, revision=revision)
        model: Any = AutoModel.from_pretrained(model_name, revision=revision)
        self._model = model.to(device)
        self._model.eval()
        self.dim = int(self._model.config.hidden_size)
        self._batch = batch_size

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        import torch

        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        out: list[npt.NDArray[Any]] = []
        with torch.no_grad():
            for i in range(0, len(texts), self._batch):
                enc = self._tok(
                    list(texts[i : i + self._batch]), max_length=512, truncation=True, padding=True, return_tensors="pt"
                )
                enc = {k: v.to(self._device) for k, v in enc.items()}
                hidden = self._model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                out.append(pooled.cpu().numpy())
        return _normalise(np.vstack(out))

    def embed_query(self, text: str) -> Vectors:
        vec: Vectors = self.embed_documents([text])[0]
        return vec


_cache: dict[tuple[str, str, str | None], Embedder] = {}
_lock = threading.Lock()


def load_embedder(model_name: str, device: str, revision: str | None = None) -> Embedder:
    """Load (once per process) the embedder for ``model_name`` at ``revision`` (None = latest)."""
    key = (model_name, device, revision or None)
    with _lock:
        if key not in _cache:
            logger.info("Loading embedding model %s (revision %s) on %s", model_name, revision or "latest", device)
            cls = MeanPoolEmbedder if model_name in MEAN_POOL_MODELS else SentenceTransformerEmbedder
            _cache[key] = cls(model_name, device, revision=revision or None)
        return _cache[key]
