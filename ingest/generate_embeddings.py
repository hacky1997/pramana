"""
ingest/generate_embeddings.py - LegalBERT embedding module.

Loads nlpaueb/legal-bert-base-uncased and exposes functions to embed lists of
text chunks or individual queries via mean-pooling over token embeddings.
Does NOT persist anything - callers receive numpy arrays.

Inputs:  List[str] of text chunks, or a single query string.
Outputs: np.ndarray of shape [N, 768] (batch) or [768,] (single query).
"""

import logging
from typing import List, Tuple, Optional

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

logger = logging.getLogger(__name__)

# Module-level singletons - populated on first call to load_embedding_model()
_model_cache: dict = {}


def load_embedding_model(
    model_name: str,
    device: str,
) -> Tuple[AutoModel, AutoTokenizer]:
    """Load (or return cached) the embedding model and tokenizer.

    Args:
        model_name: HuggingFace model identifier, e.g. 'nlpaueb/legal-bert-base-uncased'.
        device:     Target device string: 'cuda', 'mps', or 'cpu'.

    Returns:
        Tuple of (model, tokenizer) ready for inference.
    """
    cache_key = (model_name, device)
    if cache_key in _model_cache:
        logger.debug("Returning cached embedding model: %s", model_name)
        return _model_cache[cache_key]

    logger.info("Loading embedding model '%s' onto device '%s'", model_name, device)
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)
        model.eval()
        model.to(device)
        _model_cache[cache_key] = (model, tokenizer)
        logger.info("Embedding model loaded. Parameters: %d M", sum(p.numel() for p in model.parameters()) // 1_000_000)
        return model, tokenizer
    except Exception as exc:
        raise RuntimeError(f"Failed to load embedding model '{model_name}': {exc}") from exc


def mean_pool(
    token_embeddings: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute mean-pooled sentence embeddings from token-level outputs.

    Expands the attention mask to match the embedding dimension, masks out
    padding tokens, sums, and divides by the actual (non-padding) token count.

    Args:
        token_embeddings: Shape [batch, seq_len, hidden_size].
        attention_mask:   Shape [batch, seq_len] - 1 for real tokens, 0 for padding.

    Returns:
        torch.Tensor of shape [batch, hidden_size].
    """
    mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * mask_expanded, dim=1)
    sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
    return sum_embeddings / sum_mask


def embed_texts(
    texts: List[str],
    model: AutoModel,
    tokenizer: AutoTokenizer,
    device: str,
    batch_size: int = 16,
) -> np.ndarray:
    """Embed a list of text strings using the provided model.

    Processes in batches, applies mean pooling, and L2-normalises each vector.

    Args:
        texts:      List of strings to embed.
        model:      Loaded AutoModel (already on device, in eval mode).
        tokenizer:  Corresponding AutoTokenizer.
        device:     Device string.
        batch_size: Number of texts per inference batch.

    Returns:
        np.ndarray of shape [len(texts), hidden_size] - unit-normalised vectors.
    """
    if not texts:
        raise ValueError("embed_texts received an empty list.")

    all_embeddings: List[np.ndarray] = []

    with torch.no_grad():
        # Progress bar only for real batch jobs; per-query calls would spam stderr/the log.
        for i in tqdm(range(0, len(texts), batch_size), desc="Embedding batches",
                      disable=len(texts) <= batch_size):
            batch = texts[i : i + batch_size]
            encoded = tokenizer(
                batch,
                max_length=512,
                truncation=True,
                padding=True,
                return_tensors="pt",
            )
            encoded = {k: v.to(device) for k, v in encoded.items()}
            outputs = model(**encoded)
            pooled = mean_pool(outputs.last_hidden_state, encoded["attention_mask"])
            # L2 normalise
            norms = pooled.norm(p=2, dim=1, keepdim=True).clamp(min=1e-9)
            normalised = (pooled / norms).cpu().numpy()
            all_embeddings.append(normalised)

    result = np.vstack(all_embeddings)
    logger.debug("Embedded %d texts → shape %s", len(texts), result.shape)
    return result


def embed_query(
    query: str,
    model: AutoModel,
    tokenizer: AutoTokenizer,
    device: str,
) -> np.ndarray:
    """Embed a single query string.

    Args:
        query:     Query text.
        model:     Loaded AutoModel.
        tokenizer: Corresponding AutoTokenizer.
        device:    Device string.

    Returns:
        np.ndarray of shape [hidden_size,] - unit-normalised vector.
    """
    if not query or not query.strip():
        raise ValueError("embed_query received an empty query string.")

    embeddings = embed_texts([query], model, tokenizer, device, batch_size=1)
    return embeddings[0]