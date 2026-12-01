"""Real embedding model (downloads from Hugging Face). Run with: pytest -m network"""

import pytest

from legal_rag.retrieval.embeddings import embed_texts, load_embedding_model
from legal_rag.settings import Settings


@pytest.mark.network
def test_real_embedder_shape_and_norm():
    s = Settings(_env_file=None, device="cpu")
    model, tok = load_embedding_model(s.embedding_model, "cpu")
    vecs = embed_texts(["The contract is terminated.", "Force majeure applies."], model, tok, "cpu")
    assert vecs.shape[0] == 2
    assert abs(float((vecs[0] ** 2).sum()) - 1.0) < 1e-4
