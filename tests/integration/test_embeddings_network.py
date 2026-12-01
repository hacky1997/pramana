"""Real embedding models (downloaded from Hugging Face). Run with: pytest -m network"""

import numpy as np
import pytest

from legal_rag.retrieval.embeddings import QUERY_PREFIXES, load_embedder


@pytest.mark.network
@pytest.mark.parametrize("model", ["BAAI/bge-small-en-v1.5", "nlpaueb/legal-bert-base-uncased"])
def test_real_embedder_unit_vectors_and_ranking(model):
    emb = load_embedder(model, "cpu")
    docs = emb.embed_documents(["Either party may terminate the contract with 30 days notice.", "Bananas are yellow."])
    assert docs.shape == (2, emb.dim)
    assert np.allclose(np.linalg.norm(docs, axis=1), 1.0, atol=1e-4)
    q = emb.embed_query("How can the contract be terminated?")
    if model in QUERY_PREFIXES:  # retrieval-trained models must rank the relevant doc first
        assert float(docs[0] @ q) > float(docs[1] @ q)
