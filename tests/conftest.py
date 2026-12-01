"""Shared offline fixtures (unit + integration)."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import chromadb
import numpy as np
import pytest

from legal_rag.llm.providers import MockProvider, set_provider
from legal_rag.settings import Settings
from tests.unit.fakes import DOCS, ScriptedProvider, fake_embed, make_settings


@pytest.fixture()
def config() -> Settings:
    return make_settings()


@pytest.fixture()
def collection() -> Iterator[Any]:
    client = chromadb.EphemeralClient()
    name = f"t_{np.random.randint(1e9)}"
    col = client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})
    ids, texts, metas = [], [], []
    for src, chunks in DOCS.items():
        for i, text in enumerate(chunks):
            ids.append(f"{src}::{i}")
            texts.append(text)
            metas.append({"source": src, "chunk_index": i})
    col.add(ids=ids, documents=texts, metadatas=metas, embeddings=fake_embed(texts).tolist())
    yield col
    client.delete_collection(name)


@pytest.fixture(autouse=True)
def _reset_provider() -> Iterator[None]:
    set_provider(MockProvider())
    yield
    set_provider(None)


@pytest.fixture()
def scripted() -> Callable[..., ScriptedProvider]:
    def make(**kw: Any) -> ScriptedProvider:
        p = ScriptedProvider(**kw)
        set_provider(p)  # type: ignore[arg-type]
        return p

    return make
