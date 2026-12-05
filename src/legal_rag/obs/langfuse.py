"""
Observer: where traces of runs, graph nodes and LLM calls go.

``NullObserver`` (the default) does nothing. The Langfuse observer is added in the next
milestone.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from legal_rag.llm.meter import Call


class NullObserver:
    enabled = False

    @contextmanager
    def query(self, name: str, **attrs: Any) -> Iterator[None]:
        yield

    @contextmanager
    def node(self, name: str) -> Iterator[None]:
        yield

    def generation(self, call: Call, started: float, ended: float) -> None:
        return None

    def finish_query(self, final: dict[str, Any]) -> None:
        return None

    def flush(self) -> None:
        return None


_observer: NullObserver = NullObserver()


def observer() -> NullObserver:
    return _observer
