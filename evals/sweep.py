"""
Retrieval parameter sweep: chunk size × overlap × semantic/BM25 blend, scored on a dataset.
No LLM. Each (chunk_size, overlap) gets a throwaway index; the results file records every
grid point, so defaults are chosen from measurements, not guesses.

    uv run python -m evals.sweep --dataset evals/datasets/derived.jsonl --corpus data/corpus
    uv run python -m evals.sweep --dataset evals/datasets/external/iltur_lsi_test.jsonl \\
        --corpus data/external/iltur_lsi/corpus --name iltur-lsi

top_k is not swept separately: every metric is reported at k = 1, 3, 5, 10 from one ranking,
so the smallest k that reaches the recall you need can be read off the table.
"""

from __future__ import annotations

import argparse
import itertools
import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from evals.metrics import KS, Ranked
from evals.run import RESULTS_DIR, _git, _sha256, _summarise, run_retrieval
from evals.schema import load_dataset


class _CachedQueries:
    """Embedder wrapper: identical queries are embedded once across the whole grid."""

    def __init__(self, inner: Any) -> None:
        self._inner, self._cache = inner, {}
        self.model_name = inner.model_name

    def embed_query(self, text: str) -> np.ndarray:
        if text not in self._cache:
            self._cache[text] = self._inner.embed_query(text)
        return self._cache[text]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _ints(s: str) -> list[int]:
    return [int(x) for x in s.split(",")]


def _floats(s: str) -> list[float]:
    return [float(x) for x in s.split(",")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--name", default=None, help="label for the results file (default: dataset stem)")
    ap.add_argument("--chunk-sizes", type=_ints, default=_ints("128,256,512"))
    ap.add_argument("--overlaps", type=_ints, default=_ints("0,32"))
    ap.add_argument("--alphas", type=_floats, default=_floats("0.4,0.6,0.8,1.0"))
    ap.add_argument("--strategy", default=None, help="chunking strategy (default: settings)")
    args = ap.parse_args()

    from legal_rag.ingest.pipeline import run_ingest
    from legal_rag.retrieval.embeddings import load_embedder
    from legal_rag.retrieval.search import hybrid_retrieve
    from legal_rag.retrieval.store import open_collection
    from legal_rag.settings import get_settings

    base = get_settings()
    items = load_dataset(args.dataset)
    embedder = _CachedQueries(load_embedder(base.embedding_model, base.device))
    k = max(KS)
    grid: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="sweep-") as tmp:
        for size, overlap in itertools.product(args.chunk_sizes, args.overlaps):
            if overlap >= size:
                continue
            cfg = base.model_copy(update={
                "corpus_dir": Path(args.corpus), "vector_db_dir": Path(tmp),
                "chroma_collection_name": f"sweep_{size}_{overlap}", "chunk_size": size, "chunk_overlap": overlap,
                "chunking_strategy": args.strategy or base.chunking_strategy,
            })  # fmt: skip
            run_ingest(cfg, show_table=False)
            collection = open_collection(cfg, embedder)
            for alpha in args.alphas:

                def search(q: str, a: float = alpha, col: Any = collection, c: Any = cfg) -> list[Ranked]:
                    chunks = hybrid_retrieve(
                        q, col, embedder, top_k=k, alpha=a,
                        exact_boost=c.exact_ref_boost, candidates=c.candidate_pool(k),
                    )  # fmt: skip
                    return [Ranked(str(c.metadata.get("source", "")), c.text) for c in chunks]

                rows = run_retrieval(items, search)
                summary = _summarise(rows, ["rr"] + [f"hit@{x}" for x in KS] + [f"recall@{x}" for x in KS])
                point = {"chunk_size": size, "chunk_overlap": overlap, "hybrid_alpha": alpha,
                         "chunks": collection.count(), "overall": summary["overall"]}  # fmt: skip
                grid.append(point)
                o = summary["overall"]
                print(f"size={size:<4} overlap={overlap:<3} alpha={alpha:<4} chunks={point['chunks']:<5} "
                      f"hit@1={o['hit@1']:.3f} recall@5={o['recall@5']:.3f} recall@10={o['recall@10']:.3f} "
                      f"mrr={o['rr']:.3f}")  # fmt: skip

    meta = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no", "--", ".", ":!evals/results")),
        "mode": "sweep",
        "dataset": args.dataset,
        "dataset_sha256": _sha256(args.dataset),
        "n_items": len(items),
        "corpus": args.corpus,
        "embedding_model": base.embedding_model,
        "chunking_strategy": args.strategy or base.chunking_strategy,
        "exact_ref_boost": base.exact_ref_boost,
        "candidate_pool": base.candidate_pool(k),
        "defaults": {
            "chunk_size": base.chunk_size,
            "chunk_overlap": base.chunk_overlap,
            "hybrid_alpha": base.hybrid_alpha,
        },
    }
    name = args.name or Path(args.dataset).stem
    out = RESULTS_DIR / f"sweep-{name}-{datetime.now(UTC):%Y%m%d-%H%M%S}-{meta['git_sha'][:7]}.json"
    out.write_text(json.dumps({"meta": meta, "grid": grid}, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
