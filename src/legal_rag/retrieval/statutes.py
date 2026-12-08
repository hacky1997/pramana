"""
Statute identification from facts: which sections a set of facts most likely involves.

Facts ("he took the money promising to return it, then disappeared") do not use the words of the
statute ("dishonestly induces the person deceived to deliver any property"), so neither dense nor
keyword search finds the section (review finding, docs/engagement/06-configuration.md: recall@10
0.06 on IL-TUR against 0.41 for always guessing the most-cited sections). A classifier trained on
court decisions learns the mapping instead: TF-IDF features and one logistic regression per
section, trained on IL-TUR's train split, whose labels are the sections the court cited (human
ground truth, AGENTS.md §9). Its ranking joins the retriever's fusion as one more list.

The model file is built by ``python -m evals.external.iltur_lsi --train-classifier`` and holds, for
every label, the knowledge-base documents it stands for: the IPC section and the BNS sections the
official correspondence table maps it to. It is loaded with joblib (pickle), so only load files
this project built.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from legal_rag.obs.logging import get_logger

logger = get_logger(__name__)

_CACHE: dict[tuple[str, float], StatuteClassifier] = {}
_LOCK = threading.Lock()


@dataclass(frozen=True)
class Prediction:
    sources: list[str]  # knowledge-base documents, most likely first
    top_probability: float  # the most likely section's probability: how sure the model is


class StatuteClassifier:
    def __init__(self, artifact: dict[str, Any]) -> None:
        self.vectorizer = artifact["vectorizer"]
        self.model = artifact["model"]
        self.label_sources: list[list[str]] = artifact["label_sources"]
        self.meta: dict[str, Any] = artifact.get("meta", {})

    def predict(self, text: str, k: int) -> Prediction:
        """The documents of the ``k`` most likely sections, in order (a section's IPC document,
        then its BNS equivalents), without repeats."""
        proba = self.model.predict_proba(self.vectorizer.transform([text]))[0]
        order = proba.argsort()[::-1][:k]
        sources: list[str] = []
        for j in order:
            sources.extend(s for s in self.label_sources[j] if s not in sources)
        return Prediction(sources, float(proba[order[0]]) if len(order) else 0.0)


def train(
    texts: Sequence[str], labels: Sequence[Sequence[int]], label_sources: list[list[str]], *, c: float,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Fit the classifier; returns the artifact ``save`` writes."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.preprocessing import MultiLabelBinarizer

    vectorizer = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=200_000)
    x = vectorizer.fit_transform(texts)
    y = MultiLabelBinarizer(classes=range(len(label_sources))).fit_transform(labels)
    model = OneVsRestClassifier(LogisticRegression(C=c, max_iter=2000, class_weight="balanced"), n_jobs=-1)
    model.fit(x, y)
    return {"vectorizer": vectorizer, "model": model, "label_sources": label_sources, "meta": meta or {}}


def save(artifact: dict[str, Any], path: str | Path) -> None:
    import joblib

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)


def load(path: str | Path) -> StatuteClassifier | None:
    """The classifier at ``path``, loaded once per file version; None if there is no file."""
    p = Path(path).expanduser()
    if not p.is_file():
        return None
    key = (str(p.resolve()), p.stat().st_mtime)
    with _LOCK:
        if key not in _CACHE:
            import joblib

            logger.info("Loading statute classifier %s", p)
            _CACHE[key] = StatuteClassifier(joblib.load(p))
        return _CACHE[key]
