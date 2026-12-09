"""
ContractNLI labels for the LegalBench-RAG ContractNLI questions: answer correctness without an LLM judge.

    uv run python -m evals.external.contract_nli      # needs evals.external.legalbench_rag run first

Source: ContractNLI (Koreeda and Manning, Findings of EMNLP 2021; CC BY 4.0),
stanfordnlp.github.io/contract-nli. 607 NDAs, 17 fixed hypotheses, each document labelled per
hypothesis Entailment, Contradiction or NotMentioned, with evidence spans. Annotation (paper,
appendix A.1.1): a computational-linguistics researcher, the primary annotator, judged every label,
helped by two Mechanical Turk workers who marked spans; the hypotheses were reviewed by paralegals.

LegalBench-RAG built its ContractNLI questions from these annotations ("Does the document
indicate that <hypothesis>?") but kept only the evidence spans, not the label. The documents are the
same text in both releases (checked here, byte for byte), so a question is matched to the hypothesis
whose evidence spans are exactly its gold spans. Entailment means the answer is "yes", Contradiction
"no". When several hypotheses share those spans and their labels differ, the question is ambiguous
and dropped (counted, not guessed). The rule is deterministic; no LLM is involved.

Nothing from the dataset is committed: the labelled rows go to evals/datasets/external/, the sampled
ids to evals/datasets/contractnli_nli_ids.txt.
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

from evals.external.legalbench_rag import DATASET as LBRAG_DATASET
from evals.external.legalbench_rag import DEV_IDS, KB
from evals.schema import EvalItem, load_dataset, write_dataset

URL = "https://stanfordnlp.github.io/contract-nli/resources/contract-nli.zip"
# The archive as first downloaded (2026-12-09, release of 2021-10-05). A different file is refused.
ARCHIVE_BYTES = 65_362_913
ARCHIVE_SHA256 = "e03fc77bbf8b53e2976a250e81d8a294bc3d5e5fb014521e477dee9340d6287b"
RAW = Path("data/external/contract_nli")
DATASET = Path("evals/datasets/external/contractnli_nli.jsonl")
IDS = Path("evals/datasets/contractnli_nli_ids.txt")
# Sampled from every labelled question except LegalBench-RAG's dev ids (the only ones ever tuned on),
# up to this many per label: Contradiction is the rarer label, and each label is reported on its own.
PER_LABEL = 50
SEED = 20261209
LABEL = {"Entailment": "yes", "Contradiction": "no"}


def fetch(raw: Path = RAW) -> Path:
    archive = raw / "contract-nli.zip"
    if not archive.exists():
        raw.mkdir(parents=True, exist_ok=True)
        part = archive.with_suffix(".part")
        with urllib.request.urlopen(URL, timeout=120) as resp, part.open("wb") as out:
            shutil.copyfileobj(resp, out, 1 << 20)
        part.replace(archive)
    data = archive.read_bytes()
    if (len(data), hashlib.sha256(data).hexdigest()) != (ARCHIVE_BYTES, ARCHIVE_SHA256):
        raise SystemExit(f"{archive}: not the verified archive ({ARCHIVE_BYTES} bytes, {ARCHIVE_SHA256})")
    return archive


def documents(archive: Path) -> dict[str, dict[str, Any]]:
    """ContractNLI documents of every split, by file name without extension (LegalBench-RAG's .txt name)."""
    docs: dict[str, dict[str, Any]] = {}
    with zipfile.ZipFile(archive) as zf:
        for split in ("train", "dev", "test"):
            for doc in json.loads(zf.read(f"contract-nli/{split}.json"))["documents"]:
                docs[Path(doc["file_name"]).stem] = doc
    return docs


def merged(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Spans with neighbours one separator apart joined, as LegalBench-RAG joined ContractNLI's."""
    out: list[tuple[int, int]] = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(e, out[-1][1]))
        else:
            out.append((s, e))
    return out


def label_of(item: EvalItem, doc: dict[str, Any]) -> str | None:
    """The label, "yes" or "no", of the hypothesis whose evidence spans are exactly the item's gold spans; None when
    no hypothesis matches or the matching ones disagree."""
    gold = merged([s for p in item.gold_passages for s in p.spans])
    choices = {
        ann["choice"]
        for ann in doc["annotation_sets"][0]["annotations"].values()
        if ann["spans"] and merged([tuple(doc["spans"][i]) for i in ann["spans"]]) == gold
    }
    return LABEL.get(choices.pop()) if len(choices) == 1 else None


def build(items: list[EvalItem], docs: dict[str, dict[str, Any]], kb: Path = KB) -> tuple[list[EvalItem], Counter[str]]:
    stats: Counter[str] = Counter()
    out = []
    for item in items:
        if item.group != "legalbench/contractnli":
            continue
        source = item.gold_passages[0].source
        doc = docs.get(Path(source).stem)
        if doc is None or (kb / source).read_text(encoding="utf-8") != doc["text"]:
            stats["document_differs"] += 1
            continue
        label = label_of(item, doc)
        if label is None:
            stats["ambiguous"] += 1
            continue
        stats[label] += 1
        out.append(item.model_copy(update={
            "gold_label": label,
            "group": f"contractnli/{label}",
            "annotation_provenance": "human:contractnli-primary-annotator",
            "source": f"stanfordnlp/contract-nli+{item.source}",
        }))  # fmt: skip
    return out, stats


def sample(items: list[EvalItem], excluded: set[str]) -> list[EvalItem]:
    rng = random.Random(SEED)  # noqa: S311, reproducible sample
    picked: list[EvalItem] = []
    for label in ("yes", "no"):
        pool = sorted((i for i in items if i.gold_label == label and i.id not in excluded), key=lambda i: i.id)
        picked += rng.sample(pool, min(PER_LABEL, len(pool)))
    return sorted(picked, key=lambda i: i.id)


def main() -> None:
    items, stats = build(load_dataset(LBRAG_DATASET), documents(fetch()))
    print(f"labelled {len(items)} ContractNLI questions: {dict(stats)}")
    write_dataset(DATASET, items)
    picked = sample(items, set(DEV_IDS.read_text(encoding="utf-8").split()))
    IDS.write_text("".join(f"{i.id}\n" for i in picked), encoding="utf-8")
    print(f"{len(picked)} sampled ({Counter(i.gold_label for i in picked)}) -> {IDS}")


if __name__ == "__main__":
    main()
