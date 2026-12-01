"""
IL-TUR Legal Statute Identification (LSI) as a retrieval benchmark.

    uv run python -m evals.external.iltur_lsi            # download + build (needs `hf auth login`
                                                         # and accepting the dataset terms on the Hub)

Source: Exploration-Lab/IL-TUR, config "lsi" (Joshi et al., ACL 2024), licence CC BY-NC-SA 4.0.
Documents: the 100 Indian Penal Code sections of the task. Queries: case facts from judgments.
Labels: the sections each judgment cites - written by the court, not by an LLM.

The data is NOT committed (licence): statutes go to data/external/iltur_lsi/corpus/, the sampled
items to evals/datasets/external/iltur_lsi_test.jsonl. Only the sampled ids are committed
(evals/datasets/iltur_lsi_test_ids.txt), so a run is reproducible from the public dataset.

Note: IL-TUR scores LSI as multi-label classification (macro-F1). Here it is used as a
retrieval task (recall@k of the cited sections), so numbers are not comparable with the paper.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

from evals.schema import EvalItem, GoldPassage, write_dataset

REPO = "Exploration-Lab/IL-TUR"
CORPUS = Path("data/external/iltur_lsi/corpus")
DATASET = Path("evals/datasets/external/iltur_lsi_test.jsonl")
IDS = Path("evals/datasets/iltur_lsi_test_ids.txt")
SEED = 20261201


def _read(split: str) -> Any:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(REPO, f"lsi/{split}-00000-of-00001.parquet", repo_type="dataset")
    return pq.read_table(path)


def statute_file(section: str) -> str:
    return "ipc/" + re.sub(r"[^\w]+", "_", section).strip("_") + ".txt"


def build(n: int) -> list[EvalItem]:
    statutes = _read("statutes")
    CORPUS.mkdir(parents=True, exist_ok=True)
    for sid, sentences in zip(statutes.column("id").to_pylist(), statutes.column("text").to_pylist(), strict=True):
        title, *body = sentences
        # DECISION: the heading names the section ("Section 302 of the Indian Penal Code"), as a
        # real statute book does; the IL-TUR text alone carries only the section's title.
        text = f"{sid} of the Indian Penal Code - {title}\n\n" + "\n".join(body)
        (CORPUS / statute_file(sid)).parent.mkdir(parents=True, exist_ok=True)
        (CORPUS / statute_file(sid)).write_text(text + "\n", encoding="utf-8")

    test = _read("test")
    names: list[str] = json.loads(test.schema.metadata[b"huggingface"])["info"]["features"]["labels"][0]["names"]
    if names != statutes.column("id").to_pylist():
        raise SystemExit("IL-TUR label names no longer match the statute list - check the dataset version")

    if IDS.exists():  # reproduce the committed sample
        wanted = [ln.strip() for ln in IDS.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        wanted = sorted(
            random.Random(SEED).sample(  # noqa: S311 - reproducible sampling, not security
                test.column("id").to_pylist(), n
            )
        )
        IDS.write_text("\n".join(wanted) + "\n", encoding="utf-8")
    index = {qid: i for i, qid in enumerate(test.column("id").to_pylist())}
    texts, labels = test.column("text").to_pylist(), test.column("labels").to_pylist()

    items = []
    for qid in wanted:
        i = index[qid]
        items.append(
            EvalItem(
                id=f"iltur-lsi:{qid}",
                query=" ".join(texts[i]),
                kind="statute_id",
                gold_passages=[GoldPassage(source=statute_file(names[j]), match="document") for j in labels[i]],
                passage_match="all",
                source=f"{REPO}:lsi/test",
                source_id=qid,
                annotation_provenance="human:iltur-lsi-court-citations",
            )
        )
    DATASET.parent.mkdir(parents=True, exist_ok=True)
    write_dataset(DATASET, items)
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", type=int, default=300, help="test items to sample (ignored if the ids file exists)")
    args = ap.parse_args()
    items = build(args.n)
    print(f"{len(list(CORPUS.rglob('*.txt')))} statutes -> {CORPUS}\n{len(items)} items -> {DATASET}\nids -> {IDS}")


if __name__ == "__main__":
    main()
