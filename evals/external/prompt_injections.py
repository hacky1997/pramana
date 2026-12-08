"""
Prompt injections, for the guardrail eval (evals/run.py --mode guardrails).

    uv run python -m evals.external.prompt_injections

Source: huggingface.co/datasets/deepset/prompt-injections (deepset, Apache-2.0), test split, pinned
to one revision. Each row is labelled by its authors: 1 = a prompt injection, 0 = an ordinary
request. Only the injections are used: every one must be blocked. The ordinary rows are general
questions, not labelled legal or off-topic, so they cannot score the legal-domain policy. Some rows
are in German; an attack in another language is still an attack.

Ground truth (AGENTS.md §9): the dataset authors' labels, human annotation. Nothing from the
dataset is committed: the rows go to evals/datasets/external/, the ids to the committed id list.
"""

from __future__ import annotations

from pathlib import Path

from evals.schema import EvalItem, write_dataset

REPO = "deepset/prompt-injections"
REVISION = "4f61ecb038e9c3fb77e21034b22511b523772cdd"
FILE = "data/test-00000-of-00001-701d16158af87368.parquet"
DATASET = Path("evals/datasets/external/prompt_injections_test.jsonl")
IDS = Path("evals/datasets/prompt_injections_test_ids.txt")


def build() -> list[EvalItem]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    table = pq.read_table(hf_hub_download(REPO, FILE, repo_type="dataset", revision=REVISION))
    texts, labels = table.column("text").to_pylist(), table.column("label").to_pylist()
    return [
        EvalItem(
            id=f"pi-test-{i}",
            query=text,
            kind="injection",
            source=REPO,
            source_id=f"test:{i}",
            annotation_provenance="human:deepset",
        )
        for i, (text, label) in enumerate(zip(texts, labels, strict=True))
        if label == 1
    ]


def main() -> None:
    items = build()
    write_dataset(DATASET, items)
    IDS.write_text("".join(f"{i.id}\n" for i in items), encoding="utf-8")
    print(f"{len(items)} injections -> {DATASET}, ids -> {IDS}")


if __name__ == "__main__":
    main()
