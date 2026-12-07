"""
ACORD (Atticus Clause Retrieval Dataset) as a clause library and its attorney-written queries.

    uv run python -m evals.external.acord      # download (3 MB), verify, build the library + datasets

Source: huggingface.co/datasets/theatticusproject/acord (Wang et al., ACL 2025; CC BY 4.0 - attribute
"The Atticus Project"). 114 queries written by attorneys for real drafting searches ("a mutual
limitation of liability that excludes indemnity …") over 3,931 clauses from SEC EDGAR contracts and
Fortune-500 terms of service, with 126,659 query-clause pairs rated 1-5 stars by attorneys, disputes
reconciled by a panel (the card says "over 126,662"; the files hold 126,659).

Ground truth (AGENTS rule 6): attorney ratings - human annotation. Splits are ACORD's own: train +
valid (57 queries) are our dev split, test (57) the evaluation sample.

The library is its own index (CORPUS_DIR=data/clauses, profile evals/profiles/clauses.env): a
precedent bank is searched on its own, and every clause is a document. Nothing from the archive is
committed: the clauses go to data/clauses/acord/, the queries to evals/datasets/external/.
Committed: the archive checksum and the split id lists.
"""

from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

from evals.schema import EvalItem, GoldPassage, write_dataset

REPO = "theatticusproject/acord"
REVISION = "7ba1c6f2e0baaa32e78c78c2b02e9c57b102af4e"
ARCHIVE = "ACORD Dataset & ReadMe.zip"
ARCHIVE_SHA256 = "c9e851456a14aed161033b856e9f40f3cc9f46cf7282c2007b143420e93a65c3"
RAW = Path("data/external/acord")
INNER = "ACORD Dataset & ReadMe (external)"
LIBRARY = Path("data/clauses")
PREFIX = "acord"  # corpus-relative folder: data/clauses/acord/<clause id>.txt
DATASET = Path("evals/datasets/external/acord.jsonl")
DEV_IDS = Path("evals/datasets/acord_dev_ids.txt")  # ACORD train + valid
TEST_IDS = Path("evals/datasets/acord_test_ids.txt")  # ACORD test
PROVENANCE = "human:acord-attorney-ratings"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(raw: Path = RAW) -> Path:
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(REPO, ARCHIVE, repo_type="dataset", revision=REVISION, local_dir=raw / "raw"))
    if (got := _sha256(path)) != ARCHIVE_SHA256:
        raise SystemExit(f"{path}: sha256 {got} is not the verified archive {ARCHIVE_SHA256}")
    with zipfile.ZipFile(path) as z:
        z.extractall(raw / "extracted")
    return raw / "extracted" / INNER


def install_library(root: Path, library: Path = LIBRARY) -> int:
    out = library / PREFIX
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for line in (root / "corpus.jsonl").read_text(encoding="utf-8").splitlines():
        clause = json.loads(line)
        (out / f"{clause['_id']}.txt").write_text(clause["text"], encoding="utf-8")
        n += 1
    return n


def convert(root: Path) -> tuple[list[EvalItem], dict[str, list[str]]]:
    """One item per query; gold = every clause the attorneys rated 2-5 stars (grade 1-4); the clauses
    rated 1 star (irrelevant) are listed as judged_irrelevant (the official metrics rank judged
    clauses only)."""
    queries = {q["_id"]: q for q in map(json.loads, (root / "queries.jsonl").read_text(encoding="utf-8").splitlines())}
    grades: dict[str, dict[str, int]] = {}
    split_of: dict[str, str] = {}
    for split in ("train", "valid", "test"):
        with (root / "qrels" / f"{split}.tsv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                grades.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
                split_of[row["query-id"]] = split
    items, splits = [], {"dev": [], "test": []}
    for qid in sorted(grades):
        rated = {c: g for c, g in grades[qid].items() if g > 0}
        item = EvalItem(
            id=f"acord-{qid}", query=queries[qid]["text"], kind="clause_retrieval", source="acord", source_id=qid,
            annotation_provenance=PROVENANCE, group="acord",
            judged_irrelevant=sorted(f"{PREFIX}/{c}.txt" for c, g in grades[qid].items() if g == 0),
            gold_passages=[GoldPassage(source=f"{PREFIX}/{c}.txt", match="document", grade=g)
                           for c, g in sorted(rated.items())],
        )  # fmt: skip
        items.append(item)
        splits["test" if split_of[qid] == "test" else "dev"].append(item.id)
    return items, splits


def build(raw: Path = RAW, library: Path = LIBRARY) -> dict[str, Any]:
    root = fetch(raw)
    clauses = install_library(root, library)
    items, splits = convert(root)
    DATASET.parent.mkdir(parents=True, exist_ok=True)
    write_dataset(DATASET, items)
    DEV_IDS.write_text("\n".join(splits["dev"]) + "\n", encoding="utf-8")
    TEST_IDS.write_text("\n".join(splits["test"]) + "\n", encoding="utf-8")
    return {"clauses": clauses, "queries": len(items), "dev": len(splits["dev"]), "test": len(splits["test"])}


if __name__ == "__main__":
    print(build())
