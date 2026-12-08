"""
IL-TUR Legal Statute Identification (LSI) as a retrieval benchmark.

    uv run python -m evals.external.iltur_lsi            # download + build (needs `hf auth login`
                                                         # and accepting the dataset terms on the Hub)

Source: Exploration-Lab/IL-TUR, config "lsi" (Joshi et al., ACL 2024), licence CC BY-NC-SA 4.0.
Documents: the 100 Indian Penal Code sections of the task. Queries: case facts from judgments.
Labels: the sections each judgment cites, written by the court, not by an LLM.

The data is NOT committed (licence): statutes go to the knowledge base (data/kb/ipc/, next to the
LegalBench-RAG documents), the sampled items to evals/datasets/external/iltur_lsi_test.jsonl. Only
the sampled ids are committed (evals/datasets/iltur_lsi_test_ids.txt, and a 25-item subset for
end-to-end LLM runs, iltur_lsi_full_ids.txt), so a run is reproducible from the public dataset.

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
CORPUS = Path("data/kb")  # the knowledge-base root (CORPUS_DIR); statutes land in ipc/
DATASET = Path("evals/datasets/external/iltur_lsi_test.jsonl")
IDS = Path("evals/datasets/iltur_lsi_test_ids.txt")
FULL_IDS = Path("evals/datasets/iltur_lsi_full_ids.txt")
# Tuning data, from the *train* split: thresholds are chosen here, never on the test sample.
DEV_DATASET = Path("evals/datasets/external/iltur_lsi_dev.jsonl")
DEV_IDS = Path("evals/datasets/iltur_lsi_dev_ids.txt")
DEV_N = 100
FULL_N = 25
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
        # real statute book does; the IL-TUR text alone carries only the section's title. It also
        # says the Code is repealed: the knowledge base holds the law now in force next to it
        # (evals.external.new_criminal_laws), and the IPC still governs offences before 1 July 2024.
        text = (f"{sid} of the Indian Penal Code (repealed by the Bharatiya Nyaya Sanhita, 2023, from 1 July 2024)"
                f" \u2014 {title}\n\n" + "\n".join(body))  # fmt: skip
        (CORPUS / statute_file(sid)).parent.mkdir(parents=True, exist_ok=True)
        (CORPUS / statute_file(sid)).write_text(text + "\n", encoding="utf-8")

    test = _read("test")
    names: list[str] = json.loads(test.schema.metadata[b"huggingface"])["info"]["features"]["labels"][0]["names"]
    if names != statutes.column("id").to_pylist():  # also guarantees label order = statute order
        raise SystemExit("IL-TUR label names no longer match the statute list, check the dataset version")

    if IDS.exists():  # reproduce the committed sample
        wanted = [ln.strip() for ln in IDS.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        wanted = sorted(
            random.Random(SEED).sample(  # noqa: S311, reproducible sampling, not security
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
                group="iltur/lsi",
            )
        )
    DATASET.parent.mkdir(parents=True, exist_ok=True)
    write_dataset(DATASET, items)
    if not FULL_IDS.exists():
        pick = random.Random(f"{SEED}:full").sample(sorted(i.id for i in items), FULL_N)  # noqa: S311
        FULL_IDS.write_text("\n".join(sorted(pick)) + "\n", encoding="utf-8")
    return items


def build_dev(n: int = DEV_N) -> list[EvalItem]:
    """A tuning set from the train split (same item form as the test sample)."""
    train = _read("train")
    names: list[str] = json.loads(train.schema.metadata[b"huggingface"])["info"]["features"]["labels"][0]["names"]
    ids = train.column("id").to_pylist()
    if DEV_IDS.exists():
        wanted = DEV_IDS.read_text(encoding="utf-8").split()
    else:
        wanted = sorted(random.Random(f"{SEED}:dev").sample(ids, n))  # noqa: S311
        DEV_IDS.write_text("\n".join(wanted) + "\n", encoding="utf-8")
    index = {qid: i for i, qid in enumerate(ids)}
    texts, labels = train.column("text").to_pylist(), train.column("labels").to_pylist()
    items = [
        EvalItem(
            id=f"iltur-lsi-dev:{qid}",
            query=" ".join(texts[index[qid]]),
            kind="statute_id",
            gold_passages=[GoldPassage(source=statute_file(names[j]), match="document") for j in labels[index[qid]]],
            passage_match="all",
            source=f"{REPO}:lsi/train",
            source_id=qid,
            annotation_provenance="human:iltur-lsi-court-citations",
            group="iltur/lsi",
        )
        for qid in wanted
        if labels[index[qid]]
    ]
    write_dataset(DEV_DATASET, items)
    return items


def prior_baseline(dataset: Path = DATASET) -> Path:
    """Reference point with no retrieval at all: always return the sections cited most often in
    the IL-TUR *train* split. A retriever that cannot beat this adds nothing for this task.
    ``dataset`` is the test sample by default, or DEV_DATASET to compare dev-split runs."""
    from collections import Counter
    from datetime import UTC, datetime

    from evals.metrics import KS, Ranked, multilabel_f1, retrieval_scores
    from evals.run import RESULTS_DIR, _git, _sha256, _summarise, section_of
    from evals.schema import load_dataset

    train = _read("train")
    names = json.loads(train.schema.metadata[b"huggingface"])["info"]["features"]["labels"][0]["names"]
    freq = Counter(j for labels in train.column("labels").to_pylist() for j in labels)
    ranking = [Ranked(statute_file(names[j]), "") for j, _ in freq.most_common(max(KS))]
    items = load_dataset(dataset)
    rows = [{"id": i.id, "kind": i.kind, **retrieval_scores(i, ranking)} for i in items]
    keys = ["rr"] + [f"hit@{k}" for k in KS] + [f"recall@{k}" for k in KS]

    # As a classifier: predict the N most-cited sections for every case, N chosen on train only.
    # Labels in the form the eval runner scores ("Section 294(b)" -> "Section 294 b").
    lab = [section_of(statute_file(n)) for n in names]
    train_gold = [{lab[j] for j in labels} for labels in train.column("labels").to_pylist()]
    top = [lab[j] for j, _ in freq.most_common(20)]
    best_n = max(range(1, 21), key=lambda n: multilabel_f1(train_gold, [set(top[:n])] * len(train_gold))["micro_f1"])
    test_gold = [{section_of(p.source) for p in i.gold_passages} for i in items]
    classification = {
        "n_predicted": best_n,
        **{k: round(v, 4) for k, v in multilabel_f1(test_gold, [set(top[:best_n])] * len(items)).items()},
    }
    meta = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": _git("rev-parse", "HEAD"),
        "mode": "prior",
        "dataset": str(dataset),
        "dataset_sha256": _sha256(str(dataset)),
        "n_items": len(rows),
        "ranking": [names[j] for j, _ in freq.most_common(max(KS))],
    }
    split = "-dev" if dataset == DEV_DATASET else ""
    out = RESULTS_DIR / f"prior-iltur-lsi{split}-{datetime.now(UTC):%Y%m%d-%H%M%S}-{meta['git_sha'][:7]}.json"
    summary = {**_summarise(rows, keys), "classification": classification}
    out.write_text(json.dumps({"meta": meta, "summary": summary}, indent=2) + "\n", encoding="utf-8")
    return out


def train_classifier(path: Path, c: float = 4.0) -> dict[str, Any]:
    """Train the statute classifier (src/legal_rag/retrieval/statutes.py) on the train split, with the
    dev and test cases left out, and save it to ``path``. Each label stands for its IPC document and,
    when the BNS correspondence table is present (evals/external/new_criminal_laws.py), the BNS
    sections it maps to. Returns the model's metadata. C=4.0 was not tuned: the first value tried,
    measured once on the dev split."""
    import hashlib

    from legal_rag.retrieval import statutes

    train = _read("train")
    names: list[str] = json.loads(train.schema.metadata[b"huggingface"])["info"]["features"]["labels"][0]["names"]
    held = {ln.strip() for f in (DEV_IDS, IDS) for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()}
    ids, texts, labels = (train.column(c_).to_pylist() for c_ in ("id", "text", "labels"))
    keep = [i for i, x in enumerate(ids) if str(x) not in held]
    sources = [[statute_file(n)] for n in names]
    try:
        from evals.external import new_criminal_laws as ncl

        table = ncl.correspondence(ncl._checked("table"))
        for s in sources:
            s.extend(f"bns/Section_{n}.txt" for n in sorted(ncl.bns_of(s[0], table)))
    except SystemExit as exc:  # the hand-downloaded table is not here: IPC documents only
        print(f"no BNS mapping ({exc}); labels point at IPC sections only")
    meta = {
        "trained_on": f"{REPO}:lsi/train", "n_train": len(keep), "n_held_out": len(ids) - len(keep), "c": c,
        "labels": len(names), "with_bns": any(len(s) > 1 for s in sources),
        "held_out_sha256": hashlib.sha256("\n".join(sorted(held)).encode()).hexdigest(),
    }  # fmt: skip
    text = [" ".join(t) if isinstance(t, list) else t for t in texts]
    artifact = statutes.train([text[i] for i in keep], [labels[i] for i in keep], sources, c=c, meta=meta)
    statutes.save(artifact, path)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", type=int, default=300, help="test items to sample (ignored if the ids file exists)")
    ap.add_argument("--prior", action="store_true", help="also write the most-cited-sections baseline")
    ap.add_argument("--train-classifier", action="store_true",
                    help="only train the statute classifier (STATUTE_CLASSIFIER_PATH) on the train split")  # fmt: skip
    args = ap.parse_args()
    if args.train_classifier:
        from legal_rag.settings import get_settings

        out = get_settings().statute_classifier_path
        print(f"statute classifier -> {out}: {train_classifier(out)}")
        return
    items = build(args.n)
    print(f"{len(build_dev())} dev items (train split) -> {DEV_DATASET}")
    if args.prior:
        print(f"prior baseline -> {prior_baseline()}")
        print(f"prior baseline (dev) -> {prior_baseline(DEV_DATASET)}")
    n_statutes = len(list((CORPUS / "ipc").rglob("*.txt")))
    print(f"{n_statutes} statutes -> {CORPUS / 'ipc'}")
    print(f"{len(items)} items -> {DATASET}\nids -> {IDS}")


if __name__ == "__main__":
    main()
