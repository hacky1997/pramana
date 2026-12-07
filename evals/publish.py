"""
Publish an eval run to the experiment trackers: Langfuse and LangSmith.

    python -m evals.publish evals/results/<run>.json --to langfuse langsmith

The results file is the record (AGENTS.md §9: numbers come from committed results). This copies
it into each tool's dataset and experiment views so runs can be browsed and compared there;
nothing is re-computed. Dataset items are upserted by id. An experiment is published once:
both tools refuse a second copy of the same results file.

Per tool:
  dataset     one per benchmark file (and subset); one item per question, keyed by the item id
  experiment  named after the results file; one run per item, linked to its dataset item,
              carrying all of the item's metrics; run metadata = the run's git sha and settings
  scores      the metrics in SCORES that the item has (the decision rule's and the headline
              ones). The free plans count every score, so the rest stay in the run's output.

Text: LangSmith receives the question, the gold quotes and, for full runs, the answer, when
LANGSMITH_CAPTURE_IO=true (AGENTS.md §9). Langfuse receives ids, sources, spans and numbers only.

The benchmark file must be the one the run used (same sha256), or nothing is published.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from evals.schema import EvalItem, load_dataset
from legal_rag.settings import Settings

# Scored per item, in this order, where the item has them: evals/compare.py's PRIMARY and GUARD,
# then the headline retrieval and answer metrics.
SCORES = ("char_recall@8", "recall@10", "doc_hit@1", "char_recall@64", "char_precision@8", "doc_hit@8", "hit@10",
          "rr", "ndcg@10", "evidence_recall", "evidence_char_recall", "cited_f1", "cited_char_recall",
          "cited_wrong_document", "answered", "verified", "wrongly_refused", "budget_stop")  # fmt: skip
_ID_NAMESPACE = uuid.UUID("6f1c9a52-3d4e-4b8a-9c1d-2e5f7a8b9c0d")  # LangSmith example ids: uuid5(this, item key)


class PublishError(RuntimeError):
    """The results file cannot be published as it is."""


def load_run(path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, EvalItem]]:
    """The run's meta and rows, and the benchmark items they refer to (checked by sha256)."""
    run = json.loads(Path(path).read_text(encoding="utf-8"))
    meta, rows = run["meta"], run["items"]
    if meta.get("valid") is False:
        raise PublishError(f"{path}: the run is marked invalid ({meta.get('invalid_reason')})")
    dataset = Path(meta["dataset"])
    if not dataset.exists():
        raise PublishError(f"{dataset}: the benchmark file is not here; fetch it first (evals/external)")
    if meta.get("dataset_sha256") and hashlib.sha256(dataset.read_bytes()).hexdigest() != meta["dataset_sha256"]:
        raise PublishError(f"{dataset}: differs from the file the run used (sha256); its questions would not match")
    items = {i.id: i for i in load_dataset(dataset)}
    missing = [r["id"] for r in rows if r["id"] not in items]
    if missing:
        raise PublishError(f"{len(missing)} run items are not in {dataset}, e.g. {missing[0]}")
    return meta, rows, items


def dataset_name(meta: dict[str, Any]) -> str:
    name = Path(meta["dataset"]).stem
    return f"{name}--{Path(meta['subset']).stem}" if meta.get("subset") else name


def experiment_name(path: str | Path) -> str:
    return Path(path).stem


def run_metadata(meta: dict[str, Any]) -> dict[str, str]:
    """Flat string metadata for an experiment (both tools show it next to the run)."""
    out = {k: str(meta[k]) for k in ("git_sha", "mode", "timestamp", "index", "n_items") if meta.get(k) is not None}
    out.update({f"setting.{k}": str(v) for k, v in sorted((meta.get("settings") or {}).items())})
    return out


def scores(row: dict[str, Any]) -> dict[str, float]:
    return {k: float(row[k]) for k in SCORES if isinstance(row.get(k), (int, float)) and not isinstance(row[k], str)}


def gold(item: EvalItem, with_text: bool) -> list[dict[str, Any]]:
    """The reference: where the answer is. Quotes are text, so only where text may go."""
    out = []
    for g in item.gold_passages:
        d: dict[str, Any] = {"source": g.source, "match": g.match}
        if g.spans:
            d["spans"] = [list(s) for s in g.spans]
        if g.grade is not None:
            d["grade"] = g.grade
        if with_text and g.quotes:
            d["quotes"] = g.quotes
        out.append(d)
    return out


def provenance(item: EvalItem) -> dict[str, Any]:
    return {"kind": item.kind, "group": item.group, "source": item.source, "source_id": item.source_id,
            "annotation_provenance": item.annotation_provenance}  # fmt: skip


def answers(path: str | Path) -> dict[str, str]:
    """Answers of a full run: in the row (synthetic corpus) or in its git-ignored side file."""
    side = Path(path).parent / "local" / f"{Path(path).stem}.answers.jsonl"
    if not side.exists():
        return {}
    rows = (json.loads(line) for line in side.read_text(encoding="utf-8").splitlines() if line.strip())
    return {d["id"]: d["answer"] for d in rows}


# ── Langfuse ─────────────────────────────────────────────────────────────────


def to_langfuse(path: str | Path, settings: Settings) -> str:
    """Publish to Langfuse (ids, sources, spans, numbers; no text). Returns the experiment URL or name."""
    from langfuse import Evaluation

    from legal_rag.obs.langfuse import build_client

    if not settings.langfuse_enabled:
        raise PublishError("Langfuse is not configured (LANGFUSE_BASE_URL, LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY)")
    meta, rows, items = load_run(path)
    lf = build_client(settings)
    name = dataset_name(meta)
    lf.create_dataset(name=name, metadata={"benchmark": meta["dataset"], "sha256": meta.get("dataset_sha256")})
    for r in rows:
        item = items[r["id"]]
        lf.create_dataset_item(
            dataset_name=name, id=f"{name}:{item.id}", input={"id": item.id},
            expected_output={"gold": gold(item, with_text=False)}, metadata=provenance(item),
        )  # fmt: skip
    dataset = lf.get_dataset(name)
    experiment = experiment_name(path)
    # Langfuse would add a second run's items to the same experiment; refuse, as LangSmith does.
    since = datetime.datetime(2000, 1, 1, tzinfo=datetime.UTC)
    if lf.api.experiments.list(from_start_time=since, name=experiment, dataset_id=dataset.id, limit=1).data:
        raise PublishError(f"Langfuse already has an experiment named {experiment}; delete it there to republish")
    by_id = {r["id"]: r for r in rows}
    wanted = {f"{name}:{r['id']}" for r in rows}
    data = [i for i in dataset.items if i.id in wanted]

    def task(*, item: Any, **_: Any) -> dict[str, Any]:
        return {k: v for k, v in by_id[item.input["id"]].items() if k != "answer"}

    def evaluate(*, output: dict[str, Any], **_: Any) -> list[Any]:
        return [Evaluation(name=k, value=v) for k, v in scores(output).items()]

    result = lf.run_experiment(name=experiment, run_name=experiment, data=data, task=task,
                               evaluators=[evaluate], metadata=run_metadata(meta), max_concurrency=8)  # fmt: skip
    lf.flush()
    return str(result.experiment_url or result.run_name)


# ── LangSmith ────────────────────────────────────────────────────────────────


def to_langsmith(path: str | Path, settings: Settings) -> str:
    """Publish to LangSmith (text per LANGSMITH_CAPTURE_IO). Returns the experiment URL."""
    from langsmith import Client
    from langsmith.run_trees import RunTree

    from legal_rag.obs.langsmith import client_kwargs

    if not settings.langsmith_api_key.get_secret_value():
        raise PublishError("LangSmith is not configured (LANGSMITH_API_KEY)")
    with_text = settings.langsmith_capture_io
    meta, rows, items = load_run(path)
    said = answers(path) if with_text else {}
    # The app's client masks run inputs/outputs unless text capture is on; here every payload is
    # built above without text unless with_text, and the outputs are the metrics, so no mask.
    client = Client(**{**client_kwargs(settings), "hide_inputs": False, "hide_outputs": False})
    name = dataset_name(meta)
    ds = (client.read_dataset(dataset_name=name) if client.has_dataset(dataset_name=name) else
          client.create_dataset(name, description=f"Benchmark {meta['dataset']}",
                                metadata={"sha256": meta.get("dataset_sha256")}))  # fmt: skip

    def ex_id(item_id: str) -> uuid.UUID:
        return uuid.uuid5(_ID_NAMESPACE, f"{name}:{item_id}")

    have = {str(e.id) for e in client.list_examples(dataset_id=ds.id)}
    new = [items[r["id"]] for r in rows if str(ex_id(r["id"])) not in have]
    for start in range(0, len(new), 100):
        client.create_examples(dataset_id=ds.id, examples=[
            {"id": ex_id(i.id), "inputs": {"id": i.id, **({"question": i.query} if with_text else {})},
             "outputs": {"gold": gold(i, with_text)}, "metadata": provenance(i)}
            for i in new[start:start + 100]
        ])  # fmt: skip

    experiment = experiment_name(path)
    if client.has_project(experiment):
        raise PublishError(f"LangSmith already has an experiment named {experiment}; delete it there to republish")
    project = client.create_project(experiment, reference_dataset_id=ds.id, metadata=run_metadata(meta))
    for r in rows:
        item = items[r["id"]]
        inputs = {"id": item.id, **({"question": item.query} if with_text else {})}
        outputs = {k: v for k, v in r.items() if k != "answer"}
        if with_text and (r.get("answer") or said.get(item.id)):
            outputs["answer"] = r.get("answer") or said[item.id]
        run = RunTree(name="eval-item", run_type="chain", inputs=inputs, project_name=experiment,
                      reference_example_id=ex_id(item.id), ls_client=client)  # fmt: skip
        run.post()
        run.end(outputs=outputs)
        run.patch()
        for k, v in scores(r).items():
            client.create_feedback(run_id=run.id, trace_id=run.trace_id, session_id=project.id, key=k, score=v)
    client.flush()
    return str(project.url) if getattr(project, "url", None) else experiment


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="+", help="evals/results/*.json files")
    ap.add_argument("--to", nargs="+", choices=["langfuse", "langsmith"], default=["langfuse", "langsmith"])
    args = ap.parse_args(argv)
    settings = Settings()
    publish = {"langfuse": to_langfuse, "langsmith": to_langsmith}
    for path in args.results:
        for tool in args.to:
            try:
                where = publish[tool](path, settings)
            except PublishError as exc:
                raise SystemExit(f"{tool}: {exc}") from exc
            print(f"{tool}: {Path(path).name} -> {where}")


if __name__ == "__main__":
    main()
