"""
How often the answer verifier is right, against a legal expert's labels.

    uv run python -m evals.calibrate_verifier --profile evals/profiles/kb.env \\
        --profile evals/profiles/llm-openai.env --split test

The verifier (agent/answer.py ``verify``, prompt ``agent_verifier``) is an LLM: it reads an answer and
its numbered sources and says SUPPORTED or UNSUPPORTED. Its verdict is the system's hallucination
check, so its own error rate has to be known. This measures it on claims a human labelled.

Data: ClaimRAG-LAW (Das, Abualhaija and Bianculli, arXiv 2605.21071, May 2026; CC BY 4.0), Hub
SNTSVV/ClaimRAG-LAW pinned below, English GDPR part. Claims were extracted from RAG answers and a
legal expert labelled each one valid or not, and Entailment, Neutral or Contradiction with respect to
its source context (dataset card; paper section 4.3). Kept: the claims the expert marked valid.
Gold: Entailment means the verifier should accept; Neutral and Contradiction mean it should reject.

Each claim goes through the production path unchanged: the same template, token cap, budget scope and
verdict parser (``verifier_supports``). The claim is the answer, citing its source as [1].

Two disjoint splits by question (claims of one question share a context): ``dev`` for wording any
change to the prompt, ``test`` run once per change to measure it. Results (ids and verdicts, no text)
go to evals/results/verifier/.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evals.metrics import mean
from evals.run import MAX_PROVIDER_ERROR_RATE, RESULTS_DIR, _git, _sha256, is_provider_error

REPO = "SNTSVV/ClaimRAG-LAW"
REVISION = "f831bb686730a16219ae44a942cd753f2e8877f0"  # 2026-05-25
FILE = "GDPR-CLAIM-LAW.json"
SEED = 20261209
OUT = RESULTS_DIR / "verifier"


def claims(path: str | Path) -> list[dict[str, Any]]:
    """The expert-valid claims: id, question id, question, context, claim text and the expected verdict."""
    out = []
    for row in json.loads(Path(path).read_text(encoding="utf-8")):
        for n, c in enumerate(row["claims"]):
            label = c["claim_entailment"]
            if c["claim_correctness"] != "Correct" or label not in ("Entailment", "Neutral", "Contradiction"):
                continue
            out.append({
                "id": f"gdpr-{row['query_id']}-{n}", "query_id": row["query_id"], "label": label,
                "supported": label == "Entailment", "question": row["query"], "context": row["relevant_chunk"],
                "claim": " ".join(c["claim"]),
            })  # fmt: skip
    return out


def split(items: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    """Half the questions are dev, half test, by a fixed shuffle of the question ids."""
    qids = sorted({i["query_id"] for i in items})
    random.Random(SEED).shuffle(qids)  # noqa: S311, reproducible split
    chosen = set(qids[: len(qids) // 2] if name == "dev" else qids[len(qids) // 2 :])
    return [i for i in items if i["query_id"] in chosen]


def scores(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Accept rate on supported claims, reject rate on unsupported ones, and their mean (balanced accuracy)."""
    judged = [r for r in rows if r["verdict"] in ("supported", "unsupported")]
    good = [r["verdict"] == "supported" for r in judged if r["supported"]]
    bad = [r["verdict"] == "unsupported" for r in judged if not r["supported"]]
    out: dict[str, Any] = {"n": len(rows), "n_judged": len(judged), "n_supported": len(good),
                           "n_unsupported": len(bad), "errors": len(rows) - len(judged)}  # fmt: skip
    if good:
        out["accepts_supported"] = round(mean(good), 4)
    if bad:
        out["rejects_unsupported"] = round(mean(bad), 4)  # the hallucinations it catches
    if good and bad:
        out["balanced_accuracy"] = round((out["accepts_supported"] + out["rejects_unsupported"]) / 2, 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", action="append", required=True)
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download

    from evals import profile as profile_mod
    from legal_rag.agent.answer import verifier_supports
    from legal_rag.agent.common import LLMCaller, numbered_context
    from legal_rag.llm import usage
    from legal_rag.llm.prompts import load_prompt_templates
    from legal_rag.llm.providers import get_provider
    from legal_rag.retrieval.search import RetrievedChunk

    # The code under test, recorded before the run: a commit made while it runs must not be credited.
    git_sha = _git("rev-parse", "HEAD")
    git_dirty = bool(_git("status", "--porcelain", "--untracked-files=no", "--", ".", ":!evals/results"))
    settings = profile_mod.apply(args.profile)
    provider = get_provider(settings)
    chain = getattr(provider, "_providers", [provider])
    llm = LLMCaller(load_prompt_templates(), settings.temperature, settings.max_context_chars,
                    settings.control_query_chars)  # fmt: skip
    path = hf_hub_download(REPO, FILE, repo_type="dataset", revision=REVISION)
    items = split(claims(path), args.split)

    rows = []
    for item in items:
        source = RetrievedChunk(id="c1", text=item["context"], score=1.0,
                                metadata={"source": "GDPR", "chunk_index": 0})  # fmt: skip
        t0 = time.perf_counter()
        with usage.run_scope(settings):
            r = llm("verifier", "agent_verifier", f"{item['question']}\n\nAnswer to verify:\n{item['claim']} [1]",
                    numbered_context([source]), max_tokens=settings.verify_max_tokens, reserve=0)  # fmt: skip
        if r.text is None:
            verdict, error = "error", r.error or "no reply"
        else:
            verdict, error = ("supported" if verifier_supports(r.text) else "unsupported"), None
        rows.append({"id": item["id"], "label": item["label"], "supported": item["supported"], "verdict": verdict,
                     "error": error, "provider_error": is_provider_error(error),
                     "latency_s": round(time.perf_counter() - t0, 3)})  # fmt: skip

    failed = sum(r["verdict"] == "error" for r in rows)
    meta = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "mode": "verifier-calibration", "dataset": f"hf:{REPO}@{REVISION}/{FILE}", "split": args.split,
        "n_items": len(rows), "llm_chain": [f"{p.name}:{getattr(p, 'model', None)}" for p in chain],
        "profiles": [{"path": p, "sha256": _sha256(p)} for p in args.profile],
        "config_sha256": profile_mod.config_sha256(settings), "verify_max_tokens": settings.verify_max_tokens,
        "errors": failed, "valid": failed / max(len(rows), 1) <= MAX_PROVIDER_ERROR_RATE,
    }  # fmt: skip
    summary = {"overall": scores(rows), "by_label": {
        lab: scores([r for r in rows if r["label"] == lab]) for lab in ("Entailment", "Neutral", "Contradiction")
    }}  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    suffix = "" if meta["valid"] else "-INVALID"
    out = OUT / f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{meta['git_sha'][:7]}-{args.split}{args.label}{suffix}.json"
    out.write_text(json.dumps({"meta": meta, "summary": summary, "items": rows}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
