"""
Command-line entry point:  `legal-rag ingest` | `legal-rag index …` | `legal-rag chat` | `legal-rag serve`.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from legal_rag.obs.logging import configure_logging, get_logger, warn_removed_settings
from legal_rag.settings import Settings, get_settings

logger = get_logger(__name__)

CHUNKING_CHOICES = ["fixed", "recursive", "sentence", "semantic", "page_aware", "llm_boundary"]
TEMPLATE_CHOICES = ["default_qa", "chain_of_thought_legal", "summarize_statute", "compare_clauses"]


def cmd_ingest(args: argparse.Namespace, settings: Settings) -> None:
    from legal_rag.ingest.pipeline import CorpusMismatchError, run_ingest
    from legal_rag.retrieval.registry import IndexBusyError, IndexConfigError

    try:
        run_ingest(settings, strategy=args.strategy, chunk_size=args.chunk_size, overlap=args.overlap,
                   force=args.force, index=getattr(args, "index", None))  # fmt: skip
    except (CorpusMismatchError, IndexConfigError, IndexBusyError) as exc:
        raise SystemExit(f"ingest refused: {exc}") from exc


def cmd_index(args: argparse.Namespace, settings: Settings) -> None:
    """legal-rag index build | eval NAME | promote NAME | rollback | list | gc."""
    from rich.console import Console
    from rich.table import Table

    from legal_rag.ingest import versions
    from legal_rag.ingest.pipeline import CorpusMismatchError
    from legal_rag.retrieval.registry import IndexBusyError, IndexConfigError

    console = Console()
    try:
        if args.action == "build":
            report = versions.build(settings)
            console.print(f"Built {report.index}. Next: `legal-rag index eval {report.index}`, then "
                          f"`legal-rag index promote {report.index}`.", markup=False)  # fmt: skip
        elif args.action == "eval":
            record = versions.evaluate(settings, args.name, args.dataset, args.subset)
            console.print(f"{args.name}: {json.dumps(record['summary'])}", markup=False)
        elif args.action == "promote":
            if args.skip_eval and not args.reason:
                raise SystemExit("--skip-eval needs --reason (it is recorded in the registry)")
            previous = versions.promote(settings, args.name, skip_eval_reason=args.reason if args.skip_eval else None)
            console.print(f"Active index: {args.name} (was {previous}). A running server switches on its "
                          "next request.", markup=False)  # fmt: skip
        elif args.action == "rollback":
            console.print(f"Active index: {versions.rollback(settings)}", markup=False)
        elif args.action == "gc":
            removed = versions.gc(settings, args.keep)
            console.print(f"Removed {len(removed)} version(s): {', '.join(removed) or '-'}", markup=False)
        else:
            table = Table(title="Index versions")
            rows = versions.describe(settings)
            table.add_column("name", overflow="fold")  # names are typed back into promote/eval: never cut
            for col in ("status", "model", "chunking", "chunks", "docs", "hit@5", "created_at"):
                table.add_column(col)
            for row in rows:
                table.add_row(*["" if v is None else str(v) for v in row.values()])
            console.print(table)
    except (IndexConfigError, IndexBusyError, CorpusMismatchError) as exc:
        raise SystemExit(f"index {args.action} refused: {exc}") from exc


def cmd_chat(args: argparse.Namespace, settings: Settings) -> None:
    from rich.console import Console
    from rich.panel import Panel
    from rich.text import Text

    from legal_rag.agent.graph import create_agentic_rag_graph
    from legal_rag.llm.prompts import load_prompt_templates
    from legal_rag.llm.providers import get_provider
    from legal_rag.memory.store import MemoryManager
    from legal_rag.obs import tracing
    from legal_rag.retrieval.store import open_index

    console = Console()
    if backends := tracing.setup(settings):
        console.print(f"[cyan]Tracing on: {', '.join(backends)}[/cyan]")
    console.print("[cyan]Loading embedding model…[/cyan]")
    embedder, collection = open_index(settings)
    console.print(f"[green]✔ Index '{collection.name}' ({collection.count()} chunks)[/green]", markup=True)
    provider = get_provider(settings)
    console.print(f"[cyan]LLM provider: {provider.name}[/cyan]")
    from legal_rag.retrieval.retriever import build_retriever

    retriever = build_retriever(settings, collection, embedder, persistent=True)
    agent_app = create_agentic_rag_graph(settings, collection, embedder, load_prompt_templates(), retriever)

    console.print(
        Panel(Text("⚖  Agentic Legal RAG\nType your question. 'exit' to quit.", justify="center"), style="bold blue")
    )
    memory = MemoryManager(
        db_path=str(settings.memory_db_path),
        profile_id=settings.memory_profile_id,
        recent_turns=settings.memory_recent_turns,
        max_facts=settings.memory_max_facts,
        enabled=settings.memory_enabled,
    )

    trace = tracing.TraceInfo(user_id=f"cli:{memory.profile_id}", session_id=memory.session_id, tags=("cli",),
                              metadata={"index": collection.name})  # fmt: skip
    try:
        _chat_loop(console, args, settings, agent_app, memory, trace)
    finally:
        tracing.shutdown()


def _chat_loop(console: Any, args: argparse.Namespace, settings: Settings, agent_app: Any, memory: Any,
               trace: Any) -> None:  # fmt: skip
    from legal_rag.agent.graph import run_query
    from legal_rag.agent.state import build_initial_state

    while True:
        try:
            query = console.input("[bold green]You:[/bold green] ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if not query or query.lower() in ("exit", "quit", "q"):
            break

        memory_action = memory.capture_explicit_memory_request(query)
        if memory_action:
            console.print(f"\n[bold yellow]Assistant:[/bold yellow] {memory_action['message']}\n", markup=False)
            memory.add_turn("user", query, metadata={"type": "memory_command"})
            memory.add_turn("assistant", memory_action["message"], metadata={"type": "memory_command"})
            continue

        t0 = time.time()
        state = build_initial_state(
            query,
            resolved_query=memory.resolve_query(query),
            template_name=args.template,
            top_k=args.top_k,
            hybrid=args.hybrid,
            rerank=args.rerank,
            memory_context=memory.build_context(query),
            chat_history=memory.history_text(),
            session_id=memory.session_id,
            profile_id=memory.profile_id,
        )
        console.print("[dim italic]Agent is thinking...[/dim italic]")
        final = run_query(agent_app, state, settings, trace)
        latency = time.time() - t0

        console.print("\n[bold yellow]Assistant:[/bold yellow]")
        console.print(final["generation"], markup=False)
        if final.get("error"):
            console.print(f"⚠ {final['error']}", style="red", markup=False)
        for c in final.get("citations", []):
            console.print(f"  [{c['n']}] {c['source']} #{c['chunk_index']}", style="cyan", markup=False)
        u = final["usage"]
        console.print(
            f"path {final.get('path')} ({final.get('route_reason')}) | verdict {final.get('verdict')} | "
            f"{latency:.1f}s | {u['llm_calls']} LLM calls | {final.get('llm_provider', '?')}\n",
            style="dim",
            markup=False,
        )
        memory.record_user_and_assistant_turn(
            user_text=query, assistant_text=final["generation"], metadata={"latency": round(latency, 2)}
        )


def cmd_serve(args: argparse.Namespace, settings: Settings) -> None:
    import uvicorn

    # log_config=None: uvicorn's loggers go through our structured logging setup.
    uvicorn.run(
        "legal_rag.api.app:app", host=args.host or settings.host, port=args.port or settings.port, log_config=None
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="legal-rag", description="Agentic Legal RAG")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Index the corpus into Chroma")
    p_ingest.add_argument("--strategy", choices=CHUNKING_CHOICES, default=None)
    p_ingest.add_argument("--chunk-size", type=int, default=None, dest="chunk_size")
    p_ingest.add_argument("--overlap", type=int, default=None)
    p_ingest.add_argument("--force", action="store_true", help="rebuild the target index version from scratch")
    p_ingest.add_argument("--index", default=None, help="index version to update (default: the active one)")

    p_index = sub.add_parser("index", help="Index versions: build, eval, promote, rollback, list, gc")
    acts = p_index.add_subparsers(dest="action", required=True)
    acts.add_parser("build", help="Build the index the current settings describe (does not switch to it)")
    p_eval = acts.add_parser("eval", help="Measure a version on the retrieval eval set")
    p_eval.add_argument("name")
    p_eval.add_argument("--dataset", default=None, help="default: INDEX_EVAL_DATASET")
    p_eval.add_argument("--subset", default=None, help="file of item ids; default: INDEX_EVAL_SUBSET")
    p_promote = acts.add_parser("promote", help="Switch to a version if it passes the quality gate")
    p_promote.add_argument("name")
    p_promote.add_argument("--skip-eval", action="store_true", dest="skip_eval")
    p_promote.add_argument("--reason", default=None)
    acts.add_parser("rollback", help="Switch back to the previous version")
    acts.add_parser("list", help="List versions")
    p_gc = acts.add_parser("gc", help="Delete old versions")
    p_gc.add_argument("--keep", type=int, default=None, help="versions to keep besides the active one")

    p_chat = sub.add_parser("chat", help="Interactive chat in the terminal")
    p_chat.add_argument("--top-k", type=int, default=None, dest="top_k")
    p_chat.add_argument("--template", default="default_qa", choices=TEMPLATE_CHOICES)
    p_chat.add_argument("--rerank", action="store_true")
    p_chat.add_argument("--hybrid", action="store_true")

    p_serve = sub.add_parser("serve", help="Run the web API + UI")
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)

    args = parser.parse_args(argv)
    settings = get_settings()
    log_file = settings.log_file or (Path("logs/cli.log") if args.command == "chat" else None)
    configure_logging(settings.log_level, settings.log_format, log_file)
    if args.command != "serve":  # the server warns at its own start-up
        warn_removed_settings()
    {"ingest": cmd_ingest, "index": cmd_index, "chat": cmd_chat, "serve": cmd_serve}[args.command](args, settings)


if __name__ == "__main__":
    main()
