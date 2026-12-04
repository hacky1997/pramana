"""
Command-line entry point:  `legal-rag ingest` | `legal-rag chat` | `legal-rag serve`.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from pathlib import Path

from legal_rag.obs.logging import configure_logging, get_logger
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


def cmd_chat(args: argparse.Namespace, settings: Settings) -> None:
    from rich.console import Console
    from rich.panel import Panel
    from rich.text import Text

    from legal_rag.agent.graph import create_agentic_rag_graph, run_query
    from legal_rag.agent.state import build_initial_state
    from legal_rag.llm.prompts import load_prompt_templates
    from legal_rag.llm.providers import get_provider
    from legal_rag.memory.store import MemoryManager
    from legal_rag.retrieval.store import open_index

    console = Console()
    console.print("[cyan]Loading embedding model…[/cyan]")
    embedder, collection = open_index(settings)
    console.print(f"[green]✔ Index '{collection.name}' ({collection.count()} chunks)[/green]", markup=True)
    provider = get_provider(settings)
    console.print(f"[cyan]LLM provider: {provider.name}[/cyan]")
    agent_app = create_agentic_rag_graph(settings, collection, embedder, load_prompt_templates())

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
        final = run_query(agent_app, state, settings)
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
    {"ingest": cmd_ingest, "chat": cmd_chat, "serve": cmd_serve}[args.command](args, settings)


if __name__ == "__main__":
    main()
