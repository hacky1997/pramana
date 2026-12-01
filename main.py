from __future__ import annotations

import argparse
import sys
import time

import utils
from agent.graph import create_agentic_rag_graph
from generate.generator import load_generator, load_prompt_templates
from ingest.generate_embeddings import load_embedding_model
from ingest.ingest_data import run_ingest
from retrieve.retriever import load_collection
from memory.memory import MemoryManager

logger = utils.get_logger(__name__)


def _normalise_config(config: dict) -> dict:
    """
    Make older/newer config names work together.
    """
    # Vector DB path aliases
    vector_db_dir = (
        config.get("CHROMA_DB_DIR")
        or config.get("VECTOR_DB_DIR")
        or "vector_db"
    )
    config["CHROMA_DB_DIR"] = vector_db_dir
    config["VECTOR_DB_DIR"] = vector_db_dir

    # Local Qwen model path aliases
    local_qwen_dir = (
        config.get("LOCAL_QWEN_MODEL_DIR")
        or config.get("GENERATION_MODEL")
        or config.get("GENAI_MODEL")
        or "./Qwen2.5-1.5B-Instruct"
    )
    config["LOCAL_QWEN_MODEL_DIR"] = local_qwen_dir
    config["GENERATION_MODEL"] = local_qwen_dir
    config["GENAI_MODEL"] = local_qwen_dir

    # Safe defaults
    config.setdefault("DEVICE", "cpu")
    config.setdefault("CHROMA_COLLECTION_NAME", "legal_rag")
    return config


def cmd_ingest(args, config):
    run_ingest(
        strategy=args.strategy,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        force=args.force,
        config=config,
    )


def cmd_chat(args, config):
    from rich.console import Console
    from rich.panel import Panel
    from rich.text import Text

    from memory.memory import MemoryManager

    console = Console()

    corpus_files = utils.list_corpus_files(config["CORPUS_DIR"])
    if not corpus_files:
        console.print("[yellow]⚠  Corpus directory is empty. Answers may be poor.[/yellow]")

    try:
        collection = load_collection(config)
        console.print(
            f"[green]✔  Collection '{config['CHROMA_COLLECTION_NAME']}' loaded "
            f"({collection.count()} documents).[/green]"
        )
    except RuntimeError as exc:
        console.print(f"[red]✗  {exc}[/red]")
        sys.exit(1)

    console.print("[cyan]Loading embedding model…[/cyan]")
    embed_model, embed_tokenizer = load_embedding_model(
        config["EMBEDDING_MODEL"], config["DEVICE"]
    )

    console.print("[cyan]Loading local generator…[/cyan]")
    load_generator(config["GENERATION_MODEL"], config["DEVICE"])

    templates = load_prompt_templates("prompt_templates.json")

    console.print("[cyan]Compiling Agentic Graph...[/cyan]")
    agent_app = create_agentic_rag_graph(
        config, collection, embed_model, embed_tokenizer, templates
    )

    console.print(
        Panel(
            Text(
                "⚖  Agentic Legal RAG Assistant\nType your question. Type 'exit' to quit.",
                justify="center",
            ),
            style="bold blue",
        )
    )

    questions_asked = 0
    total_latency = 0.0

    memory = MemoryManager(
        db_path=config.get("MEMORY_DB_PATH", "memory/memory.db"),
        profile_id=config.get("MEMORY_PROFILE_ID", "default"),
        recent_turns=int(config.get("MEMORY_RECENT_TURNS", 4)),
        enabled=str(config.get("MEMORY_ENABLED", "true")).lower() == "true",
    )

    while True:
        try:
            query = console.input("[bold green]You:[/bold green] ").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if not query or query.lower() in ("exit", "quit", "q"):
            break

        # Handle explicit memory commands like:
        # "remember that my preferred template is default_qa"
        memory_action = memory.capture_explicit_memory_request(query)
        if memory_action:
            console.print(f"\n[bold yellow]Assistant:[/bold yellow] {memory_action['message']}\n")
            memory.add_turn("user", query, metadata={"type": "memory_command"})
            memory.add_turn("assistant", memory_action["message"], metadata={"type": "memory_command"})
            continue

        t0 = time.time()

        resolved_query = memory.resolve_query(query)
        memory_context = memory.build_context(query)

        initial_state = {
            "original_query": query,
            "current_query": resolved_query,
            "sub_queries": [],
            "retrieved_chunks": [],
            "generation": "",
            "loop_count": 0,
            "web_search_count": 0,
            "route_decision": "",
            "grader_decision": "",
            "domain_check": "",
            "template_name": args.template,
            "answer_style": "normal",
            "retrieval_mode": "hybrid" if args.hybrid else "auto",
            "top_k": args.top_k,
            "hybrid_alpha": 0.6,
            "force_rerank": args.rerank,
            "memory_context": memory_context,
            "session_id": memory.session_id,
            "profile_id": memory.profile_id,
        }

        console.print("[dim italic]Agent is thinking...[/dim italic]")
        final_state = agent_app.invoke(initial_state)

        latency = time.time() - t0
        total_latency += latency
        questions_asked += 1

        console.print(f"\n[bold yellow]Assistant:[/bold yellow] {final_state['generation']}\n")

        sources = [
            f"{chunk.metadata.get('source', '?')} (chunk #{chunk.metadata.get('chunk_index', '?')})"
            for chunk in final_state.get("retrieved_chunks", [])
        ]
        unique_sources = list(dict.fromkeys(sources))

        console.print(
            f"[dim]Sources: {', '.join(unique_sources)} | "
            f"Latency: {latency:.2f}s | "
            f"Loops: {final_state.get('loop_count', 0)}[/dim]\n"
        )

        memory.record_user_and_assistant_turn(
            user_text=query,
            assistant_text=final_state["generation"],
            metadata={
                "template": args.template,
                "top_k": args.top_k,
                "latency": round(latency, 2),
            },
        )

    avg_latency = total_latency / max(questions_asked, 1)
    console.print(
        f"\n[bold]Session summary:[/bold] {questions_asked} question(s) asked. "
        f"Avg latency: {avg_latency:.2f}s"
    )


def main():
    config = utils.load_env()
    config = _normalise_config(config)
    utils.ensure_dirs(config)

    parser = argparse.ArgumentParser(description="Legal RAG Pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Ingest corpus into ChromaDB")
    p_ingest.add_argument(
        "--strategy",
        default="recursive",
        choices=["fixed", "recursive", "sentence", "semantic", "page_aware", "llm_boundary"],
    )
    p_ingest.add_argument("--chunk-size", type=int, default=256, dest="chunk_size")
    p_ingest.add_argument("--overlap", type=int, default=32)
    p_ingest.add_argument("--force", action="store_true")

    p_chat = sub.add_parser("chat", help="Interactive RAG chat")
    p_chat.add_argument("--top-k", type=int, default=5, dest="top_k")
    p_chat.add_argument(
        "--template",
        default="default_qa",
        choices=[
            "default_qa",
            "chain_of_thought_legal",
            "summarize_statute",
            "compare_clauses",
        ],
    )
    p_chat.add_argument("--rerank", action="store_true")
    p_chat.add_argument("--hybrid", action="store_true")

    args = parser.parse_args()

    if args.command == "ingest":
        cmd_ingest(args, config)
    elif args.command == "chat":
        cmd_chat(args, config)


if __name__ == "__main__":
    main()