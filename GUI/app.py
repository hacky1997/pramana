"""
GUI/app.py - PySimpleGUI chatbot interface for the Legal RAG system.

This version routes queries through the Agentic RAG graph so the selected
template truly controls generation.
"""

from __future__ import annotations

import threading
import time

import PySimpleGUI as sg

import utils
from agent.graph import create_agentic_rag_graph
from generate.generator import load_generator, load_prompt_templates
from ingest.generate_embeddings import load_embedding_model
from retrieve.retriever import load_collection

logger = utils.get_logger(__name__)

_resources = {}


def _load_models_thread(config, window):
    window.write_event_value("-MODEL-STATUS-", "Loading embedding model…")
    try:
        embed_model, embed_tok = load_embedding_model(
            config["EMBEDDING_MODEL"], config["DEVICE"]
        )
        window.write_event_value("-MODEL-STATUS-", "Loading generator client…")
        load_generator(config["GENERATION_MODEL"], config["DEVICE"])
        collection = load_collection(config)
        templates = load_prompt_templates("prompt_templates.json")
        agent_app = create_agentic_rag_graph(
            config, collection, embed_model, embed_tok, templates
        )
        _resources.update(
            {
                "embed_model": embed_model,
                "embed_tok": embed_tok,
                "collection": collection,
                "templates": templates,
                "agent_app": agent_app,
                "config": config,
            }
        )
        window.write_event_value("-MODELS-READY-", True)
    except Exception as exc:
        window.write_event_value("-MODEL-STATUS-", f"Error loading models: {exc}")


def build_layout():
    settings_col = sg.Frame(
        "Settings",
        [
            [sg.Text("Top-K:"), sg.Slider(range=(1, 10), default_value=5, orientation="h", size=(20, 15), key="-TOPK-")],
            [
                sg.Text("Template:"),
                sg.Combo(
                    ["default_qa", "chain_of_thought_legal", "summarize_statute", "compare_clauses"],
                    default_value="default_qa",
                    size=(28, 1),
                    key="-TEMPLATE-",
                    readonly=True,
                ),
            ],
            [sg.Checkbox("Use hybrid retrieval", default=True, key="-HYBRID-")],
            [sg.Checkbox("Force BM25 re-rank", default=False, key="-RERANK-")],
        ],
    )

    layout = [
        [
            sg.Multiline(
                size=(90, 28),
                key="-OUTPUT-",
                disabled=True,
                autoscroll=True,
                font="Courier 11",
                background_color="#1e1e2e",
                text_color="#cdd6f4",
            )
        ],
        [
            sg.InputText("", key="-QUERY-", size=(65, 1), font="Courier 12"),
            sg.Button("Ask", bind_return_key=True, button_color=("#1e1e2e", "#89b4fa"), key="-ASK-", disabled=True),
            sg.Button("Clear", key="-CLEAR-"),
            sg.Button("Exit", key="-EXIT-"),
        ],
        [settings_col],
        [sg.StatusBar("Initialising…", size=(90, 1), key="-STATUS-")],
    ]
    return layout


def launch():
    config = utils.load_env()
    utils.ensure_dirs(config)

    sg.theme("DarkBlue14")
    window = sg.Window(
        "⚖ Legal RAG Assistant",
        build_layout(),
        resizable=True,
        finalize=True,
    )
    window["-STATUS-"].update("Loading models in background…")

    t = threading.Thread(target=_load_models_thread, args=(config, window), daemon=True)
    t.start()

    while True:
        event, values = window.read(timeout=100)

        if event in (sg.WIN_CLOSED, "-EXIT-"):
            break

        if event == "-MODEL-STATUS-":
            window["-STATUS-"].update(values[event])

        if event == "-MODELS-READY-":
            window["-STATUS-"].update("Models loaded. Ready.")
            window["-ASK-"].update(disabled=False)

        if event == "-CLEAR-":
            window["-OUTPUT-"].update("")

        if event == "-ASK-":
            query = values["-QUERY-"].strip()
            if not query:
                window["-STATUS-"].update("⚠ Please enter a question.")
                continue
            if not _resources:
                window["-STATUS-"].update("⚠ Models not loaded yet.")
                continue

            window["-STATUS-"].update("Thinking…")
            window["-ASK-"].update(disabled=True)
            window.refresh()

            t0 = time.time()
            top_k = int(values["-TOPK-"])
            template = values["-TEMPLATE-"]
            force_hybrid = bool(values["-HYBRID-"])
            force_rerank = bool(values["-RERANK-"])

            try:
                initial_state = {
                    "original_query": query,
                    "current_query": query,
                    "sub_queries": [],
                    "retrieved_chunks": [],
                    "generation": "",
                    "loop_count": 0,
                    "web_search_count": 0,
                    "route_decision": "",
                    "grader_decision": "",
                    "domain_check": "",
                    "template_name": template,
                    "answer_style": "normal",
                    "retrieval_mode": "hybrid" if force_hybrid else "auto",
                    "top_k": top_k,
                    "hybrid_alpha": 0.6,
                    "force_rerank": force_rerank,
                }

                final_state = _resources["agent_app"].invoke(initial_state)
                latency = time.time() - t0

                sources = [
                    f"{chunk.metadata.get('source', '?')} (chunk {chunk.metadata.get('chunk_index', '?')})"
                    for chunk in final_state.get("retrieved_chunks", [])
                ]
                unique_sources = list(dict.fromkeys(sources))

                output_block = (
                    f"Q: {query}\n\n"
                    f"A: {final_state.get('generation', '')}\n\n"
                    f"[Sources: {', '.join(unique_sources) if unique_sources else 'None'}]\n"
                    + "─" * 60 + "\n"
                )
                window["-OUTPUT-"].print(output_block)
                window["-STATUS-"].update(f"Done in {latency:.2f}s")
            except Exception as exc:
                window["-OUTPUT-"].print(f"Error: {exc}\n")
                window["-STATUS-"].update(f"Error: {exc}")
            finally:
                window["-QUERY-"].update("")
                window["-ASK-"].update(disabled=False)

    window.close()


if __name__ == "__main__":
    launch()