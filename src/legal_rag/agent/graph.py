# agent/graph.py
# Orchestration layer for the Agentic RAG graph.

from langgraph.graph import END, StateGraph

from legal_rag.agent.edges import make_edges
from legal_rag.agent.fast_path import make_nodes
from legal_rag.agent.state import AgenticRAGState
from legal_rag.obs.logging import get_logger
from legal_rag.settings import Settings

logger = get_logger(__name__)


def create_agentic_rag_graph(
    config: Settings,
    collection,
    embed_model,
    embed_tokenizer,
    templates: dict,
):
    nodes = make_nodes(config, collection, embed_model, embed_tokenizer, templates)
    edges = make_edges(config)

    workflow = StateGraph(AgenticRAGState)

    for name, fn in nodes.items():
        workflow.add_node(name, fn)

    workflow.set_entry_point("domain_checker_node")

    workflow.add_conditional_edges(
        "domain_checker_node",
        edges["route_from_domain_checker"],
        {
            "policy_node": "policy_node",
            "generator_node": "generator_node",
        },
    )

    workflow.add_edge("policy_node", "planner_node")

    workflow.add_conditional_edges(
        "planner_node",
        edges["route_from_planner"],
        {
            "retriever_node": "retriever_node",
            "decomposer_node": "decomposer_node",
            "expander_node": "expander_node",
        },
    )

    workflow.add_edge("decomposer_node", "retriever_node")
    workflow.add_edge("expander_node", "retriever_node")
    workflow.add_edge("retriever_node", "grader_node")

    workflow.add_conditional_edges(
        "grader_node",
        edges["route_from_grader"],
        {
            "generator_node": "generator_node",
            "rewriter_node": "rewriter_node",
            "web_search_node": "web_search_node",
        },
    )

    workflow.add_edge("rewriter_node", "retriever_node")
    workflow.add_edge("web_search_node", "web_grader_node")

    workflow.add_edge("web_grader_node", "generator_node")

    workflow.add_edge("generator_node", END)

    app = workflow.compile()
    logger.info("Agentic RAG graph compiled successfully.")
    return app
