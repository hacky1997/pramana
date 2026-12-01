# agent/edges.py
# Routing functions for the Agentic RAG graph. The rewrite loop is bounded by
# MAX_REWRITE_LOOPS and web search runs at most once, so every run terminates.

from collections.abc import Callable

from legal_rag.agent.state import AgenticRAGState
from legal_rag.obs.logging import get_logger
from legal_rag.settings import Settings

logger = get_logger(__name__)


def make_edges(config: Settings) -> dict[str, Callable[[AgenticRAGState], str]]:
    max_rewrite_loops = int(config.max_rewrite_loops)
    web_enabled = bool(config.web_search_enabled)

    def route_from_domain_checker(state: AgenticRAGState) -> str:
        if state.get("domain_check") == "OFF_TOPIC":
            logger.warning("Query classified as OFF_TOPIC - short-circuiting to generator.")
            return "generator_node"
        return "policy_node"

    def route_from_planner(state: AgenticRAGState) -> str:
        decision = state.get("route_decision", "SIMPLE")
        if decision == "PRECISE":
            return "retriever_node"
        if decision == "COMPLEX":
            return "decomposer_node"
        return "expander_node"

    def route_from_grader(state: AgenticRAGState) -> str:
        if state.get("grader_decision") == "YES":
            return "generator_node"
        loops = int(state.get("loop_count", 0))
        searched = int(state.get("web_search_count", 0)) > 0
        if loops < max_rewrite_loops and not searched:
            return "rewriter_node"
        if web_enabled and not searched:
            logger.warning("Rewrite budget exhausted (loop_count=%s). Routing to WEB SEARCH...", loops)
            return "web_search_node"
        logger.warning("Retrieval budget exhausted and grader still unsatisfied. Forcing generation.")
        return "generator_node"

    return {
        "route_from_domain_checker": route_from_domain_checker,
        "route_from_planner": route_from_planner,
        "route_from_grader": route_from_grader,
    }
