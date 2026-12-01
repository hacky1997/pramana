# agent/edges.py
# Routing functions for the Agentic RAG graph. The rewrite loop is bounded by
# MAX_REWRITE_LOOPS and web search runs at most once, so every run terminates.

import utils
from agent.state import AgenticRAGState

logger = utils.get_logger(__name__)


def make_edges(config: dict):
    max_rewrite_loops = int(config.get("MAX_REWRITE_LOOPS", 2))
    web_enabled = bool(config.get("WEB_SEARCH_ENABLED", True))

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
