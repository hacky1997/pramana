# agent/edges.py
# Routing functions for the Agentic RAG graph.

import utils
from agent.state import AgenticRAGState

logger = utils.get_logger(__name__)


def make_edges(config: dict):
    MAX_REWRITE_LOOPS = config.get("MAX_REWRITE_LOOPS", 2)

    def route_from_domain_checker(state: AgenticRAGState) -> str:
        if state["domain_check"] == "OFF_TOPIC":
            logger.warning("Query classified as OFF_TOPIC - short-circuiting to generator.")
            return "generator_node"
        return "policy_node"

    def route_from_policy(state: AgenticRAGState) -> str:
        return "planner_node"

    def route_from_planner(state: AgenticRAGState) -> str:
        decision = state.get("route_decision", "SIMPLE")
        if decision == "PRECISE":
            return "retriever_node"
        if decision == "COMPLEX":
            return "decomposer_node"
        if decision == "AMBIGUOUS":
            return "expander_node"
        return "expander_node"

    def route_from_grader(state: AgenticRAGState) -> str:
        if state["grader_decision"] == "YES":
            return "generator_node"

        if state["loop_count"] < MAX_REWRITE_LOOPS and state["web_search_count"] == 0:
            return "rewriter_node"

        if state["web_search_count"] == 0:
            logger.warning(
                "Rewrite budget exhausted (loop_count=%s). Routing to WEB SEARCH...",
                state["loop_count"],
            )
            return "web_search_node"

        logger.warning("Web search used and grader still unsatisfied. Forcing generation.")
        return "generator_node"

    def route_from_web_grader(state: AgenticRAGState) -> str:
        return "generator_node"

    return {
        "route_from_domain_checker": route_from_domain_checker,
        "route_from_policy": route_from_policy,
        "route_from_planner": route_from_planner,
        "route_from_grader": route_from_grader,
        "route_from_web_grader": route_from_web_grader,
    }