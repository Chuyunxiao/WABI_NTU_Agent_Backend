"""
LangGraph orchestration skeleton (Milestone 1).

Wires a single no-op node so the graph compiles. Subsequent milestones
will replace the identity node with guardrail, router, and agent branches.
"""

from __future__ import annotations

from .state import GraphState

try:
    from langgraph.graph import StateGraph, END
except ImportError:  # documentation builds without runtime deps
    StateGraph = END = object  # type: ignore


def identity(state: GraphState) -> GraphState:  # noqa: D401
    """Return state unchanged (placeholder node)."""
    return state


def create_graph() -> "StateGraph":
    """Return a compiled LangGraph with a single identity node."""
    sg = StateGraph(GraphState)  # type: ignore[valid-type]
    sg.add_node("start", identity)
    sg.add_edge("start", END)
    return sg.compile()