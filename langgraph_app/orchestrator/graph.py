"""
LangGraph orchestration skeleton (Milestone 1).

Wires a single no-op node so the graph compiles. Subsequent milestones
will replace the identity node with guardrail, router, and agent branches.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .state import GraphState
from guardrails.depressive_check import depressive_guard

# ---------------------------------------------------------------------------
# Optional import of LangGraph runtime dependencies
# ---------------------------------------------------------------------------
# We import the real classes when they are available at runtime. However, during
# documentation builds or in minimal environments these dependencies may be
# absent.  By using the `TYPE_CHECKING` guard we can still provide accurate type
# information to static analyzers (Pylance, mypy) without requiring the
# dependency to be installed at execution time.
if TYPE_CHECKING:  # pragma: no cover
    from langgraph.graph import StateGraph as _StateGraphT
    from langgraph.graph import END as _END_T
    from langgraph.graph import START as _START_T

try:
    from langgraph.graph import StateGraph, END, START
except ImportError:  # documentation builds without runtime deps
    # Provide stub fall-backs so the module remains importable.
    StateGraph = END = START = object  # type: ignore[misc,assignment]


def identity(state: GraphState) -> GraphState:  # noqa: D401
    """Return state unchanged (placeholder node)."""
    return state


def create_graph() -> "_StateGraphT":  # type: ignore[name-defined]
    """Return a compiled LangGraph with a single identity node."""
    sg = StateGraph(GraphState)  # type: ignore[valid-type]
    sg.add_node("start", identity)
    sg.add_node("safety", depressive_guard)
    # Flow: START → safety → start → END
    sg.add_edge(START, "safety")
    sg.add_edge("safety", "start")
    sg.add_edge("start", END)
    return sg.compile()