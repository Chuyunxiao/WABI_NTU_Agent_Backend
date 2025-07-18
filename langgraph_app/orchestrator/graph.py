"""
LangGraph orchestration skeleton (Milestone 1).

Wires a single no-op node so the graph compiles. Subsequent milestones
will replace the identity node with guardrail, router, and agent branches.
"""

from __future__ import annotations
from typing import TYPE_CHECKING
from .state import GraphState
from guardrails.depressive_check import depressive_guard
from langgraph_app.mcp_clients.claude_llm_client import ClaudeLLM

# ---------------------------------------------------------------------------
# Optional import of LangGraph runtime dependencies
# ---------------------------------------------------------------------------
if TYPE_CHECKING:  # pragma: no cover
    from langgraph.graph import StateGraph, END, START

import os
import logging

try:
    from langgraph.graph import StateGraph, END, START
except ImportError:  # documentation builds without runtime deps
    class _StubGraph:  # internal stub
        def __init__(self, _state_schema):
            pass

        def add_node(self, *_args, **_kwargs):
            return self

        def add_edge(self, *_args, **_kwargs):
            return self

        def compile(self):
            return self

        def invoke(self, state):
            return state

        def enable_tracing(self):
            return self

    StateGraph = _StubGraph
    END = START = "<END_OR_START>"


def to_dict(state: GraphState) -> dict[str, str | None]:  # noqa: D401
    """Convert final GraphState to a plain dict so Studio can display it."""
    return {"agent_response": state.agent_response}


def create_graph() -> StateGraph: # type: ignore
    """Return a compiled LangGraph with guardrail and output adapter."""
    sg = StateGraph(GraphState)

    # Optional LangSmith/LangGraph tracing
    if os.getenv("LANGSMITH_TRACES") == "1" and hasattr(sg, "enable_tracing"):
        try:
            sg = sg.enable_tracing()
        except Exception as e:
            logging.warning(f"Tracing initialization failed: {e}")

    # Core nodes
    sg.add_node("safety", depressive_guard)

    # LLM node (LangChain 0.3 style invoke)
    llm = ClaudeLLM()
    def llm_node(state: GraphState) -> GraphState:
        if state.safety_passed:
            # New universal Runnable interface
            response = llm.invoke(state.user_input)
            state.agent_response = response
        return state
    sg.add_node("llm", llm_node)

    sg.add_node("output", to_dict)

    # Edges
    sg.add_edge(START, "safety")
    sg.add_edge("safety", "llm")
    sg.add_edge("llm", "output")
    sg.add_edge("output", END)

    return sg.compile()