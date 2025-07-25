"""
LangGraph orchestration skeleton

Wires a single no-op node so the graph compiles. Subsequent milestones
will replace the identity node with guardrail, router, and agent branches.
"""

from __future__ import annotations
from typing import TYPE_CHECKING
from langchain_core.messages import HumanMessage
from .state import GraphState
from guardrails.depressive_check import depressive_guard
from langgraph_app.mcp_clients.claude_llm_client import ClaudeLLM
from langgraph_app.agents.food_recognition.agent import detect_food, store_entry
from langgraph_app import route_intent, db_write_reco

# ---------------------------------------------------------------------------
# Optional import of LangGraph runtime dependencies
# ---------------------------------------------------------------------------
if TYPE_CHECKING:  # pragma: no cover
    from langgraph.graph import StateGraph, END, START

import os
import logging

# Enable DEBUG tracing when env var set so the ">> node.enter" logs surface
if os.getenv("LANGGRAPH_DEBUG") == "1":
    logging.basicConfig(level=logging.DEBUG, format="%(message)s")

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

# ---------------------------------------------------------------------------
# Debug tracing helper
# ---------------------------------------------------------------------------
def _trace(node_name: str):
    """
    Decorator that logs node entry/exit to help diagnose blocking runs seen in
    `langgraph dev` UI. Emits DEBUG lines so they appear in both local stdout
    and LangSmith traces (when enabled).
    """
    def decorator(fn):
        def wrapper(*args, **kwargs):
            logging.debug(">> %s.enter", node_name)
            result = fn(*args, **kwargs)
            logging.debug("<< %s.exit", node_name)
            return result
        return wrapper
    return decorator

# ---------------------------------------------------------------------------
# Helper node: append incoming user input to chat history
# ---------------------------------------------------------------------------
def append_history(state: GraphState) -> GraphState:  # noqa: D401
    """
    Ensure the latest user turn is reflected in both `chat_history` and
    `user_input`.

    When invoked from `langgraph dev` Studio, the incoming state often already
    contains the new `HumanMessage` in `chat_history` and leaves
    `user_input` as `None`. This helper normalises the state so downstream
    routing works regardless of the entry‐point.
    """
    if state.user_input is not None:
        # Normalise Studio-style structured payloads (list of blocks) to plain str
        if isinstance(state.user_input, list):
            first = state.user_input[0] if state.user_input else {}
            if isinstance(first, dict):
                extracted = first.get("text") or first.get("content")
                if extracted:
                    state.user_input = extracted
        # Append to history as plain HumanMessage
        state.chat_history.append(HumanMessage(content=str(state.user_input)))
    elif state.chat_history:
        # Studio path – derive user_input from the last chat message
        last = state.chat_history[-1]
        if hasattr(last, "content"):  # BaseMessage instance
            state.user_input = last.content
        elif isinstance(last, dict):  # serialised dict from Studio
            state.user_input = last.get("content")
    return state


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
    sg.add_node("append_history", _trace("append_history")(append_history))
    sg.add_node("router", _trace("router")(route_intent))

    # LLM node (LangChain 0.3 style invoke)
    llm = ClaudeLLM()
    def llm_node(state: GraphState) -> GraphState:
        """LLM node: always generates a response; downstream guard may overwrite."""
        response = llm.invoke(state.user_input)
        state.agent_response = response
        return state
    sg.add_node("llm", _trace("llm")(llm_node))
    # Post-model guardrail hook
    sg.add_node("post_guard", _trace("post_guard")(depressive_guard))
    # Agent/tool nodes for recognition & persistence
    sg.add_node("detect_food", _trace("detect_food")(detect_food))
    sg.add_node("store_entry", _trace("store_entry")(store_entry))
    sg.add_node("db_write_reco", _trace("db_write_reco")(db_write_reco))

    sg.add_node("output", _trace("output")(to_dict))

    # Edges
    sg.add_edge(START, "append_history")
    sg.add_edge("append_history", "router")

    # Conditional routing based on intent
    sg.add_conditional_edges(
        "router",
        lambda s: s.intent,
        {
            "recognition": "detect_food",
            "recommendation": "llm",
            "exit": "output",
        },
    )

    # Recognition branch
    sg.add_edge("detect_food", "store_entry")
    sg.add_edge("store_entry", "post_guard")
 
    # Recommendation branch
    sg.add_edge("llm", "db_write_reco")
    sg.add_edge("db_write_reco", "post_guard")
 
    # Guard executes once before any response is returned
    sg.add_edge("post_guard", "output")

    # End
    sg.add_edge("output", END)

    return sg.compile()