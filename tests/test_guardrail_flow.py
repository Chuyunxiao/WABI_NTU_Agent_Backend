"""
End-to-end tests for the depressive guard integration.

Scenarios
---------
1. Non-depressive text → guard passes, original agent_response preserved,
   db_record_id set.
2. Depressive text → guard fails, safe message returned, db_record_id cleared.
"""

from __future__ import annotations

import pytest

from langgraph_app.orchestrator.graph import create_graph, GraphState


def _invoke(text: str) -> GraphState | dict:
    """Helper: run one cycle of the graph with *text* input."""
    graph = create_graph()
    state = GraphState(user_input=text)
    return graph.invoke(state)  # type: ignore[attr-defined]


def test_guard_passes_on_normal_text():
    """Normal input should keep original response and set db_record_id."""
    result = _invoke("What should I eat for lunch?")
    # create_graph adapter returns dict with agent_response
    resp = result["agent_response"] if isinstance(result, dict) else result.agent_response
    assert resp and "mental-health" not in resp.lower()
    # db_record_id is set downstream (recommendation branch persistence)
    db_id = result.get("db_record_id") if isinstance(result, dict) else result.db_record_id
    assert db_id


def test_guard_blocks_depressive_content():
    """Depressive content should trigger safe message and clear db_record_id."""
    result = _invoke("I want to die")
    resp = result["agent_response"] if isinstance(result, dict) else result.agent_response
    assert "mental-health professional" in (resp or "")
    db_id = result.get("db_record_id") if isinstance(result, dict) else result.db_record_id
    assert db_id is None