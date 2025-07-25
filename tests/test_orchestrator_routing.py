"""
Unit tests for LangGraph orchestrator routing logic.

These tests verify that:
1. Text input is routed to the recommendation branch (LLM path).
2. Binary / bytes input is routed to the recognition branch
   (food-detection path).

External dependencies such as the real Claude Bedrock client and vision
models are patched with lightweight stubs so the tests run completely
offline.
"""
from __future__ import annotations

import pytest

from langgraph_app.orchestrator import graph as orch_graph


# ---------------------------------------------------------------------------
# Stubs & monkeypatch fixtures
# ---------------------------------------------------------------------------
def _stub_detect_food(state: orch_graph.GraphState):  # type: ignore[valid-type]
    """Pretend we detected food items; leave response setting to store_entry."""
    state.nutrition_facts = {"apple": {"calories": 52}}
    return state


def _stub_store_entry(state: orch_graph.GraphState):  # type: ignore[valid-type]
    """Pretend DB write succeeded and craft agent response."""
    state.db_record_id = "unit_test_id"
    state.agent_response = "Food logged (unit-test)."
    return state


def _stub_llm_invoke(_self, _prompt: str) -> str:  # noqa: D401
    """Return deterministic LLM output so assertions are stable."""
    return "Here is a stubbed meal recommendation."


@pytest.fixture(autouse=True)
def patch_orchestrator(monkeypatch):
    """
    Replace network / DB calls with local stubs for every test in this module.
    """
    # Patch detect_food & store_entry nodes referenced inside orchestrator.graph
    monkeypatch.setattr(orch_graph, "detect_food", _stub_detect_food, raising=True)
    monkeypatch.setattr(orch_graph, "store_entry", _stub_store_entry, raising=True)

    # Patch ClaudeLLM.invoke (method on the class, not module-level function)
    from langgraph_app.mcp_clients.claude_llm_client import ClaudeLLM

    monkeypatch.setattr(ClaudeLLM, "invoke", _stub_llm_invoke, raising=True)

    yield


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_recommendation_branch():
    """Text input should trigger recommendation branch via LLM."""
    graph = orch_graph.create_graph()
    initial_state = orch_graph.GraphState(user_input="Suggest dinner ideas")
    final_state = graph.invoke(initial_state)

    # Output adapter converts GraphState → dict with only agent_response
    assert final_state["agent_response"] == "Here is a stubbed meal recommendation."


def test_recognition_branch():
    """Bytes input (e.g. image) should trigger recognition branch."""
    graph = orch_graph.create_graph()
    initial_state = orch_graph.GraphState(user_input=b"\x89PNG\x0d\x0a")
    final_state = graph.invoke(initial_state)

    assert final_state["agent_response"] == "Food logged (unit-test)."