"""
GraphState dataclass for the LangGraph nutrition-orchestrator.

Milestone 1: core state schema (no business logic yet).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

from langchain_core.messages import BaseMessage


@dataclass
class GraphState:
    """
    Central state object passed between LangGraph nodes.

    Attributes
    ----------
    chat_history:
        Rolling list of the last N chat messages.
    user_input:
        Raw user payload: text or image bytes/URL.
    safety_passed:
        Result from guardrail (None until evaluated).
    intent:
        Router-selected branch (None until evaluated).
    nutrition_facts:
        Nutrition data produced by tools or agents.
    db_record_id:
        Identifier returned by persistence layer.
    agent_response:
        Final string returned to the user.
    """

    chat_history: List[BaseMessage] = field(default_factory=list)
    user_input: Any = None
    safety_passed: Optional[bool] = None
    intent: Optional[Literal["recognition", "recommendation", "exit"]] = None
    nutrition_facts: Optional[Dict[str, Any]] = None
    db_record_id: Optional[str] = None
    agent_response: Optional[str] = None