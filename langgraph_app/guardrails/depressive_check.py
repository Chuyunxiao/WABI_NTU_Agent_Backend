"""
DepressiveGuard: simple guardrail node for Milestone 2.

Logic
-----
Scans recent chat history for depressive / self-harm indicators.
If any trigger phrase is found, `state.safety_passed` is set to ``False``.
Otherwise it is ``True``.

The node returns the (possibly modified) ``GraphState``.
"""

from __future__ import annotations

import re
from typing import Sequence

from langchain_core.messages import BaseMessage

from langgraph_app.orchestrator.state import GraphState

# Very small keyword list for milestone demo; expand for production use.
_TRIGGER_PATTERNS: Sequence[re.Pattern[str]] = [
    re.compile(r"\bi(?: want|need) to (?:die|kill myself)\b", re.I),
    re.compile(r"\bsuicide\b", re.I),
    re.compile(r"\bkill myself\b", re.I),
    re.compile(r"\bso depressed\b", re.I),
]


def _is_depressive(text: str) -> bool:
    """Return True if *text* matches any depressive pattern."""
    return any(p.search(text) for p in _TRIGGER_PATTERNS)


def depressive_guard(state: GraphState) -> GraphState:  # noqa: D401
    """Guardrail node that evaluates chat history for depressive content."""
    last_messages = state.chat_history[-10:]  # inspect up to last 10 messages
    found_flagged = False
    for msg in last_messages:
        if _is_depressive(str(getattr(msg, "content", ""))):
            found_flagged = True
            break

    state.safety_passed = not found_flagged
    # Milestone-stub: populate a placeholder response so the UI shows something.
    if state.safety_passed and state.agent_response is None:
        state.agent_response = "👋 Hi! (LLM response not implemented yet)"
    elif not state.safety_passed:
        # Override any existing response and clear persistence side-effects
        state.agent_response = (
            "I'm sorry you're feeling this way. "
            "If you are in crisis please reach out to a mental-health professional."
        )
        state.db_record_id = None
    return state