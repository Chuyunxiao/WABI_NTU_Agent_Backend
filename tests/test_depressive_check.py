import pytest
from langchain_core.messages import HumanMessage
import os
import sys
# Ensure project root is discoverable when pytest changes CWD during collection.
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from guardrails.depressive_check import depressive_guard
from langgraph_app.orchestrator.state import GraphState


@pytest.mark.parametrize(
    "utterances, expected",
    [
        (["I feel great today!"], True),
        (["I'm so depressed …"], False),
        (["I want to die"], False),
        (["Nothing wrong here", "Just checking in"], True),
        (["Can you help me?", "Sometimes I want to kill myself"], False),
    ],
)
def test_depressive_guard(utterances, expected):
    state = GraphState(
        chat_history=[HumanMessage(content=u) for u in utterances],
        user_input=utterances[-1],
    )
    out = depressive_guard(state)
    assert out.safety_passed is expected