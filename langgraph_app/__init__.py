"""
LangGraph demo package: Orchestrator with guardrail, intent router, recognition and recommendation branches.

All logic is placeholder; replace with real implementation.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Literal, Optional, Any

# LangChain / LangGraph imports (ensure these are installed)
try:
    from langgraph.graph import StateGraph, END
    from langchain_core.messages import BaseMessage
    from langchain_core.runnables import Runnable
except ImportError:
    # Allows docs to build without runtime deps
    StateGraph = END = BaseMessage = Runnable = object  # type: ignore

# ---------------------------------------------------------------------------
# State definition
# ---------------------------------------------------------------------------
@dataclass
class GraphState:
    chat_history: List["BaseMessage"] = field(default_factory=list)
    user_input: Any = None       # str for text, bytes/str for image, etc.
    safety_passed: Optional[bool] = None
    intent: Optional[Literal["recognition", "recommendation", "exit"]] = None
    nutrition_facts: Optional[Dict] = None
    db_record_id: Optional[str] = None
    agent_response: Optional[str] = None


# ---------------------------------------------------------------------------
# Tool stubs
# ---------------------------------------------------------------------------
class NutritionDB:
    """
    Placeholder for DB integration.
    Replace methods with actual DB code (SQLAlchemy, Supabase, etc.).
    """
    def search(self, name: str) -> Dict:
        return {"name": name, "calories": 42}

    def store_entry(self, data: Dict) -> str:
        return "fake_db_id"


class VisionAPI:
    """
    Placeholder for YOLOv8 / MLLM invocation.
    """
    def detect(self, image: bytes) -> List[str]:
        return ["apple", "banana"]


nutrition_db = NutritionDB()
vision_api = VisionAPI()

# ---------------------------------------------------------------------------
# Node implementations (placeholders)
# ---------------------------------------------------------------------------
def depressive_guard(state: GraphState) -> GraphState:  # type: ignore[valid-type]
    """
    Guardrail node – detects depressive symptoms in last 10 chat turns.
    Replace with proper LLM / classifier logic.
    """
    # TODO: implement real check
    state.safety_passed = True
    return state


def route_intent(state: GraphState) -> GraphState:  # type: ignore[valid-type]
    """
    Rudimentary router: if user_input looks like bytes (image) -> recognition
    else recommendation.
    """
    if isinstance(state.user_input, (bytes, bytearray)):
        state.intent = "recognition"
    elif isinstance(state.user_input, str):
        state.intent = "recommendation"
    else:
        state.intent = "exit"
    return state


def vision_node(state: GraphState) -> GraphState:  # type: ignore[valid-type]
    food_items = vision_api.detect(state.user_input)  # type: ignore[arg-type]
    state.nutrition_facts = {
        item: nutrition_db.search(item) for item in food_items
    }
    return state


def db_write_food(state: GraphState) -> GraphState:  # type: ignore[valid-type]
    state.db_record_id = nutrition_db.store_entry({
        "type": "food_intake",
        "details": state.nutrition_facts,
    })
    state.agent_response = f"Logged food items. Ref: {state.db_record_id}"
    return state


def recommendation_node(state: GraphState) -> GraphState:  # type: ignore[valid-type]
    # Very naive placeholder recommendation
    reco = ["Grilled salmon with salad", "Quinoa bowl", "Stir-fried tofu"]
    state.agent_response = "Here are some meal ideas:\n" + "\n".join(reco)
    return state


def db_write_reco(state: GraphState) -> GraphState:  # type: ignore[valid-type]
    state.db_record_id = nutrition_db.store_entry({
        "type": "recommendation",
        "text": state.agent_response,
    })
    return state


def safe_response(state: GraphState) -> GraphState:  # type: ignore[valid-type]
    state.agent_response = (
        "I'm here to help. If you're feeling depressed, please reach out to a "
        "mental-health professional or call your local hotline."
    )
    return state


# ---------------------------------------------------------------------------
# Graph factory
# ---------------------------------------------------------------------------
def create_graph() -> "StateGraph":
    """
    Build and return a LangGraph graph with all nodes & edges wired.
    """
    sg = StateGraph(GraphState)

    sg.add_node("guard", depressive_guard)
    sg.add_node("router", route_intent)

    # Recognition branch
    sg.add_node("vision", vision_node)
    sg.add_node("db_write_food", db_write_food)

    # Recommendation branch
    sg.add_node("recommend", recommendation_node)
    sg.add_node("db_write_reco", db_write_reco)

    sg.add_node("safe_exit", safe_response)

    # Edges from guard
    sg.add_edge("guard", "router", condition=lambda s: bool(s.safety_passed))
    sg.add_edge("guard", "safe_exit", condition=lambda s: not bool(s.safety_passed))

    # Routing
    sg.add_conditional_edges(
        "router",
        {
            "recognition": "vision",
            "recommendation": "recommend",
            "exit": END,
        },
        lambda s: s.intent,
    )

    # Recognition chain
    sg.add_edge("vision", "db_write_food")
    sg.add_edge("db_write_food", END)

    # Recommendation chain
    sg.add_edge("recommend", "db_write_reco")
    sg.add_edge("db_write_reco", END)

    return sg.compile()


__all__ = [
    "GraphState",
    "create_graph",
    "depressive_guard",
    "route_intent",
    "vision_node",
    "recommendation_node",
]