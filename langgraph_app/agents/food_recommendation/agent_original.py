# === agent.py ===
"""
Food Recommendation Agent

Provides two LangGraph node callables:

* recommend_meals LLM-backed node generating meal suggestions from text.
* store_recommendation persists nutrition facts for the recommended meals.

Both functions take/return ``GraphState`` so they can be wired directly into
the LangGraph orchestrator.
"""

from __future__ import annotations

import uuid
from typing import Dict, List

from langgraph_app.orchestrator.state import GraphState
from langgraph_app.mcp_clients import ClaudeLLM, NutritionDB, NutritionRecord

from . import prompts


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _parse_meal_list(text: str) -> List[str]:
    """
    Very simple parser that extracts meal names from the LLM response.

    The stub ClaudeLLM currently echoes the prompt; nevertheless, this parser
    will work once a real LLM returns output formatted as one meal per line.
    """
    meals: List[str] = []
    for line in text.splitlines():
        line = line.strip("•*- \t")
        if line:
            meals.append(line)
    return meals


# --------------------------------------------------------------------------- #
# LangGraph runnables
# --------------------------------------------------------------------------- #
def recommend_meals(state: GraphState) -> GraphState:  # noqa: D401
    """
    LLM stage that recommends meals based on ``state.user_input``.

    Populates ``state.nutrition_facts`` with ``{meal_name: NutritionRecord}``
    and sets ``state.agent_response`` to the raw LLM output.
    """
    user_text = str(state.user_input or "")
    prompt = prompts.SYSTEM_RECOMMEND_PROMPT + "\n\n" + prompts.HUMAN_PROMPT_TEMPLATE.format(
        user_input=user_text
    )

    llm_raw = ClaudeLLM.complete(prompt, max_tokens=256)
    meal_names = _parse_meal_list(llm_raw) or ["Salad"]  # fallback

    nutrition: Dict[str, NutritionRecord] = {
        meal: NutritionDB.lookup(meal) for meal in meal_names
    }

    state.nutrition_facts = nutrition
    state.agent_response = llm_raw
    return state


def store_recommendation(state: GraphState) -> GraphState:  # noqa: D401
    """
    Persistence stage that stores nutrition entries and records an ID.
    """
    if not state.nutrition_facts:  # nothing to persist
        return state

    for meal, record in state.nutrition_facts.items():
        NutritionDB.insert(meal, record)

    state.db_record_id = str(uuid.uuid4())
    return state