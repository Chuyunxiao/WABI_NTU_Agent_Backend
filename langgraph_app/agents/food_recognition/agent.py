"""
Food Recognition Agent (Milestone 4).

Provides two LangGraph node callables:

* detect_food: uses VisionAPI MCP client to detect food items in an image.
* store_entry: looks up nutrition for each food via NutritionDB and stores it.

Both functions receive and return GraphState so they can be registered
directly as LangGraph nodes.
"""

from __future__ import annotations

import uuid
from typing import Dict

from langgraph_app.orchestrator.state import GraphState
from langgraph_app.mcp_clients import NutritionDB, NutritionRecord, VisionAPI


def detect_food(state: GraphState) -> GraphState:  # noqa: D401
    """
    Vision-stage runnable.

    Reads ``state.user_input`` (image bytes or URL) and populates
    ``state.nutrition_facts`` with a mapping ``{food_name: None}``.
    """
    image = state.user_input
    food_items = VisionAPI.detect_food(image)
    # Initialise nutrition_facts; values will be filled in during store_entry.
    state.nutrition_facts = {food: None for food in food_items}
    return state


def store_entry(state: GraphState) -> GraphState:  # noqa: D401
    """
    Persistence-stage runnable.

    For each detected food, fetch nutrition data from NutritionDB and insert it
    (idempotent with current stub).  Updates ``state.nutrition_facts`` with the
    full records and sets ``state.db_record_id`` to a UUID4 string.
    """
    if not state.nutrition_facts:  # Nothing to do
        return state

    updated: Dict[str, NutritionRecord] = {}
    for food in list(state.nutrition_facts.keys()):
        record = NutritionDB.lookup(food)
        NutritionDB.insert(food, record)  # Safe no-op with current stub
        updated[food] = record

    state.nutrition_facts = updated
    state.db_record_id = str(uuid.uuid4())
    return state