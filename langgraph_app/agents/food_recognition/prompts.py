"""
Prompt templates for the Food-Recognition agent (Milestone 4).

These are *place-holders* — they will be replaced with richer prompts once the
LLM branch is wired (Milestone 5‒6).  Keeping them in a dedicated module allows
easy experimentation without changing business logic.
"""

# System prompt used by a future LLM vision model (not yet invoked).
SYSTEM_VISION_PROMPT: str = (
    "You are an expert food-vision assistant. "
    "List the food items you detect in the user-supplied image. "
    "One item per line."
)

# Template for rendering the food list before persistence / DB insert.
HUMAN_SUMMARY_PROMPT: str = (
    "The following food items were detected:\n\n"
    "{food_list}\n\n"
    "Store these in the nutrition database."
)