# === prompts.py ===
"""
Prompt templates for the Food-Recommendation agent (Milestone 5).

These are placeholders to unblock wiring; richer, persona-driven prompts will
arrive in later milestones.
"""

# --------------------------------------------------------------------------- #
# System-level prompt
# --------------------------------------------------------------------------- #
SYSTEM_RECOMMEND_PROMPT: str = (
    "You are a certified nutritionist and culinary expert. "
    "Propose balanced meal ideas based on the user's dietary needs."
)

# --------------------------------------------------------------------------- #
# Human prompt template
# --------------------------------------------------------------------------- #
HUMAN_PROMPT_TEMPLATE: str = (
    "User request:\n"
    "{user_input}\n\n"
    "Provide a list of 3–5 meal suggestions, one per line. Respond with only "
    "the meal names."
)