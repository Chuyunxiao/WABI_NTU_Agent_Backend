"""Food Recommendation agent package (Milestone 5).

Exports
-------
recommend_meals, store_recommendation – runnable node callables
prompts                                – prompt template module
"""

from __future__ import annotations

from .agent import recommend_meals, store_recommendation  # noqa: F401
from . import prompts  # re-export

__all__: list[str] = ["recommend_meals", "store_recommendation", "prompts"]