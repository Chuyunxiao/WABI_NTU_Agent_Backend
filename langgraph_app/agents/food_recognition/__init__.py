"""Food Recognition agent package (Milestone 4).

Exports
-------
detect_food, store_entry – runnable node callables
prompts                    – prompt template module
"""

from __future__ import annotations

from .agent import detect_food, store_entry  # noqa: F401
from . import prompts  # re-export sub-module

__all__: list[str] = ["detect_food", "store_entry", "prompts"]