"""Local stub implementations for MCP clients (Milestone 3).

These lightweight classes let the orchestrator import MCP-client
facades *today* while external servers are still under development.

The module auto-registers itself and three child sub-modules
(`nutrition_db`, `vision_api`, `claude_llm`) in ``sys.modules`` so that
import paths such as

    from langgraph_app.tools.nutrition_db import NutritionDB

continue to work exactly as described in the Implementation Plan.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Dict, List, Tuple

# --------------------------------------------------------------------------- #
# nutrition_db stub
# --------------------------------------------------------------------------- #
@dataclass
class NutritionRecord:
    calories: float
    protein: float
    fat: float
    carbs: float
    raw: Dict[str, Any] | None = None


class NutritionDB:  # noqa: D101 – simple stub
    _store: Dict[str, NutritionRecord] = {}

    @classmethod
    def lookup(cls, food_name: str) -> NutritionRecord:
        """Return a fake nutrition record for *food_name* (demo only)."""
        return cls._store.get(food_name) or NutritionRecord(
            calories=100, protein=5, fat=3, carbs=20, raw={"food": food_name}
        )

    @classmethod
    def insert(cls, food_name: str, record: NutritionRecord) -> None:
        """Insert or overwrite *record* keyed by *food_name*."""
        cls._store[food_name] = record


# --------------------------------------------------------------------------- #
# vision_api stub
# --------------------------------------------------------------------------- #
class VisionAPI:  # noqa: D101 – simple stub
    @staticmethod
    def detect_food(image: bytes | str) -> List[str]:
        """Return a hard-coded list of food items detected in *image*."""
        return ["apple", "banana"]


# --------------------------------------------------------------------------- #
# claude_llm stub
# --------------------------------------------------------------------------- #
class ClaudeLLM:  # noqa: D101 – runnable-compatible stub
    """
    Minimal LangChain-0.3 style wrapper so orchestrator.graph can call
    ``llm.invoke`` and friends without hitting AttributeError.
    """

    # ------------------------------------------------------------------ #
    # Legacy helper kept for back-compat with earlier milestones
    # ------------------------------------------------------------------ #
    @staticmethod
    def complete(prompt: str, *, max_tokens: int | None = None) -> str:
        """Echo the prompt to emulate an LLM response."""
        return f"[Stub ClaudeLLM] {prompt}"

    # ------------------------------------------------------------------ #
    # Runnable interface (sync)
    # ------------------------------------------------------------------ #
    def invoke(self, prompt: str, **_kwargs):  # noqa: D401
        """Return deterministic synchronous reply."""
        return self.complete(prompt)

    # ------------------------------------------------------------------ #
    # Runnable interface (async stream)
    # ------------------------------------------------------------------ #
    async def astream(self, prompt: str, **_kwargs):
        """Yield a single echo chunk to satisfy streaming interface."""
        yield self.complete(prompt)

    # ------------------------------------------------------------------ #
    # Misc helpers used by some LangChain utilities
    # ------------------------------------------------------------------ #
    def __call__(self, prompt: str, **_kwargs):
        return self.invoke(prompt)

    def batch(self, prompts, **_kwargs):
        return [self.invoke(p) for p in prompts]


# --------------------------------------------------------------------------- #
# dynamic sub-module registration
# --------------------------------------------------------------------------- #
def _make_submodule(name: str, symbols: Dict[str, Any]) -> ModuleType:
    mod = ModuleType(name)
    mod.__dict__.update(symbols)
    return mod


sys.modules.update(
    {
        "langgraph_app.tools.nutrition_db": _make_submodule(
            "langgraph_app.tools.nutrition_db",
            {"NutritionDB": NutritionDB, "NutritionRecord": NutritionRecord},
        ),
        "langgraph_app.tools.vision_api": _make_submodule(
            "langgraph_app.tools.vision_api", {"VisionAPI": VisionAPI}
        ),
        "langgraph_app.tools.claude_llm": _make_submodule(
            "langgraph_app.tools.claude_llm", {"ClaudeLLM": ClaudeLLM}
        ),
    }
)

# Re-export public names at package level
__all__: Tuple[str, ...] = (
    "NutritionDB",
    "NutritionRecord",
    "VisionAPI",
    "ClaudeLLM",
)
def use_mcp_tool(server_name: str, tool_name: str = None, arguments: dict | None = None):
    """
    Temporary stub for MCP tool invocation.
    Currently just logs the call. Replace with real MCP server integration later.
    """
    print(f"[use_mcp_tool stub] server={server_name}, tool={tool_name}, args={arguments}")
    return {"status": "stubbed", "server": server_name, "tool": tool_name, "args": arguments}