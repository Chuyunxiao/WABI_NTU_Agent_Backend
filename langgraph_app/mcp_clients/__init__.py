"""
MCP Clients package (Milestone 3).

For the transition period this package simply re-exports the existing
local stub implementations that live in ``langgraph_app.tools``.  Once
real MCP servers are available the underlying imports can be swapped
without touching the orchestrator code.

Exported names
--------------
* NutritionDB, NutritionRecord – nutrition service client
* VisionAPI                      – food-vision service client
* ClaudeLLM                      – Bedrock Claude client
"""

from __future__ import annotations

# Re-export current in-process stubs
from langgraph_app.tools.claude_llm import ClaudeLLM
from langgraph_app.tools.nutrition_db import NutritionDB, NutritionRecord
from langgraph_app.tools.vision_api import VisionAPI

__all__: list[str] = [
    "NutritionDB",
    "NutritionRecord",
    "VisionAPI",
    "ClaudeLLM",
]