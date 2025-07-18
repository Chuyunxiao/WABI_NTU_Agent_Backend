"""
Nutrition DB MCP client stub.

During the transition phase this module simply re-exports the local
in-process stub from ``langgraph_app.tools.nutrition_db`` so that import
paths conform to the Implementation Plan *without* breaking runtime.

When an external MCP server is ready, swap the underlying implementation
to call::

    <use_mcp_tool server_name="nutrition-db" tool_name="lookup"> … </use_mcp_tool>
"""

from __future__ import annotations

from langgraph_app.tools.nutrition_db import NutritionDB, NutritionRecord

__all__: list[str] = ["NutritionDB", "NutritionRecord"]