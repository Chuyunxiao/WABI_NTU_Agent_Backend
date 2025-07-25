"""
Nutrition-DB MCP client.

Maps local method calls to remote MCP tools defined in docs/MCP_SCHEMAS.md
"""

from __future__ import annotations
from typing import Any

from langgraph import use_mcp_tool
from langgraph_app.tools.nutrition_db import NutritionRecord  # keep type alias


class NutritionDB:
    """Thin wrapper around the `nutrition-db` MCP server."""

    @staticmethod
    def lookup(name: str) -> NutritionRecord:
        try:
            return use_mcp_tool(  # type: ignore
                server_name="nutrition-db",
                tool_name="lookup",
                arguments={"name": name},
            )
        except Exception as e:
            raise RuntimeError("nutrition-db MCP server unreachable") from e

    @staticmethod
    def insert(name: str, record: NutritionRecord) -> None:
        try:
            use_mcp_tool(  # type: ignore
                server_name="nutrition-db",
                tool_name="insert",
                arguments={"name": name, "record": record},
            )
        except Exception as e:
            raise RuntimeError("nutrition-db MCP server unreachable") from e


__all__: list[str] = ["NutritionDB", "NutritionRecord"]
