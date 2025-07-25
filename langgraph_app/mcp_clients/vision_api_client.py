"""
Vision-API MCP client.
"""

from __future__ import annotations
from langgraph import use_mcp_tool


class VisionAPI:
    @staticmethod
    def detect_food(image: bytes | str):
        try:
            return use_mcp_tool(  # type: ignore
                server_name="vision-api",
                tool_name="detect_food",
                arguments={"image": image},
            )
        except Exception as e:
            raise RuntimeError("vision-api MCP server unreachable") from e


__all__: list[str] = ["VisionAPI"]
