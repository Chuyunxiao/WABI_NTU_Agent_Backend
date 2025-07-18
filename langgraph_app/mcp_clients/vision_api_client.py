"""
Vision API MCP client stub.

Currently re-exports the local synchronous stub so existing tests and
examples keep working.  Replace the implementation with a real
``use_mcp_tool`` call once the remote vision service is available.
"""

from __future__ import annotations

from langgraph_app.tools.vision_api import VisionAPI

__all__: list[str] = ["VisionAPI"]