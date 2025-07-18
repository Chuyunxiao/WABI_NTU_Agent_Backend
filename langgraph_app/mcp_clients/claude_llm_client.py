"""
Claude LLM MCP client stub.

For now this simply re-exports the local synchronous stub so the
orchestrator can import from ``langgraph_app.mcp_clients`` in line with
the Implementation Plan.

When an external Bedrock Claude MCP server is live, replace this with
a call similar to::

    <use_mcp_tool server_name="claude-llm" tool_name="complete">
        ...
    </use_mcp_tool>
"""

from __future__ import annotations

from langgraph_app.tools.claude_llm import ClaudeLLM

__all__: list[str] = ["ClaudeLLM"]