"""
ClaudeLLM stub (Milestone 3).

A thin wrapper exposing a Runnable-compatible interface expected by
LangGraph nodes. The real implementation will call AWS Bedrock Claude
for streaming or complete generation, but to keep the dependency
surface minimal at this milestone we return a deterministic response.

Environment variables
---------------------
AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY – not used yet but retrieved
so the interface is ready for a drop-in Bedrock client later.
"""

from __future__ import annotations

import os
from typing import Any, Iterable, List


class ClaudeLLM:
    """Minimal callable that mimics an LLM `invoke` / `astream` API."""

    def __init__(self) -> None:
        # Preload env vars to fail fast if absent when we upgrade implementation
        self._aws_key = os.getenv("AWS_ACCESS_KEY_ID")
        self._aws_secret = os.getenv("AWS_SECRET_ACCESS_KEY")

    # ------------------------------------------------------------------ #
    # Synchronous completion
    # ------------------------------------------------------------------ #
    def invoke(self, prompt: str, **kwargs: Any) -> str:  # noqa: D401
        """Return a fixed response so downstream nodes can continue."""
        return f"(stub Claude response to): {prompt}"

    # ------------------------------------------------------------------ #
    # Streaming completion
    # ------------------------------------------------------------------ #
    async def astream(self, prompt: str, **kwargs: Any) -> Iterable[str]:
        """Asynchronous text stream yielding a deterministic reply."""
        yield "(stub stream) "
        yield prompt[::-1]  # reversed prompt as fake generative output
        yield " (end)"

    # ------------------------------------------------------------------ #
    # LangChain/LangGraph adapter: treat instance as a Runnable
    # ------------------------------------------------------------------ #
    def __call__(self, prompt: str, **kwargs: Any) -> str:
        return self.invoke(prompt, **kwargs)

    def batch(self, prompts: List[str], **kwargs: Any) -> List[str]:
        """Vectorised invocation used by some LangChain utilities."""
        return [self.invoke(p, **kwargs) for p in prompts]


__all__: list[str] = ["ClaudeLLM"]