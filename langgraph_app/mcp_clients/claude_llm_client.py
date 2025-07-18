"""
Claude LLM client (Bedrock first-class).

Resolution order:
1. If AWS credentials are present **and** boto3 is installed → use
   `bedrock-runtime` Claude Sonnet (or model ID from env var).
2. Otherwise fallback to the local deterministic stub so CI/dev remain
   offline-friendly.

No OpenAI branch - the project is Bedrock-only per .env guidance.

Primary resolution order:
1. If ``OPENAI_API_KEY`` is configured and ``langchain-openai`` is
   installed, use the real ChatOpenAI model (gpt-4* by default).
2. Fallback to the local deterministic stub so dev/CI still works
   without external credentials.

This keeps the orchestrator import stable while allowing production
deployments to hit a real LLM.
"""

from __future__ import annotations

import os
from typing import Any, Iterable, List

import json
from typing import Any, Iterable, List, Optional

try:
    import boto3  # type: ignore
except Exception:  # pragma: no cover
    boto3 = None


class _StubClaude:  # noqa: D101 – local fallback
    from langgraph_app.tools.claude_llm import ClaudeLLM as _LocalStub

    # Re-export methods so type checkers see them
    def __getattr__(self, name: str):  # noqa: D401
        return getattr(self._LocalStub(), name)


_AWS_READY = (
    boto3 is not None
    and (
        os.getenv("AWS_ACCESS_KEY_ID")
        or os.getenv("AWS_PROFILE")
        or os.getenv("AWS_SESSION_TOKEN")
    )
)

if _AWS_READY:
    _REGION = os.getenv("AWS_DEFAULT_REGION", "us-east-1")
    # Default to Haiku which supports on-demand throughput; override with
    # BEDROCK_CLAUDE_MODEL for Sonnet/Opus or inference-profile ARNs.
    _MODEL_ID = os.getenv(
        "BEDROCK_CLAUDE_MODEL", "anthropic.claude-3-haiku-20240307-v1:0"
    )

    class ClaudeLLM:
        """Bedrock Claude wrapper exposing LangChain Runnable surface."""

        def __init__(
            self,
            *,
            model_id: str = _MODEL_ID,
            temperature: float = 0.0,
            max_tokens: int = 512,
            **_: Any,
        ) -> None:
            self._model_id = model_id
            self._temperature = temperature
            self._max_tokens = max_tokens
            self._runtime = boto3.client("bedrock-runtime", region_name=_REGION)

        # ------------------------------------------------------------------ #
        # Synchronous
        # ------------------------------------------------------------------ #
        def _payload(self, prompt: str) -> dict[str, Any]:
            return {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": self._max_tokens,
                "temperature": self._temperature,
                "messages": [{"role": "user", "content": prompt}],
            }

        # ------------------------------------------------------------------ #
        # Synchronous
        # ------------------------------------------------------------------ #
        def invoke(self, prompt: str, **_kwargs: Any) -> str:  # noqa: D401
            resp = self._runtime.invoke_model(
                modelId=self._model_id,
                contentType="application/json",
                accept="application/json",
                body=json.dumps(self._payload(prompt)),
            )
            body = json.loads(resp["body"].read())
            return body["content"][0]["text"]

        # ------------------------------------------------------------------ #
        # Streaming – naive single-chunk yield (Bedrock streaming API is
        # different; integration left for future milestone)
        # ------------------------------------------------------------------ #
        async def astream(self, prompt: str, **_kwargs: Any) -> Iterable[str]:
            yield self.invoke(prompt)

        # ------------------------------------------------------------------ #
        # Batch helpers used by some LangChain utilities
        # ------------------------------------------------------------------ #
        def batch(self, prompts: List[str], **_kwargs: Any) -> List[str]:
            return [self.invoke(p) for p in prompts]

        # Legacy call compatibility
        def __call__(self, prompt: str, **kwargs: Any) -> str:
            return self.invoke(prompt, **kwargs)

else:
    # Development / CI path
    from langgraph_app.tools.claude_llm import ClaudeLLM as ClaudeLLM  # type: ignore


__all__: list[str] = ["ClaudeLLM"]