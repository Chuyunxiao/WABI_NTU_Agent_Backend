"""
Claude LLM client (Bedrock first-class).

Resolution order:
1. If AWS credentials are present **and** boto3 is installed → use
   `bedrock-runtime` Claude Sonnet (or model ID from env var).
2. Otherwise fallback to the local deterministic stub so CI/dev remain
   offline-friendly.

Bedrock-only.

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

import pathlib
def _load_dotenv_if_present() -> None:
    env_path = pathlib.Path(".env")
    if not env_path.is_file():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k, v)

# --------------------------------------------------------------------------- #
# Load .env before evaluating AWS credential presence
# --------------------------------------------------------------------------- #
_load_dotenv_if_present()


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
            # Defer boto3 client creation to avoid sync I/O on import
            self._runtime: Optional["botocore.client.BaseClient"] = None

        # ------------------------------------------------------------------ #
        # Private helper to lazily instantiate Bedrock runtime client
        # ------------------------------------------------------------------ #
        def _ensure_runtime(self):
            """
            Lazily create and cache a synchronous Bedrock `boto3` client.

            The previous implementation returned a `Future` from
            `run_in_executor`, which breaks downstream `invoke_model` calls.
            Creating the client synchronously is acceptable because it happens
            only once on first use.
            """
            if self._runtime is None:
                import boto3  # deferred import for quicker cold-start
                self._runtime = boto3.client("bedrock-runtime", region_name=_REGION)
            return self._runtime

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
            rt = self._ensure_runtime()
            resp = rt.invoke_model(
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
    # Development or when AWS creds missing – relay through `claude-llm` MCP server
    from typing import Any
    from langgraph import use_mcp_tool

    class ClaudeLLM:  # type: ignore
        def __init__(self, *, max_tokens: int = 512, **_: Any) -> None:
            self._max_tokens = max_tokens

        # Synchronous completion
        def invoke(self, prompt: str, **_: Any) -> str:  # noqa: D401
            try:
                return use_mcp_tool(  # type: ignore
                    server_name="claude-llm",
                    tool_name="complete",
                    arguments={"prompt": prompt, "max_tokens": self._max_tokens},
                )
            except Exception as e:
                raise RuntimeError("claude-llm MCP server unreachable") from e

        # Minimal async stream passthrough
        async def astream(self, prompt: str, **_: Any):
            yield self.invoke(prompt)

        # Batch helper for LangChain
        def batch(self, prompts, **_):
            return [self.invoke(p) for p in prompts]

        # Legacy call alias
        def __call__(self, prompt: str, **kw):
            return self.invoke(prompt, **kw)



__all__: list[str] = ["ClaudeLLM"]