"""
Simple CLI entry points for the LangGraph nutrition-orchestrator skeleton.

* `dev` convenience wrapper for `langgraph dev`
* `run` invoke the graph once with a dummy text prompt

Usage
-----
python -m langgraph_app.cli dev
python -m langgraph_app.cli run "What should I eat for lunch?"
"""

from __future__ import annotations

import argparse
import sys
import subprocess
import os
import pathlib


def _load_dotenv() -> None:
    """Populate os.environ with variables from a local `.env` file (if present).

    Must run *before* importing modules that look for AWS creds (e.g.,
    ClaudeLLM). Lines starting with `#` or without `=` are ignored; existing
    env vars are preserved so injected secrets win over `.env`.
    """
    env_path = pathlib.Path(".env")
    if not env_path.is_file():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key, value)


# Ensure credentials are loaded before Bedrock client resolution
_load_dotenv()

from langgraph_app.orchestrator.graph import create_graph
from langgraph_app.orchestrator.state import GraphState
from langchain_core.messages import HumanMessage


def cmd_dev(_: argparse.Namespace) -> None:
    """Launch `langgraph dev` with sensible defaults for local Studio."""
    try:
        # Propagate current env so credentials (AWS etc.) still work
        env = os.environ.copy()
        # Prevent 403 unauthenticated calls in the browser – switch to local mode
        env.setdefault("LANGCHAIN_API_KEY", "skip")
        # Ensure graph events stream to UI unless the user explicitly disables
        env.setdefault("LANGSMITH_TRACES", "1")
        subprocess.run(["langgraph", "dev"], check=True, env=env)
    except FileNotFoundError:
        print(
            "langgraph CLI not found. Install with:\n"
            '    pip install --upgrade "langgraph-cli[inmem]"'
        )
        sys.exit(1)


def cmd_run(args: argparse.Namespace) -> None:
    """Run a single-cycle invocation of the graph with provided input."""
    graph = create_graph()
    # Provide both raw input and initial chat history for downstream nodes
    state = GraphState(
        user_input=args.prompt,
        chat_history=[HumanMessage(content=args.prompt)],
    )
    out = graph.invoke(state)  # type: ignore[attr-defined]
    if isinstance(out, dict):
        resp = out.get("agent_response")
    else:
        resp = out.agent_response
    print(resp or "<no response>")


# --------------------------------------------------------------------------- #
# helpers (placeholder – _load_dotenv defined at top)
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="langgraph_app")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dev = sub.add_parser("dev", help="Start LangGraph dev server (Studio UI).")
    p_dev.set_defaults(func=cmd_dev)

    p_run = sub.add_parser("run", help="Run graph once with a text prompt.")
    p_run.add_argument("prompt", type=str, help="Text input for recommendation agent")
    p_run.set_defaults(func=cmd_run)

    return parser


def main(argv: list[str] | None = None) -> None:
    _load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()