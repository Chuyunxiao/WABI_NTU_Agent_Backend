# LangGraph Nutrition Orchestrator

This package implements a LangGraph-based orchestration layer that coordinates multiple LLM agents (food recognition + food recommendation) under an overarching safety guardrail.

## Prerequisites

| Requirement | Version | Notes |
|-------------|---------|-------|
| Python | **3.11** | Use a clean virtual-env (venv, conda, or poetry). |
| Git | latest | For cloning and version control. |
| pip | ≥ 23 | Needed for `pyproject.toml` installation. |

## Environment setup

```bash
# 1. Clone the repository
git clone <your-fork-url>
cd WABI_NTU_Agent_Backend

# 2. Create & activate virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

# 3. Install project in editable mode
pip install -e .
```

The editable install uses `pyproject.toml` at repository root, which pins core dependencies:
* `langgraph-cli[inmem]`
* `langgraph`
* `langchain`
* `dataclasses-json` (indirect)

## Data requirement

To run the **food recommendation** component, you’ll need to place the following file under the specified path:

```bash
langgraph_app/agents/food_recommendation/wabi_usda_hpb_database_full.feather
```

**Note**: This file is **not included in the repository**. You will need to request it separately.

## Development workflow

| Task | Command |
|------|---------|
| Start LangGraph Studio | `langgraph dev` |
| Run single cycle | `python -m langgraph_app.cli run "What should I eat?"` |
| Open orchestrator source | `langgraph_app/orchestrator/*` |

LangGraph Studio starts an in-memory server on `:2024` and prints a URL. Open it in the browser for step-through debugging.

### MCP Clients (local stubs)

No additional services need to be started before running `langgraph dev`.
The three external integrations are currently **local stub clients** that
live in `langgraph_app/mcp_clients/` and are automatically imported by the
orchestrator:

* `nutrition_db_client.py`
* `vision_api_client.py`
* `claude_llm_client.py`

When real MCP servers become available these stub modules will be
replaced with thin wrappers around `use_mcp_tool` calls, but the startup
command for developers will remain the same.

## Project structure (work-in-progress)

```
langgraph_app/
├── orchestrator/
│   ├── graph.py          # LangGraph wiring (Milestone 1 complete)
│   └── state.py          # Typed GraphState dataclass
├── mcp_clients/          # External-service clients (Milestone 3)
│   ├── nutrition_db_client.py
│   ├── vision_api_client.py
│   └── claude_llm_client.py
├── cli.py                # Convenience entry-points (dev / run)
└── README.md             # You are here
docs/
└── IMPLEMENTATION_PLAN.md
```


## Next milestones

See [`docs/IMPLEMENTATION_PLAN.md`](../docs/IMPLEMENTATION_PLAN.md) for the staged roadmap.
