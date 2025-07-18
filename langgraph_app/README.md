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

## Development workflow

| Task | Command |
|------|---------|
| Start LangGraph Studio | `langgraph dev` |
| Run single cycle | `python -m langgraph_app.cli run "What should I eat?"` |
| Open orchestrator source | `langgraph_app/orchestrator/*` |

LangGraph Studio starts an in-memory server on `:2024` and prints a URL. Open it in the browser for step-through debugging.

## Project structure (work-in-progress)

```
langgraph_app/
├── orchestrator/
│   ├── graph.py          # LangGraph wiring (Milestone 1 complete)
│   └── state.py          # Typed GraphState dataclass
├── cli.py                # Convenience entry-points (dev / run)
└── README.md             # You are here
docs/
└── IMPLEMENTATION_PLAN.md
```

## Next milestones

See [`docs/IMPLEMENTATION_PLAN.md`](../docs/IMPLEMENTATION_PLAN.md) for the staged roadmap.