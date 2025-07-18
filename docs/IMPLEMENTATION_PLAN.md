# LangGraph Nutrition-Orchestrator — Incremental Implementation Plan  
*(Last updated: 2025-07-18)*  

This document breaks the work into **eight progressive milestones**.  Each stage produces runnable code and folders that progressively evolve into the full system.  PRs (or Git commits) should align with these milestones.

---

## 0. Target Project Layout (final shape)

```
langgraph_app/
│
├── orchestrator/            # LangGraph wiring + state schemas
│   ├── graph.py
│   └── state.py
│
├── agents/
│   ├── food_recognition/
│   │   ├── agent.py
│   │   ├── prompts.py
│   │   └── __init__.py
│   └── food_recommendation/
│       ├── agent.py
│       ├── prompts.py
│       └── __init__.py
│
├── tools/
│   ├── nutrition_db.py
│   └── vision_api.py
│
├── guardrails/
│   ├── depressive_check.py
│   └── __init__.py
│
└── cli.py                    # Entry-points (e.g. `python -m langgraph_app.cli dev`)
```

---

## 1. Milestone 1 – Core State & Orchestrator Skeleton
* **Folder(s)**: `orchestrator/`
* **Deliverables**
  * `state.py` containing a well-typed `GraphState` dataclass.
  * `graph.py` wiring nodes (empty callables for now) with LangGraph.
  * CLI script (`cli.py`) that exposes `dev` (launch LangGraph Studio) and simple `run` command.

---

## 2. Milestone 2 – Guardrail Module
* **Folder**: `guardrails/`
* **Deliverables**
  * `depressive_check.py` with a stub `DepressiveGuard` runnable.
  * Unit tests validating threshold logic with fake chat history.
  * Integrate guardrail node into orchestrator graph.

---

## 3. Milestone 3 – Shared Tools Layer
* **Folder**: `tools/`
* **Deliverables**
  * `nutrition_db.py` – abstraction for nutrition lookup & persistence (in-memory dict first).
  * `vision_api.py` – wrapper for YOLOv8 / MLLM call (returns fake list initially).
  * Both tools injectable via orchestrator dependency container.

---

## 4. Milestone 4 – Food Recognition Agent
* **Folder**: `agents/food_recognition/`
* **Deliverables**
  * `agent.py` with two Runnable stages: `detect_food` and `store_entry`.
  * `prompts.py` containing placeholder prompt templates.
  * End-to-end flow: image bytes → food list → nutrition lookup → DB insert.

---

## 5. Milestone 5 – Food Recommendation Agent
* **Folder**: `agents/food_recommendation/`
* **Deliverables**
  * `agent.py` with `recommend_meals` (LLM) and `store_recommendation`.
  * `prompts.py` for recommendation prompts.
  * Integrate nutrition lookup tool for macro/micro nutrient filtering.

---

## 6. Milestone 6 – Router & Orchestrator Integration
* Enhance `graph.py`:
  * Implement intent routing logic (text vs. image vs. other).
  * Wire both agent branches plus guardrail and safe-exit nodes.
  * Add logging middleware for LangSmith / Studio.

---

## 7. Milestone 7 – Observability & Tests
* **Deliverables**
  * Automated tests for each node (pytest).
  * LangSmith traces enabled behind env var.
  * README updates with testing instructions.

---

## 8. Milestone 8 – Deployment & Packaging
* **Deliverables**
  * `pyproject.toml` / `setup.cfg` for pip install.
  * Dockerfile for running `langgraph dev` in container.
  * Optional Electron or Docker-compose for offline Studio.

---

## Contribution Guidelines
1. Follow Milestone order; avoid merging unfinished stages into `main`.
2. Keep PRs small and focussed (≤ 400 LOC diff).
3. Add/update documentation in `/docs` with each milestone.
4. Run `pytest -q` before pushing.

---

*End of Plan*