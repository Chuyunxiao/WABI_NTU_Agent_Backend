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
├── mcp_clients/
│   ├── nutrition_db_client.py
│   ├── vision_api_client.py
│   └── claude_llm_client.py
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

## 3. Milestone 3 – MCP Client Layer & LLM Integration
* **Folder**: `mcp_clients/`
* **Deliverables**
  * `nutrition_db_client.py` – MCP client for nutrition lookup & persistence service (in-memory default server first).
  * `vision_api_client.py` – MCP client hitting a food-vision detection MCP server (returns fake list initially).
  * `claude_llm_client.py` – MCP client proxying AWS Bedrock Claude via `use_mcp_tool`; reads env vars and supports streaming/completed text.
  * Define MCP tool schemas for each service and ensure orchestrator nodes call them via `use_mcp_tool` / `access_mcp_resource`.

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
<!-- ------------------------------------------------------------------- -->
## Current TODO Breakdown (2025-07-22)

The following incremental tasks will be implemented over several commits to move from the skeleton graph to a functional multi-branch orchestrator that:

* appends user messages to chat history  
* routes by intent (text → recommendation branch, image → recognition branch)  
* employs a post-LLM safety guard  
* persists/returns structured results

1. **Graph plumbing**
   1. Add `append_history` node – pushes `user_input` into `chat_history`.
   2. Wire `START → append_history → router`.
   3. Implement / register `route_intent` node (already placeholder) returning `recognition | recommendation | exit`.
2. **Recognition branch**
   1. Register `detect_food` (vision) and `store_entry` (DB) nodes.
   2. Edges: `detect_food → store_entry → output`.
3. **Recommendation branch**
   1. Register `llm_node` and downstream `post_guard`.
   2. Add `db_write_reco` persistence node.
   3. Edges: `llm_node → post_guard → db_write_reco → output`.
4. **Safety guard**
   * Keep depressive guard as post-model hook; set `agent_response` override on failure.
5. **CLI & harness**
   * Update `cli.py run` to wrap text prompt in `HumanMessage`, set both `user_input` and initial `chat_history`.
6. **Tests**
   * Unit tests for new nodes, routing, and branches using stubs.

This section will be kept up-to-date as tasks are completed.