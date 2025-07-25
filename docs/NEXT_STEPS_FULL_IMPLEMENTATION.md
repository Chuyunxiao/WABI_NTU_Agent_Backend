# Next-Steps Plan — From Skeleton to Production-Ready Multi-Agent System  
_Last updated: 2025-07-25_

This document lists **concrete, sequential tasks** required to transform the current LangGraph nutrition-orchestrator from stub/demo code to a fully-functional, production-ready system.  
Each task should be delivered via a dedicated PR (or commit) and linked back to this checklist.

---

## Legend  
- **⬜︎** Pending  **🔄** In progress  **✅** Done  
- **[Milestone #]** references the original `IMPLEMENTATION_PLAN.md`.

---

## 1  Guardrail Coverage & Safety (Milestone 2 extension)

Breakdown into granular, verifiable steps:

| Status | Task |
|--------|------|
| ✅ | 1.1 Refactor `orchestrator.graph` so **`depressive_guard`** (`post_guard`) executes exactly once, immediately before messages are returned to the user <br/>_Done in commit: recognition → store_entry → post_guard → output; recommendation → db_write_reco → post_guard → output_. |
| ✅ | 1.2a Extend `depressive_guard` to set `safety_passed=False` **and override** `agent_response` with a safe message when depressive content is detected. _Completed: guard now clears `db_record_id` and sets safe message._ |
| ⬜︎ | 1.2b (optional) Add conditional edge logic to skip persistence nodes entirely when `safety_passed is False`. |
| ✅ | 1.3a Unit test (pass): ensure normal input flows through guard and original `agent_response` is preserved. _Implemented in `tests/test_guardrail_flow.py`_ |
| ✅ | 1.3b Unit test (fail): inject depressive text, assert safe message returned and `db_record_id` is `None`. _Implemented in `tests/test_guardrail_flow.py`_ |

---

## 2  Remote MCP Integration (Milestone 3 completion)  

| Status | Task |
|--------|------|
| ✅ | 2.1 Define **MCP server schemas** for `nutrition-db`, `vision-api`, `claude-llm`. _Done: see `docs/MCP_SCHEMAS.md`_ |
| ✅ | 2.2 Replace stub calls with `use_mcp_tool` in<br>  • `mcp_clients/nutrition_db_client.py` → `lookup`, `insert`<br>  • `vision_api_client.py` → `detect_food`<br>  • `claude_llm_client.py` → `complete`/`stream`. _Implemented_ |
| ⬜︎ | 2.3 Add **fallback logic**: if server unreachable, raise descriptive error (no silent stub). |
| ⬜︎ | 2.4 Write **integration tests** using mocked MCP server responses. |

---

## 3  Food Recognition Agent — Full Logic (Milestone 4 enhancement)  

| Status | Task |
|--------|------|
| ⬜︎ | 3.1 `detect_food`: call remote Vision MCP; raise if no food items found. |
| ⬜︎ | 3.2 `store_entry`: for each food item, fetch nutrition via NutritionDB MCP; construct rich `NutritionRecord` (macros, micros). |
| ⬜︎ | 3.3 Persist intake to DB MCP and return `db_record_id`. |
| ⬜︎ | 3.4 Unit test end-to-end image → DB flow with stubs/mocks. |

---

## 4  Food Recommendation Agent — Full Logic (Milestone 5 enhancement)  

| Status | Task |
|--------|------|
| ⬜︎ | 4.1 `recommend_meals`: craft final Claude prompt (system + examples); parse JSON-formatted meal list from response. |
| ⬜︎ | 4.2 For each meal, fetch nutrition via NutritionDB MCP; annotate `state.nutrition_facts`. |
| ⬜︎ | 4.3 `store_recommendation`: persist structured recommendation (meals + macros) via DB MCP. |
| ⬜︎ | 4.4 Unit tests with deterministic Claude mock. |

---

## 5  Orchestrator Enhancements (Milestone 6 finish)  

| Status | Task |
|--------|------|
| ⬜︎ | 5.1 Add **middleware logger** (LangSmith when `LANGSMITH_TRACES=1`). |
| ⬜︎ | 5.2 Ensure **typed edges** using `StateGraph.add_conditional_edges` with validators. |
| ⬜︎ | 5.3 Create **output adapter** that returns: `response`, `nutrition_facts`, `db_record_id`, `safety_passed`. |

---

## 6  Observability & CI (Milestone 7)  

| Status | Task |
|--------|------|
| ⬜︎ | 6.1 Expand pytest suite: happy paths + guard-fail + MCP error cases. |
| ⬜︎ | 6.2 Add **coverage report** threshold ≥ 90 %. |
| ⬜︎ | 6.3 Integrate **pre-commit** with black, ruff, mypy. |

---

## 7  Documentation Updates  

| Status | Task |
|--------|------|
| ⬜︎ | 7.1 Update README quick-start & environment setup (AWS creds, MCP URLs). |
| ⬜︎ | 7.2 Add **Architecture diagram** (PNG + mermaid src). |
| ⬜︎ | 7.3 Write user-facing **API reference** for MCP service contracts. |

---

## 8  Deployment & Packaging (Milestone 8)  

| Status | Task |
|--------|------|
| ⬜︎ | 8.1 Finalize `pyproject.toml` with extras: `vision`, `bedrock` |
| ⬜︎ | 8.2 Create **Dockerfile** with poetry install & `langgraph dev`. |
| ⬜︎ | 8.3 Add GitHub Actions workflow: lint → test → build image → push registry. |

---

### How to use this checklist  
1. **Assign** a developer to each unchecked box.  
2. Move item to 🔄 _In progress_ on branch start; mark ✅ when merged to `main`.  
3. Keep file updated in every PR touching these areas.
