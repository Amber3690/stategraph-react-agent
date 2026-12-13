# State-Graph ReAct Agent with Short-Term Memory, Cycle Bounds & Human-in-the-Loop (HITL)

## System Architecture & State Graph Flow
- `START -> agent_node`
- `agent_node` routes to `circuit_breaker_node` when tool calls are present, or `END` otherwise.
- `circuit_breaker_node` routes to `error_node` on `iteration_count > 6` or duplicate consecutive SHA-256 tool-call hash; routes to `human_approval_gate` (`interrupt(...)`) for sensitive tools; otherwise routes to `tool_executor_node`.
- `human_approval_gate` routes to `tool_executor_node` when `APPROVED`, or to `agent_node` with a `REJECTED_BY_OPERATOR` `ToolMessage` when `REJECTED`.
- `tool_executor_node` loops back to `agent_node`; `error_node` exits to `END`.

## Installation & Setup Instructions
- Python `3.11+` and `uv`
- Run `uv sync` and configure `.env` from `.env.example` (`OPENAI_API_KEY`) for live LLM calls.

## State Schema & Tool Specification
`AgentState` in `src/state.py` stores `messages` (`add_messages`), `iteration_count`, `executed_tool_hashes`, `pending_approval`, `approval_status`, `error_reason`, and `force_tool_error`.

- `query_service_metrics(service_name)` — Safe (Read-Only): service telemetry lookup.
- `check_billing_balance(account_id)` — Safe (Read-Only): account balance lookup.
- `scale_kubernetes_cluster(service_name, replica_count)` — Sensitive (Infra Mutation): requires HITL approval.
- `execute_wire_transfer(recipient_id, amount_usd)` — Sensitive (Financial Action): requires HITL approval.

## Interruption & Resumption Protocol
Sensitive tool requests pause at `human_approval_gate` via `interrupt(...)` with state saved under `configurable.thread_id` in `MemorySaver`, resuming with `Command(resume={"approval_status": "APPROVED" | "REJECTED"})`.

## Execution Commands
- Web UI: `uv run streamlit run src/app.py`
- Test suite: `uv run pytest -v`

## AI Audit Log Summary
See `ai_prompt_log.md` for full details on pure state updates, rejection loop prevention, canonical SHA-256 tool-call hashing, and `thread_id` isolation.
