import json
import os
from typing import Any, Callable, Literal
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from src.circuit_breaker import MAX_ITERATIONS, check_cycle_and_repeat
from src.state import AgentState
from src.tools import ALL_TOOLS, TOOLS_BY_NAME, is_tool_sensitive

SYSTEM_INSTRUCTIONS = (
    "You are a deterministic Internal Cloud & Financial Operations ReAct Agent. "
    "Use read-only tools (query_service_metrics, check_billing_balance) to inspect telemetry and balances. "
    "Use sensitive tools (scale_kubernetes_cluster, execute_wire_transfer) only when needed and requested. "
    "If a tool call is REJECTED by a human operator, do NOT repeat the exact same rejected action; "
    "acknowledge the denial clearly and explain the outcome or safe alternative."
)


def _default_llm_factory() -> Any:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key == "your_openai_key" or api_key.startswith("sk-test"):
        raise RuntimeError("OPENAI_API_KEY is not configured.")
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model="gpt-4o-mini", temperature=0.0, api_key=api_key).bind_tools(ALL_TOOLS)


def build_agent_graph(
    checkpointer: MemorySaver | None = None,
    llm_factory: Callable[[], Any] | None = None,
):
    cp = checkpointer if checkpointer is not None else MemorySaver()
    model_provider = llm_factory if llm_factory is not None else _default_llm_factory

    def agent_node(state: AgentState) -> dict[str, Any]:
        next_iter = int(state.get("iteration_count", 0)) + 1
        messages = list(state.get("messages", []))
        has_system = any(isinstance(m, SystemMessage) for m in messages)
        payload_messages = (
            messages if has_system else [SystemMessage(content=SYSTEM_INSTRUCTIONS), *messages]
        )
        llm = model_provider()
        response = llm.invoke(payload_messages)
        if not isinstance(response, AIMessage):
            response = AIMessage(content=str(response))
        return {
            "messages": [response],
            "iteration_count": next_iter,
        }

    def circuit_breaker_node(state: AgentState) -> dict[str, Any]:
        messages = list(state.get("messages", []))
        last_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
        tool_calls = list(getattr(last_ai, "tool_calls", None) or [])
        iter_count = int(state.get("iteration_count", 0))
        existing_hashes = list(state.get("executed_tool_hashes", []))

        tripped, reason, updated_hashes = check_cycle_and_repeat(
            iteration_count=iter_count,
            executed_hashes=existing_hashes,
            tool_calls=tool_calls,
            max_iterations=MAX_ITERATIONS,
        )
        if tripped:
            return {
                "executed_tool_hashes": updated_hashes,
                "error_reason": reason,
            }

        sensitive_call = next(
            (tc for tc in tool_calls if is_tool_sensitive(str(tc.get("name", "")))),
            None,
        )
        if sensitive_call is not None:
            pending = {
                "id": sensitive_call.get("id", "pending_call"),
                "name": sensitive_call.get("name", ""),
                "args": sensitive_call.get("args", {}),
                "risk": "HIGH",
            }
            return {
                "executed_tool_hashes": updated_hashes,
                "pending_approval": pending,
                "approval_status": None,
                "error_reason": None,
            }

        return {
            "executed_tool_hashes": updated_hashes,
            "pending_approval": None,
            "error_reason": None,
        }

    def human_approval_gate(state: AgentState) -> dict[str, Any]:
        pending = state.get("pending_approval") or {}
        decision = interrupt(
            {
                "status": "AWAITING_HUMAN_APPROVAL",
                "tool_name": pending.get("name", ""),
                "arguments": pending.get("args", {}),
                "risk": pending.get("risk", "HIGH"),
            }
        )

        if isinstance(decision, dict):
            raw_status = str(decision.get("approval_status", "REJECTED")).upper()
        else:
            raw_status = str(decision or "REJECTED").upper()

        normalized_status: Literal["APPROVED", "REJECTED"] = (
            "APPROVED" if raw_status == "APPROVED" else "REJECTED"
        )
        return {
            "approval_status": normalized_status,
        }

    def tool_executor_node(state: AgentState) -> dict[str, Any]:
        messages = list(state.get("messages", []))
        last_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
        tool_calls = list(getattr(last_ai, "tool_calls", None) or [])
        force_err = bool(state.get("force_tool_error", False))
        approval_status = state.get("approval_status")
        pending = state.get("pending_approval") or {}

        if approval_status == "REJECTED":
            tool_msgs: list[ToolMessage] = []
            for tc in tool_calls:
                tc_id = str(tc.get("id", "call_unknown"))
                tc_name = str(tc.get("name", "unknown_tool"))
                tool_msgs.append(
                    ToolMessage(
                        content=json.dumps(
                            {
                                "status": "REJECTED_BY_OPERATOR",
                                "tool": tc_name,
                                "message": (
                                    f"Human operator REJECTED '{tc_name}'. Do not retry this exact "
                                    "sensitive action; inform the user that the operation was cancelled."
                                ),
                            }
                        ),
                        tool_call_id=tc_id,
                    )
                )
            return {
                "messages": tool_msgs,
                "pending_approval": None,
            }

        tool_msgs = []
        for tc in tool_calls:
            tc_id = str(tc.get("id", "call_unknown"))
            tc_name = str(tc.get("name", ""))
            tc_args = tc.get("args") if isinstance(tc.get("args"), dict) else {}

            if force_err:
                output = json.dumps({"error": f"Simulated transient failure in '{tc_name}'."})
            else:
                tool_obj = TOOLS_BY_NAME.get(tc_name)
                if tool_obj is None:
                    output = json.dumps({"error": f"Unknown tool '{tc_name}'."})
                else:
                    try:
                        output = str(tool_obj.invoke(tc_args))
                    except Exception as exc:
                        output = json.dumps({"error": f"Tool execution error: {exc}"})

            tool_msgs.append(ToolMessage(content=output, tool_call_id=tc_id))

        return {
            "messages": tool_msgs,
            "pending_approval": None if pending else state.get("pending_approval"),
        }

    def error_node(state: AgentState) -> dict[str, Any]:
        reason = state.get("error_reason") or "Execution halted by safety/loop guardrails."
        return {
            "messages": [AIMessage(content=f"[HALTED] {reason}")],
            "pending_approval": None,
        }

    def route_after_agent(state: AgentState) -> Literal["circuit_breaker_node", "__end__"]:
        messages = list(state.get("messages", []))
        last_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
        tool_calls = getattr(last_ai, "tool_calls", None) or []
        if tool_calls:
            return "circuit_breaker_node"
        return "__end__"

    def route_after_circuit_breaker(
        state: AgentState,
    ) -> Literal["error_node", "human_approval_gate", "tool_executor_node"]:
        if state.get("error_reason"):
            return "error_node"
        if state.get("pending_approval"):
            return "human_approval_gate"
        return "tool_executor_node"

    builder = StateGraph(AgentState)
    builder.add_node("agent_node", agent_node)
    builder.add_node("circuit_breaker_node", circuit_breaker_node)
    builder.add_node("human_approval_gate", human_approval_gate)
    builder.add_node("tool_executor_node", tool_executor_node)
    builder.add_node("error_node", error_node)

    builder.add_edge(START, "agent_node")
    builder.add_conditional_edges("agent_node", route_after_agent)
    builder.add_conditional_edges("circuit_breaker_node", route_after_circuit_breaker)
    builder.add_edge("human_approval_gate", "tool_executor_node")
    builder.add_edge("tool_executor_node", "agent_node")
    builder.add_edge("error_node", END)

    return builder.compile(checkpointer=cp)
