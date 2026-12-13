from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from src.circuit_breaker import compute_tool_call_hash
from src.graph import build_agent_graph


def test_maximum_iteration_hard_bound():
    step = {"n": 0}

    def fake_llm_factory():
        class FakeBoundModel:
            def invoke(self, messages):
                step["n"] += 1
                # Vary arguments slightly on each turn so iteration_count > 6 is reached
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": f"call_iter_{step['n']}",
                            "name": "query_service_metrics",
                            "args": {"service_name": f"svc-{step['n']}"},
                        }
                    ],
                )

        return FakeBoundModel()

    cp = MemorySaver()
    graph = build_agent_graph(checkpointer=cp, llm_factory=fake_llm_factory)
    cfg = {"configurable": {"thread_id": "test-max-iter-3"}}
    state = graph.invoke(
        {
            "messages": [("user", "Keep polling metrics.")],
            "iteration_count": 0,
            "executed_tool_hashes": [],
            "pending_approval": None,
            "approval_status": None,
            "error_reason": None,
            "force_tool_error": False,
        },
        config=cfg,
    )

    assert state["iteration_count"] == 7
    assert "Circuit breaker tripped" in (state.get("error_reason") or "")
    assert "[HALTED]" in state["messages"][-1].content


def test_sha256_payload_hash_tripping():
    h1 = compute_tool_call_hash("check_billing_balance", {"account_id": "OPS-MAIN", "flag": True})
    h2 = compute_tool_call_hash("check_billing_balance", {"flag": True, "account_id": "OPS-MAIN"})
    assert h1 == h2

    def fake_llm_factory():
        class FakeBoundModel:
            def invoke(self, messages):
                # Always emit the exact same call on every agent turn
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_dup",
                            "name": "check_billing_balance",
                            "args": {"account_id": "OPS-MAIN"},
                        }
                    ],
                )

        return FakeBoundModel()

    cp = MemorySaver()
    graph = build_agent_graph(checkpointer=cp, llm_factory=fake_llm_factory)
    cfg = {"configurable": {"thread_id": "test-repeat-hash-4"}}
    state = graph.invoke(
        {
            "messages": [("user", "Check balance repeatedly.")],
            "iteration_count": 0,
            "executed_tool_hashes": [],
            "pending_approval": None,
            "approval_status": None,
            "error_reason": None,
            "force_tool_error": False,
        },
        config=cfg,
    )

    assert "duplicate consecutive tool call" in (state.get("error_reason") or "").lower()
    assert "[HALTED]" in state["messages"][-1].content
