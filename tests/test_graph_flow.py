from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from src.graph import build_agent_graph


def test_safe_tool_autonomous_traversal():
    calls = {"n": 0}

    def fake_llm_factory():
        class FakeBoundModel:
            def invoke(self, messages):
                calls["n"] += 1
                if calls["n"] == 1:
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "call_metrics_1",
                                "name": "query_service_metrics",
                                "args": {"service_name": "billing-service"},
                            }
                        ],
                    )
                return AIMessage(content="billing-service is healthy with 0.4% error rate.")

        return FakeBoundModel()

    cp = MemorySaver()
    graph = build_agent_graph(checkpointer=cp, llm_factory=fake_llm_factory)
    cfg = {"configurable": {"thread_id": "test-safe-flow-1"}}
    state = graph.invoke(
        {
            "messages": [("user", "Check billing-service metrics.")],
            "iteration_count": 0,
            "executed_tool_hashes": [],
            "pending_approval": None,
            "approval_status": None,
            "error_reason": None,
            "force_tool_error": False,
        },
        config=cfg,
    )

    snap = graph.get_state(cfg)
    assert not snap.next
    assert state["pending_approval"] is None
    assert "0.4%" in state["messages"][-1].content


def test_multi_turn_memory_checkpointing():
    seen_histories = []

    def fake_llm_factory():
        class FakeBoundModel:
            def invoke(self, messages):
                seen_histories.append([getattr(m, "content", "") for m in messages])
                last_text = str(getattr(messages[-1], "content", ""))
                if "Alice" in last_text:
                    return AIMessage(content="Got it, I will remember that your name is Alice.")
                recalled = any("Alice" in str(getattr(m, "content", "")) for m in messages)
                return AIMessage(
                    content="Your name is Alice." if recalled else "I do not see your name yet."
                )

        return FakeBoundModel()

    cp = MemorySaver()
    graph = build_agent_graph(checkpointer=cp, llm_factory=fake_llm_factory)
    cfg = {"configurable": {"thread_id": "test-memory-thread-2"}}

    graph.invoke(
        {
            "messages": [("user", "My name is Alice")],
            "iteration_count": 0,
            "executed_tool_hashes": [],
            "pending_approval": None,
            "approval_status": None,
            "error_reason": None,
            "force_tool_error": False,
        },
        config=cfg,
    )
    out2 = graph.invoke({"messages": [("user", "What is my name?")]}, config=cfg)

    assert "Alice" in out2["messages"][-1].content
    assert any("My name is Alice" in str(c) for hist in seen_histories for c in hist)
