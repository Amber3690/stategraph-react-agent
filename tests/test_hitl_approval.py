from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from src.graph import build_agent_graph


def _sensitive_llm_factory():
    def factory():
        class FakeBoundModel:
            def invoke(self, messages):
                has_tool_msg = any(isinstance(m, ToolMessage) for m in messages)
                if not has_tool_msg:
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "call_wire_1",
                                "name": "execute_wire_transfer",
                                "args": {"recipient_id": "V-8812", "amount_usd": 1500.0},
                            }
                        ],
                    )
                last_tool = next(m for m in reversed(messages) if isinstance(m, ToolMessage))
                if "REJECTED_BY_OPERATOR" in str(last_tool.content):
                    return AIMessage(
                        content="Wire transfer to V-8812 was cancelled per operator rejection."
                    )
                return AIMessage(
                    content="Wire transfer of $1,500.00 to V-8812 completed after approval."
                )

        return FakeBoundModel()

    return factory


def test_sensitive_action_interruption():
    cp = MemorySaver()
    graph = build_agent_graph(checkpointer=cp, llm_factory=_sensitive_llm_factory())
    cfg = {"configurable": {"thread_id": "test-hitl-pause-5"}}

    graph.invoke(
        {
            "messages": [("user", "Transfer $1,500 to V-8812.")],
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
    assert "human_approval_gate" in snap.next
    assert snap.values["pending_approval"]["name"] == "execute_wire_transfer"


def test_approval_resumption():
    cp = MemorySaver()
    graph = build_agent_graph(checkpointer=cp, llm_factory=_sensitive_llm_factory())
    cfg = {"configurable": {"thread_id": "test-hitl-approve-6"}}

    graph.invoke(
        {
            "messages": [("user", "Transfer $1,500 to V-8812.")],
            "iteration_count": 0,
            "executed_tool_hashes": [],
            "pending_approval": None,
            "approval_status": None,
            "error_reason": None,
            "force_tool_error": False,
        },
        config=cfg,
    )

    resumed = graph.invoke(Command(resume={"approval_status": "APPROVED"}), config=cfg)
    snap = graph.get_state(cfg)
    assert not snap.next
    assert resumed["approval_status"] == "APPROVED"
    assert any("TRANSFERRED" in str(getattr(m, "content", "")) for m in resumed["messages"])
    assert "completed after approval" in resumed["messages"][-1].content


def test_rejection_recovery():
    cp = MemorySaver()
    graph = build_agent_graph(checkpointer=cp, llm_factory=_sensitive_llm_factory())
    cfg = {"configurable": {"thread_id": "test-hitl-reject-7"}}

    graph.invoke(
        {
            "messages": [("user", "Transfer $1,500 to V-8812.")],
            "iteration_count": 0,
            "executed_tool_hashes": [],
            "pending_approval": None,
            "approval_status": None,
            "error_reason": None,
            "force_tool_error": False,
        },
        config=cfg,
    )

    resumed = graph.invoke(Command(resume={"approval_status": "REJECTED"}), config=cfg)
    snap = graph.get_state(cfg)
    assert not snap.next
    assert resumed["approval_status"] == "REJECTED"
    assert any("REJECTED_BY_OPERATOR" in str(getattr(m, "content", "")) for m in resumed["messages"])
    assert "cancelled" in resumed["messages"][-1].content.lower()
