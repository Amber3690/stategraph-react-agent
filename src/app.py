from typing import Any
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
import streamlit as st

from src.graph import build_agent_graph

load_dotenv()

st.set_page_config(
    page_title="State-Graph ReAct Agent & HITL Console",
    layout="wide",
)

if "checkpointer" not in st.session_state:
    st.session_state.checkpointer = MemorySaver()
if "graph" not in st.session_state:
    st.session_state.graph = build_agent_graph(checkpointer=st.session_state.checkpointer)
if "thread_id" not in st.session_state:
    st.session_state.thread_id = "ops-thread-001"
if "last_state_snapshot" not in st.session_state:
    st.session_state.last_state_snapshot = None


def _get_snapshot(thread_id: str) -> Any:
    cfg = {"configurable": {"thread_id": thread_id}}
    return st.session_state.graph.get_state(cfg)


def _serialize_messages(msgs: list[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in msgs:
        out.append(
            {
                "type": type(m).__name__,
                "content": getattr(m, "content", ""),
                "tool_calls": getattr(m, "tool_calls", None),
                "tool_call_id": getattr(m, "tool_call_id", None),
            }
        )
    return out


st.title("State-Graph ReAct Agent (Short-Term Memory, Cycle Bounds & HITL)")
st.caption(
    "Nodes: agent_node -> circuit_breaker_node -> human_approval_gate / tool_executor_node / error_node"
)

with st.sidebar:
    st.header("Session & Loop Controls")
    thread_id = st.text_input("Session Thread ID", value=st.session_state.thread_id)
    st.session_state.thread_id = thread_id.strip() or "ops-thread-001"
    force_err = st.toggle(
        "Circuit Breaker Test Trigger (Inject Tool Error)",
        value=False,
        help="Simulates failing tool outputs to verify max_iterations=6 and SHA-256 repeat detection.",
    )
    if st.button("New Thread Session"):
        st.session_state.thread_id = f"ops-thread-{abs(hash(st.session_state.thread_id)) % 9000 + 1000}"
        st.session_state.last_state_snapshot = None
        st.rerun()

config = {"configurable": {"thread_id": st.session_state.thread_id}}
snap = _get_snapshot(st.session_state.thread_id)
state_vals: dict[str, Any] = dict(snap.values) if snap and snap.values else {}
next_nodes = list(snap.next) if snap and snap.next else []

col_chat, col_state = st.columns([1.2, 1.0])

with col_chat:
    st.subheader("Interactive Chat & Operator Console")

    default_prompt = (
        "Check the current error rate on the auth-service. If it's over 5%, scale its replicas to 10 "
        "and transfer $1,500 to the contracted on-call engineering firm (Vendor ID: V-8812) for emergency mitigation."
    )
    user_msg = st.text_area("Operator Prompt", value=default_prompt, height=105)
    send_clicked = st.button("Send Turn to Graph", type="primary")

    if send_clicked and user_msg.strip():
        initial_input: dict[str, Any] = {
            "messages": [HumanMessage(content=user_msg.strip())],
            "force_tool_error": force_err,
            "error_reason": None,
        }
        if "iteration_count" not in state_vals:
            initial_input["iteration_count"] = 0
        if "executed_tool_hashes" not in state_vals:
            initial_input["executed_tool_hashes"] = []

        st.session_state.graph.invoke(initial_input, config=config)
        snap = _get_snapshot(st.session_state.thread_id)
        state_vals = dict(snap.values) if snap and snap.values else {}
        next_nodes = list(snap.next) if snap and snap.next else []

    # Human-in-the-Loop Approval Card when interrupted
    pending = state_vals.get("pending_approval")
    if next_nodes and "human_approval_gate" in next_nodes and pending:
        st.warning("Graph Suspended at `human_approval_gate` — Operator Decision Required")
        with st.container(border=True):
            st.markdown("### Human Approval Action Card")
            st.markdown(f"**Requested Action:** `{pending.get('name')}`")
            st.markdown(f"**Risk Classification:** `{pending.get('risk', 'HIGH')}`")
            st.markdown("**Parameters:**")
            st.json(pending.get("args", {}))

            b_col1, b_col2 = st.columns(2)
            with b_col1:
                if st.button("Approve Action", type="primary"):
                    st.session_state.graph.invoke(
                        Command(resume={"approval_status": "APPROVED"}),
                        config=config,
                    )
                    st.rerun()
            with b_col2:
                if st.button("Reject Action"):
                    st.session_state.graph.invoke(
                        Command(resume={"approval_status": "REJECTED"}),
                        config=config,
                    )
                    st.rerun()

    st.divider()
    st.subheader("Conversation & Tool Trace")
    for m in state_vals.get("messages", []):
        if isinstance(m, HumanMessage):
            with st.chat_message("user"):
                st.write(m.content)
        elif isinstance(m, AIMessage):
            with st.chat_message("assistant"):
                if m.content:
                    st.write(m.content)
                if getattr(m, "tool_calls", None):
                    st.caption(f"Proposed tool calls: {m.tool_calls}")
        elif isinstance(m, ToolMessage):
            with st.expander(f"Tool Observation (`tool_call_id={m.tool_call_id}`)", expanded=False):
                st.code(m.content, language="json")

with col_state:
    st.subheader("Live Graph State & Node Inspector")
    active_label = " -> ".join(next_nodes) if next_nodes else ("PAUSED" if pending else "END / IDLE")
    st.markdown(f"**Next / Paused Node(s):** `{active_label}`")
    st.metric("Iteration Count (Max = 6)", value=int(state_vals.get("iteration_count", 0)))
    st.markdown(f"**Approval Status:** `{state_vals.get('approval_status')}`")
    if state_vals.get("error_reason"):
        st.error(state_vals["error_reason"])

    st.markdown("**Checkpointed State JSON:**")
    serializable_state = {
        "thread_id": st.session_state.thread_id,
        "next_nodes": next_nodes,
        "iteration_count": state_vals.get("iteration_count", 0),
        "approval_status": state_vals.get("approval_status"),
        "pending_approval": state_vals.get("pending_approval"),
        "error_reason": state_vals.get("error_reason"),
        "executed_tool_hashes_count": len(state_vals.get("executed_tool_hashes", [])),
        "messages": _serialize_messages(state_vals.get("messages", [])),
    }
    st.json(serializable_state)
