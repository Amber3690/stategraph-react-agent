from typing import Annotated, Any, Literal, Optional, TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    iteration_count: int
    executed_tool_hashes: list[str]
    pending_approval: Optional[dict[str, Any]]
    approval_status: Optional[Literal["APPROVED", "REJECTED"]]
    error_reason: Optional[str]
    force_tool_error: bool
