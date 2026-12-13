import json
from typing import Any
from langchain_core.tools import tool

SENSITIVE_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "scale_kubernetes_cluster",
        "execute_wire_transfer",
    }
)

_MOCK_METRICS: dict[str, dict[str, Any]] = {
    "auth-service": {
        "service_name": "auth-service",
        "error_rate_pct": 8.4,
        "p99_latency_ms": 420,
        "current_replicas": 3,
        "status": "DEGRADED",
    },
    "billing-service": {
        "service_name": "billing-service",
        "error_rate_pct": 0.4,
        "p99_latency_ms": 85,
        "current_replicas": 4,
        "status": "HEALTHY",
    },
    "inventory-service": {
        "service_name": "inventory-service",
        "error_rate_pct": 1.1,
        "p99_latency_ms": 110,
        "current_replicas": 3,
        "status": "HEALTHY",
    },
}

_MOCK_BALANCES: dict[str, dict[str, Any]] = {
    "OPS-MAIN": {"account_id": "OPS-MAIN", "available_usd": 48500.00, "currency": "USD"},
    "INCIDENT-POOL": {"account_id": "INCIDENT-POOL", "available_usd": 12000.00, "currency": "USD"},
}


@tool(extras={"is_sensitive": False})
def query_service_metrics(service_name: str) -> str:
    """Read-only lookup of live error rate, latency, and replica count for a cloud service."""
    key = service_name.strip().lower()
    payload = _MOCK_METRICS.get(
        key,
        {
            "service_name": service_name.strip(),
            "error_rate_pct": 1.8,
            "p99_latency_ms": 135,
            "current_replicas": 2,
            "status": "HEALTHY",
        },
    )
    return json.dumps(payload)


@tool(extras={"is_sensitive": False})
def check_billing_balance(account_id: str) -> str:
    """Read-only lookup of available USD funds for an operational billing account."""
    acct = _MOCK_BALANCES.get(
        account_id.strip().upper(),
        {"account_id": account_id.strip().upper(), "available_usd": 25000.00, "currency": "USD"},
    )
    return json.dumps(acct)


@tool(extras={"is_sensitive": True})
def scale_kubernetes_cluster(service_name: str, replica_count: int) -> str:
    """Sensitive mutation: scale Kubernetes deployment replicas for a production/staging service."""
    if replica_count < 1 or replica_count > 50:
        return json.dumps({"error": "replica_count must be between 1 and 50."})
    return json.dumps(
        {
            "action": "scale_kubernetes_cluster",
            "service_name": service_name,
            "new_replicas": replica_count,
            "status": "SCALED",
        }
    )


@tool(extras={"is_sensitive": True})
def execute_wire_transfer(recipient_id: str, amount_usd: float) -> str:
    """Sensitive financial action: execute an outbound USD wire transfer to a vendor or recipient."""
    if amount_usd <= 0 or amount_usd > 100000:
        return json.dumps({"error": "amount_usd must be positive and within single-transfer ceiling."})
    return json.dumps(
        {
            "action": "execute_wire_transfer",
            "recipient_id": recipient_id,
            "amount_usd": round(float(amount_usd), 2),
            "status": "TRANSFERRED",
        }
    )


ALL_TOOLS = [
    query_service_metrics,
    check_billing_balance,
    scale_kubernetes_cluster,
    execute_wire_transfer,
]

TOOLS_BY_NAME: dict[str, Any] = {t.name: t for t in ALL_TOOLS}


def is_tool_sensitive(tool_name: str) -> bool:
    if tool_name in SENSITIVE_TOOL_NAMES:
        return True
    tool_obj = TOOLS_BY_NAME.get(tool_name)
    if tool_obj is None:
        return True
    extras = getattr(tool_obj, "extras", None) or {}
    return bool(extras.get("is_sensitive", False))
