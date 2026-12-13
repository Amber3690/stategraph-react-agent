import hashlib
import json
from typing import Any

MAX_ITERATIONS = 6


def compute_tool_call_hash(tool_name: str, args: dict[str, Any]) -> str:
    canonical_args = json.dumps(args or {}, sort_keys=True, separators=(",", ":"), default=str)
    payload = f"{tool_name.strip()}::{canonical_args}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def check_cycle_and_repeat(
    iteration_count: int,
    executed_hashes: list[str],
    tool_calls: list[dict[str, Any]],
    max_iterations: int = MAX_ITERATIONS,
) -> tuple[bool, str | None, list[str]]:
    if iteration_count > max_iterations:
        return (
            True,
            f"Circuit breaker tripped: iteration_count ({iteration_count}) exceeded max_iterations ({max_iterations}).",
            list(executed_hashes),
        )

    updated_hashes = list(executed_hashes)
    for call in tool_calls:
        name = str(call.get("name", ""))
        args = call.get("args") if isinstance(call.get("args"), dict) else {}
        digest = compute_tool_call_hash(name, args)
        if updated_hashes and updated_hashes[-1] == digest:
            return (
                True,
                f"Circuit breaker tripped: duplicate consecutive tool call detected for '{name}' (hash={digest[:12]}).",
                updated_hashes,
            )
        updated_hashes.append(digest)

    return False, None, updated_hashes
