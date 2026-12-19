"""Session-scoped orchestration and exactly-once request bookkeeping."""

import asyncio
import logging
from time import perf_counter
from typing import Any, Callable, MutableMapping
from uuid import uuid4

from agents.supervisor import Supervisor, SupervisorResult

logger = logging.getLogger(__name__)

Executor = Callable[[Supervisor, str, str], SupervisorResult]


def initialize_session_state(state: MutableMapping[str, Any]) -> None:
    """Create isolated runtime, history, and statistics for one browser session."""
    if "supervisor" not in state:
        state["supervisor"] = Supervisor()
    state.setdefault("messages", [])
    state.setdefault("processed_submission_ids", [])
    state.setdefault("show_technical_details", False)
    state.setdefault("execution_strategy", "parallel")
    state.setdefault("session_stats", _empty_stats())


def execute_supervisor_request(
    supervisor: Supervisor, query: str, strategy: str
) -> SupervisorResult:
    """Run one Supervisor request on a fresh event loop, closed on return."""
    return asyncio.run(supervisor.execute(query, strategy=strategy))


def submit_request(
    state: MutableMapping[str, Any],
    query: str,
    *,
    submission_id: str | None = None,
    strategy: str | None = None,
    executor: Executor | None = None,
) -> bool:
    """Execute a unique submission once and persist its result in session state."""
    normalized_query = query.strip()
    if not normalized_query:
        return False

    identifier = submission_id or uuid4().hex
    processed = state.setdefault("processed_submission_ids", [])
    if identifier in processed:
        return False
    processed.append(identifier)
    state["processed_submission_ids"] = processed[-500:]

    state["messages"].append({"role": "user", "content": normalized_query})
    stats = state["session_stats"]
    stats["submitted_requests"] += 1
    started = perf_counter()
    try:
        run = executor or execute_supervisor_request
        result = run(
            state["supervisor"],
            normalized_query,
            strategy or state["execution_strategy"],
        )
    except Exception:
        duration = max(0.0, perf_counter() - started)
        logger.exception("Streamlit request execution failed.")
        state["messages"].append(
            {
                "role": "assistant",
                "content": "The request could not be completed. Please try again.",
                "error": True,
                "wall_time_seconds": duration,
                "submission_id": identifier,
            }
        )
        stats["failed_requests"] += 1
        _record_duration(stats, duration)
        return True

    duration = max(0.0, perf_counter() - started)
    state["messages"].append(
        {
            "role": "assistant",
            "content": result.response,
            "result": result,
            "wall_time_seconds": duration,
            "submission_id": identifier,
        }
    )
    _update_stats(stats, result, duration)
    return True


def reset_conversation(state: MutableMapping[str, Any]) -> None:
    """Clear conversational state and statistics while retaining the data cache."""
    state["supervisor"].memory.reset()
    state["messages"] = []
    state["processed_submission_ids"] = []
    state["session_stats"] = _empty_stats()


def start_independent_session(state: MutableMapping[str, Any]) -> None:
    """Replace the Supervisor, memory, cache, history, and statistics."""
    state["supervisor"] = Supervisor()
    state["messages"] = []
    state["processed_submission_ids"] = []
    state["session_stats"] = _empty_stats()


def build_refresh_query(context: Any) -> str:
    """Build a fresh-search phrase that keeps the saved news query parameters."""
    count = getattr(context, "limit", 5)
    language = getattr(context, "language", "en")
    country = getattr(context, "country", "US")
    prefix = f"Refresh {count} language {language} country {country}"
    topic = getattr(context, "topic", None)
    category = getattr(context, "category", None)
    if topic:
        return f"{prefix} news about {topic}, {count} articles"
    if category:
        return f"{prefix} {category} news, {count} articles"
    return f"{prefix} latest news, {count} articles"


def _empty_stats() -> dict[str, Any]:
    return {
        "submitted_requests": 0,
        "successful_requests": 0,
        "partial_successes": 0,
        "clarification_requests": 0,
        "no_result_requests": 0,
        "failed_requests": 0,
        "mcp_tool_invocations": 0,
        "cache_hits": 0,
        "cache_misses": 0,
        "retry_attempts": 0,
        "request_durations_seconds": [],
    }


def _update_stats(
    stats: dict[str, Any], result: SupervisorResult, wall_time_seconds: float
) -> None:
    """Count only measured outcomes and events from this unique request."""
    if result.status in {"success", "conversational"}:
        stats["successful_requests"] += 1
    elif result.status == "partial_success":
        stats["partial_successes"] += 1
    elif result.status == "clarification_required":
        stats["clarification_requests"] += 1
    elif result.status == "no_results":
        stats["no_result_requests"] += 1
    elif result.status == "error":
        stats["failed_requests"] += 1

    events = result.execution_trace.events
    stats["mcp_tool_invocations"] += sum(
        event.event_type == "tool" for event in events
    )
    stats["cache_hits"] += sum(
        event.event_type == "cache" and event.outcome == "hit"
        for event in events
    )
    stats["cache_misses"] += sum(
        event.event_type == "cache" and event.outcome in {"miss", "expired"}
        for event in events
    )
    stats["retry_attempts"] += sum(
        event.event_type == "recovery" and event.outcome == "retrying"
        for event in events
    )
    _record_duration(stats, wall_time_seconds)


def _record_duration(stats: dict[str, Any], duration: float) -> None:
    durations = stats["request_durations_seconds"]
    durations.append(duration)
    stats["request_durations_seconds"] = durations[-100:]
