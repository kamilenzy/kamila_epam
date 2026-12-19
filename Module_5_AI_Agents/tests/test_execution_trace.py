"""Tests for bounded, request-scoped execution trace events."""

from core.execution_trace import (
    ExecutionTrace,
    bind_task_trace,
    record_active_tool_event,
)


def test_events_include_request_plan_task_tool_and_cache_metadata() -> None:
    trace = ExecutionTrace(
        request_id="request-1",
        conversation_id="session-1",
        plan_id="plan-1",
    )
    with bind_task_trace(
        trace,
        plan_id="plan-1",
        task_id="task-1",
        agent_name="News Agent",
    ):
        record_active_tool_event(
            event_type="tool",
            tool_name="search_news",
            outcome="success",
            duration_seconds=0.25,
            message="MCP tool returned a structured provider result.",
            attempt_number=2,
            cache_status="miss",
        )
        record_active_tool_event(
            event_type="cache",
            tool_name="search_news",
            outcome="hit",
            duration_seconds=0,
            message="Cache hit.",
            cache_status="hit",
            cache_age_seconds=4.5,
        )

    tool, cache = trace.events
    assert tool.request_id == "request-1"
    assert tool.conversation_id == "session-1"
    assert tool.plan_id == "plan-1"
    assert tool.task_id == "task-1"
    assert tool.agent_name == "News Agent"
    assert tool.mcp_tool_name == "search_news"
    assert tool.attempt_number == 2
    assert cache.cache_status == "hit"
    assert cache.cache_age_seconds == 4.5


def test_unbound_tool_events_are_not_fabricated() -> None:
    trace = ExecutionTrace(request_id="r", conversation_id="c")
    assert (
        record_active_tool_event(
            event_type="tool",
            tool_name="get_weather",
            outcome="success",
            duration_seconds=0.01,
            message="No active trace.",
        )
        is None
    )
    assert trace.events == []


def test_trace_history_is_bounded_to_newest_events() -> None:
    trace = ExecutionTrace(
        request_id="r",
        conversation_id="c",
        max_events=2,
    )
    for index in range(3):
        trace.add_event(
            stage="Plan",
            event_type="stage",
            duration_seconds=0,
            outcome="completed",
            message=f"event-{index}",
        )

    assert [item.message for item in trace.events] == ["event-1", "event-2"]
