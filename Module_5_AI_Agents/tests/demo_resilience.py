"""Offline resilience walkthrough with deterministic, explicitly injected faults."""

import asyncio
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcp.types import CallToolResult, TextContent

from agents.base_agent import AgentErrorDetails, AgentResult, AgentTask, BaseAgent
from agents.news_agent import NewsTask
from agents.supervisor import Supervisor
from agents.weather_agent import WeatherTask
from core.execution_trace import ExecutionTrace, bind_task_trace
from core.memory import ConversationMemory
from utils.cache import InMemoryToolCache
from utils.mcp_client import MCPClient


def _mcp_result(payload: dict[str, Any]) -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text="Injected MCP response")],
        structured_content=payload,
    )


class _InjectedSession:
    """Return a known sequence of tool outcomes without network access."""

    def __init__(self, outcomes: list[dict[str, Any]]) -> None:
        self.outcomes = list(outcomes)
        self.attempts = 0

    async def call_tool(
        self,
        name: str,
        *,
        arguments: dict[str, Any],
        read_timeout_seconds: float,
    ) -> CallToolResult:
        self.attempts += 1
        return _mcp_result(self.outcomes.pop(0))


async def _run_injected_tool_case(
    label: str, outcomes: list[dict[str, Any]]
) -> tuple[dict[str, Any], ExecutionTrace, int]:
    print(f"\nFault injection: {label} (offline MCP session mock)")
    client = MCPClient(
        "news",
        cache=InMemoryToolCache(),
        retry_backoff_seconds=0,
    )
    session = _InjectedSession(outcomes)
    client._session = session
    trace = ExecutionTrace(
        request_id=f"demo-{label}",
        conversation_id="offline-demo",
        plan_id="injected-plan",
    )
    with bind_task_trace(
        trace,
        plan_id="injected-plan",
        task_id="injected-news-task",
        agent_name="News Agent",
    ):
        response = await client.call_tool(
            "search_news",
            {"topic": "AI", "limit": 5, "language": "en", "country": "US"},
        )
    for event in trace.events:
        print(
            f"  {event.event_type}: {event.outcome}; tool={event.mcp_tool_name}; "
            f"attempt={event.attempt_number}; decision={event.recovery_decision or '-'}"
        )
    print(
        f"  Final provider result: {response.get('status')}; "
        f"actual injected attempts={session.attempts}"
    )
    return response, trace, session.attempts


class _CombinedAgent(BaseAgent):
    """Return a deterministic result for the combined partial-success case."""

    def __init__(self, name: str, *, fail: bool = False) -> None:
        super().__init__(
            name=name,
            role="offline fault-injection agent",
            description="Deterministic demonstration-only fake.",
            capabilities=("offline-demo",),
        )
        self.fail = fail

    async def execute(self, task: AgentTask) -> AgentResult:
        if self.fail:
            return AgentResult(
                agent_name=self.name,
                task_id=task.task_id,
                execution_status="error",
                response="The injected Weather task failed.",
                error_details=AgentErrorDetails(
                    code="connection_error",
                    message="Injected network connection failure.",
                ),
                execution_duration_seconds=0.01,
            )
        assert isinstance(task, NewsTask)
        articles = [
            {
                "title": f"Injected article {index}",
                "publisher": "Offline fixture",
                "published_at": "2026-12-19T10:00:00+00:00",
                "article_url": (
                    "https://news.google.com/rss/articles/"
                    f"injected-{index}"
                ),
            }
            for index in range(task.limit)
        ]
        return AgentResult(
            agent_name=self.name,
            task_id=task.task_id,
            execution_status="success",
            response="Injected News success.",
            structured_data={
                "provider": "Offline fixture",
                "query": task.topic,
                "articles": articles,
            },
            source_attribution=["Offline fixture"],
            tools_invoked=["search_news"],
            execution_duration_seconds=0.01,
        )


async def run_demo() -> dict[str, Any]:
    """Run isolated transient, permanent, exhausted, partial, cache, and trace cases."""
    recovered, recovered_trace, recovered_attempts = await _run_injected_tool_case(
        "transient-then-success",
        [
            {
                "status": "error",
                "error": {
                    "code": "temporary_upstream_failure",
                    "message": "Injected temporary failure.",
                },
            },
            {
                "status": "ok",
                "retrieved_at": "2026-12-19T10:00:00+00:00",
                "articles": [{"title": "Recovered", "article_url": "https://news.google.com/a"}],
            },
        ],
    )
    assert recovered["status"] == "ok" and recovered_attempts == 2
    assert any(event.event_type == "recovery" for event in recovered_trace.events)

    permanent, _, permanent_attempts = await _run_injected_tool_case(
        "permanent-malformed-feed",
        [
            {
                "status": "error",
                "error": {
                    "code": "malformed_rss",
                    "message": "Injected malformed feed.",
                },
            }
        ],
    )
    assert permanent["status"] == "error" and permanent_attempts == 1

    exhausted, _, exhausted_attempts = await _run_injected_tool_case(
        "transient-budget-exhausted",
        [
            {
                "status": "error",
                "error": {
                    "code": "timeout",
                    "message": "Injected timeout.",
                },
            },
            {
                "status": "error",
                "error": {
                    "code": "timeout",
                    "message": "Injected timeout again.",
                },
            },
        ],
    )
    assert exhausted["status"] == "error" and exhausted_attempts == 2

    print("\nFault injection: combined request with one successful independent agent")
    combined = await Supervisor(
        weather_agent=_CombinedAgent("Weather Agent", fail=True),
        news_agent=_CombinedAgent("News Agent"),
        memory=ConversationMemory("offline-partial"),
    ).execute("Weather in Paris and latest headlines")
    assert combined.status == "partial_success"
    assert [result.execution_status for result in combined.agent_results] == [
        "error",
        "success",
    ]
    print(
        f"  Aggregate status={combined.status}; weather="
        f"{combined.agent_results[0].execution_status}; news="
        f"{combined.agent_results[1].execution_status}; "
        f"system failure={combined.evaluation.system_failure}"
    )

    print("\nCache demonstration: controlled expiry")
    monotonic_now = [10.0]
    wall_now = [datetime(2026, 12, 19, tzinfo=timezone.utc)]
    cache = InMemoryToolCache(
        monotonic_clock=lambda: monotonic_now[0],
        utc_clock=lambda: wall_now[0],
    )
    key = cache.make_key("weather", "get_weather", {"latitude": 43.25})
    cache.store(key, {"retrieved_at": wall_now[0].isoformat()}, ttl_seconds=5)
    print(f"  Before expiry: cache_hit={cache.lookup(key).hit}")
    monotonic_now[0] += 5
    wall_now[0] = wall_now[0].replace(second=5)
    expired = cache.lookup(key)
    assert expired.expired and not expired.hit
    print(f"  At expiry: cache_hit={expired.hit}; expired={expired.expired}")

    summary = {
        "recovered_attempts": recovered_attempts,
        "permanent_failure_attempts": permanent_attempts,
        "exhausted_attempts": exhausted_attempts,
        "combined_status": combined.status,
        "cache_expired": expired.expired,
        "trace_events": len(recovered_trace.events),
    }
    print(f"\nOffline resilience demo summary: {summary}")
    return summary


def main() -> None:
    """Run all deterministic assertions and use a failing exit on regression."""
    asyncio.run(run_demo())


if __name__ == "__main__":
    main()
