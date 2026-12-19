"""Live cache and cached-candidate smoke test using the configured MCP servers."""

import asyncio
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.base_agent import AgentResult
from agents.supervisor import Supervisor, SupervisorResult
from core.memory import ConversationMemory, normalize_article_identifier
from utils.cache import InMemoryToolCache


def _news_result(result: SupervisorResult) -> AgentResult:
    matches = [
        item for item in result.agent_results if item.agent_name == "News Agent"
    ]
    if not matches:
        raise AssertionError("The live request returned no News Agent result.")
    return matches[0]


def _article_ids(result: AgentResult) -> set[str]:
    articles = result.structured_data.get("articles", [])
    if not isinstance(articles, list):
        return set()
    return {
        identifier
        for article in articles
        if isinstance(article, dict)
        and isinstance(article.get("article_url"), str)
        and (identifier := normalize_article_identifier(article["article_url"]))
    }


def _cache_event(result: SupervisorResult, *, tool: str, outcome: str):
    return next(
        (
            event
            for event in result.execution_trace.events
            if event.event_type == "cache"
            and event.mcp_tool_name == tool
            and event.outcome == outcome
        ),
        None,
    )


def _tool_invocation_count(result: SupervisorResult, tool: str) -> int:
    return sum(
        1
        for event in result.execution_trace.events
        if event.event_type == "tool"
        and event.mcp_tool_name == tool
        and event.outcome in {"success", "error"}
    )


def _print_request(label: str, result: SupervisorResult) -> None:
    """Print measured duration, cache state, calls, and timestamps compactly."""
    cache_events = [
        event
        for event in result.execution_trace.events
        if event.event_type == "cache"
        and event.outcome in {"hit", "miss", "expired", "bypassed"}
    ]
    cache_state = ", ".join(
        f"{event.mcp_tool_name}:{event.cache_status}"
        f"{' age=' + format(event.cache_age_seconds, '.2f') + 's' if event.cache_age_seconds is not None else ''}"
        for event in cache_events
    ) or "none"
    print(
        f"{label}: status={result.status}; "
        f"duration={result.execution_duration_seconds:.3f}s; "
        f"strategy={result.execution_plan.strategy}; "
        f"agent-reported tools={','.join(result.tools_invoked) or 'none'}; "
        f"cache={cache_state}"
    )
    for event in result.execution_trace.events:
        if event.event_type == "tool" and event.mcp_tool_name:
            print(
                f"  MCP invocation: {event.mcp_tool_name}, attempt="
                f"{event.attempt_number}, outcome={event.outcome}"
            )


async def run_live_smoke() -> dict[str, Any]:
    """Verify cache miss/hit/bypass and continuation filtering on cached candidates."""
    cache = InMemoryToolCache()
    supervisor = Supervisor(
        tool_cache=cache,
        task_timeout_seconds=45,
        request_timeout_seconds=60,
    )
    memory = ConversationMemory("live-cache-smoke")

    first = await supervisor.execute(
        "Show me five news articles about AI",
        memory=memory,
    )
    _print_request("Initial request", first)
    first_news = _news_result(first)
    first_ids = _article_ids(first_news)
    miss = _cache_event(first, tool="search_news", outcome="miss")
    if miss is None:
        raise AssertionError("The first news request did not record a cache miss.")
    if not first_ids:
        raise AssertionError("The live News MCP response contained no usable articles.")

    repeated = await supervisor.execute(
        "Show me five news articles about AI",
        memory=memory,
    )
    _print_request("Equivalent request", repeated)
    repeated_news = _news_result(repeated)
    hit = _cache_event(repeated, tool="search_news", outcome="hit")
    if hit is None:
        raise AssertionError("The equivalent request did not use cached candidates.")
    if repeated_news.structured_data.get("retrieved_at") != first_news.structured_data.get(
        "retrieved_at"
    ):
        raise AssertionError("The provider retrieval timestamp changed on a cache hit.")
    if _tool_invocation_count(repeated, "search_news") != 0:
        raise AssertionError("A cache hit was incorrectly counted as an MCP invocation.")

    refreshed = await supervisor.execute(
        "Refresh latest news about AI",
        memory=memory,
    )
    _print_request("Explicit refresh", refreshed)
    _news_result(refreshed)
    if not refreshed.execution_plan.tasks[0].task.refresh:
        raise AssertionError("The explicit refresh flag did not reach the News task.")
    if _cache_event(refreshed, tool="search_news", outcome="bypassed") is None:
        raise AssertionError("The refresh request did not bypass the cache.")
    if _tool_invocation_count(refreshed, "search_news") < 1:
        raise AssertionError("The refresh did not invoke the News MCP tool.")

    continuation_one = await supervisor.execute("five more", memory=memory)
    _print_request("News continuation 1", continuation_one)
    first_continuation_news = _news_result(continuation_one)
    continuation_one_ids = _article_ids(first_continuation_news)
    if not continuation_one_ids:
        raise AssertionError("The first live continuation returned no unseen articles.")

    continuation_two = await supervisor.execute("five more", memory=memory)
    _print_request("News continuation 2 (same candidate key)", continuation_two)
    second_continuation_news = _news_result(continuation_two)
    continuation_two_ids = _article_ids(second_continuation_news)
    cached_candidates = _cache_event(
        continuation_two, tool="search_news", outcome="hit"
    )
    if cached_candidates is None:
        raise AssertionError("The second continuation did not use cached candidates.")
    overlap = continuation_one_ids & continuation_two_ids
    if overlap:
        raise AssertionError("Cached candidate continuation repeated displayed IDs.")
    metrics = second_continuation_news.structured_data.get("deduplication", {})
    if not isinstance(metrics, dict):
        raise AssertionError("The continuation omitted deduplication metrics.")
    print(
        "Cached continuation: "
        f"requested={metrics.get('requested_count')}; "
        f"retrieved={metrics.get('retrieved_candidate_count')}; "
        f"excluded={metrics.get('total_excluded_duplicate_count')}; "
        f"returned={len(continuation_two_ids)}; overlap="
        f"{len(overlap)}; cache_age={cached_candidates.cache_age_seconds:.2f}s; "
        f"original_retrieval={cached_candidates.original_retrieved_at}"
    )

    summary = {
        "cache_miss_recorded": True,
        "equivalent_request_cache_hit": True,
        "refresh_bypassed_cache": True,
        "first_request_seconds": first.execution_duration_seconds,
        "cache_hit_request_seconds": repeated.execution_duration_seconds,
        "first_request_mcp_calls": _tool_invocation_count(first, "search_news"),
        "cache_hit_mcp_calls": _tool_invocation_count(repeated, "search_news"),
        "refresh_mcp_calls": _tool_invocation_count(refreshed, "search_news"),
        "continuation_cached_candidate_hit": True,
        "continuation_overlap": len(overlap),
        "continuation_unseen_count": len(continuation_two_ids),
        "original_retrieved_at": cached_candidates.original_retrieved_at.isoformat()
        if cached_candidates.original_retrieved_at
        else None,
    }
    print(f"\nLive cache smoke summary: {summary}")
    return summary


def main() -> None:
    """Run live MCP assertions; failures produce a nonzero process exit."""
    asyncio.run(run_live_smoke())


if __name__ == "__main__":
    main()
