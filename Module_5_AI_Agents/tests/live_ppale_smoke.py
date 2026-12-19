"""Concise live PPALE demonstration using the configured MCP servers."""

import asyncio
import re
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.base_agent import AgentResult
from agents.supervisor import Supervisor, SupervisorResult
from core.memory import ConversationMemory, normalize_article_identifier


def _news_results(result: SupervisorResult) -> list[AgentResult]:
    """Return only News Agent results from an aggregate request."""
    return [
        item for item in result.agent_results if item.agent_name == "News Agent"
    ]


def _article_ids(result: SupervisorResult) -> set[str]:
    """Read stable identifiers from the final displayed news results."""
    identifiers: set[str] = set()
    for news_result in _news_results(result):
        articles = news_result.structured_data.get("articles", [])
        if not isinstance(articles, list):
            continue
        for article in articles:
            if isinstance(article, dict) and isinstance(
                article.get("article_url"), str
            ):
                identifier = normalize_article_identifier(article["article_url"])
                if identifier:
                    identifiers.add(identifier)
    return identifiers


def _show_result(label: str, result: SupervisorResult) -> None:
    """Print concise request outcome, actual calls, timings, and trace stages."""
    print(f"\n{label}: {result.detected_intent} -> {result.status}")
    print(
        f"  Request duration: {result.execution_duration_seconds:.3f}s; "
        f"strategy: {result.execution_plan.strategy}; "
        f"tools: {', '.join(result.tools_invoked) or 'none'}"
    )
    print(f"  Evaluation: {result.evaluation.outcome_summary}")
    compact_response = re.sub(r"https?://\S+", "[article link]", result.response)
    compact_response = re.sub(r"\s+", " ", compact_response).strip()
    print(f"  Response: {compact_response[:260]}")
    for agent_result in result.agent_results:
        print(
            f"  {agent_result.agent_name}: {agent_result.execution_status}, "
            f"{agent_result.execution_duration_seconds:.3f}s, "
            f"tools={','.join(agent_result.tools_invoked) or 'none'}"
        )
    for event in result.execution_trace.events:
        print(
            f"  {event.stage}: {event.outcome}, {event.duration_seconds:.3f}s — "
            f"{event.message}"
        )


async def _resolve_location_if_needed(
    supervisor: Supervisor,
    result: SupervisorResult,
    memory: ConversationMemory,
    label: str,
) -> SupervisorResult:
    """Display actual candidates and model an explicit user choice only if needed."""
    if result.status != "clarification_required":
        return result
    if result.clarification is None or not result.clarification.candidates:
        raise AssertionError(f"{label} needs clarification but returned no candidates.")
    print(f"\n{label}: location candidates returned by the Weather Agent:")
    for index, candidate in enumerate(result.clarification.candidates, start=1):
        print(
            f"  {index}. {candidate.name}, {candidate.admin1}, "
            f"{candidate.country} ({candidate.country_code})"
        )
    print("  Smoke-test user explicitly replies: 1")
    resolved = await supervisor.execute("1", memory=memory)
    _show_result(f"{label} explicit selection", resolved)
    return resolved


async def run_smoke_test() -> dict[str, Any]:
    """Verify actual weather/news workflows, continuation deduplication, and reset."""
    supervisor = Supervisor(task_timeout_seconds=45)

    weather_memory = ConversationMemory("live-ppale-weather")
    weather = await supervisor.execute(
        "Weather in Almaty", memory=weather_memory
    )
    _show_result("Weather request", weather)
    weather = await _resolve_location_if_needed(
        supervisor, weather, weather_memory, "Weather request"
    )
    if weather.status not in {"success", "partial_success"}:
        raise AssertionError("The live Almaty weather request did not complete.")

    followup = await supervisor.execute(
        "And tomorrow?", memory=weather_memory
    )
    _show_result("Weather context follow-up", followup)
    if followup.status not in {"success", "partial_success"}:
        raise AssertionError("The weather follow-up did not use confirmed context.")

    news_memory = ConversationMemory("live-ppale-news")
    first_news = await supervisor.execute(
        "Show me five news articles about AI", memory=news_memory
    )
    _show_result("Five AI news articles", first_news)
    if not _news_results(first_news):
        raise AssertionError("The live request returned no News Agent result.")
    first_ids = _article_ids(first_news)
    first_news_result = _news_results(first_news)[0]
    first_articles = first_news_result.structured_data.get("articles", [])
    for article in first_articles[:3]:
        print(
            f"  Article: {article.get('title')} — "
            f"{article.get('publisher') or 'publisher unavailable'}"
        )

    more_news = await supervisor.execute("five more", memory=news_memory)
    _show_result("Five more AI articles", more_news)
    if not _news_results(more_news):
        raise AssertionError("The continuation returned no News Agent result.")
    more_news_result = _news_results(more_news)[0]
    more_ids = _article_ids(more_news)
    deduplication = more_news_result.structured_data.get("deduplication", {})
    if not isinstance(deduplication, dict):
        raise AssertionError("The continuation omitted deduplication metrics.")
    overlap = first_ids & more_ids
    requested = deduplication.get("requested_count")
    retrieved = deduplication.get("retrieved_candidate_count")
    excluded = deduplication.get("total_excluded_duplicate_count")
    unseen_returned = len(more_ids)
    print(
        "News continuation counts: "
        f"requested={requested}; retrieved candidates={retrieved}; "
        f"excluded duplicates={excluded}; unseen returned={unseen_returned}; "
        f"overlap with first display={len(overlap)}."
    )
    if overlap:
        raise AssertionError("Previously displayed article identifiers were repeated.")

    combined_memory = ConversationMemory("live-ppale-combined")
    combined = await supervisor.execute(
        "Weather in Almaty tomorrow and latest news about AI",
        memory=combined_memory,
    )
    _show_result("Combined weather and news", combined)
    if {item.agent_name for item in combined.agent_results} != {
        "Weather Agent",
        "News Agent",
    }:
        raise AssertionError("The combined request did not execute both agents.")
    if any(item.execution_status == "error" for item in combined.agent_results):
        raise AssertionError("An agent failed during the live combined request.")
    if combined.status == "clarification_required":
        combined = await _resolve_location_if_needed(
            supervisor,
            combined,
            combined_memory,
            "Combined weather request",
        )

    history_before_reset = sum(
        len(item.identifiers)
        for item in news_memory.state.displayed_news_articles
    )
    news_memory.reset()
    if (
        news_memory.state.displayed_news_articles
        or news_memory.state.news_context
        or news_memory.state.turns
    ):
        raise AssertionError("Conversation reset did not clear session memory.")
    print(
        f"Memory reset: cleared {history_before_reset} article identifiers, "
        "news context, and conversation turns."
    )

    summary = {
        "weather_followup_status": followup.status,
        "first_news_count": len(first_ids),
        "requested_more_count": requested,
        "retrieved_candidate_count": retrieved,
        "excluded_duplicate_count": excluded,
        "unseen_returned_count": unseen_returned,
        "displayed_set_overlap": len(overlap),
        "combined_status": combined.status,
        "reset_article_history": len(news_memory.state.displayed_news_articles),
    }
    print(f"\nPPALE live smoke summary: {summary}")
    return summary


def main() -> None:
    """Run actual MCP interactions and fail loudly on broken assertions."""
    asyncio.run(run_smoke_test())


if __name__ == "__main__":
    main()
