"""Live end-to-end Supervisor smoke test using the configured MCP servers."""

import asyncio
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.supervisor import Supervisor, SupervisorResult
from core.memory import ConversationMemory


def _show(label: str, result: SupervisorResult) -> None:
    """Print actual plan, agent responses, tools, and execution timings."""
    print(f"\n=== {label} ===")
    print(f"Intent/status: {result.detected_intent}/{result.status}")
    print(f"Strategy: {result.execution_plan.strategy}")
    print(f"Response:\n{result.response}")
    print(f"Tools invoked: {result.tools_invoked}")
    print(f"Sources: {result.source_attribution}")
    print(f"Duration: {result.execution_duration_seconds:.3f}s")
    print(
        "Evaluation: "
        f"requested={result.evaluation.requested_article_count}; "
        f"candidates={result.evaluation.retrieved_candidate_count}; "
        f"excluded={result.evaluation.excluded_duplicate_count}; "
        f"returned={result.evaluation.returned_article_count}"
    )
    for agent_result in result.agent_results:
        print(
            "Agent: "
            f"{agent_result.agent_name}; status={agent_result.execution_status}; "
            f"tools={agent_result.tools_invoked}; "
            f"duration={agent_result.execution_duration_seconds:.3f}s"
        )
    print(
        "Trace: "
        + json.dumps(
            [
                entry.model_dump(mode="json")
                for entry in result.execution_trace.events
            ],
            ensure_ascii=False,
        )
    )


async def _select_first_candidate(
    supervisor: Supervisor,
    result: SupervisorResult,
    memory: ConversationMemory,
) -> SupervisorResult | None:
    """Resolve actual MCP candidates only after printing an explicit choice prompt."""
    if result.clarification is None or not result.clarification.candidates:
        return None
    print(
        "\nSmoke-test user explicitly chooses candidate 1 from this displayed list; "
        "no candidate is selected by the Supervisor."
    )
    for index, candidate in enumerate(result.clarification.candidates, start=1):
        print(
            f"{index}. {candidate.name}; {candidate.admin1}; {candidate.country}; "
            f"{candidate.country_code}; ({candidate.latitude}, {candidate.longitude})"
        )
    resolved = await supervisor.execute("1", memory=memory)
    _show("Explicit candidate selection", resolved)
    return resolved


async def run_smoke_test() -> None:
    """Exercise multi-turn weather/news flows through actual specialized agents."""
    supervisor = Supervisor(task_timeout_seconds=45)

    almaty_memory = ConversationMemory("live-almaty")
    almaty = await supervisor.execute(
        "Should I wear warm clothes in Almaty tomorrow?",
        memory=almaty_memory,
    )
    _show("Almaty forecast and clothing recommendation", almaty)
    if almaty.status == "clarification_required":
        await _select_first_candidate(supervisor, almaty, almaty_memory)

    news_memory = ConversationMemory("live-news-followup")
    ai_news = await supervisor.execute(
        "Show me five news articles about artificial intelligence",
        memory=news_memory,
    )
    _show("Five AI news articles", ai_news)
    more_news = await supervisor.execute(
        "Give me five more", memory=news_memory
    )
    _show("Five more requested (feed deduplication is not guaranteed)", more_news)

    location_memory = ConversationMemory("live-location-change")
    paris = await supervisor.execute("Weather in Paris", memory=location_memory)
    _show("Paris weather", paris)
    if paris.status == "clarification_required":
        await _select_first_candidate(supervisor, paris, location_memory)
    london = await supervisor.execute("What about London?", memory=location_memory)
    _show("Weather location changed to London", london)
    if london.status == "clarification_required":
        await _select_first_candidate(supervisor, london, location_memory)

    category_memory = ConversationMemory("live-category-change")
    technology = await supervisor.execute(
        "Show me three technology news stories", memory=category_memory
    )
    _show("Technology news", technology)
    business = await supervisor.execute(
        "What about business?", memory=category_memory
    )
    _show("Business category follow-up", business)

    combined_memory = ConversationMemory("live-combined-clarification")
    combined = await supervisor.execute(
        "Weather in Almaty, Kazakhstan tomorrow and latest AI news",
        memory=combined_memory,
    )
    _show("Combined weather and AI news", combined)
    if combined.status == "partial_success":
        _show(
            "Weather clarification while preserving news",
            combined,
        )
    if combined.status == "partial_success" and combined.clarification:
        await _select_first_candidate(supervisor, combined, combined_memory)


def main() -> None:
    """Run the live test; MCP server and network errors remain visible."""
    asyncio.run(run_smoke_test())


if __name__ == "__main__":
    main()
