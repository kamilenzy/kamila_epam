"""Offline demonstrations of parser and memory behavior across turns."""

import json
from datetime import datetime, timezone
from typing import Any

if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.base_agent import AgentResult
from core.intent_parser import IntentParser, ParsedIntent
from core.memory import ConversationMemory


def _mock_result(
    *,
    agent_name: str,
    status: str,
    data: dict[str, Any],
    task_id: str,
) -> AgentResult:
    """Create a clearly labeled local mock result; no tools or network are used."""
    return AgentResult(
        agent_name=agent_name,
        task_id=task_id,
        execution_status=status,
        response="[MOCK AGENT RESULT]",
        structured_data=data,
        tools_invoked=["[mock MCP tool]"],
        execution_duration_seconds=0.01,
    )


def _print_turn(
    scenario: str,
    query: str,
    parsed: ParsedIntent,
    memory: ConversationMemory,
    *,
    update: AgentResult | None = None,
) -> None:
    """Print parse details and typed memory snapshots around a mock update."""
    before = memory.state.model_dump(mode="json")
    if update is not None:
        memory.record_turn(query, parsed, update)
    else:
        memory.record_turn(query, parsed)
    after = memory.state.model_dump(mode="json")
    print(f"\n=== {scenario} ===")
    print(f"User query: {query}")
    print(f"Parsed intent: {parsed.intent}")
    print(
        "Extracted parameters: "
        + json.dumps(parsed.explicitly_supplied_parameters, ensure_ascii=False)
    )
    print(
        "Inherited parameters: "
        + json.dumps(parsed.inherited_parameters, ensure_ascii=False)
    )
    print(f"Clarification required: {parsed.clarification_required}")
    print("Memory before update: " + json.dumps(before, ensure_ascii=False))
    print("Memory after update: " + json.dumps(after, ensure_ascii=False))
    if update is not None:
        print(
            f"Applied explicitly labeled mock AgentResult: "
            f"{update.agent_name}/{update.execution_status}"
        )


MOCK_LOCATIONS = {
    "almaty": {
        "latitude": 43.25,
        "longitude": 76.95,
        "country_code": "KZ",
        "country": "Kazakhstan",
        "admin1": "Almaty",
        "timezone": "Asia/Almaty",
    },
    "paris": {
        "latitude": 48.8566,
        "longitude": 2.3522,
        "country_code": "FR",
        "country": "France",
        "admin1": "Ile-de-France",
        "timezone": "Europe/Paris",
    },
    "london": {
        "latitude": 51.5072,
        "longitude": -0.1276,
        "country_code": "GB",
        "country": "United Kingdom",
        "admin1": "England",
        "timezone": "Europe/London",
    },
}


def _weather_result(parsed: ParsedIntent) -> AgentResult:
    """Make a labeled mock result with consistent city-specific metadata."""
    location = MOCK_LOCATIONS[(parsed.location or "Almaty").casefold()]
    return _mock_result(
        agent_name="Weather Agent",
        status="success",
        task_id="mock-weather-success",
        data={
            "location": {
                "name": parsed.location or "Almaty",
                **location,
            },
            "timezone": location["timezone"],
        },
    )


def main() -> None:
    """Run six reproducible conversation-memory demonstrations."""
    parser = IntentParser()

    memory = ConversationMemory("demo-weather-followup")
    first = parser.parse("Weather in Almaty, Kazakhstan")
    _print_turn(
        "1. Confirmed weather location and tomorrow follow-up",
        first.original_query,
        first,
        memory,
        update=_weather_result(first),
    )
    followup = parser.parse("And tomorrow?", memory)
    _print_turn(
        "1b. Inherited tomorrow request",
        followup.original_query,
        followup,
        memory,
    )

    memory = ConversationMemory("demo-news-more")
    initial_news = parser.parse("Show me AI news")
    _print_turn(
        "2. Topic news and a request for more",
        initial_news.original_query,
        initial_news,
        memory,
        update=_mock_result(
            agent_name="News Agent",
            status="success",
            task_id="mock-news-success",
            data={"query": "AI", "category": None},
        ),
    )
    more = parser.parse("Give me five more.", memory)
    _print_turn("2b. News context follow-up", more.original_query, more, memory)

    memory = ConversationMemory("demo-city-change")
    paris = parser.parse("Weather in Paris for 3 days")
    _print_turn(
        "3. Location change with period retained and coordinates discarded",
        paris.original_query,
        paris,
        memory,
        update=_weather_result(paris),
    )
    london = parser.parse("What about London?", memory)
    _print_turn("3b. New explicit location", london.original_query, london, memory)

    memory = ConversationMemory("demo-category")
    technology = parser.parse("Show me technology news")
    _print_turn(
        "4. News category replacement",
        technology.original_query,
        technology,
        memory,
        update=_mock_result(
            agent_name="News Agent",
            status="success",
            task_id="mock-news-category",
            data={"query": None, "category": "technology"},
        ),
    )
    business = parser.parse("What about business?", memory)
    _print_turn("4b. Business category follow-up", business.original_query, business, memory)

    memory = ConversationMemory("demo-combined")
    combined = parser.parse("Weather in Almaty and AI news")
    _print_turn(
        "5. Combined weather and news request",
        combined.original_query,
        combined,
        memory,
        update=_weather_result(combined),
    )
    tomorrow = parser.parse("And tomorrow?", memory)
    _print_turn("5b. Weather follow-up after combined intent", tomorrow.original_query, tomorrow, memory)

    memory = ConversationMemory("demo-ambiguous-location")
    ambiguous = parser.parse("Weather in Almaty tomorrow")
    candidates = [
        {
            "name": "Almaty",
            "latitude": 43.25,
            "longitude": 76.95,
            "country_code": "KZ",
            "country": "Kazakhstan",
            "admin1": "Almaty",
            "timezone": "Asia/Almaty",
        },
        {
            "name": "Almaty",
            "latitude": 49.57,
            "longitude": 72.67,
            "country_code": "KZ",
            "country": "Kazakhstan",
            "admin1": "Karaganda",
            "timezone": "Asia/Almaty",
        },
    ]
    _print_turn(
        "6. Ambiguous Almaty followed by explicit candidate selection",
        ambiguous.original_query,
        ambiguous,
        memory,
        update=_mock_result(
            agent_name="Weather Agent",
            status="clarification_required",
            task_id="mock-weather-ambiguous",
            data={"query": "Almaty", "candidates": candidates},
        ),
    )
    selection_query = "The one in Karaganda"
    before_selection = memory.state.model_dump(mode="json")
    selection = parser.parse(selection_query, memory)
    memory.record_turn(selection_query, selection)
    after_selection = memory.state.model_dump(mode="json")
    print("\n=== 6b. Candidate selection ===")
    print(f"User query: {selection_query}")
    print(f"Parsed intent: {selection.intent}")
    print(
        "Extracted parameters: "
        + json.dumps(selection.explicitly_supplied_parameters, ensure_ascii=False)
    )
    print(
        "Inherited parameters: "
        + json.dumps(selection.inherited_parameters, ensure_ascii=False)
    )
    print(f"Clarification required: {selection.clarification_required}")
    print("Memory before selection: " + json.dumps(before_selection, ensure_ascii=False))
    print("Memory after selection: " + json.dumps(after_selection, ensure_ascii=False))


if __name__ == "__main__":
    main()
