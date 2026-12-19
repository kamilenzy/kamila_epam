"""Live smoke test for WeatherAgent and NewsAgent over their MCP servers."""

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.base_agent import AgentResult
from agents.news_agent import NewsAgent, NewsTask
from agents.weather_agent import WeatherAgent, WeatherTask


async def _run_weather() -> list[AgentResult]:
    """Run current and tomorrow/recommendation tasks for Almaty."""
    agent = WeatherAgent()
    current = await agent.execute(
        WeatherTask(task_type="current_weather", location="Almaty", country_code="KZ")
    )
    results = [current]

    if current.execution_status == "clarification_required":
        candidates = current.structured_data.get("candidates", [])
        exact_matches = [
            candidate
            for candidate in candidates
            if candidate.get("name", "").casefold() == "almaty"
            and candidate.get("country_code", "").upper() == "KZ"
            and candidate.get("admin1", "").casefold() == "almaty"
        ]
        if len(exact_matches) != 1:
            raise RuntimeError(
                "Almaty was ambiguous; the smoke test requires exactly one candidate "
                "named Almaty in the Almaty administrative region of Kazakhstan."
            )
        selected = exact_matches[0]
        print(
            "Clarification response: "
            f"{current.response}\n"
            f"Candidates returned: {json.dumps(candidates, ensure_ascii=False)}\n"
            "Explicitly resolving to the unique city candidate "
            f"{selected['name']}, {selected.get('country')}, "
            f"{selected.get('admin1')}, "
            f"{selected['latitude']}, {selected['longitude']}."
        )
        current = await agent.execute(
            WeatherTask(
                task_type="current_weather",
                location_name=selected["name"],
                latitude=selected["latitude"],
                longitude=selected["longitude"],
                country_code=selected.get("country_code"),
                country=selected.get("country"),
                admin1=selected.get("admin1"),
                timezone=selected.get("timezone"),
            )
        )
        results.append(current)

    if current.execution_status not in {"success", "partial_success"}:
        return results

    location = current.structured_data["location"]
    required_metadata = ("country_code", "country", "admin1", "timezone")
    missing_metadata = [key for key in required_metadata if not location.get(key)]
    if missing_metadata:
        raise RuntimeError(
            "The live weather result lost confirmed location metadata: "
            + ", ".join(missing_metadata)
        )
    tomorrow = await agent.execute(
        WeatherTask(
            task_type="recommendations",
            location_name=location.get("name", "Almaty"),
            latitude=location["latitude"],
            longitude=location["longitude"],
            country_code=location["country_code"],
            country=location["country"],
            admin1=location["admin1"],
            timezone=location["timezone"],
        )
    )
    if tomorrow.structured_data.get("location") != location:
        raise RuntimeError(
            "The follow-up weather task did not preserve the complete resolved location."
        )
    results.append(tomorrow)
    return results


async def run_smoke_test() -> dict[str, Any]:
    """Execute the actual weather and news agent tasks."""
    weather_results = await _run_weather()
    news_agent = NewsAgent()
    latest = await news_agent.execute(
        NewsTask(task_type="latest_headlines", limit=3)
    )
    topic = await news_agent.execute(
        NewsTask(task_type="topic_search", topic="artificial intelligence", limit=3)
    )
    return {
        "weather": [result.model_dump(mode="json") for result in weather_results],
        "latest_news": latest.model_dump(mode="json"),
        "topic_news": topic.model_dump(mode="json"),
    }


def main() -> None:
    """Run the live agents and print actual responses and execution metadata."""
    result = asyncio.run(run_smoke_test())
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
