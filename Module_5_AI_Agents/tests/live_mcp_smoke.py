"""Live MCP smoke test against the Open-Meteo geocoding and forecast APIs."""

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.mcp_client import MCPClient


async def run_smoke_test() -> dict[str, Any]:
    """Initialize the weather MCP server and fetch live Almaty weather."""
    async with MCPClient("weather").connect() as client:
        tools = await client.list_tools()
        tool_names = [tool.name for tool in tools]
        required_tools = {"geocode_location", "get_weather"}
        if not required_tools.issubset(tool_names):
            raise RuntimeError(
                f"Weather server is missing tools: {sorted(required_tools - set(tool_names))}"
            )

        geocoding = await client.call_tool(
            "geocode_location",
            {"name": "Almaty", "country_code": "KZ"},
        )
        candidates = geocoding["candidates"]
        exact_matches = [
            candidate
            for candidate in candidates
            if candidate["name"].casefold() == "almaty"
            and candidate.get("country_code", "").upper() == "KZ"
            and (candidate.get("admin1") or "").casefold() == "almaty"
        ]
        if len(exact_matches) != 1:
            raise RuntimeError(
                "Could not resolve Almaty, Kazakhstan unambiguously. "
                f"Geocoding status: {geocoding['status']}; candidates: "
                f"{json.dumps(candidates, ensure_ascii=False)}"
            )

        location = exact_matches[0]
        weather = await client.call_tool(
            "get_weather",
            {
                "latitude": location["latitude"],
                "longitude": location["longitude"],
                "timezone": location.get("timezone") or "auto",
                "forecast_days": 2,
            },
        )
        return {
            "tools": tool_names,
            "location": location,
            "weather": weather,
        }


def main() -> None:
    """Run and display the live MCP smoke-test results."""
    results = asyncio.run(run_smoke_test())
    print(json.dumps(results, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
