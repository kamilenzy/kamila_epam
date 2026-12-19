"""Live MCP smoke test for Google News RSS headline and topic feeds."""

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.mcp_client import MCPClient


async def run_smoke_test() -> dict[str, Any]:
    """Initialize the News MCP server and fetch live headlines and search hits."""
    async with MCPClient("news").connect() as client:
        tools = await client.list_tools()
        tool_names = [tool.name for tool in tools]
        required_tools = {"get_latest_news", "search_news"}
        if not required_tools.issubset(tool_names):
            raise RuntimeError(
                f"News server is missing tools: {sorted(required_tools - set(tool_names))}"
            )

        headlines = await client.call_tool(
            "get_latest_news",
            {"limit": 5, "language": "en", "country": "US"},
        )
        search_results = await client.call_tool(
            "search_news",
            {
                "topic": "artificial intelligence",
                "limit": 5,
                "language": "en",
                "country": "US",
            },
        )
        for result in (headlines, search_results):
            if result.get("status") != "ok":
                error = result.get("error")
                raise RuntimeError(f"Live news request failed: {error}")
        return {
            "tools": tool_names,
            "headlines": headlines,
            "topic_search": search_results,
        }


def main() -> None:
    """Run and display actual live news results."""
    results = asyncio.run(run_smoke_test())
    print(json.dumps(results, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
