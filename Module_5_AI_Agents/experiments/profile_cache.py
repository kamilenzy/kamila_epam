"""Measure actual client setup and cache-hit latency using a live news feed."""

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter

from agents.supervisor import Supervisor
from utils.cache import InMemoryToolCache
import utils.mcp_client as client_module


async def measure() -> list[dict]:
    """Run one provider request followed by an equivalent cached request."""
    measurements = []
    current: dict[str, float] = {}
    original_stdio = client_module.stdio_client
    original_initialize = client_module.ClientSession.initialize
    original_list = client_module.ClientSession.list_tools
    original_lookup = InMemoryToolCache.lookup

    @asynccontextmanager
    async def timed_stdio(*args, **kwargs):
        started = perf_counter()
        async with original_stdio(*args, **kwargs) as streams:
            current["stdio_start_seconds"] = perf_counter() - started
            yield streams

    async def timed_initialize(session, *args, **kwargs):
        started = perf_counter()
        try:
            return await original_initialize(session, *args, **kwargs)
        finally:
            current["session_initialize_seconds"] = perf_counter() - started

    async def timed_list(session, *args, **kwargs):
        started = perf_counter()
        try:
            return await original_list(session, *args, **kwargs)
        finally:
            current["tool_discovery_seconds"] = perf_counter() - started

    def timed_lookup(cache, key, **kwargs):
        started = perf_counter()
        try:
            return original_lookup(cache, key, **kwargs)
        finally:
            current["cache_lookup_seconds"] = perf_counter() - started

    client_module.stdio_client = timed_stdio
    client_module.ClientSession.initialize = timed_initialize
    client_module.ClientSession.list_tools = timed_list
    InMemoryToolCache.lookup = timed_lookup
    try:
        supervisor = Supervisor()
        for condition in ("miss", "hit"):
            current = {}
            started = perf_counter()
            result = await supervisor.execute("Show me five news articles about AI")
            wall = perf_counter() - started
            stages = {
                event.stage: event.duration_seconds
                for event in result.execution_trace.events
                if event.event_type == "stage"
            }
            tools = [
                event for event in result.execution_trace.events
                if event.event_type == "tool"
            ]
            caches = [
                event.cache_status for event in result.execution_trace.events
                if event.event_type == "cache"
            ]
            measurements.append({
                "condition": condition,
                "status": result.status,
                "wall_seconds": wall,
                "supervisor_seconds": result.execution_duration_seconds,
                "stage_seconds": stages,
                "agent_seconds": [item.execution_duration_seconds for item in result.agent_results],
                "actual_mcp_calls": len(tools),
                "mcp_tool_roundtrip_seconds": sum(event.duration_seconds for event in tools),
                "cache_statuses": caches,
                **current,
            })
    finally:
        client_module.stdio_client = original_stdio
        client_module.ClientSession.initialize = original_initialize
        client_module.ClientSession.list_tools = original_list
        InMemoryToolCache.lookup = original_lookup
    return measurements


def main() -> None:
    """Persist observations without substituting measurements for failures."""
    results = asyncio.run(measure())
    directory = Path(__file__).parent / "results"
    directory.mkdir(exist_ok=True)
    path = directory / "cache_profile_after.json"
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
