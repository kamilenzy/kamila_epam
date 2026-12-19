"""MCP client tests using the real weather server and a local mock API."""

import asyncio
import json
import threading
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from time import monotonic
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
from mcp.types import CallToolResult, TextContent

from core.execution_trace import ExecutionTrace, bind_task_trace
from utils.mcp_client import MCPClient, MCPToolCallError
from utils.cache import InMemoryToolCache
from utils.resilience import request_deadline_scope


def _mock_geocoding_payload() -> dict[str, Any]:
    """Return a local geocoding fixture for Almaty."""
    return {
        "results": [
            {
                "id": 1526384,
                "name": "Almaty",
                "latitude": 43.25,
                "longitude": 76.95,
                "country": "Kazakhstan",
                "country_code": "KZ",
                "admin1": "Almaty",
                "timezone": "Asia/Almaty",
            }
        ]
    }


def _mock_forecast_payload() -> dict[str, Any]:
    """Return aligned current and daily values for local MCP integration."""
    today = date.today()
    return {
        "latitude": 43.25,
        "longitude": 76.95,
        "timezone": "Asia/Almaty",
        "current_units": {
            "temperature_2m": "°C",
            "apparent_temperature": "°C",
            "relative_humidity_2m": "%",
            "weather_code": "wmo code",
            "wind_speed_10m": "km/h",
            "precipitation": "mm",
        },
        "current": {
            "time": f"{today.isoformat()}T12:00",
            "temperature_2m": 10.5,
            "apparent_temperature": 8.2,
            "relative_humidity_2m": 55,
            "weather_code": 2,
            "wind_speed_10m": 12.4,
            "precipitation": 0.1,
        },
        "daily_units": {
            "temperature_2m_min": "°C",
            "temperature_2m_max": "°C",
            "weather_code": "wmo code",
            "precipitation_probability_max": "%",
        },
        "daily": {
            "time": [today.isoformat(), (today + timedelta(days=1)).isoformat()],
            "temperature_2m_min": [4.0, 5.0],
            "temperature_2m_max": [14.0, 15.0],
            "weather_code": [2, 61],
            "precipitation_probability_max": [10, 60],
        },
    }


def _tool_result(payload: dict[str, Any]) -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text="scripted MCP result")],
        structured_content=payload,
    )


class ScriptedSession:
    """Return controlled MCP results and count actual tool operations."""

    def __init__(self, results: list[CallToolResult]) -> None:
        self.results = list(results)
        self.calls: list[str] = []

    async def call_tool(
        self,
        name: str,
        *,
        arguments: dict[str, Any],
        read_timeout_seconds: float,
    ) -> CallToolResult:
        self.calls.append(name)
        return self.results.pop(0)


@pytest.mark.asyncio
async def test_client_initializes_discovers_and_calls_weather_tools(
    tmp_path: Path,
) -> None:
    """A configured client invokes real weather tools over stdio."""
    class OpenMeteoMockHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            request = urlsplit(self.path)
            if request.path.endswith("/search"):
                payload = _mock_geocoding_payload()
            elif request.path.endswith("/forecast"):
                payload = _mock_forecast_payload()
            else:
                self.send_error(404)
                return
            encoded = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: object) -> None:
            return

    with ThreadingHTTPServer(("127.0.0.1", 0), OpenMeteoMockHandler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{server.server_port}"
        config_path = tmp_path / "servers.json"
        config_path.write_text(
            json.dumps(
                {
                    "servers": {
                        "weather": {
                            "command": "${PYTHON}",
                            "args": ["-m", "mcp_servers.weather_server"],
                            "cwd": ".",
                            "env": {
                                "OPEN_METEO_GEOCODING_API_URL": (
                                    f"{base_url}/v1/search"
                                ),
                                "OPEN_METEO_FORECAST_API_URL": (
                                    f"{base_url}/v1/forecast"
                                ),
                            },
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        client = MCPClient("weather", config_path=config_path, timeout_seconds=10)

        try:
            async with client.connect():
                tools = await client.list_tools()
                tool_names = {tool.name for tool in tools}
                assert tool_names == {"geocode_location", "get_weather"}

                geocoding = await client.call_tool(
                    "geocode_location",
                    {"name": "Almaty", "country_code": "KZ"},
                )
                assert geocoding["status"] == "matched"
                location = geocoding["candidates"][0]

                weather = await client.call_tool(
                    "get_weather",
                    {
                        "latitude": location["latitude"],
                        "longitude": location["longitude"],
                        "timezone": location["timezone"],
                        "forecast_days": 2,
                    },
                )
                assert weather["current"]["temperature"] == 10.5
                assert weather["tomorrow_forecast"]["precipitation_probability"] == 60
        finally:
            server.shutdown()
            thread.join(timeout=2)


@pytest.mark.asyncio
async def test_transient_tool_failure_retries_only_that_operation() -> None:
    cache = InMemoryToolCache()
    client = MCPClient("news", cache=cache, retry_backoff_seconds=0)
    session = ScriptedSession(
        [
            _tool_result(
                {
                    "status": "error",
                    "error": {
                        "code": "temporary_upstream_failure",
                        "message": "Temporary upstream outage.",
                    },
                }
            ),
            _tool_result(
                {
                    "status": "ok",
                    "retrieved_at": "2026-12-19T10:00:00+00:00",
                    "articles": [{"article_url": "https://news.google.com/a"}],
                }
            ),
        ]
    )
    client._session = session
    trace = ExecutionTrace(request_id="request", conversation_id="session")

    with bind_task_trace(
        trace,
        plan_id="plan",
        task_id="task",
        agent_name="News Agent",
    ):
        result = await client.call_tool("search_news", {"topic": "AI"})

    assert result["status"] == "ok"
    assert session.calls == ["search_news", "search_news"]
    retry_events = [event for event in trace.events if event.event_type == "recovery"]
    assert len(retry_events) == 1
    assert retry_events[0].attempt_number == 2
    assert all(event.task_id == "task" for event in trace.events)
    first_failure = next(
        event
        for event in trace.events
        if event.event_type == "tool" and event.outcome == "error"
    )
    assert trace.events.index(first_failure) < trace.events.index(retry_events[0])


@pytest.mark.asyncio
async def test_rate_limit_retry_after_is_honored_when_deadline_allows() -> None:
    client = MCPClient("weather", retry_backoff_seconds=0)
    rate_limit = CallToolResult(
        content=[
            TextContent(
                type="text",
                text="Open-Meteo returned HTTP 429. retry_after_seconds=0",
            )
        ],
        is_error=True,
    )
    recovered = _tool_result({"retrieved_at": "2026-12-19T10:00:00+00:00"})
    session = ScriptedSession([rate_limit, recovered])
    client._session = session

    result = await client.call_tool(
        "get_weather",
        {"latitude": 1.0, "longitude": 2.0, "timezone": "UTC", "forecast_days": 2},
    )

    assert result["retrieved_at"] == "2026-12-19T10:00:00+00:00"
    assert len(session.calls) == 2


@pytest.mark.asyncio
async def test_rate_limit_wait_beyond_deadline_is_not_retried() -> None:
    client = MCPClient("weather", retry_backoff_seconds=0)
    rate_limit = CallToolResult(
        content=[
            TextContent(
                type="text",
                text="Open-Meteo returned HTTP 429. retry_after_seconds=2",
            )
        ],
        is_error=True,
    )
    session = ScriptedSession([rate_limit])
    client._session = session

    with request_deadline_scope(monotonic() + 1):
        with pytest.raises(MCPToolCallError):
            await client.call_tool(
                "get_weather",
                {
                    "latitude": 1.0,
                    "longitude": 2.0,
                    "timezone": "UTC",
                    "forecast_days": 2,
                },
            )

    assert len(session.calls) == 1


@pytest.mark.asyncio
async def test_transient_tool_failure_stops_after_one_additional_attempt() -> None:
    client = MCPClient("news", retry_backoff_seconds=0)
    failure = _tool_result(
        {
            "status": "error",
            "error": {
                "code": "timeout",
                "message": "Provider timed out.",
            },
        }
    )
    session = ScriptedSession([failure, failure])
    client._session = session

    result = await client.call_tool("search_news", {"topic": "AI"})

    assert result["status"] == "error"
    assert len(session.calls) == 2


@pytest.mark.asyncio
async def test_permanent_provider_failure_is_not_retried() -> None:
    client = MCPClient("news", retry_backoff_seconds=0)
    failure = _tool_result(
        {
            "status": "error",
            "error": {
                "code": "malformed_rss",
                "message": "Provider returned malformed feed.",
            },
        }
    )
    session = ScriptedSession([failure])
    client._session = session

    result = await client.call_tool("search_news", {"topic": "AI"})

    assert result["error"]["code"] == "malformed_rss"
    assert len(session.calls) == 1


@pytest.mark.asyncio
async def test_cache_hit_preserves_retrieval_time_and_skips_mcp_tool_call() -> None:
    cache = InMemoryToolCache()
    client = MCPClient("news", cache=cache)
    args = {"topic": "AI", "limit": 5, "language": "en", "country": "US"}
    cached_payload = {
        "status": "ok",
        "retrieved_at": "2026-12-19T10:00:00+00:00",
        "articles": [{"article_url": "https://news.google.com/a"}],
    }
    session = ScriptedSession([_tool_result(cached_payload)])
    client._session = session
    trace = ExecutionTrace(request_id="request", conversation_id="session")

    with bind_task_trace(
        trace,
        plan_id="plan",
        task_id="task",
        agent_name="News Agent",
    ):
        first = await client.call_tool("search_news", args)
        client.cache_validated_result("search_news", args, first)
        second = await client.call_tool("search_news", args)

    assert first["retrieved_at"] == second["retrieved_at"]
    assert len(session.calls) == 1
    assert client.last_call_was_cached is True
    hit = next(event for event in trace.events if event.outcome == "hit")
    assert hit.original_retrieved_at.isoformat() == "2026-12-19T10:00:00+00:00"
    assert not any(
        event.event_type == "tool" and event.attempt_number == 2
        for event in trace.events
    )


@pytest.mark.asyncio
async def test_explicit_cache_bypass_calls_provider_and_records_bypass() -> None:
    cache = InMemoryToolCache()
    client = MCPClient("news", cache=cache)
    args = {"topic": "AI"}
    key = cache.make_key("news", "search_news", args)
    cache.store(
        key,
        {"status": "ok", "articles": [], "retrieved_at": "2026-12-19T10:00:00+00:00"},
        ttl_seconds=120,
    )
    session = ScriptedSession(
        [
            _tool_result(
                {
                    "status": "ok",
                    "retrieved_at": "2026-12-19T10:01:00+00:00",
                    "articles": [{"article_url": "https://news.google.com/new"}],
                }
            )
        ]
    )
    client._session = session
    trace = ExecutionTrace(request_id="request", conversation_id="session")

    with bind_task_trace(
        trace,
        plan_id="plan",
        task_id="task",
        agent_name="News Agent",
    ):
        result = await client.call_tool("search_news", args, bypass_cache=True)

    assert result["retrieved_at"] == "2026-12-19T10:01:00+00:00"
    assert session.calls == ["search_news"]
    assert any(event.cache_status == "bypassed" for event in trace.events)
