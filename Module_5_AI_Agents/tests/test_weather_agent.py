"""Deterministic tests for WeatherAgent using mocked MCP responses."""

from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

import pytest

from agents.weather_agent import WeatherAgent, WeatherTask
from utils.mcp_client import (
    MCPClientConnectionError,
    MCPClientTimeoutError,
    MCPToolCallError,
)


def _geocode(*, status: str = "matched", candidates: list[dict[str, Any]] | None = None):
    """Build a geocoding-tool response."""
    return {
        "query": "Almaty",
        "status": status,
        "candidates": candidates
        if candidates is not None
        else [
            {
                "name": "Almaty",
                "latitude": 43.25,
                "longitude": 76.95,
                "country": "Kazakhstan",
                "country_code": "KZ",
                "admin1": "Almaty",
                "timezone": "Asia/Almaty",
            }
        ],
    }


def _weather(**overrides: Any) -> dict[str, Any]:
    """Build an Open-Meteo MCP result, allowing selected missing values."""
    today = date.today()
    result: dict[str, Any] = {
        "latitude": 43.25,
        "longitude": 76.95,
        "timezone": "Asia/Almaty",
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "source_attribution": "Weather data by Open-Meteo",
        "units": {
            "temperature": "°C",
            "apparent_temperature": "°C",
            "humidity": "%",
            "wind_speed": "km/h",
            "precipitation": "mm",
            "precipitation_probability": "%",
        },
        "current": {
            "observed_at": f"{today.isoformat()}T12:00",
            "temperature": 10.5,
            "apparent_temperature": 8.2,
            "relative_humidity": 55,
            "weather_code": 2,
            "condition": "Partly cloudy",
            "wind_speed": 12.4,
            "precipitation": 0.1,
        },
        "tomorrow_forecast": {
            "forecast_date": (today + timedelta(days=1)).isoformat(),
            "minimum_temperature": 5.0,
            "maximum_temperature": 15.0,
            "weather_code": 61,
            "condition": "Slight rain",
            "precipitation_probability": 60,
        },
        "daily_forecast": [
            {
                "forecast_date": (today + timedelta(days=offset)).isoformat(),
                "minimum_temperature": 5.0 + offset,
                "maximum_temperature": 15.0 + offset,
                "weather_code": 2,
                "condition": "Partly cloudy",
                "precipitation_probability": 20,
            }
            for offset in range(5)
        ],
    }
    result.update(overrides)
    return result


class FakeMCPClient:
    """Small async MCP client stub that records discovery and tool calls."""

    def __init__(
        self,
        responses: dict[str, Any] | None = None,
        *,
        failure: Exception | None = None,
        tool_names: tuple[str, ...] = ("geocode_location", "get_weather"),
    ) -> None:
        self.responses = responses or {}
        self.failure = failure
        self.tool_names = tool_names
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.cached: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

    def connect(self):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        return False

    async def list_tools(self):
        return [SimpleNamespace(name=name) for name in self.tool_names]

    async def call_tool(self, name: str, arguments: dict[str, Any]):
        self.calls.append((name, arguments))
        if self.failure:
            raise self.failure
        response = self.responses.get(name)
        if callable(response):
            return response(arguments)
        return response

    @property
    def last_call_was_cached(self) -> bool:
        return False

    def cache_validated_result(
        self, name: str, arguments: dict[str, Any], value: dict[str, Any]
    ) -> None:
        self.cached.append((name, arguments, value))


def _agent(client: FakeMCPClient) -> WeatherAgent:
    return WeatherAgent(client_factory=lambda server: client)


@pytest.mark.asyncio
async def test_current_weather_geocodes_and_invokes_weather_tool() -> None:
    client = FakeMCPClient(
        {"geocode_location": _geocode(), "get_weather": _weather()}
    )

    result = await _agent(client).execute(
        WeatherTask(location="Almaty", country_code="kz")
    )

    assert result.execution_status == "success"
    assert result.tools_invoked == ["geocode_location", "get_weather"]
    assert [name for name, _ in client.calls] == result.tools_invoked
    assert client.calls[0][1] == {"name": "Almaty", "country_code": "KZ"}
    assert client.calls[1][1] == {
        "latitude": 43.25,
        "longitude": 76.95,
        "timezone": "Asia/Almaty",
        "forecast_days": 2,
    }
    assert "10.5 °C" in result.response
    assert result.source_attribution == ["Weather data by Open-Meteo"]
    assert result.execution_duration_seconds >= 0
    assert [item[0] for item in client.cached] == [
        "geocode_location",
        "get_weather",
    ]


@pytest.mark.asyncio
async def test_tomorrow_forecast_uses_local_date_and_data() -> None:
    client = FakeMCPClient(
        {"geocode_location": _geocode(), "get_weather": _weather()}
    )

    result = await _agent(client).execute(
        {"task_type": "tomorrow_weather", "location": "Almaty"}
    )

    tomorrow = (date.today() + timedelta(days=1)).isoformat()
    assert result.execution_status == "success"
    assert tomorrow in result.response
    assert "low 5.0 °C" in result.response
    assert result.structured_data["timezone"] == "Asia/Almaty"


@pytest.mark.asyncio
async def test_today_forecast_uses_local_daily_entry() -> None:
    """A today's-forecast task renders the first provider daily date."""
    client = FakeMCPClient(
        {"geocode_location": _geocode(), "get_weather": _weather()}
    )

    result = await _agent(client).execute(
        {"task_type": "today_weather", "location": "Almaty"}
    )

    assert result.execution_status == "success"
    assert date.today().isoformat() in result.response
    assert result.structured_data["selected_forecast"][0][
        "forecast_date"
    ] == date.today().isoformat()


@pytest.mark.asyncio
async def test_multi_day_forecast_requests_seven_local_days() -> None:
    client = FakeMCPClient(
        {"geocode_location": _geocode(), "get_weather": _weather()}
    )

    result = await _agent(client).execute(
        {"task_type": "multi_day_forecast", "location": "Almaty"}
    )

    assert result.execution_status == "success"
    assert client.calls[-1][1]["forecast_days"] == 7
    assert len(result.structured_data["selected_forecast"]) == 5


@pytest.mark.asyncio
async def test_precipitation_probability_selects_its_forecast_value() -> None:
    client = FakeMCPClient(
        {"geocode_location": _geocode(), "get_weather": _weather()}
    )

    result = await _agent(client).execute(
        {"task_type": "precipitation_probability", "location": "Almaty"}
    )

    assert "60 %" in result.response
    assert result.structured_data["selected_forecast"][0][
        "precipitation_probability"
    ] == 60


@pytest.mark.asyncio
async def test_recommendations_follow_configurable_rules() -> None:
    weather = _weather()
    weather["current"]["apparent_temperature"] = 2.0
    weather["current"]["wind_speed"] = 40.0
    weather["tomorrow_forecast"]["weather_code"] = 71
    weather["tomorrow_forecast"]["precipitation_probability"] = 70
    client = FakeMCPClient({"geocode_location": _geocode(), "get_weather": weather})

    result = await _agent(client).execute(
        {"task_type": "recommendations", "location": "Almaty"}
    )

    assert result.execution_status == "success"
    recommendations = result.structured_data["recommendations"]
    assert any("umbrella" in recommendation for recommendation in recommendations)
    assert any("warm layers" in recommendation for recommendation in recommendations)
    assert any("Strong winds" in recommendation for recommendation in recommendations)
    assert any("slippery" in recommendation for recommendation in recommendations)
    assert any("not official" in warning for warning in result.warnings)


@pytest.mark.asyncio
async def test_missing_weather_values_are_not_replaced_with_zero() -> None:
    weather = _weather()
    weather["current"]["temperature"] = None
    weather["current"]["wind_speed"] = None
    client = FakeMCPClient(
        {"geocode_location": _geocode(), "get_weather": weather}
    )

    result = await _agent(client).execute(
        {"task_type": "current_weather", "location": "Almaty"}
    )

    assert result.execution_status == "partial_success"
    assert "Temperature: unavailable" in result.response
    assert result.structured_data["weather"]["current"]["temperature"] is None
    assert "current.temperature" in result.structured_data["missing_values"]
    assert any("not treated as zero" in warning for warning in result.warnings)


@pytest.mark.asyncio
async def test_ambiguous_location_requests_clarification_without_weather_call() -> None:
    candidates = _geocode()["candidates"] * 2
    client = FakeMCPClient(
        {
            "geocode_location": _geocode(status="ambiguous", candidates=candidates),
            "get_weather": _weather(),
        }
    )

    result = await _agent(client).execute({"location": "Almaty"})

    assert result.execution_status == "clarification_required"
    assert result.tools_invoked == ["geocode_location"]
    assert len(result.structured_data["candidates"]) == 2
    assert "select a candidate" in result.response
    assert client.cached == []


@pytest.mark.asyncio
async def test_unknown_location_returns_no_results() -> None:
    client = FakeMCPClient(
        {
            "geocode_location": _geocode(status="not_found", candidates=[]),
            "get_weather": _weather(),
        }
    )

    result = await _agent(client).execute({"location": "Unknown Town"})

    assert result.execution_status == "no_results"
    assert result.tools_invoked == ["geocode_location"]
    assert not any(name == "get_weather" for name, _ in client.calls)


@pytest.mark.asyncio
async def test_confirmed_coordinates_skip_geocoding() -> None:
    client = FakeMCPClient({"get_weather": _weather()})

    result = await _agent(client).execute(
        {
            "location_name": "Almaty",
            "latitude": 43.25,
            "longitude": 76.95,
            "timezone": "Asia/Almaty",
        }
    )

    assert result.execution_status == "success"
    assert result.tools_invoked == ["get_weather"]
    assert client.calls[0][1]["timezone"] == "Asia/Almaty"
    assert result.structured_data["location"]["country_code"] is None


@pytest.mark.asyncio
async def test_confirmed_location_metadata_is_preserved_in_result() -> None:
    """Coordinate-based requests retain the user's confirmed country and region."""
    client = FakeMCPClient({"get_weather": _weather()})

    result = await _agent(client).execute(
        {
            "location_name": "Almaty",
            "latitude": 43.25,
            "longitude": 76.95,
            "country_code": "KZ",
            "country": "Kazakhstan",
            "admin1": "Almaty",
            "timezone": "Asia/Almaty",
        }
    )

    assert result.structured_data["location"]["country_code"] == "KZ"
    assert result.structured_data["location"]["country"] == "Kazakhstan"
    assert result.structured_data["location"]["admin1"] == "Almaty"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "error_code"),
    [
        (MCPClientConnectionError("private connection detail"), "connection_error"),
        (MCPClientTimeoutError("private timeout detail"), "timeout"),
        (MCPToolCallError("private tool detail"), "tool_error"),
    ],
)
async def test_mcp_failures_return_safe_structured_errors(
    failure: Exception, error_code: str
) -> None:
    client = FakeMCPClient(failure=failure)

    result = await _agent(client).execute({"location": "Almaty"})

    assert result.execution_status == "error"
    assert result.error_details.code == error_code
    assert "private" not in result.response


@pytest.mark.asyncio
async def test_malformed_weather_response_is_reported() -> None:
    client = FakeMCPClient(
        {"geocode_location": _geocode(), "get_weather": {"current": {}}}
    )

    result = await _agent(client).execute({"location": "Almaty"})

    assert result.execution_status == "error"
    assert result.error_details.code == "malformed_response"
    assert result.tools_invoked == ["geocode_location", "get_weather"]
    assert [item[0] for item in client.cached] == ["geocode_location"]


@pytest.mark.asyncio
async def test_invalid_weather_task_returns_error_without_connecting() -> None:
    connected = False

    def factory(server: str):
        nonlocal connected
        connected = True
        raise AssertionError("MCP should not be reached for invalid task input.")

    result = await WeatherAgent(client_factory=factory).execute(
        {"latitude": 91, "longitude": 0}
    )

    assert result.execution_status == "error"
    assert result.error_details.code == "invalid_task"
    assert not connected
