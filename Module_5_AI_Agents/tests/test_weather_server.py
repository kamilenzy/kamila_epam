"""Unit tests for the Open-Meteo MCP server tools."""

from datetime import date, timedelta
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from mcp_servers import weather_server


def _geocoding_payload(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a representative geocoding API payload."""
    return {"results": results}


def _location(
    name: str = "Almaty",
    latitude: float = 43.25,
    longitude: float = 76.95,
) -> dict[str, Any]:
    """Build a representative location candidate."""
    return {
        "id": 1526384,
        "name": name,
        "latitude": latitude,
        "longitude": longitude,
        "country": "Kazakhstan",
        "country_code": "KZ",
        "admin1": "Almaty",
        "timezone": "Asia/Almaty",
    }


def _forecast_payload() -> dict[str, Any]:
    """Build aligned current and daily forecast data."""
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


def _mock_api(
    monkeypatch: pytest.MonkeyPatch,
    handler: Any,
) -> None:
    """Route httpx calls through an in-memory MockTransport."""
    original_async_client = httpx.AsyncClient

    def make_client(*, timeout: float) -> httpx.AsyncClient:
        return original_async_client(
            transport=httpx.MockTransport(handler),
            timeout=timeout,
        )

    monkeypatch.setattr(weather_server.httpx, "AsyncClient", make_client)


@pytest.mark.asyncio
async def test_geocode_location_returns_structured_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A successful city lookup returns coordinates and the country filter."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json=_geocoding_payload([_location()]),
            request=request,
        )

    _mock_api(monkeypatch, handler)
    result = await weather_server.geocode_location("  Almaty  ", country_code="kz")

    assert result.status == "matched"
    assert result.candidates[0].latitude == 43.25
    assert result.candidates[0].country == "Kazakhstan"
    assert requests[0].url.params["countryCode"] == "KZ"


@pytest.mark.asyncio
async def test_geocode_location_reports_unknown_city(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty geocoding result is reported as not found."""
    _mock_api(
        monkeypatch,
        lambda request: httpx.Response(
            200,
            json=_geocoding_payload([]),
            request=request,
        ),
    )

    result = await weather_server.geocode_location("No Such City")

    assert result.status == "not_found"
    assert result.candidates == []


@pytest.mark.asyncio
async def test_geocode_location_preserves_ambiguous_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multiple matches are returned without choosing a city automatically."""
    candidates = [
        _location("Springfield", 39.8, -89.6),
        _location("Springfield", 37.2, -93.3),
    ]
    _mock_api(
        monkeypatch,
        lambda request: httpx.Response(
            200,
            json=_geocoding_payload(candidates),
            request=request,
        ),
    )

    result = await weather_server.geocode_location("Springfield")

    assert result.status == "ambiguous"
    assert len(result.candidates) == 2


@pytest.mark.asyncio
async def test_get_weather_returns_current_and_tomorrow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Current values and tomorrow's daily forecast are returned with units."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=_forecast_payload(), request=request)

    _mock_api(monkeypatch, handler)
    result = await weather_server.get_weather(43.25, 76.95, "Asia/Almaty", 2)

    assert result.current.temperature == 10.5
    assert result.current.condition == "Partly cloudy"
    assert result.tomorrow_forecast.forecast_date == date.today() + timedelta(days=1)
    assert result.tomorrow_forecast.precipitation_probability == 60
    assert result.units.temperature == "°C"
    assert result.units.wind_speed == "km/h"
    assert result.source_attribution == weather_server.OPEN_METEO_ATTRIBUTION
    assert requests[0].url.params["forecast_days"] == "2"
    assert "temperature_unit=celsius" in str(requests[0].url)
    assert "wind_speed_unit=kmh" in str(requests[0].url)


@pytest.mark.asyncio
async def test_get_weather_rejects_invalid_coordinates() -> None:
    """Out-of-range coordinates fail validation before any HTTP request."""
    with pytest.raises(ValidationError):
        await weather_server.get_weather(91, 76.95)


@pytest.mark.asyncio
async def test_open_meteo_timeout_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An upstream timeout becomes an explicit service error."""
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("request timed out", request=request)

    _mock_api(monkeypatch, handler)

    with pytest.raises(weather_server.OpenMeteoError, match="timed out"):
        await weather_server.geocode_location("Almaty")


@pytest.mark.asyncio
async def test_open_meteo_http_failure_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unsuccessful HTTP response becomes an explicit service error."""
    _mock_api(
        monkeypatch,
        lambda request: httpx.Response(
            503,
            json={"error": True, "reason": "Service unavailable"},
            request=request,
        ),
    )

    with pytest.raises(weather_server.OpenMeteoError, match="HTTP 503"):
        await weather_server.geocode_location("Almaty")


@pytest.mark.asyncio
async def test_malformed_json_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-JSON upstream response is not treated as an empty result."""
    _mock_api(
        monkeypatch,
        lambda request: httpx.Response(
            200,
            content=b"not json",
            request=request,
        ),
    )

    with pytest.raises(weather_server.OpenMeteoError, match="invalid JSON"):
        await weather_server.geocode_location("Almaty")


@pytest.mark.asyncio
async def test_malformed_forecast_payload_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing or inconsistent forecast fields are rejected."""
    payload = _forecast_payload()
    payload["daily"]["temperature_2m_max"] = [14.0]
    _mock_api(
        monkeypatch,
        lambda request: httpx.Response(200, json=payload, request=request),
    )

    with pytest.raises(weather_server.OpenMeteoError, match="malformed forecast"):
        await weather_server.get_weather(43.25, 76.95)
