"""MCP server exposing Open-Meteo geocoding and forecast tools."""

import math
import os
from datetime import date, datetime, timezone as datetime_timezone
from email.utils import parsedate_to_datetime
from typing import Annotated, Literal
from urllib.parse import urlsplit

import httpx
from mcp.server import MCPServer
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from utils.logger import get_logger

GEOCODING_API_URL = os.environ.get(
    "OPEN_METEO_GEOCODING_API_URL",
    "https://geocoding-api.open-meteo.com/v1/search",
)
FORECAST_API_URL = os.environ.get(
    "OPEN_METEO_FORECAST_API_URL",
    "https://api.open-meteo.com/v1/forecast",
)
HTTP_TIMEOUT_SECONDS = 10.0
MAX_GEOCODING_RESULTS = 10
OPEN_METEO_ATTRIBUTION = "Weather data by Open-Meteo (https://open-meteo.com/)"

logger = get_logger("weather_mcp")


class OpenMeteoError(RuntimeError):
    """Raised when an Open-Meteo request or response is invalid."""


class GeocodeRequest(BaseModel):
    """Validated request parameters for location search."""

    name: str = Field(min_length=2, max_length=100)
    country_code: str | None = Field(default=None, pattern=r"^[A-Za-z]{2}$")

    @field_validator("name")
    @classmethod
    def strip_location_name(cls, value: str) -> str:
        """Normalize and reject whitespace-only location names."""
        normalized = value.strip()
        if len(normalized) < 2:
            raise ValueError("Location name must contain at least two characters.")
        return normalized


class LocationCandidate(BaseModel):
    """A geocoding result with location details."""

    model_config = ConfigDict(extra="ignore")

    id: int | None = None
    name: str
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    country: str | None = None
    country_code: str | None = None
    admin1: str | None = None
    timezone: str | None = None


class GeocodingResponse(BaseModel):
    """Validated payload returned by the Open-Meteo geocoding API."""

    model_config = ConfigDict(extra="ignore")

    results: list[LocationCandidate]


class GeocodeResult(BaseModel):
    """Structured result of a location search."""

    query: str
    status: Literal["matched", "ambiguous", "not_found"]
    candidates: list[LocationCandidate]


class WeatherRequest(BaseModel):
    """Validated coordinates and forecast options."""

    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    timezone: str = Field(min_length=1, max_length=64)
    forecast_days: int = Field(ge=2, le=16)

    @field_validator("timezone")
    @classmethod
    def strip_timezone(cls, value: str) -> str:
        """Reject an empty timezone after trimming whitespace."""
        normalized = value.strip()
        if not normalized:
            raise ValueError("Timezone must not be empty.")
        return normalized


class CurrentAPIData(BaseModel):
    """Required current-weather values from the forecast API."""

    model_config = ConfigDict(extra="ignore")

    time: str
    temperature_2m: float
    apparent_temperature: float
    relative_humidity_2m: int
    weather_code: int
    wind_speed_10m: float
    precipitation: float


class CurrentAPIUnits(BaseModel):
    """Units returned for current-weather values."""

    model_config = ConfigDict(extra="ignore")

    temperature_2m: str
    apparent_temperature: str
    relative_humidity_2m: str
    weather_code: str
    wind_speed_10m: str
    precipitation: str


class DailyAPIData(BaseModel):
    """Daily forecast arrays from the forecast API."""

    model_config = ConfigDict(extra="ignore")

    time: list[date]
    temperature_2m_min: list[float]
    temperature_2m_max: list[float]
    weather_code: list[int]
    precipitation_probability_max: list[int | None]

    @model_validator(mode="after")
    def validate_array_lengths(self) -> "DailyAPIData":
        """Require aligned daily series and a tomorrow entry."""
        expected_length = len(self.time)
        series = {
            "temperature_2m_min": self.temperature_2m_min,
            "temperature_2m_max": self.temperature_2m_max,
            "weather_code": self.weather_code,
            "precipitation_probability_max": self.precipitation_probability_max,
        }
        mismatched = [
            name for name, values in series.items() if len(values) != expected_length
        ]
        if mismatched:
            raise ValueError(
                f"Daily forecast arrays have inconsistent lengths: {', '.join(mismatched)}."
            )
        if expected_length < 2:
            raise ValueError("The daily forecast must include tomorrow.")
        if any(
            probability is not None and not 0 <= probability <= 100
            for probability in self.precipitation_probability_max
        ):
            raise ValueError("Precipitation probabilities must be between 0 and 100.")
        return self


class DailyAPIUnits(BaseModel):
    """Units returned for daily forecast values."""

    model_config = ConfigDict(extra="ignore")

    temperature_2m_min: str
    temperature_2m_max: str
    weather_code: str
    precipitation_probability_max: str


class ForecastAPIResponse(BaseModel):
    """Validated response returned by the Open-Meteo forecast API."""

    model_config = ConfigDict(extra="ignore")

    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    timezone: str
    current: CurrentAPIData
    current_units: CurrentAPIUnits
    daily: DailyAPIData
    daily_units: DailyAPIUnits


class WeatherUnits(BaseModel):
    """Units associated with the returned weather values."""

    temperature: str
    apparent_temperature: str
    humidity: str
    wind_speed: str
    precipitation: str
    precipitation_probability: str


class CurrentWeather(BaseModel):
    """Current weather values and their observation timestamp."""

    observed_at: str
    temperature: float
    apparent_temperature: float
    relative_humidity: int
    weather_code: int
    condition: str
    wind_speed: float
    precipitation: float


class DailyForecast(BaseModel):
    """Weather values for one local calendar day."""

    forecast_date: date
    minimum_temperature: float
    maximum_temperature: float
    weather_code: int
    condition: str
    precipitation_probability: int | None


class WeatherReport(BaseModel):
    """Structured current conditions and daily forecast."""

    latitude: float
    longitude: float
    timezone: str
    retrieved_at: datetime
    source_attribution: str
    units: WeatherUnits
    current: CurrentWeather
    tomorrow_forecast: DailyForecast
    daily_forecast: list[DailyForecast]


WEATHER_CONDITIONS = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snow fall",
    73: "Moderate snow fall",
    75: "Heavy snow fall",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}

mcp = MCPServer(
    name="Open-Meteo Weather",
    instructions=(
        "Use geocode_location to identify places and get_weather for current "
        "conditions and daily forecasts. When geocoding is ambiguous, ask the "
        "user to choose a candidate rather than selecting one automatically."
    ),
)


async def _request_json(
    url: str, params: dict[str, str | int | float]
) -> dict[str, object]:
    """Fetch and validate a JSON object from an Open-Meteo endpoint."""
    try:
        async with httpx.AsyncClient(timeout=HTTP_TIMEOUT_SECONDS) as client:
            response = await client.get(url, params=params)
            response.raise_for_status()
            payload = response.json()
    except httpx.TimeoutException as exc:
        logger.warning("provider=open_meteo outcome=timeout endpoint=%s", urlsplit(url).path)
        raise OpenMeteoError("The Open-Meteo request timed out.") from exc
    except httpx.HTTPStatusError as exc:
        retry_after = (
            _retry_after_seconds(exc.response.headers.get("Retry-After"))
            if exc.response.status_code == 429
            else None
        )
        logger.warning(
            "provider=open_meteo outcome=http_error status=%s endpoint=%s",
            exc.response.status_code,
            urlsplit(url).path,
        )
        retry_hint = (
            f" retry_after_seconds={retry_after}"
            if retry_after is not None
            else ""
        )
        raise OpenMeteoError(
            f"Open-Meteo returned HTTP {exc.response.status_code}.{retry_hint}"
        ) from exc
    except httpx.RequestError as exc:
        logger.warning(
            "provider=open_meteo outcome=network_error endpoint=%s",
            urlsplit(url).path,
        )
        raise OpenMeteoError("The Open-Meteo service could not be reached.") from exc
    except ValueError as exc:
        logger.warning(
            "provider=open_meteo outcome=invalid_json endpoint=%s",
            urlsplit(url).path,
        )
        raise OpenMeteoError("Open-Meteo returned invalid JSON.") from exc

    if not isinstance(payload, dict):
        raise OpenMeteoError("Open-Meteo returned an invalid response object.")
    if payload.get("error") is True:
        reason = payload.get("reason")
        raise OpenMeteoError(
            f"Open-Meteo rejected the request: {reason or 'invalid parameters'}."
        )
    return payload


def _retry_after_seconds(value: str | None) -> float | None:
    """Parse numeric or HTTP-date Retry-After headers from Open-Meteo."""
    if not value:
        return None
    try:
        seconds = float(value.strip())
        return seconds if math.isfinite(seconds) and seconds >= 0 else None
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=datetime_timezone.utc)
        seconds = (retry_at - datetime.now(datetime_timezone.utc)).total_seconds()
        return max(0.0, seconds) if math.isfinite(seconds) else None


def _condition_description(weather_code: int) -> str:
    """Convert a WMO weather code into a concise English description."""
    return WEATHER_CONDITIONS.get(weather_code, f"Unknown weather code {weather_code}")


@mcp.tool()
async def geocode_location(
    name: Annotated[
        str, Field(min_length=2, max_length=100, description="City or location name.")
    ],
    country_code: Annotated[
        str | None,
        Field(
            pattern=r"^[A-Za-z]{2}$",
            description="Optional ISO 3166-1 alpha-2 country code.",
        ),
    ] = None,
) -> GeocodeResult:
    """Find location candidates; ambiguous searches return all matches."""
    request = GeocodeRequest(name=name, country_code=country_code)
    params: dict[str, str | int | float] = {
        "name": request.name,
        "count": MAX_GEOCODING_RESULTS,
        "language": "en",
    }
    if request.country_code:
        params["countryCode"] = request.country_code.upper()

    payload = await _request_json(GEOCODING_API_URL, params)
    try:
        response = GeocodingResponse.model_validate(payload)
    except ValidationError as exc:
        logger.warning("Open-Meteo returned malformed geocoding data: %s", exc)
        raise OpenMeteoError("Open-Meteo returned malformed geocoding data.") from exc

    candidate_count = len(response.results)
    status: Literal["matched", "ambiguous", "not_found"]
    if candidate_count == 0:
        status = "not_found"
    elif candidate_count == 1:
        status = "matched"
    else:
        status = "ambiguous"
    return GeocodeResult(
        query=request.name,
        status=status,
        candidates=response.results,
    )


@mcp.tool()
async def get_weather(
    latitude: Annotated[
        float, Field(ge=-90, le=90, description="Latitude in decimal degrees.")
    ],
    longitude: Annotated[
        float, Field(ge=-180, le=180, description="Longitude in decimal degrees.")
    ],
    timezone: Annotated[
        str, Field(min_length=1, max_length=64, description="IANA timezone or 'auto'.")
    ] = "auto",
    forecast_days: Annotated[
        int,
        Field(
            ge=2,
            le=16,
            description="Number of daily dates, including today; minimum 2 includes tomorrow.",
        ),
    ] = 2,
) -> WeatherReport:
    """Return current weather and daily forecasts, including tomorrow."""
    request = WeatherRequest(
        latitude=latitude,
        longitude=longitude,
        timezone=timezone,
        forecast_days=forecast_days,
    )
    params: dict[str, str | int | float] = {
        "latitude": request.latitude,
        "longitude": request.longitude,
        "current": (
            "temperature_2m,apparent_temperature,relative_humidity_2m,"
            "weather_code,wind_speed_10m,precipitation"
        ),
        "daily": (
            "temperature_2m_min,temperature_2m_max,weather_code,"
            "precipitation_probability_max"
        ),
        "timezone": request.timezone,
        "forecast_days": request.forecast_days,
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
    }
    payload = await _request_json(FORECAST_API_URL, params)
    try:
        response = ForecastAPIResponse.model_validate(payload)
    except ValidationError as exc:
        logger.warning("Open-Meteo returned malformed forecast data: %s", exc)
        raise OpenMeteoError("Open-Meteo returned malformed forecast data.") from exc

    daily_forecast = [
        DailyForecast(
            forecast_date=forecast_date,
            minimum_temperature=response.daily.temperature_2m_min[index],
            maximum_temperature=response.daily.temperature_2m_max[index],
            weather_code=response.daily.weather_code[index],
            condition=_condition_description(response.daily.weather_code[index]),
            precipitation_probability=response.daily.precipitation_probability_max[
                index
            ],
        )
        for index, forecast_date in enumerate(response.daily.time)
    ]
    current = response.current
    current_units = response.current_units
    daily_units = response.daily_units
    return WeatherReport(
        latitude=response.latitude,
        longitude=response.longitude,
        timezone=response.timezone,
        retrieved_at=datetime.now(datetime_timezone.utc),
        source_attribution=OPEN_METEO_ATTRIBUTION,
        units=WeatherUnits(
            temperature=current_units.temperature_2m,
            apparent_temperature=current_units.apparent_temperature,
            humidity=current_units.relative_humidity_2m,
            wind_speed=current_units.wind_speed_10m,
            precipitation=current_units.precipitation,
            precipitation_probability=daily_units.precipitation_probability_max,
        ),
        current=CurrentWeather(
            observed_at=current.time,
            temperature=current.temperature_2m,
            apparent_temperature=current.apparent_temperature,
            relative_humidity=current.relative_humidity_2m,
            weather_code=current.weather_code,
            condition=_condition_description(current.weather_code),
            wind_speed=current.wind_speed_10m,
            precipitation=current.precipitation,
        ),
        tomorrow_forecast=daily_forecast[1],
        daily_forecast=daily_forecast,
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
