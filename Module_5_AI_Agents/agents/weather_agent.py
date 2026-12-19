"""Deterministic weather agent backed exclusively by the Weather MCP server."""

import logging
from collections.abc import Mapping
from datetime import date, datetime
from time import perf_counter
from typing import Any, Callable, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from agents.base_agent import (
    AgentErrorDetails,
    AgentResult,
    AgentStatus,
    AgentTask,
    BaseAgent,
)
from utils.cache import InMemoryToolCache
from utils.mcp_client import (
    MCPClient,
    MCPClientConnectionError,
    MCPClientError,
    MCPClientTimeoutError,
    MCPToolCallError,
)

logger = logging.getLogger(__name__)

WeatherTaskType = Literal[
    "current_weather",
    "today_weather",
    "tomorrow_weather",
    "multi_day_forecast",
    "precipitation_probability",
    "recommendations",
]


class WeatherTask(AgentTask):
    """Validated request for current weather or a local-date forecast."""

    task_type: WeatherTaskType = "current_weather"
    location: str | None = Field(default=None, min_length=2, max_length=100)
    country_code: str | None = Field(default=None, pattern=r"^[A-Za-z]{2}$")
    country: str | None = Field(default=None, min_length=1, max_length=100)
    admin1: str | None = Field(default=None, min_length=1, max_length=100)
    location_name: str | None = Field(default=None, min_length=1, max_length=100)
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    timezone: str | None = Field(default=None, min_length=1, max_length=64)
    forecast_days: int | None = Field(default=None, ge=2, le=16)
    refresh: bool = False

    @field_validator("location", "location_name", "timezone")
    @classmethod
    def strip_optional_text(cls, value: str | None) -> str | None:
        """Normalize optional text without allowing whitespace-only values."""
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("Text values must not be blank.")
        return value

    @field_validator("country_code")
    @classmethod
    def normalize_country_code(cls, value: str | None) -> str | None:
        """Normalize ISO country codes for the geocoding tool."""
        return value.upper() if value else None

    @model_validator(mode="after")
    def validate_location(self) -> "WeatherTask":
        """Require a place name or a complete confirmed coordinate pair."""
        has_latitude = self.latitude is not None
        has_longitude = self.longitude is not None
        if has_latitude != has_longitude:
            raise ValueError("Latitude and longitude must be supplied together.")
        if not has_latitude and not self.location:
            raise ValueError("Provide a location or confirmed coordinates.")
        if has_latitude and self.location:
            raise ValueError(
                "Provide either a location to resolve or confirmed coordinates, not both."
            )
        return self


class WeatherRecommendationThresholds(BaseModel):
    """Configurable heuristics; these values are not official weather warnings."""

    precipitation_probability_percent: int = Field(default=40, ge=0, le=100)
    cold_temperature_celsius: float = Field(default=8.0, ge=-100, le=60)
    strong_wind_kmh: float = Field(default=35.0, ge=0, le=300)


class _LocationCandidate(BaseModel):
    """Validated location candidate returned by the geocoding MCP tool."""

    model_config = ConfigDict(extra="ignore")

    name: str
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    country: str | None = None
    country_code: str | None = None
    admin1: str | None = None
    timezone: str | None = None


class _GeocodeResponse(BaseModel):
    """Validated location search result returned by MCP."""

    model_config = ConfigDict(extra="ignore")

    query: str
    status: Literal["matched", "ambiguous", "not_found"]
    candidates: list[_LocationCandidate]


class _CurrentWeather(BaseModel):
    """Current values may be absent; missing values are never coerced to zero."""

    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    observed_at: str | None = None
    temperature: float | None = None
    apparent_temperature: float | None = None
    relative_humidity: int | None = Field(default=None, ge=0, le=100)
    weather_code: int | None = None
    condition: str | None = None
    wind_speed: float | None = None
    precipitation: float | None = None


class _DailyForecast(BaseModel):
    """Daily values from the Weather MCP tool, preserving unavailable data."""

    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    forecast_date: date
    minimum_temperature: float | None = None
    maximum_temperature: float | None = None
    weather_code: int | None = None
    condition: str | None = None
    precipitation_probability: int | None = Field(default=None, ge=0, le=100)


class _WeatherUnits(BaseModel):
    """Units needed to render weather measurements accurately."""

    model_config = ConfigDict(extra="ignore")

    temperature: str
    apparent_temperature: str
    humidity: str
    wind_speed: str
    precipitation: str
    precipitation_probability: str


class _WeatherReport(BaseModel):
    """Validated structure returned by the Open-Meteo MCP tool."""

    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    timezone: str = Field(min_length=1)
    retrieved_at: datetime
    source_attribution: str = Field(min_length=1)
    units: _WeatherUnits
    current: _CurrentWeather
    tomorrow_forecast: _DailyForecast | None = None
    daily_forecast: list[_DailyForecast] = Field(default_factory=list)


class WeatherAgent(BaseAgent):
    """Resolve locations and present Open-Meteo data with transparent heuristics."""

    RAIN_CODES = frozenset({51, 53, 55, 61, 63, 65, 80, 81, 82, 95, 96, 99})
    SNOW_OR_FREEZING_CODES = frozenset({56, 57, 66, 67, 71, 73, 75, 77, 85, 86})

    def __init__(
        self,
        *,
        client_factory: Callable[[str], MCPClient] | None = None,
        thresholds: WeatherRecommendationThresholds | None = None,
        cache: InMemoryToolCache | None = None,
    ) -> None:
        """Configure the weather MCP connection and recommendation heuristics."""
        super().__init__(
            name="Weather Agent",
            role="Weather specialist",
            description="Retrieves and explains weather data from Open-Meteo via MCP.",
            capabilities=(
                "current_weather",
                "today_weather",
                "tomorrow_weather",
                "multi_day_forecast",
                "precipitation_probability",
                "weather_recommendations",
            ),
        )
        self.tool_cache = cache or InMemoryToolCache()
        self._client_factory = client_factory or (
            lambda server: MCPClient(server, cache=self.tool_cache)
        )
        self.thresholds = thresholds or WeatherRecommendationThresholds()

    async def execute(
        self, task: AgentTask | Mapping[str, Any]
    ) -> AgentResult:
        """Resolve the requested place and return validated weather information."""
        started_at = perf_counter()
        task_id = _task_id(task)
        tools_invoked: list[str] = []
        try:
            weather_task = _validate_task(task)
            task_id = weather_task.task_id
        except (ValidationError, TypeError, ValueError):
            return self.make_result(
                task_id=task_id,
                execution_status="error",
                response="The weather request is invalid. Check the location and forecast parameters.",
                started_at=started_at,
                error_details=AgentErrorDetails(
                    code="invalid_task",
                    message="Weather task parameters did not pass validation.",
                ),
            )

        try:
            async with self._client_factory("weather").connect() as client:
                available_tools = await client.list_tools()
                required = {"get_weather"}
                if weather_task.latitude is None:
                    required.add("geocode_location")
                missing_tools = required - _tool_names(available_tools)
                if missing_tools:
                    return self.make_result(
                        task_id=task_id,
                        execution_status="error",
                        response="The weather service is missing a required MCP tool.",
                        started_at=started_at,
                        structured_data={"missing_tools": sorted(missing_tools)},
                        error_details=AgentErrorDetails(
                            code="missing_tool",
                            message="Required weather tools were not available.",
                        ),
                        tools_invoked=tools_invoked,
                    )

                if weather_task.latitude is None:
                    geocode_arguments = {
                        "name": weather_task.location,
                        "country_code": weather_task.country_code,
                    }
                    try:
                        raw_geocode = await _call_tool(
                            client,
                            "geocode_location",
                            geocode_arguments,
                            bypass_cache=weather_task.refresh,
                        )
                    finally:
                        if _tool_was_invoked(client):
                            tools_invoked.append("geocode_location")
                    geocode = _GeocodeResponse.model_validate(raw_geocode)
                    if not _valid_geocode_result(geocode):
                        raise ValueError(
                            "Geocoding response status and candidates disagree."
                        )
                    if geocode.status == "matched":
                        _cache_validated_result(
                            client, "geocode_location", geocode_arguments, raw_geocode
                        )
                    if geocode.status == "not_found":
                        return self.make_result(
                            task_id=task_id,
                            execution_status="no_results",
                            response=f"No location matched {weather_task.location!r}.",
                            started_at=started_at,
                            structured_data=geocode.model_dump(mode="json"),
                            source_attribution=["Open-Meteo Geocoding API"],
                            tools_invoked=tools_invoked,
                        )
                    if geocode.status == "ambiguous":
                        choices = [
                            _format_candidate(candidate)
                            for candidate in geocode.candidates
                        ]
                        return self.make_result(
                            task_id=task_id,
                            execution_status="clarification_required",
                            response=(
                                f"More than one location matched {weather_task.location!r}. "
                                "Please select a candidate before I retrieve weather."
                            ),
                            started_at=started_at,
                            structured_data={
                                "query": geocode.query,
                                "candidates": [
                                    candidate.model_dump(mode="json")
                                    for candidate in geocode.candidates
                                ],
                            },
                            source_attribution=["Open-Meteo Geocoding API"],
                            warnings=choices,
                            tools_invoked=tools_invoked,
                        )
                    location = geocode.candidates[0]
                    location_data = location.model_dump(mode="json")
                    latitude, longitude = location.latitude, location.longitude
                    requested_timezone = (
                        location.timezone or weather_task.timezone or "auto"
                    )
                else:
                    location_data = {
                        "name": weather_task.location_name or "Confirmed coordinates",
                        "latitude": weather_task.latitude,
                        "longitude": weather_task.longitude,
                        "country_code": weather_task.country_code,
                        "country": weather_task.country,
                        "admin1": weather_task.admin1,
                        "timezone": weather_task.timezone,
                    }
                    latitude, longitude = weather_task.latitude, weather_task.longitude
                    requested_timezone = weather_task.timezone or "auto"

                forecast_days = weather_task.forecast_days
                if forecast_days is None:
                    forecast_days = (
                        7 if weather_task.task_type == "multi_day_forecast" else 2
                    )
                weather_arguments = {
                    "latitude": latitude,
                    "longitude": longitude,
                    "timezone": requested_timezone,
                    "forecast_days": forecast_days,
                }
                try:
                    raw_report = await _call_tool(
                        client,
                        "get_weather",
                        weather_arguments,
                        bypass_cache=weather_task.refresh,
                    )
                finally:
                    if _tool_was_invoked(client):
                        tools_invoked.append("get_weather")
                report = _WeatherReport.model_validate(raw_report)
                result = self._weather_result(
                    weather_task,
                    report,
                    location_data,
                    started_at,
                    tools_invoked,
                )
                if result.execution_status == "success":
                    _cache_validated_result(
                        client, "get_weather", weather_arguments, raw_report
                    )
                return result
        except MCPClientTimeoutError:
            return self._service_error(
                task_id,
                started_at,
                tools_invoked,
                "timeout",
                "The weather service did not respond in time.",
            )
        except MCPClientConnectionError:
            return self._service_error(
                task_id,
                started_at,
                tools_invoked,
                "connection_error",
                "Could not connect to the weather service.",
            )
        except MCPToolCallError as exc:
            return self._service_error(
                task_id,
                started_at,
                tools_invoked,
                exc.error_code,
                "The weather service could not complete the request.",
            )
        except MCPClientError:
            return self._service_error(
                task_id,
                started_at,
                tools_invoked,
                "mcp_error",
                "The weather service returned an invalid MCP response.",
            )
        except ValidationError:
            return self._service_error(
                task_id,
                started_at,
                tools_invoked,
                "malformed_response",
                "The weather service returned incomplete or malformed weather data.",
            )
        except TimeoutError:
            return self._service_error(
                task_id,
                started_at,
                tools_invoked,
                "timeout",
                "The weather service did not respond in time.",
            )
        except ValueError:
            return self._service_error(
                task_id,
                started_at,
                tools_invoked,
                "malformed_response",
                "The weather service returned incomplete or malformed weather data.",
            )
        except Exception:
            logger.error("Unexpected Weather Agent execution failure.")
            return self._service_error(
                task_id,
                started_at,
                tools_invoked,
                "unexpected_error",
                "An unexpected error occurred while retrieving weather.",
            )

    def _weather_result(
        self,
        task: WeatherTask,
        report: _WeatherReport,
        location: dict[str, Any],
        started_at: float,
        tools_invoked: list[str],
    ) -> AgentResult:
        """Render the requested view and preserve missing values explicitly."""
        missing_values: list[str] = []
        recommendations: list[str] = []
        if task.task_type == "current_weather":
            missing_values = _missing_fields(
                report.current,
                (
                    "temperature",
                    "apparent_temperature",
                    "relative_humidity",
                    "weather_code",
                    "condition",
                    "wind_speed",
                    "precipitation",
                ),
                prefix="current",
            )
            response = _format_current(report)
            selected_forecast: list[dict[str, Any]] = []
        elif task.task_type in {"tomorrow_weather", "precipitation_probability"}:
            tomorrow = report.tomorrow_forecast
            if tomorrow is None:
                missing_values = ["tomorrow_forecast"]
                response = "Tomorrow's forecast is unavailable."
                selected_forecast = []
            else:
                fields = (
                    ("precipitation_probability",)
                    if task.task_type == "precipitation_probability"
                    else (
                        "minimum_temperature",
                        "maximum_temperature",
                        "condition",
                    )
                )
                missing_values = _missing_fields(
                    tomorrow, fields, prefix="tomorrow_forecast"
                )
                selected_forecast = [tomorrow.model_dump(mode="json")]
                response = _format_daily(
                    tomorrow,
                    report.units.temperature,
                    report.units.precipitation_probability,
                    probability_only=task.task_type == "precipitation_probability",
                )
        elif task.task_type == "today_weather":
            today = report.daily_forecast[0] if report.daily_forecast else None
            if today is None:
                missing_values = ["today_forecast"]
                response = "Today's forecast is unavailable."
                selected_forecast = []
            else:
                missing_values = _missing_fields(
                    today,
                    ("minimum_temperature", "maximum_temperature", "condition"),
                    prefix="today_forecast",
                )
                selected_forecast = [today.model_dump(mode="json")]
                response = _format_daily(
                    today,
                    report.units.temperature,
                    report.units.precipitation_probability,
                )
        elif task.task_type == "multi_day_forecast":
            selected_forecast = [
                forecast.model_dump(mode="json") for forecast in report.daily_forecast
            ]
            for index, forecast in enumerate(report.daily_forecast):
                missing_values.extend(
                    _missing_fields(
                        forecast,
                        (
                            "minimum_temperature",
                            "maximum_temperature",
                            "condition",
                            "precipitation_probability",
                        ),
                        prefix=f"daily_forecast[{index}]",
                    )
                )
            if not selected_forecast:
                missing_values.append("daily_forecast")
            response = _format_multi_day(
                report.daily_forecast,
                report.units.temperature,
                report.units.precipitation_probability,
            )
        else:
            recommendations, missing_values = self._recommendations(report)
            selected_forecast = (
                [report.tomorrow_forecast.model_dump(mode="json")]
                if report.tomorrow_forecast
                else []
            )
            response = _format_recommendations(
                report,
                recommendations,
                selected_forecast[0] if selected_forecast else None,
            )

        status: AgentStatus = "partial_success" if missing_values else "success"
        warnings: list[str] = []
        if missing_values:
            warnings.append(
                "Some weather values were unavailable and were not treated as zero."
            )
        if task.task_type == "recommendations":
            warnings.append(
                "Recommendations use configurable heuristics and are not official weather warnings."
            )
        data = {
            "task_type": task.task_type,
            "location": location,
            "weather": report.model_dump(mode="json"),
            "selected_forecast": selected_forecast,
            "recommendations": recommendations,
            "missing_values": missing_values,
            "timezone": report.timezone,
        }
        return self.make_result(
            task_id=task.task_id,
            execution_status=status,
            response=response,
            started_at=started_at,
            structured_data=data,
            source_attribution=[report.source_attribution],
            warnings=warnings,
            tools_invoked=tools_invoked,
        )

    def _recommendations(
        self, report: _WeatherReport
    ) -> tuple[list[str], list[str]]:
        """Apply transparent threshold rules to available current/tomorrow values."""
        recommendations: list[str] = []
        missing: list[str] = []
        current = report.current
        tomorrow = report.tomorrow_forecast
        rain_probability = (
            tomorrow.precipitation_probability if tomorrow is not None else None
        )
        forecast_code = tomorrow.weather_code if tomorrow is not None else None

        rain_suggested = False
        if rain_probability is None:
            missing.append("tomorrow_forecast.precipitation_probability")
        elif rain_probability >= self.thresholds.precipitation_probability_percent:
            recommendations.append(
                f"Consider an umbrella or rain protection "
                f"({rain_probability}% precipitation probability)."
            )
            rain_suggested = True
        if forecast_code in self.RAIN_CODES and not rain_suggested:
            recommendations.append(
                "Rain is in the forecast; consider an umbrella or rain protection."
            )
            rain_suggested = True
        if current.precipitation is None:
            missing.append("current.precipitation")
        elif current.precipitation > 0 and not rain_suggested:
            recommendations.append(
                "Precipitation is currently reported; consider weather protection."
            )

        temperature_for_clothing = (
            tomorrow.minimum_temperature if tomorrow is not None else None
        )
        if temperature_for_clothing is None:
            temperature_for_clothing = current.apparent_temperature
        if temperature_for_clothing is None:
            missing.append("temperature_for_clothing")
        elif temperature_for_clothing <= self.thresholds.cold_temperature_celsius:
            recommendations.append("Wear warm layers; temperatures may be cold.")

        if current.wind_speed is None:
            missing.append("current.wind_speed")
        elif current.wind_speed >= self.thresholds.strong_wind_kmh:
            recommendations.append(
                "Strong winds are possible; consider a wind-resistant outer layer."
            )

        if (
            forecast_code in self.SNOW_OR_FREEZING_CODES
            or current.weather_code in self.SNOW_OR_FREEZING_CODES
        ):
            recommendations.append(
                "Snow or freezing precipitation is present in the current or forecast "
                "conditions; surfaces may be slippery."
            )
        elif forecast_code is None and current.weather_code is None:
            missing.append("tomorrow_forecast.weather_code")
        return recommendations, missing

    def _service_error(
        self,
        task_id: str,
        started_at: float,
        tools_invoked: list[str],
        code: str,
        message: str,
    ) -> AgentResult:
        """Return a safe error result without exposing exception internals."""
        return self.make_result(
            task_id=task_id,
            execution_status="error",
            response=message,
            started_at=started_at,
            error_details=AgentErrorDetails(code=code, message=message),
            tools_invoked=tools_invoked,
        )


def _validate_task(task: AgentTask | Mapping[str, Any]) -> WeatherTask:
    """Validate either a typed task or a mapping supplied by an orchestrator."""
    if isinstance(task, WeatherTask):
        return task
    values = task.model_dump() if isinstance(task, AgentTask) else task
    if not isinstance(values, Mapping):
        raise TypeError("Agent task must be a mapping or Pydantic task model.")
    return WeatherTask.model_validate(values)


def _task_id(task: AgentTask | Mapping[str, Any]) -> str:
    """Retain a valid supplied task id even when other task fields are invalid."""
    if isinstance(task, AgentTask):
        return task.task_id
    value = task.get("task_id") if isinstance(task, Mapping) else None
    return value if isinstance(value, str) and value else "invalid-weather-task"


def _tool_names(tools: list[Any]) -> set[str]:
    """Extract names from the MCP SDK's dynamically discovered tool objects."""
    return {
        name
        for tool in tools
        if isinstance((name := getattr(tool, "name", None)), str)
    }


async def _call_tool(
    client: Any,
    name: str,
    arguments: dict[str, Any],
    *,
    bypass_cache: bool,
) -> dict[str, Any]:
    """Call the production client with refresh support and simple test doubles."""
    if isinstance(client, MCPClient):
        return await client.call_tool(
            name, arguments, bypass_cache=bypass_cache
        )
    return await client.call_tool(name, arguments)


def _last_call_was_cached(client: Any) -> bool:
    """Read cache metadata when supplied by the production MCP client."""
    return bool(getattr(client, "last_call_was_cached", False))


def _tool_was_invoked(client: Any) -> bool:
    """Count only actual tool attempts, treating simple test doubles as invoked."""
    invoked = getattr(client, "last_call_was_invoked", None)
    if isinstance(invoked, bool):
        return invoked
    return not _last_call_was_cached(client)


def _cache_validated_result(
    client: Any,
    name: str,
    arguments: dict[str, Any],
    value: dict[str, Any],
) -> None:
    """Store only results that have already passed the agent's Pydantic schema."""
    if _last_call_was_cached(client):
        return
    store = getattr(client, "cache_validated_result", None)
    if callable(store):
        store(name, arguments, value)


def _valid_geocode_result(result: _GeocodeResponse) -> bool:
    """Reject inconsistent geocoder statuses instead of guessing a location."""
    if result.status == "not_found":
        return not result.candidates
    if result.status == "matched":
        return len(result.candidates) == 1
    return len(result.candidates) > 1


def _format_candidate(candidate: _LocationCandidate) -> str:
    """Format one candidate for an explicit clarification prompt."""
    details = [
        candidate.name,
        candidate.admin1,
        candidate.country,
        candidate.country_code,
    ]
    return ", ".join(part for part in details if part)


def _missing_fields(
    model: BaseModel, fields: tuple[str, ...], *, prefix: str
) -> list[str]:
    """Report absent optional data without assigning it a numeric default."""
    return [
        f"{prefix}.{field}"
        for field in fields
        if getattr(model, field, None) is None
    ]


def _format_current(report: _WeatherReport) -> str:
    """Build a concise current-weather response from available observations."""
    current = report.current
    units = report.units
    pieces = [
        f"Current weather ({report.timezone}, observed {current.observed_at or 'time unavailable'}):",
        f"Temperature: {_value(current.temperature, units.temperature)}",
        f"Feels like: {_value(current.apparent_temperature, units.apparent_temperature)}",
        f"Humidity: {_value(current.relative_humidity, units.humidity)}",
        f"Conditions: {current.condition or 'unavailable'}",
        f"Wind: {_value(current.wind_speed, units.wind_speed)}",
        f"Precipitation: {_value(current.precipitation, units.precipitation)}",
    ]
    return "\n".join(pieces)


def _format_daily(
    forecast: _DailyForecast,
    temperature_unit: str,
    probability_unit: str,
    *,
    probability_only: bool = False,
) -> str:
    """Render one local-calendar-day forecast or precipitation probability."""
    if probability_only:
        probability = (
            f"{forecast.precipitation_probability} {probability_unit}"
            if forecast.precipitation_probability is not None
            else "unavailable"
        )
        return (
            f"Precipitation probability for {forecast.forecast_date.isoformat()}: "
            f"{probability}."
        )
    return (
        f"Forecast for {forecast.forecast_date.isoformat()}: "
        f"{forecast.condition or 'conditions unavailable'}; "
        f"low {_value(forecast.minimum_temperature, temperature_unit)}, "
        f"high {_value(forecast.maximum_temperature, temperature_unit)}; "
        f"precipitation probability "
        f"{_value(forecast.precipitation_probability, probability_unit)}."
    )


def _format_multi_day(
    forecasts: list[_DailyForecast],
    temperature_unit: str,
    probability_unit: str,
) -> str:
    """Render each returned forecast date in the location's timezone."""
    if not forecasts:
        return "The requested multi-day forecast is unavailable."
    return "\n".join(
        _format_daily(forecast, temperature_unit, probability_unit)
        for forecast in forecasts
    )


def _format_recommendations(
    report: _WeatherReport,
    recommendations: list[str],
    tomorrow: dict[str, Any] | None,
) -> str:
    """Present available tomorrow data alongside heuristic recommendations."""
    lines = ["Weather outlook and practical suggestions:"]
    if tomorrow is not None:
        forecast = _DailyForecast.model_validate(tomorrow)
        lines.append(
            _format_daily(
                forecast,
                report.units.temperature,
                report.units.precipitation_probability,
            )
        )
    lines.extend(
        recommendations or ["No recommendation was triggered by available data."]
    )
    return "\n".join(lines)


def _value(value: Any, unit: str) -> str:
    """Format a known measurement or explicitly mark it unavailable."""
    return f"{value} {unit}" if value is not None else "unavailable"
