"""Safe rendering of typed agent results and observed lifecycle metadata."""

from datetime import datetime
from typing import Any
from urllib.parse import urlsplit

import streamlit as st

from agents.base_agent import AgentResult
from agents.supervisor import SupervisorResult
from core.execution_trace import ExecutionTraceEvent

UNAVAILABLE = "Unavailable"
WEATHER_ATTRIBUTION = "Weather data provided by Open-Meteo."
NEWS_LIMITATION = (
    "News results contain RSS metadata only. Article bodies are not read or "
    "independently verified; external content is untrusted."
)
STATUS_COLORS = {
    "success": "green",
    "completed": "green",
    "partial_success": "orange",
    "clarification_required": "blue",
    "no_results": "gray",
    "error": "red",
    "failed": "red",
    "interrupted": "orange",
    "skipped": "gray",
    "conversational": "blue",
}


def render_assistant_result(
    result: SupervisorResult,
    *,
    wall_time_seconds: float,
    show_technical_details: bool,
) -> None:
    """Render one aggregate response from the actual Supervisor result."""
    st.badge(_status_label(result.status), color=STATUS_COLORS.get(result.status, "gray"))
    if result.agent_results:
        for agent_result in result.agent_results:
            render_agent_result(agent_result, result)
    else:
        _render_status_message(result.status, result.response)

    if result.status == "partial_success":
        st.warning(result.evaluation.outcome_summary)
    elif result.status == "clarification_required":
        st.info(result.evaluation.outcome_summary)
    elif result.status == "error":
        st.error(result.evaluation.outcome_summary)

    render_lifecycle(result)
    if show_technical_details:
        render_technical_details(result, wall_time_seconds=wall_time_seconds)


def render_agent_result(
    result: AgentResult, supervisor_result: SupervisorResult
) -> None:
    """Render weather/news structured data without interpreting provider text."""
    is_weather = result.agent_name.casefold().startswith("weather")
    heading = "Weather" if is_weather else "News"
    color = "blue" if is_weather else "green"
    st.markdown(f"#### :{color}[{heading}]")

    if result.execution_status == "error":
        st.error(_safe_error_message(result))
        return
    if result.execution_status == "no_results":
        st.info(result.response)
        return
    if result.execution_status == "clarification_required":
        st.info(result.response)
        return

    if is_weather:
        _render_weather(result, supervisor_result)
    else:
        _render_news(result, supervisor_result)

    for warning in result.warnings:
        st.caption(warning)


def render_lifecycle(result: SupervisorResult) -> None:
    """Show the five lifecycle stages from actual stage trace events."""
    stages = ("Perceive", "Plan", "Act", "Learn", "Evaluate")
    stage_events = {
        event.stage: event
        for event in result.execution_trace.events
        if event.event_type == "stage"
    }
    st.caption("PPALE lifecycle · Learn is short-term memory adaptation, not model training.")
    columns = st.columns(len(stages))
    for column, stage in zip(columns, stages):
        event = stage_events.get(stage)
        with column:
            st.markdown(f"**{stage}**")
            if event is None:
                st.text("Not recorded")
                continue
            st.badge(_status_label(event.outcome), color=STATUS_COLORS.get(event.outcome, "gray"))
            st.caption(f"{event.duration_seconds:.3f}s")
            st.caption(event.message)


def render_technical_details(
    result: SupervisorResult, *, wall_time_seconds: float
) -> None:
    """Display actual plan, task, tool, cache, retry, and evaluation metadata."""
    with st.expander("Technical details", expanded=False):
        st.write(f"Request ID: {result.request_id}")
        st.write(f"Conversation ID: {result.conversation_id}")
        st.write(f"Detected intent: {result.detected_intent}")
        st.write(f"Execution strategy: {result.execution_plan.strategy}")
        st.write(f"Wall-clock request duration: {wall_time_seconds:.3f}s")
        st.write(
            "Supervisor lifecycle duration: "
            f"{result.execution_duration_seconds:.3f}s"
        )
        st.write(f"Evaluation: {result.evaluation.status}")
        st.text(result.evaluation.outcome_summary)

        st.markdown("**Planned tasks**")
        planned_rows = [
            {
                "Domain": item.domain,
                "Task type": getattr(item.task, "task_type", "unknown"),
                "Task ID": item.task.task_id,
            }
            for item in result.execution_plan.tasks
        ]
        if planned_rows:
            st.dataframe(planned_rows, hide_index=True, width="stretch")
        else:
            st.text("No agent tasks were planned.")

        st.markdown("**Agent results**")
        if result.agent_results:
            st.dataframe(
                [
                    {
                        "Agent": item.agent_name,
                        "Status": item.execution_status,
                        "Duration (s)": round(item.execution_duration_seconds, 3),
                        "MCP tools reported": ", ".join(item.tools_invoked) or "None",
                        "Task ID": item.task_id,
                    }
                    for item in result.agent_results
                ],
                hide_index=True,
                width="stretch",
            )
        else:
            st.text("No agent results.")

        tool_events = [
            event
            for event in result.execution_trace.events
            if event.event_type == "tool"
        ]
        st.markdown("**Actual MCP tool invocations**")
        if tool_events:
            st.dataframe(
                [_trace_row(event) for event in tool_events],
                hide_index=True,
                width="stretch",
            )
        else:
            st.text("No MCP tool invocation was recorded for this request.")

        cache_events = [
            event
            for event in result.execution_trace.events
            if event.event_type == "cache"
        ]
        st.markdown("**Cache events**")
        if cache_events:
            st.dataframe(
                [_trace_row(event) for event in cache_events],
                hide_index=True,
                width="stretch",
            )
        else:
            st.text("No cache event was recorded.")

        recovery_events = [
            event
            for event in result.execution_trace.events
            if event.event_type == "recovery"
        ]
        st.markdown("**Recovery events**")
        if recovery_events:
            st.dataframe(
                [_trace_row(event) for event in recovery_events],
                hide_index=True,
                width="stretch",
            )
        else:
            st.text("No recovery attempt was recorded.")

        st.markdown("**Source attribution**")
        if result.source_attribution:
            for source in result.source_attribution:
                st.text(source)
        else:
            st.text(UNAVAILABLE)

        st.markdown("**Execution timeline**")
        timeline = [_trace_row(event) for event in result.execution_trace.events]
        if timeline:
            st.dataframe(timeline, hide_index=True, width="stretch")
        else:
            st.text("No trace events were recorded.")


def safe_http_url(value: Any) -> str | None:
    """Accept only absolute HTTP(S) links without embedded credentials."""
    if not isinstance(value, str):
        return None
    candidate = value.strip()
    try:
        parsed = urlsplit(candidate)
        if (
            parsed.scheme.casefold() not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
        ):
            return None
        parsed.port
    except ValueError:
        return None
    return candidate


def weather_icon(weather_code: Any) -> str:
    """Map known WMO codes to a small icon; unknown codes stay neutral."""
    if isinstance(weather_code, bool) or not isinstance(weather_code, int):
        return "🌡️"
    if weather_code == 0:
        return "☀️"
    if weather_code in {1, 2}:
        return "🌤️"
    if weather_code == 3:
        return "☁️"
    if weather_code in {45, 48}:
        return "🌫️"
    if weather_code in {51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82}:
        return "🌧️"
    if weather_code in {71, 73, 75, 77, 85, 86}:
        return "🌨️"
    if weather_code in {95, 96, 99}:
        return "⛈️"
    return "🌡️"


def _render_weather(
    result: AgentResult, supervisor_result: SupervisorResult
) -> None:
    data = result.structured_data
    location = _mapping(data.get("location"))
    weather = _mapping(data.get("weather"))
    current = _mapping(weather.get("current"))
    units = _mapping(weather.get("units"))
    location_name = _first_text(location.get("name"), location.get("location_name"))
    country = _first_text(location.get("country"), location.get("country_code"))
    display_location = ", ".join(item for item in (location_name, country) if item)
    if display_location:
        st.markdown("**Confirmed location:**")
        st.text(display_location)

    st.markdown("**Current observations**")
    st.text(
        f"{weather_icon(current.get('weather_code'))} "
        f"{current.get('condition') or UNAVAILABLE} · "
        f"{current.get('observed_at') or UNAVAILABLE}"
    )
    if weather.get("retrieved_at") is not None:
        st.text(f"Provider retrieval time: {weather['retrieved_at']}")
    labels = [
        ("Temperature", current.get("temperature"), units.get("temperature")),
        (
            "Feels like",
            current.get("apparent_temperature"),
            units.get("apparent_temperature"),
        ),
        ("Humidity", current.get("relative_humidity"), units.get("humidity")),
        ("Wind", current.get("wind_speed"), units.get("wind_speed")),
        ("Precipitation", current.get("precipitation"), units.get("precipitation")),
    ]
    columns = st.columns(len(labels))
    for column, (label, value, unit) in zip(columns, labels):
        with column:
            st.metric(label, _measurement(value, unit))

    timezone = data.get("timezone") or weather.get("timezone")
    if timezone:
        st.text(f"Local timezone: {timezone}")

    forecasts = data.get("selected_forecast")
    if isinstance(forecasts, list) and forecasts:
        st.markdown("**Forecast**")
        rows = []
        for forecast in forecasts:
            if not isinstance(forecast, dict):
                continue
            rows.append(
                {
                    "Date": forecast.get("forecast_date") or UNAVAILABLE,
                    "Condition": (
                        f"{weather_icon(forecast.get('weather_code'))} "
                        f"{forecast.get('condition') or UNAVAILABLE}"
                    ),
                    "Low": _measurement(
                        forecast.get("minimum_temperature"),
                        units.get("temperature"),
                    ),
                    "High": _measurement(
                        forecast.get("maximum_temperature"),
                        units.get("temperature"),
                    ),
                    "Precipitation probability": _measurement(
                        forecast.get("precipitation_probability"),
                        units.get("precipitation_probability"),
                    ),
                }
            )
        if rows:
            st.dataframe(rows, hide_index=True, width="stretch")

    recommendations = data.get("recommendations")
    if isinstance(recommendations, list) and recommendations:
        st.markdown("**Rule-based suggestions**")
        for suggestion in recommendations:
            if isinstance(suggestion, str):
                st.info(suggestion)
        st.caption("These are educational heuristics, not official weather warnings.")

    missing = data.get("missing_values")
    if isinstance(missing, list) and missing:
        st.caption("Some measurements are unavailable; they are not treated as zero.")

    _render_cache_freshness(supervisor_result, "get_weather")
    attribution = result.source_attribution or [WEATHER_ATTRIBUTION]
    for source in attribution:
        st.text(source)


def _render_news(
    result: AgentResult, supervisor_result: SupervisorResult
) -> None:
    data = result.structured_data
    articles = data.get("articles")
    if not isinstance(articles, list) or not articles:
        st.info(result.response)
        return
    st.text(f"Provider: {data.get('provider') or UNAVAILABLE}")
    st.text(f"Retrieved at: {data.get('retrieved_at') or UNAVAILABLE}")

    deduplication = _mapping(data.get("deduplication"))
    requested = deduplication.get("requested_count")
    if isinstance(requested, int) and len(articles) < requested:
        st.warning(
            f"Returned {len(articles)} unseen article(s) out of {requested} requested. "
            "The available feed did not contain enough unseen candidates."
        )

    for index, article in enumerate(articles, start=1):
        if not isinstance(article, dict):
            continue
        with st.container(border=True):
            title = article.get("title")
            st.text(f"{index}. {title if isinstance(title, str) else UNAVAILABLE}")
            st.text(
                f"{article.get('publisher') or UNAVAILABLE} · "
                f"{_format_date(article.get('published_at'))}"
            )
            description = article.get("description")
            if isinstance(description, str) and description.strip():
                st.text(description)
            link = safe_http_url(article.get("article_url"))
            if link:
                st.link_button("Open article", link)
            else:
                st.caption("No valid HTTP(S) article link was supplied.")

    for source in result.source_attribution:
        st.text(source)
    st.caption(NEWS_LIMITATION)
    _render_cache_freshness(supervisor_result, "search_news", "get_latest_news")


def _render_cache_freshness(
    result: SupervisorResult, *tool_names: str
) -> None:
    events = [
        event
        for event in result.execution_trace.events
        if event.event_type == "cache" and event.mcp_tool_name in tool_names
    ]
    if not events:
        return
    latest = events[-1]
    if latest.cache_age_seconds is not None:
        st.caption(f"Cached provider result age: {latest.cache_age_seconds:.1f}s")
    if latest.original_retrieved_at is not None:
        st.caption(
            "Original provider retrieval: "
            f"{latest.original_retrieved_at.isoformat()}"
        )
    if latest.cache_expires_at is not None:
        st.caption(f"Cache entry expires: {latest.cache_expires_at.isoformat()}")


def _render_status_message(status: str, message: str) -> None:
    if status in {"error"}:
        st.error(message)
    elif status in {"partial_success", "clarification_required"}:
        st.warning(message)
    elif status == "no_results":
        st.info(message)
    else:
        st.text(message)


def _safe_error_message(result: AgentResult) -> str:
    code = (
        result.error_details.code.casefold()
        if result.error_details is not None
        else ""
    )
    messages = {
        "timeout": "The provider did not respond before the request timed out.",
        "connection_error": "Could not connect to the provider.",
        "rate_limited": "The provider is rate limiting requests. Please try again later.",
        "rate_limiting": "The provider is rate limiting requests. Please try again later.",
        "malformed_response": "The provider returned data that could not be validated.",
        "missing_tool": "A required MCP tool is unavailable.",
    }
    return messages.get(code, "This agent could not complete its request.")


def _trace_row(event: ExecutionTraceEvent) -> dict[str, Any]:
    return {
        "Timestamp": event.timestamp.isoformat(),
        "Stage": event.stage,
        "Type": event.event_type,
        "Outcome": event.outcome,
        "Agent": event.agent_name or "",
        "Tool": event.mcp_tool_name or "",
        "Attempt": event.attempt_number,
        "Cache": event.cache_status,
        "Cache age (s)": (
            round(event.cache_age_seconds, 2)
            if event.cache_age_seconds is not None
            else None
        ),
        "Duration (s)": round(event.duration_seconds, 3),
        "Message": event.message,
    }


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _first_text(*values: Any) -> str | None:
    return next(
        (value.strip() for value in values if isinstance(value, str) and value.strip()),
        None,
    )


def _measurement(value: Any, unit: Any) -> str:
    if value is None or isinstance(value, bool):
        return UNAVAILABLE
    suffix = f" {unit}" if isinstance(unit, str) and unit else ""
    return f"{value}{suffix}"


def _format_date(value: Any) -> str:
    if not isinstance(value, str):
        return UNAVAILABLE
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).strftime(
            "%Y-%m-%d %H:%M %Z"
        )
    except ValueError:
        return value


def _status_label(outcome: str) -> str:
    labels = {
        "completed": "Completed",
        "success": "Successful",
        "partial_success": "Partial success",
        "clarification_required": "Clarification required",
        "failed": "Failed",
        "error": "Failed",
        "skipped": "Skipped",
        "interrupted": "Interrupted",
        "no_results": "No results",
        "conversational": "Conversational",
    }
    return labels.get(outcome, outcome.replace("_", " ").title())
