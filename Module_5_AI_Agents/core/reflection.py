"""Deterministic reflection over validated task outcomes and structured results."""

from typing import Any, Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field

from agents.base_agent import AgentResult, AgentStatus

ErrorCategory = Literal[
    "invalid_user_input",
    "missing_parameters",
    "ambiguous_location",
    "location_not_found",
    "no_news_results",
    "network_connection_failure",
    "timeout",
    "rate_limiting",
    "temporary_upstream_failure",
    "malformed_provider_response",
    "mcp_protocol_or_tool_failure",
    "unexpected_internal_error",
]
RecoveryAction = Literal[
    "accept_success",
    "request_user_clarification",
    "retry_transient_operation",
    "preserve_partial_result",
    "return_no_results",
    "stop_permanent_failure",
]
ReflectionOutcome = Literal[
    "success",
    "partial_success",
    "clarification_required",
    "no_results",
    "error",
]

TRANSIENT_ERROR_CATEGORIES = frozenset(
    {
        "network_connection_failure",
        "timeout",
        "rate_limiting",
        "temporary_upstream_failure",
    }
)
DEFAULT_MAX_OPERATION_ATTEMPTS = 2


class ReflectionAssessment(BaseModel):
    """Typed summary of completion, classification, and permitted recovery."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    agent_name: str
    original_execution_status: AgentStatus
    result_complete: bool
    error_category: ErrorCategory | None = None
    retry_eligible: bool
    recommended_recovery_action: RecoveryAction
    concise_explanation: str
    final_outcome: ReflectionOutcome
    attempts_observed: int = Field(default=1, ge=0)


class ReflectionEngine:
    """Assess observable results with fixed rules; it performs no hidden reasoning."""

    def __init__(
        self, *, max_operation_attempts: int = DEFAULT_MAX_OPERATION_ATTEMPTS
    ) -> None:
        """Set the assessment's bounded operation retry budget."""
        if max_operation_attempts < 1:
            raise ValueError("max_operation_attempts must be at least one.")
        self.max_operation_attempts = max_operation_attempts

    def assess(
        self,
        result: AgentResult,
        *,
        domain: str,
        task_type: str | None = None,
        requested_count: int | None = None,
        attempts_observed: int = 1,
    ) -> ReflectionAssessment:
        """Assess status, minimum required fields, and transient-retry eligibility."""
        status = result.execution_status
        complete = _result_is_complete(
            result,
            domain=domain,
            task_type=task_type,
            requested_count=requested_count,
        )
        raw_code = result.error_details.code if result.error_details else None
        raw_message = result.error_details.message if result.error_details else ""
        category = classify_error(
            raw_code,
            raw_message,
            domain=domain,
            status=status,
        )
        retry_eligible = bool(
            status == "error"
            and category in TRANSIENT_ERROR_CATEGORIES
            and attempts_observed < self.max_operation_attempts
        )

        if status == "clarification_required":
            action: RecoveryAction = "request_user_clarification"
            outcome: ReflectionOutcome = "clarification_required"
            explanation = "The task needs an explicit user choice; no retry is appropriate."
        elif status == "no_results":
            action = "return_no_results"
            outcome = "no_results"
            explanation = "The provider returned no usable results; this is not retried."
        elif status == "partial_success":
            action = "preserve_partial_result"
            outcome = "partial_success"
            explanation = "A useful but incomplete result is preserved without rerunning the task."
        elif status == "success" and complete:
            action = "accept_success"
            outcome = "success"
            explanation = "The result has the required structured fields and attribution."
        elif status == "success":
            action = "preserve_partial_result"
            outcome = "partial_success"
            category = "malformed_provider_response"
            explanation = "The agent reported success, but required structured fields are missing."
        elif retry_eligible:
            action = "retry_transient_operation"
            outcome = "error"
            explanation = (
                "The error is transient and the MCP operation has remaining retry budget."
            )
        else:
            action = "stop_permanent_failure"
            outcome = "error"
            explanation = (
                "The failure is permanent or its bounded recovery budget is exhausted."
            )

        return ReflectionAssessment(
            task_id=result.task_id,
            agent_name=result.agent_name,
            original_execution_status=status,
            result_complete=complete,
            error_category=category,
            retry_eligible=retry_eligible,
            recommended_recovery_action=action,
            concise_explanation=explanation,
            final_outcome=outcome,
            attempts_observed=attempts_observed,
        )


def classify_error(
    code: str | None,
    message: str = "",
    *,
    domain: str | None = None,
    status: str | None = None,
) -> ErrorCategory:
    """Map known safe error codes/messages to stable domain-neutral categories."""
    normalized_code = (code or "").casefold().replace("-", "_")
    normalized_message = message.casefold()
    if "429" in normalized_message or "too many requests" in normalized_message:
        return "rate_limiting"
    if any(
        marker in normalized_message
        for marker in ("http 5", "http 50", "http 51", "http 52", "http 53", "http 54", "http 55")
    ):
        return "temporary_upstream_failure"
    if normalized_code in {"invalid_task", "invalid_input", "invalid_request"}:
        return "invalid_user_input"
    if normalized_code in {
        "missing_parameter",
        "missing_parameters",
        "missing_location",
        "missing_news_topic",
    }:
        return "missing_parameters"
    if normalized_code in {"ambiguous_location", "ambiguous"}:
        return "ambiguous_location"
    if normalized_code in {"location_not_found", "not_found"}:
        return "location_not_found"
    if (
        (status == "no_results" or normalized_code == "no_results")
        and domain == "news"
    ):
        return "no_news_results"
    if normalized_code in {"timeout", "timed_out", "request_timeout"}:
        return "timeout"
    if normalized_code in {"rate_limited", "rate_limit", "too_many_requests"}:
        return "rate_limiting"
    if normalized_code in {
        "temporary_upstream_failure",
        "temporary_upstream_error",
        "upstream_5xx",
        "service_unavailable",
    }:
        return "temporary_upstream_failure"
    if normalized_code in {"connection_error", "network_error", "network_failure"}:
        return "network_connection_failure"
    if any(token in normalized_message for token in ("timed out", "timeout")):
        return "timeout"
    if any(
        token in normalized_message
        for token in ("could not be reached", "connection", "network")
    ):
        return "network_connection_failure"
    if normalized_code in {
        "malformed_response",
        "invalid_response",
        "invalid_json",
        "malformed_rss",
    } or "malformed" in normalized_message or "invalid json" in normalized_message:
        return "malformed_provider_response"
    if normalized_code in {
        "tool_error",
        "mcp_error",
        "mcp_protocol_error",
        "missing_tool",
        "provider_error",
        "http_error",
        "missing_tool",
    }:
        return "mcp_protocol_or_tool_failure"
    if status == "no_results" and domain == "weather":
        return "location_not_found"
    if status == "clarification_required":
        return "ambiguous_location"
    if status == "error":
        return "unexpected_internal_error"
    return "unexpected_internal_error"


def _result_is_complete(
    result: AgentResult,
    *,
    domain: str,
    task_type: str | None,
    requested_count: int | None,
) -> bool:
    """Check only the contract's required fields, not external factual truth."""
    if result.execution_status != "success" or not result.source_attribution:
        return False
    data = result.structured_data
    if domain == "weather":
        location = data.get("location")
        weather = data.get("weather")
        if not isinstance(location, Mapping) or not isinstance(weather, Mapping):
            return False
        if not _valid_coordinates(location):
            return False
        missing = data.get("missing_values", [])
        if isinstance(missing, list) and missing:
            return False
        if task_type == "multi_day_forecast":
            forecasts = data.get("selected_forecast")
            return isinstance(forecasts, list) and bool(forecasts)
        if task_type in {
            "today_weather",
            "tomorrow_weather",
            "precipitation_probability",
        }:
            forecasts = data.get("selected_forecast")
            return isinstance(forecasts, list) and bool(forecasts)
        return isinstance(weather.get("current"), Mapping)
    if domain == "news":
        articles = data.get("articles")
        if not isinstance(articles, list) or not articles:
            return False
        if requested_count is not None and len(articles) < requested_count:
            return False
        return all(
            isinstance(article, Mapping)
            and isinstance(article.get("article_url"), str)
            and isinstance(article.get("title"), str)
            for article in articles
        )
    return False


def _valid_coordinates(location: Mapping[str, Any]) -> bool:
    latitude = location.get("latitude")
    longitude = location.get("longitude")
    return (
        isinstance(latitude, (int, float))
        and not isinstance(latitude, bool)
        and -90 <= latitude <= 90
        and isinstance(longitude, (int, float))
        and not isinstance(longitude, bool)
        and -180 <= longitude <= 180
    )
