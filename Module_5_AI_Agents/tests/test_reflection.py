"""Deterministic tests for rule-based result reflection."""

import pytest

from agents.base_agent import AgentErrorDetails, AgentResult
from core.reflection import ReflectionEngine, classify_error


def _news_result(
    *,
    status: str = "success",
    articles: list[dict[str, str]] | None = None,
    code: str | None = None,
) -> AgentResult:
    values = articles if articles is not None else [
        {
            "title": "Article",
            "article_url": "https://news.google.com/rss/articles/a",
        },
        {
            "title": "Another article",
            "article_url": "https://news.google.com/rss/articles/b",
        },
    ]
    return AgentResult(
        agent_name="News Agent",
        task_id="news-task",
        execution_status=status,
        response="Structured test result.",
        structured_data={"articles": values},
        source_attribution=["Google News RSS"],
        error_details=(
            AgentErrorDetails(code=code or "test_error", message="Injected failure.")
            if status == "error"
            else None
        ),
        execution_duration_seconds=0.01,
    )


def test_complete_news_result_is_accepted() -> None:
    assessment = ReflectionEngine().assess(
        _news_result(),
        domain="news",
        task_type="topic_search",
        requested_count=2,
    )

    assert assessment.result_complete is True
    assert assessment.recommended_recovery_action == "accept_success"
    assert assessment.final_outcome == "success"
    assert assessment.retry_eligible is False


def test_success_claim_with_missing_required_fields_becomes_partial() -> None:
    assessment = ReflectionEngine().assess(
        _news_result(articles=[{"title": "No stable link"}]),
        domain="news",
        requested_count=2,
    )

    assert assessment.result_complete is False
    assert assessment.final_outcome == "partial_success"
    assert assessment.error_category == "malformed_provider_response"


@pytest.mark.parametrize(
    ("code", "category"),
    [
        ("invalid_task", "invalid_user_input"),
        ("missing_parameter", "missing_parameters"),
        ("ambiguous_location", "ambiguous_location"),
        ("location_not_found", "location_not_found"),
        ("no_results", "no_news_results"),
        ("connection_error", "network_connection_failure"),
        ("timeout", "timeout"),
        ("rate_limited", "rate_limiting"),
        ("temporary_upstream_failure", "temporary_upstream_failure"),
        ("malformed_response", "malformed_provider_response"),
        ("mcp_error", "mcp_protocol_or_tool_failure"),
        ("unknown", "unexpected_internal_error"),
    ],
)
def test_error_categories_are_stable(code: str, category: str) -> None:
    assert classify_error(code, domain="news") == category


def test_transient_error_recommends_only_remaining_bounded_attempt() -> None:
    result = _news_result(status="error", code="timeout")

    eligible = ReflectionEngine(max_operation_attempts=2).assess(
        result, domain="news", attempts_observed=1
    )
    exhausted = ReflectionEngine(max_operation_attempts=2).assess(
        result, domain="news", attempts_observed=2
    )

    assert eligible.retry_eligible is True
    assert eligible.recommended_recovery_action == "retry_transient_operation"
    assert exhausted.retry_eligible is False
    assert exhausted.recommended_recovery_action == "stop_permanent_failure"


def test_clarification_and_empty_results_are_never_retried() -> None:
    clarification = _news_result(status="clarification_required")
    no_results = _news_result(status="no_results", articles=[])

    clarification_assessment = ReflectionEngine().assess(
        clarification, domain="weather"
    )
    empty_assessment = ReflectionEngine().assess(no_results, domain="news")

    assert clarification_assessment.retry_eligible is False
    assert (
        clarification_assessment.recommended_recovery_action
        == "request_user_clarification"
    )
    assert empty_assessment.retry_eligible is False
    assert empty_assessment.recommended_recovery_action == "return_no_results"


def test_partial_results_are_preserved_without_reexecution() -> None:
    result = _news_result(status="partial_success")
    assessment = ReflectionEngine().assess(result, domain="news")

    assert assessment.final_outcome == "partial_success"
    assert assessment.recommended_recovery_action == "preserve_partial_result"
    assert assessment.retry_eligible is False
