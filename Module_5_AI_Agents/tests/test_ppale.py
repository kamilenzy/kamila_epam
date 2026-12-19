"""Deterministic PPALE lifecycle and context-based news-learning tests."""

import asyncio
from collections.abc import Callable
from typing import Any

import pytest

from agents.base_agent import AgentErrorDetails, AgentResult, AgentTask, BaseAgent
from agents.news_agent import NewsTask
from agents.supervisor import Supervisor
from agents.weather_agent import WeatherTask
from core.execution_trace import ExecutionTraceEvent
from core.memory import ConversationMemory


def _article(identifier: str, *, title: str | None = None) -> dict[str, Any]:
    """Create local RSS metadata with a stable redirect URL."""
    return {
        "title": title or f"Article {identifier}",
        "publisher": "Example Publisher",
        "published_at": "2026-12-19T10:00:00+00:00",
        "article_url": (
            f"https://news.google.com/rss/articles/{identifier}?oc=5"
        ),
        "description": None,
        "description_generated": False,
        "provider_attribution": "Google News RSS",
        "content_is_untrusted": True,
    }


def _news_result(
    task: NewsTask,
    identifiers: list[str],
    *,
    status: str = "success",
    source: bool = True,
) -> AgentResult:
    """Build a structured mock result resembling the News Agent contract."""
    return AgentResult(
        agent_name="News Agent",
        task_id=task.task_id,
        execution_status=status,
        response="Mock RSS response.",
        structured_data={
            "provider": "Google News RSS",
            "query": task.topic,
            "category": task.category,
            "articles": [_article(identifier) for identifier in identifiers],
            "content_is_untrusted": True,
        },
        source_attribution=["Google News RSS"] if source else [],
        tools_invoked=[
            "search_news" if task.task_type == "topic_search" else "get_latest_news"
        ],
        execution_duration_seconds=0.02,
    )


def _weather_result(
    task: WeatherTask,
    *,
    status: str = "success",
    source: bool = True,
) -> AgentResult:
    """Build a valid mock weather result carrying confirmed location metadata."""
    location = {
        "name": task.location_name or task.location or "Almaty",
        "latitude": task.latitude if task.latitude is not None else 43.25,
        "longitude": task.longitude if task.longitude is not None else 76.95,
        "country_code": task.country_code or "KZ",
        "country": task.country or "Kazakhstan",
        "admin1": task.admin1 or "Almaty",
        "timezone": task.timezone or "Asia/Almaty",
    }
    return AgentResult(
        agent_name="Weather Agent",
        task_id=task.task_id,
        execution_status=status,
        response="Weather result.",
        structured_data={
            "location": location,
            "timezone": location["timezone"],
            "task_type": task.task_type,
            "weather": {"current": {}},
            "selected_forecast": [{"forecast_date": "2026-12-19"}],
            "missing_values": [],
        },
        source_attribution=["Open-Meteo"] if source else [],
        tools_invoked=["get_weather"],
        error_details=(
            AgentErrorDetails(code="test_error", message="Test failure.")
            if status == "error"
            else None
        ),
        execution_duration_seconds=0.02,
    )


class MockAgent(BaseAgent):
    """Agent test double with deterministic task-specific responses."""

    def __init__(
        self,
        name: str,
        responder: Callable[[AgentTask, int], AgentResult],
        *,
        delay: float = 0,
        failure: Exception | None = None,
    ) -> None:
        super().__init__(
            name=name,
            role="test specialist",
            description="deterministic PPALE test double",
            capabilities=("test",),
        )
        self.responder = responder
        self.delay = delay
        self.failure = failure
        self.tasks: list[AgentTask] = []

    async def execute(self, task: AgentTask) -> AgentResult:
        self.tasks.append(task)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.failure:
            raise self.failure
        return self.responder(task, len(self.tasks))


def _default_weather(task: AgentTask, _: int) -> AgentResult:
    assert isinstance(task, WeatherTask)
    return _weather_result(task)


def _empty_news(task: AgentTask, _: int) -> AgentResult:
    assert isinstance(task, NewsTask)
    return _news_result(task, [])


def _supervisor(
    *,
    weather: MockAgent | None = None,
    news: MockAgent | None = None,
    memory: ConversationMemory | None = None,
    timeout: float = 2,
) -> Supervisor:
    return Supervisor(
        weather_agent=weather
        or MockAgent("Weather Agent", _default_weather),
        news_agent=news or MockAgent("News Agent", _empty_news),
        memory=memory,
        task_timeout_seconds=timeout,
    )


def _trace_stage_events(result) -> list[ExecutionTraceEvent]:
    return result.execution_trace.events


@pytest.mark.asyncio
async def test_successful_lifecycle_records_all_stages_and_one_memory_turn() -> None:
    memory = ConversationMemory("ppale-lifecycle")
    news = MockAgent(
        "News Agent",
        lambda task, _: _news_result(task, ["one", "two", "three", "four", "five"]),
    )

    result = await _supervisor(news=news, memory=memory).execute(
        "Show me five news articles about AI"
    )

    stages = [
        event.stage
        for event in _trace_stage_events(result)
        if event.event_type == "stage"
    ]
    assert stages[0:2] == ["Perceive", "Plan"]
    assert "Act" in stages
    assert stages[-2:] == ["Learn", "Evaluate"]
    assert all(event.duration_seconds >= 0 for event in _trace_stage_events(result))
    assert all(event.timestamp.tzinfo is not None for event in _trace_stage_events(result))
    assert result.status == "success"
    assert result.evaluation.article_count_satisfied is True
    assert len(memory.state.turns) == 1
    assert len(memory.state.turns[0].agent_results) == 1


@pytest.mark.asyncio
async def test_unsupported_request_skips_act_and_is_not_a_failure() -> None:
    weather = MockAgent("Weather Agent", _default_weather)
    news = MockAgent("News Agent", _empty_news)

    result = await _supervisor(weather=weather, news=news).execute(
        "Translate this sentence into French"
    )

    assert result.status == "conversational"
    assert not weather.tasks
    assert not news.tasks
    act_events = [
        event for event in _trace_stage_events(result) if event.stage == "Act"
    ]
    assert len(act_events) == 1
    assert act_events[0].outcome == "skipped"
    assert result.evaluation.system_failure is False


@pytest.mark.asyncio
async def test_clarification_keeps_news_and_resumes_only_weather() -> None:
    candidate = {
        "name": "Almaty",
        "latitude": 43.25,
        "longitude": 76.95,
        "country_code": "KZ",
        "country": "Kazakhstan",
        "admin1": "Almaty",
        "timezone": "Asia/Almaty",
    }

    def weather_response(task: AgentTask, _: int) -> AgentResult:
        assert isinstance(task, WeatherTask)
        if task.latitude is None:
            return AgentResult(
                agent_name="Weather Agent",
                task_id=task.task_id,
                execution_status="clarification_required",
                response="Choose a location.",
                structured_data={"query": "Almaty", "candidates": [candidate]},
                source_attribution=["Open-Meteo Geocoding API"],
                tools_invoked=["geocode_location"],
                execution_duration_seconds=0.01,
            )
        return _weather_result(task)

    memory = ConversationMemory("ppale-resume")
    weather = MockAgent("Weather Agent", weather_response)
    news = MockAgent(
        "News Agent",
        lambda task, _: _news_result(
            task, ["news-1", "news-2", "news-3", "news-4", "news-5"]
        ),
    )
    supervisor = _supervisor(weather=weather, news=news, memory=memory)

    initial = await supervisor.execute(
        "Weather in Almaty tomorrow and AI news"
    )
    resumed = await supervisor.execute("1")

    assert initial.status == "partial_success"
    assert initial.evaluation.system_failure is False
    assert initial.agent_results[1].execution_status == "success"
    assert resumed.status == "success"
    assert len(weather.tasks) == 2
    assert len(news.tasks) == 1
    resumed_task = weather.tasks[1]
    assert isinstance(resumed_task, WeatherTask)
    assert resumed_task.latitude == candidate["latitude"]
    assert resumed_task.country_code == candidate["country_code"]
    assert resumed_task.country == candidate["country"]
    assert resumed_task.admin1 == candidate["admin1"]
    assert resumed_task.timezone == candidate["timezone"]
    perceive_event = _trace_stage_events(resumed)[0]
    assert "confirmed_weather_location" in perceive_event.details["memory_updates"]
    assert len(memory.state.turns) == 2


@pytest.mark.asyncio
async def test_news_more_retrieves_candidates_and_displays_only_unseen_articles() -> None:
    first_batch = ["a", "b", "c", "d", "e"]
    second_batch = ["c", "d", "e", "f", "g", "h", "i", "j", "k"]

    def respond(task: AgentTask, call: int) -> AgentResult:
        assert isinstance(task, NewsTask)
        if call == 1:
            assert task.limit == 5
            return _news_result(task, first_batch)
        assert task.limit == 20
        return _news_result(task, second_batch)

    memory = ConversationMemory("ppale-dedupe-full")
    news = MockAgent("News Agent", respond)
    supervisor = _supervisor(news=news, memory=memory)
    first = await supervisor.execute("Show me five news articles about AI")
    more = await supervisor.execute("five more")

    first_urls = {
        item["article_url"] for item in first.agent_results[0].structured_data["articles"]
    }
    more_articles = more.agent_results[0].structured_data["articles"]
    more_urls = {item["article_url"] for item in more_articles}
    metrics = more.agent_results[0].structured_data["deduplication"]

    assert more.status == "success"
    assert more_urls.isdisjoint(first_urls)
    assert len(more_articles) == 5
    assert metrics["requested_count"] == 5
    assert metrics["retrieved_candidate_count"] == 9
    assert metrics["previously_displayed_excluded_count"] == 3
    assert metrics["returned_article_count"] == 5
    assert more.evaluation.excluded_duplicate_count == 3
    assert isinstance(news.tasks[1], NewsTask)
    assert news.tasks[1].limit == 20
    assert len(memory.state.turns) == 2


@pytest.mark.asyncio
async def test_cached_candidate_batch_is_deduplicated_against_all_displays() -> None:
    candidates = [f"cached-{index}" for index in range(20)]

    def respond(task: AgentTask, _: int) -> AgentResult:
        assert isinstance(task, NewsTask)
        if task.limit == 5:
            return _news_result(task, candidates[:5])
        return _news_result(task, candidates)

    memory = ConversationMemory("ppale-cached-candidates")
    news = MockAgent("News Agent", respond)
    supervisor = _supervisor(news=news, memory=memory)
    first = await supervisor.execute("Show me five news articles about AI")
    continuation_one = await supervisor.execute("five more")
    continuation_two = await supervisor.execute("five more")

    initial_ids = {
        article["article_url"]
        for article in first.agent_results[0].structured_data["articles"]
    }
    one_ids = {
        article["article_url"]
        for article in continuation_one.agent_results[0].structured_data["articles"]
    }
    two_ids = {
        article["article_url"]
        for article in continuation_two.agent_results[0].structured_data["articles"]
    }
    assert len(one_ids) == 5
    assert len(two_ids) == 5
    assert one_ids.isdisjoint(initial_ids)
    assert two_ids.isdisjoint(initial_ids | one_ids)


@pytest.mark.asyncio
async def test_news_more_reports_partial_unseen_article_availability() -> None:
    batches = [["a", "b", "c", "d", "e"], ["a", "b", "f"]]
    news = MockAgent(
        "News Agent",
        lambda task, call: _news_result(task, batches[call - 1]),
    )
    supervisor = _supervisor(news=news, memory=ConversationMemory())

    await supervisor.execute("Show me five news articles about AI")
    more = await supervisor.execute("Give me five more")

    assert more.status == "partial_success"
    assert more.evaluation.requested_article_count == 5
    assert more.evaluation.retrieved_candidate_count == 3
    assert more.evaluation.excluded_duplicate_count == 2
    assert more.evaluation.returned_article_count == 1
    assert more.evaluation.article_count_satisfied is False
    assert "Only 1 unseen article(s)" in more.response
    assert [item["title"] for item in more.agent_results[0].structured_data["articles"]] == [
        "Article f"
    ]


@pytest.mark.asyncio
async def test_news_more_with_no_unseen_articles_returns_no_results() -> None:
    batch = ["a", "b", "c", "d", "e"]
    news = MockAgent(
        "News Agent",
        lambda task, _: _news_result(task, batch),
    )
    supervisor = _supervisor(news=news, memory=ConversationMemory())

    await supervisor.execute("Show me five news articles about AI")
    more = await supervisor.execute("five more")

    assert more.status == "no_results"
    assert more.evaluation.returned_article_count == 0
    assert more.evaluation.excluded_duplicate_count == 5
    assert more.agent_results[0].structured_data["articles"] == []
    assert "No unseen articles remain" in more.response


@pytest.mark.asyncio
async def test_explicit_fresh_search_does_not_apply_continuation_deduplication() -> None:
    batch = ["a", "b", "c", "d", "e"]
    news = MockAgent(
        "News Agent",
        lambda task, _: _news_result(task, batch),
    )
    supervisor = _supervisor(news=news, memory=ConversationMemory())

    await supervisor.execute("Show me five news articles about AI")
    fresh = await supervisor.execute("Search for more news about AI")

    assert fresh.status == "success"
    assert fresh.execution_plan.news_continuation is False
    assert isinstance(news.tasks[1], NewsTask)
    assert news.tasks[1].limit == 5
    assert fresh.evaluation.excluded_duplicate_count == 0
    assert len(fresh.agent_results[0].structured_data["articles"]) == 5


@pytest.mark.asyncio
async def test_news_context_change_uses_a_separate_identifier_history() -> None:
    batch = ["shared-article"]
    news = MockAgent(
        "News Agent",
        lambda task, _: _news_result(task, batch),
    )
    supervisor = _supervisor(news=news, memory=ConversationMemory())

    await supervisor.execute("Show me technology news")
    business = await supervisor.execute("What about business?")

    assert business.status == "partial_success"
    assert news.tasks[1].category == "business"
    assert business.evaluation.excluded_duplicate_count == 0
    assert len(business.agent_results[0].structured_data["articles"]) == 1


@pytest.mark.asyncio
async def test_incomplete_results_and_agent_failures_are_evaluated_explicitly() -> None:
    def partial_weather(task: AgentTask, _: int) -> AgentResult:
        assert isinstance(task, WeatherTask)
        return _weather_result(task, status="partial_success", source=False)

    weather = MockAgent("Weather Agent", partial_weather)
    result = await _supervisor(weather=weather).execute("Weather in Almaty")

    assert result.status == "partial_success"
    assert result.evaluation.missing_attribution_task_ids
    assert result.evaluation.article_count_satisfied is None

    failing = MockAgent(
        "Weather Agent",
        _default_weather,
        failure=RuntimeError("unexposed implementation detail"),
    )
    failed = await _supervisor(weather=failing).execute("Weather in Almaty")
    assert failed.status == "error"
    assert failed.evaluation.system_failure is True
    assert failed.evaluation.structured_errors[0].code == "agent_execution_error"
    assert "unexposed implementation detail" not in failed.response


@pytest.mark.asyncio
async def test_lifecycle_timeout_is_traced_as_execution_failure() -> None:
    weather = MockAgent("Weather Agent", _default_weather, delay=0.1)
    result = await _supervisor(weather=weather, timeout=0.01).execute(
        "Weather in Almaty"
    )

    assert result.status == "error"
    assert result.evaluation.system_failure is True
    act_task_events = [
        event
        for event in _trace_stage_events(result)
        if event.stage == "Act" and event.task_ids
    ]
    assert act_task_events[0].outcome == "error"
