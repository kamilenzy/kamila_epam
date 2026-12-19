"""Deterministic Supervisor tests with in-process mock agents."""

import asyncio
from collections.abc import Callable
from typing import Any

import pytest

from agents.base_agent import AgentResult, AgentTask, BaseAgent
from agents.news_agent import NewsTask
from agents.supervisor import Supervisor
from agents.weather_agent import WeatherTask
from core.memory import ConversationMemory

ALMATY_CANDIDATE = {
    "name": "Almaty",
    "latitude": 43.25,
    "longitude": 76.95,
    "country_code": "KZ",
    "country": "Kazakhstan",
    "admin1": "Almaty",
    "timezone": "Asia/Almaty",
}


class StubAgent(BaseAgent):
    """Configurable agent fake that records the exact planned tasks it receives."""

    def __init__(
        self,
        name: str,
        result_factory: Callable[[AgentTask], AgentResult] | None = None,
        *,
        delay: float = 0,
        failure: Exception | None = None,
        on_start: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(
            name=name,
            role="test specialist",
            description="test double",
            capabilities=("test",),
        )
        self.tasks: list[AgentTask] = []
        self.result_factory = result_factory
        self.delay = delay
        self.failure = failure
        self.on_start = on_start

    async def execute(self, task: AgentTask) -> AgentResult:
        self.tasks.append(task)
        if self.on_start:
            self.on_start()
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.failure:
            raise self.failure
        if self.result_factory:
            return self.result_factory(task)
        return _success(self.name, task)


def _success(name: str, task: AgentTask) -> AgentResult:
    """Produce a successful typed result with the task's real metadata."""
    data: dict[str, Any]
    tools: list[str]
    sources: list[str]
    if isinstance(task, WeatherTask):
        data = {
            "location": {
                "name": task.location_name or task.location or "Almaty",
                "latitude": task.latitude or 43.25,
                "longitude": task.longitude or 76.95,
                "country_code": task.country_code,
                "country": task.country,
                "admin1": task.admin1,
                "timezone": task.timezone or "Asia/Almaty",
            },
            "timezone": task.timezone or "Asia/Almaty",
            "task_type": task.task_type,
            "weather": {"current": {}},
            "selected_forecast": [{"forecast_date": "2026-01-01"}],
            "missing_values": [],
        }
        tools = ["get_weather"] if task.latitude is not None else [
            "geocode_location",
            "get_weather",
        ]
        sources = ["Open-Meteo"]
    else:
        assert isinstance(task, NewsTask)
        data = {
            "query": task.topic,
            "category": task.category,
            "provider": "Google News RSS",
            "articles": [
                {
                    "title": f"Mock article {index + 1}",
                    "publisher": "Mock Publisher",
                    "published_at": "2026-01-01T00:00:00+00:00",
                    "article_url": (
                        "https://news.google.com/rss/articles/"
                        f"{task.task_id}-{index}"
                    ),
                    "description": None,
                    "content_is_untrusted": True,
                }
                for index in range(task.limit)
            ],
        }
        tools = ["search_news"] if task.task_type == "topic_search" else [
            "get_latest_news"
        ]
        sources = ["Google News RSS"]
    return AgentResult(
        agent_name=name,
        task_id=task.task_id,
        execution_status="success",
        response=f"{name} mock response",
        structured_data=data,
        source_attribution=sources,
        tools_invoked=tools,
        execution_duration_seconds=0.01,
    )


@pytest.mark.asyncio
async def test_routes_weather_news_and_combined_tasks_with_typed_arguments() -> None:
    weather = StubAgent("Weather Agent")
    news = StubAgent("News Agent")
    supervisor = Supervisor(weather_agent=weather, news_agent=news)

    weather_result = await supervisor.execute("Weather in Almaty tomorrow")
    news_result = await supervisor.execute("Search news about artificial intelligence")
    combined = await supervisor.execute("Weather in Paris and three technology headlines")

    assert weather_result.status == "success"
    assert isinstance(weather.tasks[0], WeatherTask)
    assert weather.tasks[0].task_type == "tomorrow_weather"
    assert weather.tasks[0].location == "Almaty"
    assert news_result.status == "success"
    assert isinstance(news.tasks[0], NewsTask)
    assert news.tasks[0].task_type == "topic_search"
    assert news.tasks[0].topic == "artificial intelligence"
    assert combined.status == "success"
    assert [item.domain for item in combined.execution_plan.tasks] == [
        "weather",
        "news",
    ]
    assert isinstance(news.tasks[1], NewsTask)
    assert news.tasks[1].category == "technology"
    assert news.tasks[1].limit == 3


@pytest.mark.asyncio
async def test_parallel_strategy_runs_overlapping_tasks_and_keeps_plan_order() -> None:
    started: set[str] = set()
    both_started = asyncio.Event()

    class BarrierAgent(StubAgent):
        async def execute(self, task: AgentTask) -> AgentResult:
            self.tasks.append(task)
            started.add(self.name)
            if len(started) == 2:
                both_started.set()
            await asyncio.wait_for(both_started.wait(), timeout=0.5)
            if self.delay:
                await asyncio.sleep(self.delay)
            return _success(self.name, task)

    weather = BarrierAgent("Weather Agent", delay=0.02)
    news = BarrierAgent("News Agent")
    result = await Supervisor(
        weather_agent=weather, news_agent=news
    ).execute("Weather in Paris and latest headlines")

    assert started == {"Weather Agent", "News Agent"}
    assert [item.agent_name for item in result.agent_results] == [
        "Weather Agent",
        "News Agent",
    ]
    assert result.execution_plan.strategy == "parallel"


@pytest.mark.asyncio
async def test_sequential_strategy_executes_in_planned_order() -> None:
    order: list[str] = []

    class OrderedAgent(StubAgent):
        async def execute(self, task: AgentTask) -> AgentResult:
            order.append(self.name)
            return await super().execute(task)

    weather = OrderedAgent("Weather Agent")
    news = OrderedAgent("News Agent")
    result = await Supervisor(
        weather_agent=weather, news_agent=news
    ).execute("Weather in Paris and latest headlines", strategy="sequential")

    assert order == ["Weather Agent", "News Agent"]
    assert result.execution_plan.strategy == "sequential"


@pytest.mark.asyncio
async def test_greeting_help_unsupported_and_missing_context_make_no_agent_calls() -> None:
    weather = StubAgent("Weather Agent")
    news = StubAgent("News Agent")
    supervisor = Supervisor(weather_agent=weather, news_agent=news)

    greeting = await supervisor.execute("Hello!")
    help_result = await supervisor.execute("Help")
    unsupported = await supervisor.execute("Translate this into French")
    clarification = await supervisor.execute("And tomorrow?")
    missing_location = await supervisor.execute("What is the weather tomorrow?")

    assert greeting.status == "conversational"
    assert help_result.status == "conversational"
    assert unsupported.status == "conversational"
    assert clarification.status == "clarification_required"
    assert missing_location.status == "clarification_required"
    assert not weather.tasks
    assert not news.tasks
    assert all(not result.tools_invoked for result in (
        greeting, help_result, unsupported, clarification, missing_location
    ))


@pytest.mark.asyncio
async def test_failed_weather_does_not_cancel_successful_news_result() -> None:
    weather = StubAgent("Weather Agent", failure=RuntimeError("private detail"))
    news = StubAgent("News Agent")
    result = await Supervisor(
        weather_agent=weather, news_agent=news
    ).execute("Weather in Paris and latest headlines")

    assert result.status == "partial_success"
    assert [item.execution_status for item in result.agent_results] == [
        "error",
        "success",
    ]
    assert "private detail" not in result.response
    assert result.tools_invoked == ["get_latest_news"]


@pytest.mark.asyncio
async def test_task_timeout_isolated_from_peer_agent() -> None:
    weather = StubAgent("Weather Agent", delay=0.1)
    news = StubAgent("News Agent")
    result = await Supervisor(
        weather_agent=weather,
        news_agent=news,
        task_timeout_seconds=0.01,
    ).execute("Weather in Paris and latest headlines")

    assert result.status == "partial_success"
    assert [item.execution_status for item in result.agent_results] == [
        "error",
        "success",
    ]
    assert result.agent_results[0].error_details.code == "timeout"


@pytest.mark.asyncio
async def test_overall_request_deadline_bounds_sequential_task_execution() -> None:
    weather = StubAgent("Weather Agent", delay=0.1)
    news = StubAgent("News Agent", delay=0.1)
    result = await Supervisor(
        weather_agent=weather,
        news_agent=news,
        task_timeout_seconds=1,
        request_timeout_seconds=0.01,
    ).execute(
        "Weather in Paris and latest headlines",
        strategy="sequential",
    )

    assert result.status == "error"
    assert all(item.error_details.code == "timeout" for item in result.agent_results)


@pytest.mark.asyncio
async def test_no_results_and_task_identifier_mismatch_are_reported() -> None:
    def no_results(name: str) -> Callable[[AgentTask], AgentResult]:
        def result(task: AgentTask) -> AgentResult:
            return AgentResult(
                agent_name=name,
                task_id=task.task_id,
                execution_status="no_results",
                response="No matching data.",
                execution_duration_seconds=0.01,
            )

        return result

    empty = await Supervisor(
        weather_agent=StubAgent("Weather Agent", no_results("Weather Agent")),
        news_agent=StubAgent("News Agent", no_results("News Agent")),
    ).execute("Weather in Paris and latest headlines")
    assert empty.status == "no_results"

    def mismatched(task: AgentTask) -> AgentResult:
        result = _success("Weather Agent", task)
        return result.model_copy(update={"task_id": "unrelated-task"})

    mismatch = await Supervisor(
        weather_agent=StubAgent("Weather Agent", mismatched),
        news_agent=StubAgent("News Agent"),
    ).execute("Weather in Paris")
    assert mismatch.status == "error"
    assert mismatch.agent_results[0].error_details.code == "task_id_mismatch"
    assert mismatch.agent_results[0].task_id == mismatch.execution_plan.tasks[0].task.task_id


@pytest.mark.asyncio
async def test_ambiguous_weather_preserves_news_and_resumes_only_weather() -> None:
    def weather_response(task: AgentTask) -> AgentResult:
        if isinstance(task, WeatherTask) and task.latitude is None:
            return AgentResult(
                agent_name="Weather Agent",
                task_id=task.task_id,
                execution_status="clarification_required",
                response="Choose a location.",
                structured_data={
                    "query": "Almaty",
                    "candidates": [ALMATY_CANDIDATE],
                },
                source_attribution=["Open-Meteo Geocoding API"],
                tools_invoked=["geocode_location"],
                execution_duration_seconds=0.01,
            )
        return _success("Weather Agent", task)

    memory = ConversationMemory("combined-clarification")
    weather = StubAgent("Weather Agent", weather_response)
    news = StubAgent("News Agent")
    supervisor = Supervisor(
        weather_agent=weather, news_agent=news, memory=memory
    )

    first = await supervisor.execute(
        "Weather in Almaty tomorrow and AI news"
    )
    second = await supervisor.execute("1")

    assert first.status == "partial_success"
    assert len(first.clarification.candidates) == 1
    assert first.agent_results[1].execution_status == "success"
    assert len(news.tasks) == 1
    assert second.status == "success"
    assert len(weather.tasks) == 2
    selected_task = weather.tasks[1]
    assert isinstance(selected_task, WeatherTask)
    assert selected_task.task_type == "tomorrow_weather"
    assert selected_task.latitude == ALMATY_CANDIDATE["latitude"]
    assert selected_task.country_code == ALMATY_CANDIDATE["country_code"]
    assert selected_task.country == ALMATY_CANDIDATE["country"]
    assert selected_task.admin1 == ALMATY_CANDIDATE["admin1"]
    assert selected_task.timezone == ALMATY_CANDIDATE["timezone"]
    assert len(memory.state.turns) == 2
    assert len(memory.state.turns[0].agent_results) == 2
    assert len(memory.state.turns[1].agent_results) == 1


@pytest.mark.asyncio
async def test_call_specific_memory_keeps_sessions_isolated() -> None:
    supervisor = Supervisor(
        weather_agent=StubAgent("Weather Agent"),
        news_agent=StubAgent("News Agent"),
    )
    first_memory = ConversationMemory("first")
    second_memory = ConversationMemory("second")

    await supervisor.execute("Weather in Paris", memory=first_memory)
    result = await supervisor.execute("And tomorrow?", memory=second_memory)

    assert first_memory.state.weather_context is not None
    assert second_memory.state.weather_context is None
    assert result.status == "clarification_required"
