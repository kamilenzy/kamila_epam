"""Tests for deterministic intent-to-agent-task planning."""

from agents.base_agent import AgentResult
from agents.news_agent import NewsTask
from agents.weather_agent import WeatherTask
from core.intent_parser import IntentParser
from core.memory import ConversationMemory
from core.planner import Planner


def test_combined_intent_creates_ordered_parallel_weather_and_news_tasks() -> None:
    parsed = IntentParser().parse(
        "Weather in Almaty and three technology headlines"
    )

    plan = Planner().plan(parsed, conversation_id="combined")

    assert plan.strategy == "parallel"
    assert [planned.domain for planned in plan.tasks] == ["weather", "news"]
    weather = plan.tasks[0].task
    news = plan.tasks[1].task
    assert isinstance(weather, WeatherTask)
    assert weather.location == "Almaty"
    assert isinstance(news, NewsTask)
    assert news.task_type == "category_news"
    assert news.category == "technology"
    assert news.limit == 3


def test_sequential_strategy_is_selectable_for_combined_tasks() -> None:
    parsed = IntentParser().parse("Weather in Paris and latest news")

    plan = Planner().plan(
        parsed, conversation_id="sequential", strategy="sequential"
    )

    assert plan.strategy == "sequential"
    assert len(plan.tasks) == 2


def test_news_continuation_requests_twenty_candidates_for_five_articles() -> None:
    memory = ConversationMemory("news-more")
    parser = IntentParser()
    initial = parser.parse("Show me five news articles about AI")
    memory.update_from_result(
        initial,
        AgentResult(
            agent_name="News Agent",
            task_id="initial-news",
            execution_status="success",
            response="mock",
            structured_data={"query": "AI", "articles": []},
            execution_duration_seconds=0.01,
        ),
    )
    followup = parser.parse("five more", memory)

    plan = Planner().plan(followup, conversation_id=memory.conversation_id)

    assert plan.news_continuation
    assert plan.requested_article_count == 5
    assert isinstance(plan.tasks[0].task, NewsTask)
    assert plan.tasks[0].task.limit == 20


def test_explicit_refresh_flag_is_forwarded_to_agent_tasks() -> None:
    planner = Planner()
    parsed_news = IntentParser().parse("Refresh latest news about AI")
    parsed_weather = IntentParser().parse("Refresh weather in Paris")

    news_plan = planner.plan(parsed_news, conversation_id="refresh")
    weather_plan = planner.plan(parsed_weather, conversation_id="refresh")

    assert news_plan.tasks[0].task.refresh is True
    assert weather_plan.tasks[0].task.refresh is True


def test_combined_request_can_run_news_when_weather_location_is_missing() -> None:
    parsed = IntentParser().parse("Weather tomorrow and latest headlines")

    plan = Planner().plan(parsed, conversation_id="missing-location")

    assert plan.intent == "both"
    assert plan.clarification_required
    assert plan.missing_required_parameters == ["location"]
    assert len(plan.tasks) == 1
    assert plan.tasks[0].domain == "news"
    assert isinstance(plan.tasks[0].task, NewsTask)


def test_greeting_help_unsupported_and_clarification_do_not_create_tasks() -> None:
    parser = IntentParser()
    planner = Planner()

    for query in (
        "hello",
        "help",
        "Translate this sentence",
        "And tomorrow?",
    ):
        plan = planner.plan(
            parser.parse(query), conversation_id=f"no-work-{query}"
        )
        assert plan.tasks == []
        assert plan.strategy == "no_execution"
        assert plan.user_response


def test_selected_location_task_retains_full_confirmed_metadata() -> None:
    parser = IntentParser()
    memory = ConversationMemory("selected-location")
    original = parser.parse("Weather in Almaty tomorrow")
    candidate = {
        "name": "Almaty",
        "latitude": 43.25,
        "longitude": 76.95,
        "country_code": "KZ",
        "country": "Kazakhstan",
        "admin1": "Almaty",
        "timezone": "Asia/Almaty",
    }
    memory.update_from_result(
        original,
        AgentResult(
            agent_name="Weather Agent",
            task_id="ambiguous",
            execution_status="clarification_required",
            response="Choose a location.",
            structured_data={"query": "Almaty", "candidates": [candidate]},
            execution_duration_seconds=0.01,
        ),
    )
    selected = parser.parse("1", memory)

    plan = Planner().plan(selected, conversation_id=memory.conversation_id)

    task = plan.tasks[0].task
    assert isinstance(task, WeatherTask)
    assert task.latitude == 43.25
    assert task.longitude == 76.95
    assert task.country_code == "KZ"
    assert task.country == "Kazakhstan"
    assert task.admin1 == "Almaty"
    assert task.timezone == "Asia/Almaty"
