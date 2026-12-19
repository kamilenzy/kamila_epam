"""Deterministic Streamlit interface tests using mocked Supervisor results."""

import asyncio
from pathlib import Path

from streamlit.testing.v1 import AppTest

from agents.base_agent import AgentResult, AgentTask, BaseAgent
from agents.news_agent import NewsTask
from agents.supervisor import Supervisor
from agents.weather_agent import WeatherTask
from core.intent_parser import IntentParser
from core.memory import NewsRequestContext
from ui.render import safe_http_url, weather_icon
from ui.session import build_refresh_query

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


class FixtureAgent(BaseAgent):
    """Return small deterministic structured results without external services."""

    def __init__(self, name: str, *, fail: bool = False) -> None:
        super().__init__(
            name=name,
            role="fixture",
            description="deterministic UI fixture",
            capabilities=("weather", "news"),
        )
        self.fail = fail

    async def execute(self, task: AgentTask) -> AgentResult:
        if self.fail:
            return AgentResult(
                agent_name=self.name,
                task_id=task.task_id,
                execution_status="error",
                response="Mock failure.",
                error_details={"code": "timeout", "message": "timeout"},
                execution_duration_seconds=0.01,
            )
        if isinstance(task, WeatherTask):
            return AgentResult(
                agent_name=self.name,
                task_id=task.task_id,
                execution_status="success",
                response="Mock weather result.",
                structured_data={
                    "task_type": task.task_type,
                    "location": {
                        "name": task.location or "Paris",
                        "latitude": 48.85,
                        "longitude": 2.35,
                        "country_code": "FR",
                        "country": "France",
                        "admin1": "Ile-de-France",
                        "timezone": "Europe/Paris",
                    },
                    "timezone": "Europe/Paris",
                    "weather": {
                        "timezone": "Europe/Paris",
                        "retrieved_at": "2026-12-19T10:00:00+00:00",
                        "source_attribution": "Open-Meteo",
                        "units": {
                            "temperature": "°C",
                            "apparent_temperature": "°C",
                            "humidity": "%",
                            "wind_speed": "km/h",
                            "precipitation": "mm",
                            "precipitation_probability": "%",
                        },
                        "current": {
                            "observed_at": "2026-12-19T10:00:00+01:00",
                            "temperature": 8.5,
                            "apparent_temperature": 7.0,
                            "relative_humidity": 70,
                            "weather_code": 3,
                            "condition": "Overcast",
                            "wind_speed": 5.0,
                            "precipitation": 0.0,
                        },
                        "tomorrow_forecast": None,
                        "daily_forecast": [],
                    },
                    "selected_forecast": [],
                    "recommendations": [],
                    "missing_values": [],
                },
                source_attribution=["Open-Meteo"],
                execution_duration_seconds=0.01,
            )

        assert isinstance(task, NewsTask)
        return AgentResult(
            agent_name=self.name,
            task_id=task.task_id,
            execution_status="success",
            response="Mock news metadata.",
            structured_data={
                "provider": "Google News RSS",
                "retrieved_at": "2026-12-19T10:00:00+00:00",
                "query": task.topic,
                "category": task.category,
                "articles": [
                    {
                        "title": (
                            "<script>not executable</script> Mock headline "
                            f"{index + 1}"
                        ),
                        "publisher": "Fixture Publisher",
                        "published_at": "2026-12-19T10:00:00+00:00",
                        "article_url": (
                            f"https://news.google.com/rss/articles/mock-{index}"
                        ),
                        "description": None,
                        "description_generated": False,
                        "provider_attribution": "Google News RSS",
                        "content_is_untrusted": True,
                    }
                    for index in range(task.limit)
                ],
                "content_is_untrusted": True,
            },
            source_attribution=["Google News RSS"],
            execution_duration_seconds=0.01,
        )


def _result(*, weather_fails: bool = False):
    supervisor = Supervisor(
        weather_agent=FixtureAgent("Weather Agent", fail=weather_fails),
        news_agent=FixtureAgent("News Agent"),
    )
    return asyncio.run(
        supervisor.execute(
            "Weather in Paris and five AI news articles"
        )
    )


def test_streamlit_application_starts_with_title_and_real_example_prompts() -> None:
    app = AppTest.from_file(str(APP_PATH)).run()

    assert not app.exception
    assert any(item.value == "Multi-Agent Weather & News Assistant" for item in app.header)
    labels = {item.label for item in app.button}
    assert {"Almaty weather", "AI articles", "Paris + AI news"} <= labels
    headings = {item.value for item in app.markdown}
    assert {"**🌤 Weather**", "**📰 News**", "**🔀 Combined request**"} <= headings


def test_example_button_executes_once_and_history_survives_reruns(monkeypatch) -> None:
    import ui.session

    calls = []
    result = _result()

    def fake_execute(supervisor, query, strategy):
        calls.append((query, strategy))
        return result

    monkeypatch.setattr(ui.session, "execute_supervisor_request", fake_execute)
    app = AppTest.from_file(str(APP_PATH)).run()
    app.button(key="example_prompt_0").click().run()

    assert calls == [("What is the weather in Almaty, Kazakhstan?", "parallel")]
    assert app.session_state["session_stats"]["submitted_requests"] == 1
    assert len(app.session_state["messages"]) == 2
    app.run()
    assert len(calls) == 1
    assert len(app.session_state["messages"]) == 2


def test_chat_submission_uses_supervisor_and_adds_one_conversation_turn(
    monkeypatch,
) -> None:
    import ui.session

    calls = []
    result = _result()

    def fake_execute(supervisor, query, strategy):
        calls.append(query)
        return result

    monkeypatch.setattr(ui.session, "execute_supervisor_request", fake_execute)
    app = AppTest.from_file(str(APP_PATH)).run()
    app.chat_input[0].set_value("Weather in Paris and five AI news articles").run()

    assert calls == ["Weather in Paris and five AI news articles"]
    assert app.session_state["session_stats"]["submitted_requests"] == 1
    assert app.session_state["messages"][0]["role"] == "user"


def test_show_more_button_submits_a_real_continuation_query(monkeypatch) -> None:
    import ui.session

    calls = []
    result = _result()
    monkeypatch.setattr(
        ui.session,
        "execute_supervisor_request",
        lambda supervisor, query, strategy: (calls.append(query) or result),
    )
    app = AppTest.from_file(str(APP_PATH)).run()
    app.button(key="example_prompt_2").click().run()
    next(item for item in app.button if item.label == "Show five more").click().run()

    assert calls == [
        "Show me five AI news articles.",
        "five more",
    ]


def test_cache_trace_and_retry_statistics_use_observed_events(monkeypatch) -> None:
    import ui.session

    result = _result()
    result.execution_trace.add_event(
        stage="Act",
        event_type="cache",
        mcp_tool_name="search_news",
        duration_seconds=0,
        outcome="hit",
        cache_status="hit",
        cache_age_seconds=2.5,
        message="Returned a validated provider result from the in-memory cache.",
    )
    result.execution_trace.add_event(
        stage="Act",
        event_type="tool",
        mcp_tool_name="get_weather",
        duration_seconds=0.1,
        outcome="success",
        attempt_number=1,
        message="MCP tool returned a structured provider result.",
    )
    result.execution_trace.add_event(
        stage="Act",
        event_type="recovery",
        mcp_tool_name="search_news",
        duration_seconds=0,
        outcome="retrying",
        attempt_number=2,
        message="Retrying only the failed MCP tool operation.",
    )
    monkeypatch.setattr(
        ui.session,
        "execute_supervisor_request",
        lambda supervisor, query, strategy: result,
    )
    app = AppTest.from_file(str(APP_PATH)).run()
    app.toggle[0].set_value(True).run()
    app.button(key="example_prompt_2").click().run()

    stats = app.session_state["session_stats"]
    assert stats["mcp_tool_invocations"] == 1
    assert stats["cache_hits"] == 1
    assert stats["cache_misses"] == 0
    assert stats["retry_attempts"] == 1
    assert any(item.label == "Technical details" for item in app.expander)


def test_weather_news_partial_and_untrusted_content_are_rendered_safely(monkeypatch) -> None:
    import ui.session

    calls = []
    result = _result(weather_fails=True)

    def fake_execute(supervisor, query, strategy):
        calls.append(query)
        return result

    monkeypatch.setattr(ui.session, "execute_supervisor_request", fake_execute)
    app = AppTest.from_file(str(APP_PATH)).run()
    app.button(key="example_prompt_4").click().run()

    assert not app.exception
    assert calls == [
        "What is the weather in Paris and what are the latest AI news articles?"
    ]
    assert app.session_state["session_stats"]["partial_successes"] == 1
    assert app.session_state["messages"][-1]["result"].status == "partial_success"
    rendered_text = "\n".join(item.value for item in app.text)
    assert "<script>not executable</script> Mock headline 1" in rendered_text
    assert any(item.label == "Open article" for item in app.link_button)


def test_refresh_action_preserves_news_context_and_bypasses_cache() -> None:
    context = NewsRequestContext(
        topic="AI",
        limit=3,
        language="fr",
        country="CA",
    )
    query = build_refresh_query(context)
    parsed = IntentParser().parse(query)

    assert query == "Refresh 3 language fr country CA news about AI, 3 articles"
    assert parsed.intent == "news"
    assert parsed.news_topic == "AI"
    assert parsed.article_limit == 3
    assert parsed.language == "fr"
    assert parsed.news_country == "CA"
    assert parsed.refresh_requested


def test_successful_weather_result_renders_structured_metrics(monkeypatch) -> None:
    import ui.session

    result = _result()
    monkeypatch.setattr(
        ui.session,
        "execute_supervisor_request",
        lambda supervisor, query, strategy: result,
    )
    app = AppTest.from_file(str(APP_PATH)).run()
    app.button(key="example_prompt_4").click().run()

    assert not app.exception
    labels = {item.label for item in app.metric}
    assert "Temperature" in labels
    assert "Feels like" in labels
    assert any("Confirmed location:" in item.value for item in app.markdown)


def test_location_candidate_button_submits_numbered_supervisor_clarification(
    monkeypatch,
) -> None:
    import ui.session

    calls = []

    def fake_execute(supervisor, query, strategy):
        calls.append(query)
        return _result()

    monkeypatch.setattr(ui.session, "execute_supervisor_request", fake_execute)
    app = AppTest.from_file(str(APP_PATH)).run()
    memory = app.session_state["supervisor"].memory
    parsed = IntentParser().parse("Weather in Almaty tomorrow")
    pending = AgentResult(
        agent_name="Weather Agent",
        task_id="pending-weather",
        execution_status="clarification_required",
        response="Choose a location.",
        structured_data={
            "query": "Almaty",
            "candidates": [
                {
                    "name": "Almaty",
                    "latitude": 43.25,
                    "longitude": 76.95,
                    "country_code": "KZ",
                    "country": "Kazakhstan",
                    "admin1": "Almaty",
                    "timezone": "Asia/Almaty",
                },
                {
                    "name": "Almaty",
                    "latitude": 49.57,
                    "longitude": 72.67,
                    "country_code": "KZ",
                    "country": "Kazakhstan",
                    "admin1": "Karaganda",
                    "timezone": "Asia/Almaty",
                },
            ],
        },
        source_attribution=["Open-Meteo Geocoding API"],
        execution_duration_seconds=0.01,
    )
    memory.update_from_result(parsed, pending)
    app.run()
    app.button(key="confirm_location_selection").click().run()

    assert calls == ["1"]
    assert app.session_state["session_stats"]["submitted_requests"] == 1


def test_reset_clears_conversation_statistics_but_not_data_cache(monkeypatch) -> None:
    import ui.session

    result = _result()
    monkeypatch.setattr(
        ui.session,
        "execute_supervisor_request",
        lambda supervisor, query, strategy: result,
    )
    app = AppTest.from_file(str(APP_PATH)).run()
    cache = app.session_state["supervisor"].tool_cache
    app.button(key="example_prompt_0").click().run()
    next(
        item for item in app.button if item.label == "Reset conversation"
    ).click().run()

    assert app.session_state["messages"] == []
    assert app.session_state["session_stats"]["submitted_requests"] == 0
    assert app.session_state["supervisor"].tool_cache is cache


def test_http_link_validation_rejects_unsafe_or_malformed_urls() -> None:
    assert safe_http_url("https://news.google.com/article") == (
        "https://news.google.com/article"
    )
    assert safe_http_url("http://example.org/article") == (
        "http://example.org/article"
    )
    assert safe_http_url("javascript:alert(1)") is None
    assert safe_http_url("https://user:pass@example.org") is None
    assert safe_http_url("https://example.org:invalid") is None


def test_weather_icon_uses_actual_known_code_and_neutral_fallback() -> None:
    assert weather_icon(0) == "☀️"
    assert weather_icon(95) == "⛈️"
    assert weather_icon(None) == "🌡️"
