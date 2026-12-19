"""Tests for bounded, isolated, session-scoped ConversationMemory."""

from agents.base_agent import AgentResult
from core.intent_parser import IntentParser
from core.memory import (
    ConversationMemory,
    ConfirmedWeatherLocation,
    LocationCandidate,
    NewsRequestContext,
)


def _weather_result(
    status: str = "success",
    *,
    location: dict | None = None,
    candidates: list[dict] | None = None,
) -> AgentResult:
    """Create a mock Weather Agent result with selected structured metadata."""
    return AgentResult(
        agent_name="Weather Agent",
        task_id="weather-task",
        execution_status=status,
        response="mock result",
        structured_data={
            "location": location or {},
            "candidates": candidates or [],
            "query": "Almaty",
            "timezone": "Asia/Almaty",
        },
        tools_invoked=["geocode_location"],
        execution_duration_seconds=0.1,
    )


def test_successful_weather_result_preserves_complete_location() -> None:
    """Country code, country, admin region, and timezone survive memory updates."""
    memory = ConversationMemory()
    intent = IntentParser().parse("Weather in Almaty, Kazakhstan")

    memory.update_from_result(
        intent,
        _weather_result(
            location={
                "name": "Almaty",
                "latitude": 43.25,
                "longitude": 76.95,
                "country_code": "KZ",
                "country": "Kazakhstan",
                "admin1": "Almaty",
                "timezone": "Asia/Almaty",
            }
        ),
    )

    context = memory.state.weather_context
    assert context == ConfirmedWeatherLocation(
        location_name="Almaty",
        latitude=43.25,
        longitude=76.95,
        country_code="KZ",
        country="Kazakhstan",
        admin1="Almaty",
        timezone="Asia/Almaty",
        task_type="current_weather",
        forecast_days=None,
    )


def test_failed_unknown_and_malformed_results_do_not_overwrite_context() -> None:
    """Only valid success or partial success can replace confirmed weather."""
    memory = ConversationMemory()
    memory._state.weather_context = ConfirmedWeatherLocation(
        location_name="Paris",
        latitude=48.85,
        longitude=2.35,
        country_code="FR",
        country="France",
        timezone="Europe/Paris",
    )
    intent = IntentParser().parse("Weather in London")

    for status in ("error", "no_results", "clarification_required"):
        memory.update_from_result(intent, _weather_result(status))
        assert memory.state.weather_context.location_name == "Paris"
        assert memory.state.weather_context.country_code == "FR"


def test_missing_metadata_on_success_does_not_erase_same_location_context() -> None:
    """A later valid result lacking optional fields preserves prior confirmation."""
    memory = ConversationMemory()
    memory._state.weather_context = ConfirmedWeatherLocation(
        location_name="Almaty",
        latitude=43.25,
        longitude=76.95,
        country_code="KZ",
        country="Kazakhstan",
        admin1="Almaty",
        timezone="Asia/Almaty",
    )
    intent = IntentParser().parse("Weather in Almaty")

    memory.update_from_result(
        intent,
        _weather_result(
            location={
                "name": "Almaty",
                "latitude": 43.25,
                "longitude": 76.95,
                "country_code": None,
                "country": None,
                "admin1": None,
                "timezone": None,
            }
        ),
    )

    context = memory.state.weather_context
    assert context.country_code == "KZ"
    assert context.country == "Kazakhstan"
    assert context.admin1 == "Almaty"
    assert context.timezone == "Asia/Almaty"


def test_pending_clarification_stores_request_and_candidates() -> None:
    """Ambiguity is retained without replacing the prior confirmed location."""
    memory = ConversationMemory()
    memory._state.weather_context = ConfirmedWeatherLocation(
        location_name="Paris",
        latitude=48.85,
        longitude=2.35,
        country_code="FR",
        country="France",
        timezone="Europe/Paris",
    )
    intent = IntentParser().parse("Weather in Almaty, Kazakhstan")
    candidates = [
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
    ]

    memory.update_from_result(
        intent,
        _weather_result("clarification_required", candidates=candidates),
    )

    pending = memory.state.pending_location_clarification
    assert pending.requested_location == "Almaty"
    assert pending.country_code == "KZ"
    assert pending.weather_task_type == "current_weather"
    assert len(pending.candidates) == 2
    assert memory.state.weather_context.location_name == "Paris"


def test_candidate_index_selection_confirms_full_location_and_resumes_request() -> None:
    """A unique 1-based selection confirms candidate details and original period."""
    memory = ConversationMemory()
    parser = IntentParser()
    original = parser.parse("Weather in Almaty tomorrow")
    candidates = [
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
    ]
    memory.update_from_result(
        original,
        _weather_result("clarification_required", candidates=candidates),
    )

    selected = parser.parse("1", memory)

    assert selected.intent == "weather"
    assert selected.weather_task_type == "tomorrow_weather"
    assert selected.latitude == 43.25
    assert selected.country_code == "KZ"
    assert selected.country == "Kazakhstan"
    assert selected.admin1 == "Almaty"
    assert selected.timezone == "Asia/Almaty"
    assert memory.state.pending_location_clarification is None
    assert memory.state.weather_context.country_code == "KZ"


def test_clear_displayed_article_history_preserves_other_conversation_context() -> None:
    memory = ConversationMemory()
    memory.record_displayed_articles(
        topic="AI",
        category=None,
        language="en",
        country="US",
        identifiers=["https://news.google.com/rss/articles/example"],
    )
    memory._state.news_context = NewsRequestContext(topic="AI", limit=5)

    memory.clear_displayed_article_history()

    assert memory.state.displayed_news_articles == []
    assert memory.state.news_context.topic == "AI"


def test_text_candidate_selection_requires_unique_match() -> None:
    """Location, administrative region, and country clues resolve only uniquely."""
    memory = ConversationMemory()
    parser = IntentParser()
    original = parser.parse("Weather in Almaty")
    candidates = [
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
    ]
    memory.update_from_result(
        original,
        _weather_result("clarification_required", candidates=candidates),
    )

    ambiguous = parser.parse("The one in Kazakhstan", memory)
    assert ambiguous.intent == "clarification"
    assert ambiguous.clarification_required
    assert memory.state.pending_location_clarification is not None
    chosen = parser.parse("The one in Karaganda", memory)
    assert chosen.intent == "weather"
    assert chosen.admin1 == "Karaganda"
    assert memory.state.weather_context.latitude == 49.57


def test_candidate_name_with_city_suffix_can_uniquely_select_exact_name() -> None:
    """An exact candidate name wins over a longer name sharing its token."""
    memory = ConversationMemory()
    parser = IntentParser()
    original = parser.parse("Weather in Almaty")
    memory.update_from_result(
        original,
        _weather_result(
            "clarification_required",
            candidates=[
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
                    "name": "Almaty Shyngy",
                    "latitude": 43.05,
                    "longitude": 76.93,
                    "country_code": "KZ",
                    "country": "Kazakhstan",
                    "admin1": None,
                    "timezone": "Asia/Almaty",
                },
            ],
        ),
    )

    selected = parser.parse("Almaty city", memory)

    assert selected.intent == "weather"
    assert selected.location == "Almaty"
    assert selected.latitude == 43.25


def test_invalid_candidate_index_is_rejected_without_clearing_pending() -> None:
    """Out-of-range selection requests clarification and preserves candidates."""
    memory = ConversationMemory()
    parser = IntentParser()
    original = parser.parse("Weather in Almaty")
    memory.update_from_result(
        original,
        _weather_result(
            "clarification_required",
            candidates=[
                {
                    "name": "Almaty",
                    "latitude": 43.25,
                    "longitude": 76.95,
                    "country_code": "KZ",
                    "country": "Kazakhstan",
                    "timezone": "Asia/Almaty",
                }
            ],
        ),
    )

    parsed = parser.parse("2", memory)

    assert parsed.intent == "clarification"
    assert parsed.clarification_required
    assert memory.state.pending_location_clarification is not None


def test_unrelated_explicit_request_is_not_candidate_selection() -> None:
    """A new weather request cancels stale selection instead of matching a candidate."""
    memory = ConversationMemory()
    parser = IntentParser()
    original = parser.parse("Weather in Almaty")
    memory.update_from_result(
        original,
        _weather_result(
            "clarification_required",
            candidates=[
                {
                    "name": "Almaty",
                    "latitude": 43.25,
                    "longitude": 76.95,
                    "country_code": "KZ",
                    "country": "Kazakhstan",
                    "timezone": "Asia/Almaty",
                }
            ],
        ),
    )

    new_request = parser.parse("Weather in London", memory)

    assert new_request.intent == "weather"
    assert new_request.location == "London"
    assert memory.state.pending_location_clarification is None


def test_independent_weather_and_news_contexts_and_failed_news_result() -> None:
    """Updating one domain leaves the other intact and failures do not replace it."""
    memory = ConversationMemory()
    memory._state.weather_context = ConfirmedWeatherLocation(
        location_name="Paris",
        latitude=48.85,
        longitude=2.35,
        country_code="FR",
        timezone="Europe/Paris",
    )
    memory._state.news_context = NewsRequestContext(
        topic="AI", limit=3, language="en", country="US"
    )
    parsed = IntentParser().parse("Show me business news")
    memory.update_from_result(
        parsed,
        AgentResult(
            agent_name="News Agent",
            task_id="news-fail",
            execution_status="error",
            response="unavailable",
            error_details={"code": "timeout", "message": "timeout"},
            execution_duration_seconds=0.1,
        ),
    )

    assert memory.state.weather_context.location_name == "Paris"
    assert memory.state.news_context.topic == "AI"


def test_news_context_updates_only_after_success() -> None:
    """A successful news response stores topic/category/request parameters."""
    memory = ConversationMemory()
    parsed = IntentParser().parse("Show me technology news")
    result = AgentResult(
        agent_name="News Agent",
        task_id="news-success",
        execution_status="success",
        response="mock",
        structured_data={"query": None, "category": "technology"},
        execution_duration_seconds=0.1,
    )

    memory.update_from_result(parsed, result)

    assert memory.state.news_context.category == "technology"
    assert memory.state.news_context.limit == 5


def test_one_turn_retains_metadata_for_multiple_agent_results() -> None:
    """A combined request is one turn with both independently executed results."""
    memory = ConversationMemory()
    parsed = IntentParser().parse("Weather in Almaty and AI news")
    memory.record_turn(parsed.original_query, parsed)
    weather = _weather_result(
        location={
            "name": "Almaty",
            "latitude": 43.25,
            "longitude": 76.95,
            "country_code": "KZ",
            "country": "Kazakhstan",
            "admin1": "Almaty",
            "timezone": "Asia/Almaty",
        }
    )
    news = AgentResult(
        agent_name="News Agent",
        task_id="news-task",
        execution_status="success",
        response="mock",
        structured_data={"query": "AI"},
        source_attribution=["Google News RSS"],
        tools_invoked=["search_news"],
        execution_duration_seconds=0.2,
    )

    memory.update_from_result(parsed, weather)
    memory.update_from_result(parsed, news)

    turn = memory.state.turns[0]
    assert turn.user_query == parsed.original_query
    assert {item.task_id for item in turn.agent_results} == {
        "weather-task",
        "news-task",
    }
    assert memory.state.weather_context.country_code == "KZ"
    assert memory.state.news_context.topic == "AI"


def test_displayed_news_identifiers_are_scoped_and_urls_normalized_conservatively() -> None:
    """URL fragments are ignored while redirect query parameters remain intact."""
    memory = ConversationMemory()
    url = "https://news.google.com/rss/articles/xYz?oc=5&hl=en#section"

    added = memory.record_displayed_articles(
        topic="AI",
        category=None,
        language="EN",
        country="us",
        identifiers=[url],
    )

    assert added == 1
    assert memory.displayed_article_identifiers(
        topic="ai",
        category=None,
        language="en",
        country="US",
    ) == {"https://news.google.com/rss/articles/xYz?oc=5&hl=en"}
    assert not memory.displayed_article_identifiers(
        topic="business",
        category=None,
        language="en",
        country="US",
    )
    assert not ConversationMemory().displayed_article_identifiers(
        topic="AI",
        category=None,
        language="en",
        country="US",
    )


def test_news_article_history_is_bounded_and_resettable() -> None:
    """Context count and article IDs are capped, then cleared by session reset."""
    memory = ConversationMemory(
        max_news_contexts=2,
        max_article_identifiers_per_context=2,
    )
    common = {"category": None, "language": "en", "country": "US"}
    memory.record_displayed_articles(
        topic="AI", identifiers=["https://news.google.com/a", "https://news.google.com/b"],
        **common,
    )
    memory.record_displayed_articles(
        topic="AI", identifiers=["https://news.google.com/c"], **common
    )
    assert memory.displayed_article_identifiers(
        topic="AI", **common
    ) == {"https://news.google.com/b", "https://news.google.com/c"}
    memory.record_displayed_articles(
        topic="business", identifiers=["https://news.google.com/d"], **common
    )
    memory.record_displayed_articles(
        topic="science", identifiers=["https://news.google.com/e"], **common
    )

    assert len(memory.state.displayed_news_articles) == 2
    session_id = memory.conversation_id
    memory.reset()

    assert memory.conversation_id == session_id
    assert memory.state.displayed_news_articles == []


def test_conversation_reset_and_bounded_history() -> None:
    """Reset clears all state; a configured turn cap retains only recent turns."""
    memory = ConversationMemory(max_turns=2)
    parser = IntentParser()
    for query in ("hello", "help", "weather"):
        memory.record_turn(query, parser.parse(query))

    assert len(memory.state.turns) == 2
    assert [turn.user_query for turn in memory.state.turns] == ["help", "weather"]
    memory.reset()

    assert memory.state.turns == []
    assert memory.state.weather_context is None
    assert memory.state.news_context is None
    assert memory.state.pending_location_clarification is None


def test_conversations_are_isolated_and_snapshots_are_copies() -> None:
    """Distinct memory instances never share state or mutable snapshots."""
    first = ConversationMemory()
    second = ConversationMemory()
    first.record_turn("hello", IntentParser().parse("hello"))
    snapshot = first.state
    snapshot.turns.clear()

    assert first.conversation_id != second.conversation_id
    assert len(first.state.turns) == 1
    assert second.state.turns == []
