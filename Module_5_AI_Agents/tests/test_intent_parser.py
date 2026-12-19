"""Parameterized tests for the deterministic English IntentParser."""

import pytest

from core.intent_parser import IntentParser
from core.memory import ConversationMemory


@pytest.mark.parametrize(
    ("query", "intent", "task_type", "location"),
    [
        ("WEATHER in Paris!", "weather", "current_weather", "Paris"),
        ("Give me today's forecast for New York.", "weather", "today_weather", "New York"),
        ("Will it rain tomorrow in London?", "weather", "precipitation_probability", "London"),
        ("Give me a 4-day forecast for Oslo.", "weather", "multi_day_forecast", "Oslo"),
        ("Should I bring an umbrella in Tokyo tomorrow?", "weather", "recommendations", "Tokyo"),
        ("Weather in Almaty, Kazakhstan", "weather", "current_weather", "Almaty"),
    ],
)
def test_weather_queries_extract_domain_type_and_place(
    query: str, intent: str, task_type: str, location: str
) -> None:
    """Weather variants map to supported task types and preserve place names."""
    parsed = IntentParser().parse(query)

    assert parsed.intent == intent
    assert parsed.weather_task_type == task_type
    assert parsed.location == location


def test_explicit_country_code_is_extracted() -> None:
    """Recognized country names map to a bounded ISO country code."""
    parsed = IntentParser().parse("Weather in Almaty, Kazakhstan")

    assert parsed.country_code == "KZ"
    assert parsed.explicitly_supplied_parameters["country_code"] == "KZ"


@pytest.mark.parametrize(
    ("query", "operation", "topic", "category", "limit"),
    [
        ("latest headlines", "latest_headlines", None, None, None),
        ("News about climate change", "topic_search", "climate change", None, None),
        ("Show me AI news", "topic_search", "AI", None, None),
        ("Show me five AI news articles", "topic_search", "AI", None, 5),
        ("Give me three technology headlines", "category_news", None, "technology", 3),
        ("Five business articles please", "category_news", None, "business", 5),
        ("News about weather", "topic_search", "weather", None, None),
        ("What is happening in AI?", "topic_search", "AI", None, None),
    ],
)
def test_news_queries_extract_parameters(
    query: str,
    operation: str,
    topic: str | None,
    category: str | None,
    limit: int | None,
) -> None:
    """News topics and categories are not misclassified as weather requests."""
    parsed = IntentParser().parse(query)

    assert parsed.intent == "news"
    assert parsed.news_operation == operation
    assert parsed.news_topic == topic
    assert parsed.news_category == category
    assert parsed.article_limit == limit


@pytest.mark.parametrize(
    "query",
    [
        "Weather in Almaty and the latest news.",
        "Will it rain tomorrow in London, and what is happening in AI?",
        "Give me the weather in Paris and three technology headlines.",
        "Weather in Almaty and AI news.",
    ],
)
def test_combined_requests_extract_weather_and_news_independently(query: str) -> None:
    """Conjoined domain requests keep weather locations apart from news topics."""
    parsed = IntentParser().parse(query)

    assert parsed.intent == "both"
    assert parsed.location in {"Almaty", "London", "Paris"}
    assert parsed.news_operation is not None
    if "AI" in query:
        assert parsed.news_topic == "AI"
    if "technology" in query:
        assert parsed.news_category == "technology"


def test_conjunctions_inside_city_and_news_topic_are_preserved() -> None:
    """Domain splitting does not truncate city or topical phrases containing 'and'."""
    parsed = IntentParser().parse(
        "Weather in Kansas City and news about research and development"
    )

    assert parsed.intent == "both"
    assert parsed.location == "Kansas City"
    assert parsed.news_topic == "research and development"


def test_city_conjunction_is_not_mistaken_for_domain_separator() -> None:
    """Only the final conjunction introducing the news domain separates a place."""
    parsed = IntentParser().parse(
        "Weather in Research and Development City and latest headlines"
    )

    assert parsed.intent == "both"
    assert parsed.location == "Research and Development City"
    assert parsed.news_operation == "latest_headlines"


def test_weather_words_inside_news_topic_do_not_create_weather_intent() -> None:
    """A news topic mentioning weather and a place remains a news-only request."""
    parsed = IntentParser().parse("News about weather in London")

    assert parsed.intent == "news"
    assert parsed.news_topic == "weather in London"
    assert parsed.location is None


def test_capitalization_and_punctuation_are_normalized() -> None:
    """Ordinary punctuation and casing do not change rule matching."""
    parsed = IntentParser().parse("  wEaThEr IN LONDON, tomorrow?!  ")

    assert parsed.intent == "weather"
    assert parsed.location == "LONDON"
    assert parsed.weather_task_type == "tomorrow_weather"


@pytest.mark.parametrize(
    ("query", "expected_intent"),
    [
        ("hello!", "greeting"),
        ("What can you do?", "help"),
        ("", "clarification"),
        ("   ", "clarification"),
        ("Translate this paragraph into French", "unsupported"),
        ("And tomorrow?", "clarification"),
        ("Weather tomorrow?", "weather"),
    ],
)
def test_general_queries_and_missing_context(
    query: str, expected_intent: str
) -> None:
    """Greetings/help are separate from empty, unsupported, or ambiguous requests."""
    parsed = IntentParser().parse(query)

    assert parsed.intent == expected_intent
    if query in {"", "   ", "And tomorrow?"}:
        assert parsed.clarification_required


@pytest.mark.parametrize(
    "query",
    [
        "Show me five news articles about artificial intelligence",
        "Show me three technology news stories",
        "Give me the weather in Paris",
    ],
)
def test_new_explicit_domain_requests_are_not_followups_without_context(
    query: str,
) -> None:
    """Imperative phrasing must not turn a complete request into a context query."""
    parsed = IntentParser().parse(query, ConversationMemory())

    assert parsed.intent in {"weather", "news"}
    assert not parsed.clarification_required


def test_ambiguous_weather_query_without_location_requests_clarification() -> None:
    """A recognized weather request does not invent an omitted city."""
    parsed = IntentParser().parse("What's the weather tomorrow?")

    assert parsed.intent == "weather"
    assert parsed.location is None
    assert parsed.missing_required_parameters == ["location"]
    assert parsed.clarification_required


def test_news_locale_and_article_count() -> None:
    """Explicit language, country, and count hints are kept as parameters."""
    parsed = IntentParser().parse(
        "Show five technology headlines in French, country CA"
    )

    assert parsed.news_operation == "category_news"
    assert parsed.article_limit == 5
    assert parsed.language == "fr"
    assert parsed.news_country == "CA"


def test_followup_inherits_confirmed_weather_context() -> None:
    """A tomorrow follow-up carries the confirmed place, country and timezone."""
    memory = ConversationMemory()
    parsed_initial = IntentParser().parse("Weather in Almaty, Kazakhstan")
    memory.update_from_result(
        parsed_initial,
        _weather_success(
            name="Almaty",
            country_code="KZ",
            country="Kazakhstan",
            admin1="Almaty",
            timezone="Asia/Almaty",
            latitude=43.25,
            longitude=76.95,
        ),
    )

    followup = IntentParser().parse("And tomorrow?", memory)

    assert followup.intent == "weather"
    assert followup.weather_task_type == "tomorrow_weather"
    assert followup.location == "Almaty"
    assert followup.country_code == "KZ"
    assert followup.timezone == "Asia/Almaty"


def test_location_change_inherits_period_but_not_old_coordinates() -> None:
    """A new city retains the request period without reusing the old position."""
    memory = ConversationMemory()
    initial = IntentParser().parse("Weather in Paris for 3 days")
    memory.update_from_result(
        initial,
        _weather_success(
            name="Paris",
            country_code="FR",
            country="France",
            admin1="Ile-de-France",
            timezone="Europe/Paris",
            latitude=48.85,
            longitude=2.35,
        ),
    )

    changed = IntentParser().parse("What about London?", memory)

    assert changed.intent == "weather"
    assert changed.location == "London"
    assert changed.weather_task_type == "multi_day_forecast"
    assert changed.forecast_days == 3
    assert changed.latitude is None
    assert changed.longitude is None


def test_followup_without_context_requests_clarification() -> None:
    """A context-dependent follow-up cannot invent a location."""
    parsed = IntentParser().parse("And tomorrow?")

    assert parsed.intent == "clarification"
    assert parsed.missing_required_parameters == ["conversation_context"]


def test_news_more_inherits_topic_and_marks_no_deduplication_guarantee() -> None:
    """A follow-up requests more results but never promises unique articles."""
    memory = ConversationMemory()
    initial = IntentParser().parse("Show me AI news")
    memory.update_from_result(initial, _news_success(query="AI"))

    followup = IntentParser().parse("Give me five more.", memory)

    assert followup.intent == "news"
    assert followup.news_operation == "topic_search"
    assert followup.news_topic == "AI"
    assert followup.article_limit == 5
    assert followup.additional_articles_requested
    assert not followup.duplicate_exclusion_implemented


def test_five_more_inherits_context_and_count() -> None:
    """A terse count continuation remains a news request with prior context."""
    memory = ConversationMemory()
    initial = IntentParser().parse("Show me five news articles about AI")
    memory.update_from_result(initial, _news_success(query="AI"))

    followup = IntentParser().parse("five more", memory)

    assert followup.intent == "news"
    assert followup.news_topic == "AI"
    assert followup.article_limit == 5
    assert followup.additional_articles_requested


def test_explicit_fresh_news_search_is_not_a_continuation() -> None:
    """An explicit search starts fresh even when it uses the word 'more'."""
    memory = ConversationMemory()
    initial = IntentParser().parse("Show me AI news")
    memory.update_from_result(initial, _news_success(query="AI"))

    fresh = IntentParser().parse("Search for more news about AI", memory)

    assert fresh.intent == "news"
    assert fresh.news_topic == "AI"
    assert not fresh.additional_articles_requested
    assert "explicit-fresh-news-search" in fresh.matched_rules


@pytest.mark.parametrize(
    ("query", "domain"),
    [
        ("Refresh weather in Paris", "weather"),
        ("Refresh latest news about AI", "news"),
    ],
)
def test_explicit_refresh_requests_bypass_result_cache(
    query: str, domain: str
) -> None:
    parsed = IntentParser().parse(query)

    assert parsed.intent == domain
    assert parsed.refresh_requested is True
    assert "explicit-cache-refresh" in parsed.matched_rules


def test_news_category_followup_replaces_category() -> None:
    """A named category follow-up overrides the previous news category."""
    memory = ConversationMemory()
    initial = IntentParser().parse("Show me technology news")
    memory.update_from_result(initial, _news_success(category="technology"))

    followup = IntentParser().parse("What about business?", memory)

    assert followup.intent == "news"
    assert followup.news_operation == "category_news"
    assert followup.news_category == "business"
    assert followup.news_topic is None


def test_both_domain_context_supports_weather_followup() -> None:
    """A weather-specific follow-up uses weather context after a combined turn."""
    memory = ConversationMemory()
    parsed = IntentParser().parse("Weather in Almaty and AI news")
    memory.update_from_result(
        parsed,
        _weather_success(
            name="Almaty",
            country_code="KZ",
            country="Kazakhstan",
            admin1="Almaty",
            timezone="Asia/Almaty",
            latitude=43.25,
            longitude=76.95,
        ),
    )

    followup = IntentParser().parse("And tomorrow?", memory)

    assert parsed.intent == "both"
    assert followup.intent == "weather"
    assert followup.location == "Almaty"
    assert followup.weather_task_type == "tomorrow_weather"


def _weather_success(
    *,
    name: str,
    country_code: str,
    country: str,
    admin1: str,
    timezone: str,
    latitude: float,
    longitude: float,
):
    """Create an explicitly mocked successful Weather Agent result."""
    from agents.base_agent import AgentResult

    return AgentResult(
        agent_name="Weather Agent",
        task_id="weather-ok",
        execution_status="success",
        response="mock weather",
        structured_data={
            "location": {
                "name": name,
                "country_code": country_code,
                "country": country,
                "admin1": admin1,
                "timezone": timezone,
                "latitude": latitude,
                "longitude": longitude,
            },
            "timezone": timezone,
        },
        tools_invoked=["geocode_location", "get_weather"],
        execution_duration_seconds=0.1,
    )


def _news_success(*, query: str | None = None, category: str | None = None):
    """Create an explicitly mocked successful News Agent result."""
    from agents.base_agent import AgentResult

    return AgentResult(
        agent_name="News Agent",
        task_id="news-ok",
        execution_status="success",
        response="mock news",
        structured_data={"query": query, "category": category},
        tools_invoked=["get_latest_news"],
        execution_duration_seconds=0.1,
    )
