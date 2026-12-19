"""Deterministic tests for bounded provider-result caching."""

from datetime import datetime, timedelta, timezone

import pytest

from utils.cache import (
    GEOCODING_TTL_SECONDS,
    NEWS_TTL_SECONDS,
    WEATHER_TTL_SECONDS,
    InMemoryToolCache,
    tool_cache_ttl,
)


def test_cache_key_isolates_operation_and_all_request_parameters() -> None:
    key = InMemoryToolCache.make_key(
        "news",
        "search_news",
        {"topic": "AI   research", "limit": 5, "language": "EN", "country": "us"},
    )
    normalized_key = InMemoryToolCache.make_key(
        "NEWS",
        "SEARCH_NEWS",
        {"topic": " ai research ", "limit": 5, "language": "en", "country": "US"},
    )

    assert key == normalized_key
    assert key != InMemoryToolCache.make_key(
        "news",
        "search_news",
        {"topic": "AI research", "limit": 20, "language": "en", "country": "US"},
    )
    assert key != InMemoryToolCache.make_key(
        "news",
        "get_latest_news",
        {"topic": "AI research", "limit": 5, "language": "en", "country": "US"},
    )


def test_cache_returns_isolated_payload_and_original_provider_timestamp() -> None:
    now = datetime(2026, 12, 19, 10, tzinfo=timezone.utc)
    cache = InMemoryToolCache(utc_clock=lambda: now)
    value = {
        "retrieved_at": "2026-12-19T09:59:00+00:00",
        "articles": [{"title": "Original"}],
    }
    key = InMemoryToolCache.make_key("news", "search_news", {"topic": "AI"})
    cache.store(key, value, ttl_seconds=NEWS_TTL_SECONDS)
    value["articles"][0]["title"] = "Mutated after write"

    first = cache.lookup(key)
    assert first.hit is True
    assert first.value["articles"][0]["title"] == "Original"
    assert first.retrieved_at == datetime(2026, 12, 19, 9, 59, tzinfo=timezone.utc)

    first.value["articles"][0]["title"] = "Mutated after read"
    second = cache.lookup(key)
    assert second.value["articles"][0]["title"] == "Original"


def test_expired_entries_are_misses_with_expiry_metadata() -> None:
    clock = [100.0]
    wall_clock = [datetime(2026, 12, 19, tzinfo=timezone.utc)]
    cache = InMemoryToolCache(
        monotonic_clock=lambda: clock[0],
        utc_clock=lambda: wall_clock[0],
    )
    key = InMemoryToolCache.make_key("weather", "get_weather", {"latitude": 1})
    cache.store(key, {"current": {}}, ttl_seconds=5)

    clock[0] += 5
    wall_clock[0] += timedelta(seconds=5)
    lookup = cache.lookup(key)

    assert lookup.hit is False
    assert lookup.expired is True
    assert lookup.age_seconds == 5
    assert lookup.expires_at == datetime(
        2026, 12, 19, 0, 0, 5, tzinfo=timezone.utc
    )
    assert cache.size == 0


def test_cache_is_bounded_and_clearable() -> None:
    cache = InMemoryToolCache(max_entries=2)
    keys = [
        InMemoryToolCache.make_key("news", "search_news", {"topic": str(index)})
        for index in range(3)
    ]
    for key in keys:
        cache.store(key, {"status": "ok"}, ttl_seconds=30)

    assert cache.size == 2
    assert cache.lookup(keys[0]).hit is False
    assert cache.lookup(keys[2]).hit is True
    cache.clear()
    assert cache.size == 0


@pytest.mark.parametrize(
    ("server", "tool", "ttl"),
    [
        ("weather", "geocode_location", GEOCODING_TTL_SECONDS),
        ("weather", "get_weather", WEATHER_TTL_SECONDS),
        ("news", "search_news", NEWS_TTL_SECONDS),
        ("news", "get_latest_news", NEWS_TTL_SECONDS),
    ],
)
def test_provider_ttls_are_configured(server: str, tool: str, ttl: int) -> None:
    assert tool_cache_ttl(server, tool) == ttl


def test_unknown_tools_are_not_cached() -> None:
    assert tool_cache_ttl("weather", "unknown_tool") is None


def test_invalid_cache_configuration_is_rejected() -> None:
    with pytest.raises(ValueError):
        InMemoryToolCache(max_entries=0)
    with pytest.raises(ValueError):
        InMemoryToolCache().store("key", {}, ttl_seconds=0)
