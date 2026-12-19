"""Bounded in-memory cache for validated MCP tool results."""

import json
import threading
import time
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping

DEFAULT_MAX_ENTRIES = 512
GEOCODING_TTL_SECONDS = 24 * 60 * 60
WEATHER_TTL_SECONDS = 5 * 60
NEWS_TTL_SECONDS = 2 * 60


@dataclass(frozen=True)
class CacheLookup:
    """Isolated cache lookup result with freshness metadata."""

    hit: bool
    value: Any = None
    age_seconds: float | None = None
    retrieved_at: datetime | None = None
    expires_at: datetime | None = None
    expired: bool = False


@dataclass(frozen=True)
class _CacheEntry:
    """Internal immutable cache metadata; payload is copied on every boundary."""

    value: Any
    stored_monotonic: float
    expires_monotonic: float
    retrieved_at: datetime
    expires_at: datetime


class InMemoryToolCache:
    """Store only validated provider results with per-entry TTL and size bounds."""

    def __init__(
        self,
        *,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        monotonic_clock: Callable[[], float] = time.monotonic,
        utc_clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        """Create a bounded cache with injectable clocks for deterministic tests."""
        if max_entries < 1:
            raise ValueError("max_entries must be at least one.")
        self.max_entries = max_entries
        self._monotonic_clock = monotonic_clock
        self._utc_clock = utc_clock
        self._entries: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._lock = threading.RLock()

    @staticmethod
    def make_key(
        server_name: str, tool_name: str, arguments: Mapping[str, Any]
    ) -> str:
        """Build a stable key containing the server, operation, and normalized args."""
        normalized = _normalize_arguments(arguments)
        return json.dumps(
            [server_name.casefold(), tool_name.casefold(), normalized],
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )

    def lookup(self, key: str, *, remove_expired: bool = True) -> CacheLookup:
        """Return a deep-copied value, or explicit miss/expiry metadata."""
        now = self._monotonic_clock()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return CacheLookup(hit=False)
            age = max(0.0, now - entry.stored_monotonic)
            if now >= entry.expires_monotonic:
                if remove_expired:
                    del self._entries[key]
                return CacheLookup(
                    hit=False,
                    age_seconds=age,
                    retrieved_at=entry.retrieved_at,
                    expires_at=entry.expires_at,
                    expired=True,
                )
            self._entries.move_to_end(key)
            return CacheLookup(
                hit=True,
                value=deepcopy(entry.value),
                age_seconds=age,
                retrieved_at=entry.retrieved_at,
                expires_at=entry.expires_at,
            )

    def store(
        self,
        key: str,
        value: Any,
        *,
        ttl_seconds: float,
        retrieved_at: datetime | str | None = None,
    ) -> datetime:
        """Store a validated result and return its UTC expiry timestamp."""
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be greater than zero.")
        now_monotonic = self._monotonic_clock()
        now_utc = _as_utc(self._utc_clock())
        provider_time = _parse_datetime(retrieved_at) or _payload_timestamp(value) or now_utc
        expires_at = now_utc + timedelta(seconds=ttl_seconds)
        entry = _CacheEntry(
            value=deepcopy(value),
            stored_monotonic=now_monotonic,
            expires_monotonic=now_monotonic + ttl_seconds,
            retrieved_at=provider_time,
            expires_at=expires_at,
        )
        with self._lock:
            self._entries.pop(key, None)
            self._entries[key] = entry
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
        return expires_at

    def clear(self) -> None:
        """Clear all cached provider data."""
        with self._lock:
            self._entries.clear()

    @property
    def size(self) -> int:
        """Return the number of unexpired entries currently retained."""
        now = self._monotonic_clock()
        with self._lock:
            expired_keys = [
                key
                for key, entry in self._entries.items()
                if now >= entry.expires_monotonic
            ]
            for key in expired_keys:
                del self._entries[key]
            return len(self._entries)


def tool_cache_ttl(server_name: str, tool_name: str) -> int | None:
    """Return the documented provider-result TTL for a known MCP tool."""
    server, tool = server_name.casefold(), tool_name.casefold()
    if server == "weather" and tool == "geocode_location":
        return GEOCODING_TTL_SECONDS
    if server == "weather" and tool == "get_weather":
        return WEATHER_TTL_SECONDS
    if server == "news" and tool in {"get_latest_news", "search_news"}:
        return NEWS_TTL_SECONDS
    return None


def _normalize_arguments(value: Any, key: str | None = None) -> Any:
    if isinstance(value, Mapping):
        return {
            str(name): _normalize_arguments(item, str(name))
            for name, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_normalize_arguments(item) for item in value]
    if isinstance(value, str):
        normalized = value.strip()
        normalized_key = (key or "").casefold()
        if normalized_key in {"country", "country_code"}:
            return normalized.upper()
        if normalized_key == "language":
            return normalized.lower()
        if normalized_key in {"name", "topic", "category"}:
            return " ".join(normalized.casefold().split())
        return normalized
    if value is None or isinstance(value, (bool, int, float)):
        return value
    raise TypeError(f"Unsupported cache-key value type: {type(value).__name__}.")


def _parse_datetime(value: datetime | str | None) -> datetime | None:
    if isinstance(value, datetime):
        return _as_utc(value)
    if isinstance(value, str):
        try:
            return _as_utc(datetime.fromisoformat(value.replace("Z", "+00:00")))
        except ValueError:
            return None
    return None


def _payload_timestamp(value: Any) -> datetime | None:
    if isinstance(value, Mapping):
        return _parse_datetime(value.get("retrieved_at"))
    return None


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)
