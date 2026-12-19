"""Bounded, session-scoped conversational state for future orchestration."""

import re
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agents.base_agent import AgentResult


class TurnAgentResult(BaseModel):
    """Safe metadata for one agent result contributing to a user turn."""

    model_config = ConfigDict(extra="forbid")

    agent_name: str
    task_id: str
    status: str
    tools_invoked: list[str] = Field(default_factory=list)
    source_attribution: list[str] = Field(default_factory=list)
    execution_duration_seconds: float = Field(ge=0)


class ConversationTurn(BaseModel):
    """Minimal turn metadata; raw tool payloads and secrets are not retained."""

    model_config = ConfigDict(extra="forbid")

    user_query: str
    intent: str
    task_id: str | None = None
    result_status: str | None = None
    agent_results: list[TurnAgentResult] = Field(default_factory=list)
    recorded_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ConfirmedWeatherLocation(BaseModel):
    """Complete, successfully resolved location context for weather follow-ups."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    location_name: str
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    country_code: str | None = Field(default=None, pattern=r"^[A-Za-z]{2}$")
    country: str | None = None
    admin1: str | None = None
    timezone: str | None = None
    task_type: str | None = None
    forecast_days: int | None = Field(default=None, ge=2, le=16)

    @model_validator(mode="after")
    def normalize_country_code(self) -> "ConfirmedWeatherLocation":
        """Store ISO country codes consistently."""
        if self.country_code:
            self.country_code = self.country_code.upper()
        return self


class NewsRequestContext(BaseModel):
    """Last successful news query parameters for follow-up requests."""

    model_config = ConfigDict(extra="forbid")

    topic: str | None = None
    category: str | None = None
    limit: int = Field(default=5, ge=1, le=20)
    language: str = "en"
    country: str = "US"


class DisplayedNewsArticles(BaseModel):
    """Bounded article identifiers previously shown for one news context."""

    model_config = ConfigDict(extra="forbid")

    context_key: str
    topic: str | None = None
    category: str | None = None
    language: str
    country: str
    identifiers: list[str] = Field(default_factory=list)


class LocationCandidate(BaseModel):
    """Validated candidate held while a location clarification is pending."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    name: str
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    country_code: str | None = Field(default=None, pattern=r"^[A-Za-z]{2}$")
    country: str | None = None
    admin1: str | None = None
    timezone: str | None = None

    @model_validator(mode="after")
    def normalize_country_code(self) -> "LocationCandidate":
        """Normalize an optional country code."""
        if self.country_code:
            self.country_code = self.country_code.upper()
        return self


class PendingLocationClarification(BaseModel):
    """Original weather request and real candidates returned by WeatherAgent."""

    model_config = ConfigDict(extra="forbid")

    clarification_type: Literal["location_selection"] = "location_selection"
    requested_location: str
    original_query: str
    weather_task_type: str = "current_weather"
    forecast_days: int | None = Field(default=None, ge=2, le=16)
    country_code: str | None = None
    candidates: list[LocationCandidate]


class LastTaskMetadata(BaseModel):
    """Small safe summary of the most recently handled task and result."""

    model_config = ConfigDict(extra="forbid")

    task_id: str | None = None
    domain: str | None = None
    status: str | None = None
    tools_invoked: list[str] = Field(default_factory=list)
    task_type: str | None = None
    query: str | None = None


class ConversationState(BaseModel):
    """Snapshot of one independent conversation's bounded short-term state."""

    model_config = ConfigDict(extra="forbid")

    conversation_id: str
    turns: list[ConversationTurn] = Field(default_factory=list)
    weather_context: ConfirmedWeatherLocation | None = None
    news_context: NewsRequestContext | None = None
    displayed_news_articles: list[DisplayedNewsArticles] = Field(
        default_factory=list
    )
    last_active_domain: str | None = None
    pending_location_clarification: PendingLocationClarification | None = None
    last_task: LastTaskMetadata = Field(default_factory=LastTaskMetadata)


class LocationSelectionOutcome(BaseModel):
    """Result of matching a user clarification answer to stored candidates."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    status: Literal["no_pending", "selected", "unresolved"]
    candidate: LocationCandidate | None = None
    pending: PendingLocationClarification | None = None
    message: str | None = None


class ConversationMemory:
    """Manage independent, bounded conversation state in process memory only."""

    def __init__(
        self,
        conversation_id: str | None = None,
        *,
        max_turns: int = 20,
        max_news_contexts: int = 20,
        max_article_identifiers_per_context: int = 200,
    ) -> None:
        """Create a fresh session; no state is shared between instances."""
        if max_turns < 1:
            raise ValueError("max_turns must be at least one.")
        if max_news_contexts < 1:
            raise ValueError("max_news_contexts must be at least one.")
        if max_article_identifiers_per_context < 1:
            raise ValueError(
                "max_article_identifiers_per_context must be at least one."
            )
        self.max_turns = max_turns
        self.max_news_contexts = max_news_contexts
        self.max_article_identifiers_per_context = (
            max_article_identifiers_per_context
        )
        self._state = ConversationState(
            conversation_id=conversation_id or uuid4().hex
        )

    @property
    def conversation_id(self) -> str:
        """Return this memory object's session identifier."""
        return self._state.conversation_id

    @property
    def state(self) -> ConversationState:
        """Return a deep, validated copy suitable for inspection or logging."""
        return self.snapshot()

    def snapshot(self) -> ConversationState:
        """Return an isolated typed state snapshot."""
        return self._state.model_copy(deep=True)

    def reset(self) -> None:
        """Clear all conversational state while retaining the session identifier."""
        self._state = ConversationState(conversation_id=self._state.conversation_id)

    def record_turn(
        self,
        user_query: str,
        parsed_intent: Any,
        result: AgentResult | None = None,
    ) -> None:
        """Record bounded turn metadata and optionally apply a completed result."""
        intent_values = _model_values(parsed_intent)
        intent = _value(intent_values, "intent") or "unknown"
        self._state.turns.append(
            ConversationTurn(
                user_query=user_query,
                intent=intent,
                task_id=result.task_id if result else None,
                result_status=result.execution_status if result else None,
            )
        )
        self._state.turns = self._state.turns[-self.max_turns :]
        self._state.last_active_domain = intent
        if result is not None:
            self.update_from_result(parsed_intent, result)

    def update_from_result(self, parsed_intent: Any, result: AgentResult) -> None:
        """Update contexts only from successful, structurally valid agent results."""
        values = _model_values(parsed_intent)
        intent = _value(values, "intent")
        domain = _domain_for_result(intent, result.agent_name)
        task_type = _value(values, "weather_task_type") or _value(
            values, "news_operation"
        )
        query = _value(values, "original_query")
        self._state.last_task = LastTaskMetadata(
            task_id=result.task_id,
            domain=domain,
            status=result.execution_status,
            tools_invoked=list(result.tools_invoked),
            task_type=task_type,
            query=query,
        )
        if self._state.turns and self._state.turns[-1].user_query == query:
            turn = self._state.turns[-1]
            if not any(item.task_id == result.task_id for item in turn.agent_results):
                turn.agent_results.append(
                    TurnAgentResult(
                        agent_name=result.agent_name,
                        task_id=result.task_id,
                        status=result.execution_status,
                        tools_invoked=list(result.tools_invoked),
                        source_attribution=list(result.source_attribution),
                        execution_duration_seconds=result.execution_duration_seconds,
                    )
                )
            if turn.task_id is None:
                turn.task_id = result.task_id
                turn.result_status = result.execution_status

        if (
            result.execution_status == "clarification_required"
            and domain == "weather"
        ):
            self._store_pending_location(values, result)
            self._state.last_active_domain = "weather"
            return

        if result.execution_status not in {"success", "partial_success"}:
            return

        if domain == "weather":
            self._store_weather_context(values, result)
        elif domain == "news":
            self._store_news_context(values, result)
        if domain:
            self._state.last_active_domain = domain

    def _store_pending_location(
        self, parsed_values: dict[str, Any], result: AgentResult
    ) -> None:
        """Keep the original request and validated candidates pending selection."""
        raw_candidates = result.structured_data.get("candidates")
        if not isinstance(raw_candidates, list):
            return
        candidates: list[LocationCandidate] = []
        for raw in raw_candidates:
            if not isinstance(raw, Mapping):
                continue
            try:
                candidates.append(LocationCandidate.model_validate(raw))
            except ValueError:
                continue
        requested = (
            _value(parsed_values, "location")
            or result.structured_data.get("query")
        )
        original_query = _value(parsed_values, "original_query") or ""
        if not isinstance(requested, str) or not requested or not candidates:
            return
        task_type = _value(parsed_values, "weather_task_type") or "current_weather"
        forecast_days = _value(parsed_values, "forecast_days")
        country_code = _value(parsed_values, "country_code")
        self._state.pending_location_clarification = PendingLocationClarification(
            requested_location=requested,
            original_query=original_query,
            weather_task_type=task_type,
            forecast_days=forecast_days,
            country_code=country_code,
            candidates=candidates,
        )

    def _store_weather_context(
        self, parsed_values: dict[str, Any], result: AgentResult
    ) -> None:
        """Store a location only when a successful result contains valid coordinates."""
        location = result.structured_data.get("location")
        if not isinstance(location, Mapping):
            return
        latitude = location.get("latitude")
        longitude = location.get("longitude")
        name = location.get("name") or location.get("location_name")
        if not isinstance(name, str) or not name:
            name = _value(parsed_values, "location")
        if (
            not isinstance(name, str)
            or isinstance(latitude, bool)
            or not isinstance(latitude, (int, float))
            or isinstance(longitude, bool)
            or not isinstance(longitude, (int, float))
        ):
            return
        previous = self._state.weather_context
        same_confirmed_place = bool(
            previous
            and previous.latitude == latitude
            and previous.longitude == longitude
        )
        country_code = location.get("country_code") or _value(
            parsed_values, "country_code"
        )
        if country_code is None and same_confirmed_place:
            country_code = previous.country_code
        if country_code is None and self._state.pending_location_clarification:
            country_code = (
                self._state.pending_location_clarification.country_code
            )
        try:
            confirmed = ConfirmedWeatherLocation(
                location_name=name,
                latitude=latitude,
                longitude=longitude,
                country_code=country_code,
                country=(
                    location.get("country")
                    or (_value(parsed_values, "country") if same_confirmed_place else None)
                    or (previous.country if same_confirmed_place else None)
                ),
                admin1=(
                    location.get("admin1")
                    or (_value(parsed_values, "admin1") if same_confirmed_place else None)
                    or (previous.admin1 if same_confirmed_place else None)
                ),
                timezone=(
                    location.get("timezone")
                    or result.structured_data.get("timezone")
                    or _value(parsed_values, "timezone")
                    or (previous.timezone if same_confirmed_place else None)
                ),
                task_type=_value(parsed_values, "weather_task_type"),
                forecast_days=_value(parsed_values, "forecast_days"),
            )
        except ValueError:
            return
        self._state.weather_context = confirmed
        self._state.pending_location_clarification = None

    def _store_news_context(
        self, parsed_values: dict[str, Any], result: AgentResult
    ) -> None:
        """Update topic/category context only after successful news retrieval."""
        data = result.structured_data
        try:
            self._state.news_context = NewsRequestContext(
                topic=data.get("query") or _value(parsed_values, "news_topic"),
                category=data.get("category") or _value(parsed_values, "news_category"),
                limit=(
                    _value(parsed_values, "article_limit")
                    or 5
                ),
                language=_value(parsed_values, "language") or "en",
                country=_value(parsed_values, "news_country") or "US",
            )
        except ValueError:
            return

    def try_resolve_location_selection(self, query: str) -> LocationSelectionOutcome:
        """Uniquely resolve an explicit candidate answer and confirm its location."""
        pending = self._state.pending_location_clarification
        if pending is None:
            return LocationSelectionOutcome(status="no_pending")
        if not _looks_like_candidate_selection(query, pending.candidates):
            return LocationSelectionOutcome(status="no_pending")

        selected = _match_candidate(query, pending.candidates)
        if selected is None:
            return LocationSelectionOutcome(
                status="unresolved",
                pending=pending.model_copy(deep=True),
                message="The selection does not uniquely identify an available candidate.",
            )

        self._state.weather_context = ConfirmedWeatherLocation(
            location_name=selected.name,
            latitude=selected.latitude,
            longitude=selected.longitude,
            country_code=selected.country_code or pending.country_code,
            country=selected.country,
            admin1=selected.admin1,
            timezone=selected.timezone,
            task_type=pending.weather_task_type,
            forecast_days=pending.forecast_days,
        )
        self._state.pending_location_clarification = None
        self._state.last_active_domain = "weather"
        return LocationSelectionOutcome(
            status="selected",
            candidate=selected.model_copy(deep=True),
            pending=pending.model_copy(deep=True),
        )

    def clear_pending_clarification(self) -> None:
        """Cancel a stale clarification after a new, unrelated explicit request."""
        self._state.pending_location_clarification = None

    def clear_displayed_article_history(self) -> None:
        """Clear continuation-deduplication IDs without resetting other context."""
        self._state.displayed_news_articles.clear()

    def displayed_article_identifiers(
        self,
        *,
        topic: str | None,
        category: str | None,
        language: str,
        country: str,
    ) -> set[str]:
        """Return identifiers previously displayed for exactly this news context."""
        key = _news_context_key(topic, category, language, country)
        entry = next(
            (
                item
                for item in self._state.displayed_news_articles
                if item.context_key == key
            ),
            None,
        )
        return set(entry.identifiers) if entry is not None else set()

    def record_displayed_articles(
        self,
        *,
        topic: str | None,
        category: str | None,
        language: str,
        country: str,
        identifiers: list[str],
    ) -> int:
        """Remember only valid, final-response article IDs within configured bounds."""
        key = _news_context_key(topic, category, language, country)
        normalized = [
            identifier
            for raw in identifiers
            if isinstance(raw, str)
            and (identifier := normalize_article_identifier(raw))
        ]
        if not normalized:
            return 0

        entry = next(
            (
                item
                for item in self._state.displayed_news_articles
                if item.context_key == key
            ),
            None,
        )
        before = set(entry.identifiers) if entry is not None else set()
        merged = list(entry.identifiers) if entry is not None else []
        seen = set(merged)
        for identifier in normalized:
            if identifier not in seen:
                merged.append(identifier)
                seen.add(identifier)
        merged = merged[-self.max_article_identifiers_per_context :]

        if entry is not None:
            self._state.displayed_news_articles.remove(entry)
        self._state.displayed_news_articles.append(
            DisplayedNewsArticles(
                context_key=key,
                topic=topic,
                category=category,
                language=language.lower(),
                country=country.upper(),
                identifiers=merged,
            )
        )
        self._state.displayed_news_articles = self._state.displayed_news_articles[
            -self.max_news_contexts :
        ]
        return len(set(normalized) - before)


def _model_values(value: Any) -> dict[str, Any]:
    """Normalize a Pydantic model or mapping without retaining arbitrary payloads."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="python")
    if isinstance(value, Mapping):
        return dict(value)
    return {}


def _value(values: Mapping[str, Any], key: str) -> Any:
    """Read an optional structured field."""
    return values.get(key)


def _domain_for_result(intent: Any, agent_name: str) -> str | None:
    """Choose one specialized domain from intent metadata and agent identity."""
    if intent in {"weather", "news"}:
        return intent
    if intent == "both":
        if "weather" in agent_name.casefold():
            return "weather"
        if "news" in agent_name.casefold():
            return "news"
    if "weather" in agent_name.casefold():
        return "weather"
    if "news" in agent_name.casefold():
        return "news"
    return None


def normalize_article_identifier(identifier: str) -> str:
    """Preserve redirect URL path/query; normalize only scheme and fragment."""
    normalized = identifier.strip()
    if not normalized:
        return ""
    parsed = urlsplit(normalized)
    if parsed.scheme.lower() in {"http", "https"} and parsed.netloc:
        return urlunsplit(
            (parsed.scheme.lower(), parsed.netloc, parsed.path, parsed.query, "")
        )
    return normalized


def _news_context_key(
    topic: str | None, category: str | None, language: str, country: str
) -> str:
    """Build a stable key without conflating topics, categories, or locales."""
    values = (
        (topic or "").strip().casefold(),
        (category or "").strip().casefold(),
        language.strip().lower(),
        country.strip().upper(),
    )
    return "\x1f".join(values)


def _looks_like_candidate_selection(
    query: str, candidates: list[LocationCandidate]
) -> bool:
    """Require selection-shaped language before matching pending candidates."""
    normalized = query.strip().casefold()
    return bool(
        re.fullmatch(r"\d+[.!]?", normalized)
        or re.fullmatch(
            r"(?:the\s+)?(?:first|second|third|fourth|fifth|last)(?:\s+one)?[.!]?",
            normalized,
        )
        or re.match(r"^(?:the\s+)?one\s+in\s+.+[.!]?$", normalized)
        or re.match(r"^(?:select|choose|i mean|the city is)\s+.+$", normalized)
        or any(
            re.search(
                rf"\b{re.escape(value.casefold())}\b",
                normalized,
            )
            for candidate in candidates
            for value in (
                candidate.name,
                candidate.admin1,
                candidate.country,
                candidate.country_code,
            )
            if value and len(value) > 1
        )
    )


def _match_candidate(
    query: str, candidates: list[LocationCandidate]
) -> LocationCandidate | None:
    """Return a single candidate match, never a best guess among ties."""
    normalized = re.sub(r"[^\w\s'-]", " ", query.casefold())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    ordinal = re.fullmatch(
        r"(?:the\s+)?(first|second|third|fourth|fifth|last)(?:\s+one)?",
        normalized,
    )
    index: int | None = None
    if normalized.isdigit():
        index = int(normalized) - 1
    elif ordinal:
        choices = {"first": 0, "second": 1, "third": 2, "fourth": 3, "fifth": 4}
        index = (
            len(candidates) - 1
            if ordinal.group(1) == "last"
            else choices[ordinal.group(1)]
        )
    if index is not None:
        return candidates[index] if 0 <= index < len(candidates) else None

    query_terms = [
        term
        for term in re.findall(r"[a-z0-9]+", normalized)
        if term
        not in {
            "the",
            "one",
            "in",
            "at",
            "of",
            "please",
            "select",
            "choose",
            "i",
            "mean",
            "city",
        }
    ]
    if not query_terms:
        return None
    clean_query = " ".join(query_terms)
    scores: list[tuple[int, LocationCandidate]] = []
    for candidate in candidates:
        fields = {
            " ".join(re.findall(r"[a-z0-9]+", value.casefold())): value
            for value in (
                candidate.name,
                candidate.admin1 or "",
                candidate.country or "",
                candidate.country_code or "",
            )
            if value
        }
        field_terms = [
            set(re.findall(r"[a-z0-9]+", field.casefold()))
            for field in fields.values()
        ]
        score = sum(
            1
            for term in query_terms
            if any(term in field for field in field_terms)
        )
        if clean_query in fields:
            score += 100
        if score:
            scores.append((score, candidate))
    if not scores:
        return None
    maximum = max(score for score, _ in scores)
    best = [candidate for score, candidate in scores if score == maximum]
    return best[0] if len(best) == 1 else None
